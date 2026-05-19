"""Hadamard-rotation variant of pseudo-quantized linear.

Companion to paroquant.module.PseudoQuantizedLinear. Replaces the learned
Givens rotations with a fixed normalized Hadamard matrix applied within each
group. Other learnable components (channel_scales, weight ft, quantizer) are
identical to the Givens variant.

Designed for stress-testing ParoQuant's "Givens is universally better than
Hadamard" claim by enabling a direct head-to-head PPL comparison under the
same optimization framework.
"""

import torch
from torch import nn
from typing import Optional
from torch.utils.checkpoint import checkpoint

from .util import get_named_linears
from .quantizer import UniformAffineQuantizer


class HadamardQuantizedLinear(nn.Module):
    """Pseudo-quantized linear layer using a fixed Hadamard rotation per group."""

    def __init__(
        self,
        linear: nn.Linear,
        channel_scales: Optional[torch.Tensor],
        *,
        group_size: int,
        n_bits: int,
    ) -> None:
        super().__init__()
        self.enable_checkpoint = False
        self.weight = nn.Parameter(linear.weight.clone())
        self.in_feat = self.weight.shape[1]
        self.out_feat = self.weight.shape[0]
        assert self.in_feat % group_size == 0
        gs_int = int(group_size) if isinstance(group_size, torch.Tensor) else int(group_size)
        assert gs_int > 0 and (gs_int & (gs_int - 1)) == 0, (
            f"group_size must be a power of 2 for Hadamard, got {gs_int}"
        )
        assert self.weight.dtype == torch.float16 or self.weight.dtype == torch.float32

        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.bias = nn.Parameter(linear.bias.clone())

        if channel_scales is None:
            channel_scales = torch.ones(
                self.in_feat, device="cuda", dtype=self.weight.dtype
            )
        self.channel_scales = nn.Parameter(channel_scales)

        H = self._make_hadamard(gs_int).to(device="cuda", dtype=self.weight.dtype)
        self.register_buffer("hadamard_matrix", H)

        self.quantizer: Optional[UniformAffineQuantizer] = None
        self.register_buffer("quantizer_optim_enabled", torch.tensor(False))
        n_bits_t = n_bits if isinstance(n_bits, torch.Tensor) else torch.tensor(n_bits)
        gs_t = group_size if isinstance(group_size, torch.Tensor) else torch.tensor(group_size)
        self.register_buffer("n_bits", n_bits_t)
        self.register_buffer("group_size", gs_t)

    @staticmethod
    def _make_hadamard(N: int) -> torch.Tensor:
        H = torch.ones(1, 1)
        size = 1
        while size < N:
            H = torch.cat(
                [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0
            )
            size *= 2
        return H / (N ** 0.5)

    def _apply_hadamard(self, weight: torch.Tensor) -> torch.Tensor:
        out_feat, in_feat = weight.shape
        N = int(self.group_size.item())
        num_groups = in_feat // N
        return (
            weight.view(out_feat, num_groups, N) @ self.hadamard_matrix
        ).view(out_feat, in_feat)

    def forward(
        self, x: torch.Tensor, weight_update: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self.weight
        if weight_update is not None:
            weight = weight + weight_update
        weight = self._pseudo_quantize(weight)
        x = self.checkpointed(torch.matmul, x, weight.T)
        if getattr(self, "bias", None) is not None:
            x = x + self.bias
        return x

    def _pseudo_quantize(self, weight: torch.Tensor) -> torch.Tensor:
        weight = weight * self.channel_scales
        weight = self.checkpointed(self._apply_hadamard, weight)
        if self.quantizer_optim_enabled or self.quantizer is not None:
            assert self.quantizer is not None, "Quantizer should be initialized."
            self.quantizer.enable_checkpoint = self.enable_checkpoint
            weight = self.quantizer(weight)
        else:
            weight = self.checkpointed(
                UniformAffineQuantizer.pseudo_quantize,
                weight,
                self.n_bits,
                self.group_size,
            )
        weight = self.checkpointed(self._apply_hadamard, weight)
        weight = weight / self.channel_scales.view(1, -1)
        return weight

    def set_optim_enabled(
        self,
        *,
        weight: bool = False,
        bias: bool = False,
        angles: bool = False,
        channel_scales: bool = False,
        quantizer: bool = False,
    ) -> None:
        self.weight.requires_grad = weight
        if self.bias is not None:
            self.bias.requires_grad = bias
        self.channel_scales.requires_grad = channel_scales

        if quantizer and self.quantizer is None:
            w = self.weight
            w = w * self.channel_scales.view(1, -1)
            w = self._apply_hadamard(w)
            self.quantizer = UniformAffineQuantizer(
                w,
                n_bits=self.n_bits,
                group_size=self.group_size,
            )

        if self.quantizer:
            self.quantizer.set_optim_enabled(quantizer)
        self.quantizer_optim_enabled = torch.tensor(quantizer)

    def get_optim_params(self, name: str) -> list[nn.Parameter]:
        if name == "weight":
            return [self.weight]
        elif name == "bias":
            return [self.bias]
        elif name == "angles":
            return []
        elif name == "channel_scales":
            return [self.channel_scales]
        elif name == "quantizer":
            return self.quantizer.optim_params()
        else:
            raise ValueError(f"Unknown parameter group: {name}")

    @classmethod
    def from_state_dict(cls, state_dict: dict) -> "HadamardQuantizedLinear":
        weight: torch.Tensor = state_dict["weight"]
        has_bias: bool = "bias" in state_dict and state_dict["bias"] is not None
        linear = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=has_bias,
            device=weight.device,
            dtype=weight.dtype,
        )
        linear.weight.data.copy_(weight)
        if has_bias:
            linear.bias.data.copy_(state_dict["bias"])

        group_size = state_dict["group_size"]
        n_bits = state_dict["n_bits"]
        channel_scales = state_dict["channel_scales"]

        qlinear = cls(
            linear,
            channel_scales,
            group_size=group_size,
            n_bits=n_bits,
        )
        if "quantizer.scale" in state_dict:
            qlinear.set_optim_enabled(quantizer=True)
        qlinear.load_state_dict(state_dict, strict=False)
        return qlinear

    @torch.no_grad()
    def reset_angles_by_mask(self):
        pass

    def checkpointed(self, fn, *args) -> torch.Tensor:
        if torch.is_grad_enabled() and self.enable_checkpoint:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @torch.no_grad()
    def pseudo_weight(self) -> torch.Tensor:
        return self._pseudo_quantize(self.weight).detach()


@torch.no_grad()
def reset_angles_by_mask_hadamard(module: nn.Module) -> None:
    """No-op for Hadamard variant. Provided for parity with Givens callback."""
    pass
