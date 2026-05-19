"""Benchmark pseudo-quantization wall-time and memory: Givens vs Hadamard.

For each saved layer-wise .pt file from prior stress runs, loads the
corresponding quantized linear module and measures the median latency,
peak memory, and theoretical FLOP count of its _pseudo_quantize operation.

Combined with known PPL values, produces a (accuracy, speed, memory)
Pareto comparison for ParoQuant's Givens vs fixed Hadamard.

Run inside docker (needs CUDA).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.append(Path(__file__).parent.parent.as_posix())

from paroquant.module import PseudoQuantizedLinear
from paroquant.module_hadamard import HadamardQuantizedLinear


CONFIGS = [
    {"name": "givens_g128_nr2", "pt": "output/stress/Qwen3-0.6B/0.self_attn.q_proj.pt"},
    {"name": "givens_g128_nr8", "pt": "output/run7_givens_g128/Qwen3-0.6B/0.self_attn.q_proj.pt"},
    {"name": "givens_g64_nr8",  "pt": "output/run7_givens_g64/Qwen3-0.6B/0.self_attn.q_proj.pt"},
    {"name": "hadamard_g128",   "pt": "output/run7_hadamard_g128/Qwen3-0.6B/0.self_attn.q_proj.pt"},
    {"name": "hadamard_g64",    "pt": "output/run7_hadamard_g64/Qwen3-0.6B/0.self_attn.q_proj.pt"},
    {"name": "hadamard_g32",    "pt": "output/run7_hadamard_g32/Qwen3-0.6B/0.self_attn.q_proj.pt"},
]

PPL_LOOKUP = {
    "givens_g128_nr2": 23.53,
    "givens_g128_nr8": 23.33,
    "givens_g64_nr8":  22.66,
    "hadamard_g128":   22.80,
    "hadamard_g64":    22.64,
    "hadamard_g32":    22.27,
}


def load_module(pt_path: str):
    sd = torch.load(pt_path, weights_only=False, map_location="cuda")
    if "pairs_grouped" in sd:
        return PseudoQuantizedLinear.from_state_dict(sd), "givens"
    return HadamardQuantizedLinear.from_state_dict(sd), "hadamard"


@torch.no_grad()
def benchmark_module(module, n_warmup: int = 100, n_iter: int = 1000):
    module.cuda()
    weight = module.weight

    for _ in range(n_warmup):
        _ = module._pseudo_quantize(weight)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(n_iter):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = module._pseudo_quantize(weight)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    times.sort()
    median = times[len(times) // 2]
    mean = sum(times) / len(times)
    p95 = times[int(len(times) * 0.95)]
    return {
        "n_iter": n_iter,
        "median_us": median * 1e6,
        "mean_us": mean * 1e6,
        "p95_us": p95 * 1e6,
        "peak_mem_mb": peak_mem_mb,
        "weight_shape": tuple(weight.shape),
    }


def theoretical_flops(method: str, weight_shape: tuple, group_size: int, num_rotations):
    out_feat, in_feat = weight_shape
    if method == "givens":
        rotation = 6 * num_rotations * (in_feat // 2) * out_feat * 2
    else:
        rotation = 2 * out_feat * in_feat * group_size
    scale = 2 * out_feat * in_feat
    quant = 3 * out_feat * in_feat
    return rotation + scale + quant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-warmup", type=int, default=100)
    parser.add_argument("--n-iter", type=int, default=1000)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for cfg in CONFIGS:
        pt_path = cfg["pt"]
        if not Path(pt_path).exists():
            print(f"SKIP: {pt_path} not found")
            continue

        print(f"\n=== {cfg['name']} ===")
        module, method = load_module(pt_path)
        group_size = int(module.group_size.item())
        if method == "givens":
            num_rot = int(module.num_rotations.item())
        else:
            num_rot = None

        timing = benchmark_module(module, n_warmup=args.n_warmup, n_iter=args.n_iter)
        flops = theoretical_flops(method, timing["weight_shape"], group_size, num_rot)
        gflops_per_sec = flops / (timing["median_us"] * 1e-6) / 1e9

        result = {
            "name": cfg["name"],
            "pt": pt_path,
            "method": method,
            "group_size": group_size,
            "num_rotations": num_rot,
            "ppl_wiki": PPL_LOOKUP.get(cfg["name"]),
            **timing,
            "theoretical_flops": flops,
            "gflops_per_sec": gflops_per_sec,
        }
        results.append(result)

        print(f"  method={method}, group={group_size}, num_rot={num_rot}")
        print(f"  PPL (wiki):       {result['ppl_wiki']}")
        print(f"  Latency median:   {timing['median_us']:.2f} us")
        print(f"  Latency mean:     {timing['mean_us']:.2f} us")
        print(f"  Peak mem:         {timing['peak_mem_mb']:.2f} MB")
        print(f"  Theoretical FLOPs: {flops:,}")
        print(f"  Effective GFLOP/s: {gflops_per_sec:.2f}")
        del module
        torch.cuda.empty_cache()

    with open(output_dir / "timings.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = []
    lines.append("Run 9 - Speed x Accuracy Pareto for Givens vs Hadamard")
    lines.append("Module benchmarked: 0.self_attn.q_proj (single representative)")
    lines.append("Measurement: median over 1000 iterations of _pseudo_quantize, FP16")
    lines.append("PPL: wikitext2 @ seqlen 2048 (from prior runs)")
    lines.append("")
    header = (
        f"{'Config':<22} {'group':>6} {'num_rot':>8} {'PPL':>7} "
        f"{'lat_us':>10} {'mem_MB':>8} {'FLOPs(M)':>10} {'GFLOP/s':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        lines.append(
            f"{r['name']:<22} {r['group_size']:>6} {str(r['num_rotations'] or '-'):>8} "
            f"{r['ppl_wiki']:>7.2f} {r['median_us']:>10.2f} "
            f"{r['peak_mem_mb']:>8.2f} {r['theoretical_flops']/1e6:>10.3f} "
            f"{r['gflops_per_sec']:>10.2f}"
        )

    lines.append("")
    lines.append("Pareto analysis (lower PPL AND lower latency = dominates):")
    for r in results:
        dominators = []
        for r2 in results:
            if r is r2:
                continue
            same_or_better_acc = r2["ppl_wiki"] <= r["ppl_wiki"]
            same_or_better_speed = r2["median_us"] <= r["median_us"]
            strictly_better = (
                r2["ppl_wiki"] < r["ppl_wiki"]
                or r2["median_us"] < r["median_us"]
            )
            if same_or_better_acc and same_or_better_speed and strictly_better:
                dominators.append(r2["name"])
        if dominators:
            lines.append(f"  {r['name']}: DOMINATED by {dominators}")
        else:
            lines.append(f"  {r['name']}: on Pareto frontier")

    lines.append("")
    lines.append("Givens vs Hadamard at matched group_size:")
    for gs in [128, 64]:
        g_cells = [r for r in results if r["method"] == "givens" and r["group_size"] == gs]
        h_cell = next((r for r in results if r["method"] == "hadamard" and r["group_size"] == gs), None)
        if h_cell is None:
            continue
        for g in g_cells:
            d_lat = g["median_us"] - h_cell["median_us"]
            d_ppl = g["ppl_wiki"] - h_cell["ppl_wiki"]
            speedup = h_cell["median_us"] / g["median_us"]
            lines.append(
                f"  g={gs}: Givens(nr={g['num_rotations']}) vs Hadamard | "
                f"Givens lat={g['median_us']:.2f}us, Hadamard lat={h_cell['median_us']:.2f}us "
                f"| Givens speedup={speedup:.2f}x | "
                f"PPL gap (Givens-Hadamard)={d_ppl:+.2f}"
            )

    summary_path = output_dir / "SUMMARY.md"
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
