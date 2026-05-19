"""Per-layer outlier-severity vs quantization-error analysis.

Post-hoc analysis comparing Givens-rotated vs Hadamard-rotated quantization
on a per-linear-module basis. Computes outlier statistics on the original
FP16 weights and Frobenius reconstruction error against each method's
pseudo-quantized output, then reports correlations.

Inputs are HF model directories from earlier runs:
- original: any standard HF model (e.g., Qwen/Qwen3-0.6B)
- givens:   models/Qwen3-0.6B-run7-givens-g128/
- hadamard: models/Qwen3-0.6B-run7-hadamard-g128/
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.append(Path(__file__).parent.parent.as_posix())

from paroquant.util import load_model, get_blocks, get_named_linears


@torch.no_grad()
def outlier_metrics(W: torch.Tensor) -> dict:
    flat = W.flatten().float()
    std = flat.std().item()
    mean = flat.mean().item()
    centered = flat - mean
    var = centered.pow(2).mean().item()
    if var > 0:
        kurt = (centered.pow(4).mean().item() / (var * var)) - 3.0
    else:
        kurt = 0.0
    max_abs = flat.abs().max().item()
    max_abs_over_std = (max_abs / std) if std > 0 else 0.0
    chan_norms = W.float().abs().max(dim=0).values
    chan_mean = chan_norms.mean().item()
    if chan_mean > 0:
        chan_imbalance = chan_norms.std().item() / chan_mean
    else:
        chan_imbalance = 0.0
    return {
        "std": std,
        "kurtosis": kurt,
        "max_abs_over_std": max_abs_over_std,
        "channel_imbalance": chan_imbalance,
    }


@torch.no_grad()
def relative_error(W_orig: torch.Tensor, W_quant: torch.Tensor) -> float:
    diff = (W_orig.float() - W_quant.float()).norm()
    norm = W_orig.float().norm()
    return (diff / norm).item() if norm > 0 else 0.0


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
    var_x = sum((xi - mx) ** 2 for xi in x)
    var_y = sum((yi - my) ** 2 for yi in y)
    if var_x == 0 or var_y == 0:
        return 0.0
    return cov / (var_x ** 0.5 * var_y ** 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orig-model", required=True)
    parser.add_argument("--givens-model", required=True)
    parser.add_argument("--hadamard-model", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-summary", required=True)
    args = parser.parse_args()

    print("Loading original model...")
    model_orig = load_model(args.orig_model, device_map="cpu", dtype=torch.float16)
    print("Loading Givens model...")
    model_givens = load_model(args.givens_model, device_map="cpu", dtype=torch.float16)
    print("Loading Hadamard model...")
    model_hadamard = load_model(args.hadamard_model, device_map="cpu", dtype=torch.float16)

    blocks_orig = get_blocks(model_orig)
    blocks_givens = get_blocks(model_givens)
    blocks_hadamard = get_blocks(model_hadamard)

    rows = []
    for layer_idx, (lo, lg, lh) in enumerate(zip(blocks_orig, blocks_givens, blocks_hadamard)):
        lins_o = get_named_linears(lo)
        lins_g = get_named_linears(lg)
        lins_h = get_named_linears(lh)
        for name in lins_o.keys():
            Wo = lins_o[name].weight.data
            Wg = lins_g[name].weight.data
            Wh = lins_h[name].weight.data
            assert Wo.shape == Wg.shape == Wh.shape, (
                Wo.shape, Wg.shape, Wh.shape
            )
            m = outlier_metrics(Wo)
            ge = relative_error(Wo, Wg)
            he = relative_error(Wo, Wh)
            rows.append({
                "layer": layer_idx,
                "module": name,
                "kurtosis": m["kurtosis"],
                "max_abs_over_std": m["max_abs_over_std"],
                "channel_imbalance": m["channel_imbalance"],
                "std": m["std"],
                "givens_rel_err": ge,
                "hadamard_rel_err": he,
                "delta_err_h_minus_g": he - ge,
            })

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved per-module CSV: {args.output_csv}")

    # Summary stats
    n_total = len(rows)
    n_g_better = sum(1 for r in rows if r["givens_rel_err"] < r["hadamard_rel_err"])
    n_h_better = sum(1 for r in rows if r["hadamard_rel_err"] < r["givens_rel_err"])

    kurt_vals = [r["kurtosis"] for r in rows]
    max_std_vals = [r["max_abs_over_std"] for r in rows]
    chan_vals = [r["channel_imbalance"] for r in rows]
    delta_vals = [r["delta_err_h_minus_g"] for r in rows]
    ge_vals = [r["givens_rel_err"] for r in rows]
    he_vals = [r["hadamard_rel_err"] for r in rows]

    corr_kurt = pearson(kurt_vals, delta_vals)
    corr_max = pearson(max_std_vals, delta_vals)
    corr_chan = pearson(chan_vals, delta_vals)

    avg_ge = sum(ge_vals) / n_total
    avg_he = sum(he_vals) / n_total

    top_g = sorted(rows, key=lambda r: -r["delta_err_h_minus_g"])[:5]
    top_h = sorted(rows, key=lambda r: r["delta_err_h_minus_g"])[:5]

    summary_lines = []
    summary_lines.append("Run 8 - Outlier distribution vs quantization error")
    summary_lines.append("Original: " + args.orig_model)
    summary_lines.append("Givens:   " + args.givens_model)
    summary_lines.append("Hadamard: " + args.hadamard_model)
    summary_lines.append("")
    summary_lines.append(f"Total linear modules analyzed: {n_total}")
    summary_lines.append(f"Avg relative error - Givens:   {avg_ge:.5f}")
    summary_lines.append(f"Avg relative error - Hadamard: {avg_he:.5f}")
    summary_lines.append(f"  -> Hadamard - Givens avg: {avg_he - avg_ge:+.5f}")
    summary_lines.append("")
    summary_lines.append(f"Modules where Givens has lower err:   {n_g_better} ({100*n_g_better/n_total:.1f}%)")
    summary_lines.append(f"Modules where Hadamard has lower err: {n_h_better} ({100*n_h_better/n_total:.1f}%)")
    summary_lines.append("")
    summary_lines.append("Pearson correlation of outlier metrics with delta_err (= H_err - G_err):")
    summary_lines.append(f"  - kurtosis:          r = {corr_kurt:+.3f}")
    summary_lines.append(f"  - max|W|/std:        r = {corr_max:+.3f}")
    summary_lines.append(f"  - channel_imbalance: r = {corr_chan:+.3f}")
    summary_lines.append("  (positive r = high outlier severity correlates with Givens being relatively better)")
    summary_lines.append("")
    summary_lines.append("Top 5 modules where Givens wins by most (high delta_err):")
    for r in top_g:
        summary_lines.append(
            f"  L{r['layer']:2d}.{r['module']:18s}: G={r['givens_rel_err']:.5f} H={r['hadamard_rel_err']:.5f}"
            f" Δ={r['delta_err_h_minus_g']:+.5f} kurt={r['kurtosis']:7.2f} max/std={r['max_abs_over_std']:.2f}"
        )
    summary_lines.append("")
    summary_lines.append("Top 5 modules where Hadamard wins by most (low/negative delta_err):")
    for r in top_h:
        summary_lines.append(
            f"  L{r['layer']:2d}.{r['module']:18s}: G={r['givens_rel_err']:.5f} H={r['hadamard_rel_err']:.5f}"
            f" Δ={r['delta_err_h_minus_g']:+.5f} kurt={r['kurtosis']:7.2f} max/std={r['max_abs_over_std']:.2f}"
        )

    Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_summary, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    print("\n".join(summary_lines))
    print(f"\nSaved summary: {args.output_summary}")


if __name__ == "__main__":
    main()
