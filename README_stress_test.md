# README — Reproducing the ParoQuant Stress Tests

This guide walks through how the ParoQuant codebase was obtained and how every
stress-test phase (run1 – run9) is reproduced. Full result tables and analysis
live in `stress_runs/STRESS_TEST_FULL_REPORT.md`; this document is the
**procedural recipe**.

All commands below use a single Docker image and a fixed set of volume mounts.
Outputs are written under `output/`, `models/`, and `stress_runs/` in the host
project tree so that container teardown does not lose data.

---

## 1. Setting up ParoQuant

### 1.1 Clone the legacy branch

The stress tests are pinned to the `legacy` branch (reproducibility branch of
ParoQuant). The main branch is under active development and not guaranteed
stable for the experiments below.

```bash
git clone -b legacy https://github.com/z-lab/paroquant
cd paroquant
```

The repository ships with:
- `optimize.py` — main calibration entry point (Givens rotation)
- `paroquant/` — core library (modules, optimizer, util, kernels)
- `kernels/` — custom CUDA kernels (built into the Docker image)
- `scripts/` — pseudo-quantization, evaluation, throughput benchmarks
- `experiments/optimize/4bit.sh` — the paper-recommended full setting

### 1.2 Docker image

The stress tests use the official optimization+eval image. It bundles a Python
3.12 venv with PyTorch, transformers, accelerate, lm-eval, and the prebuilt
`paroquant_kernels` extension.

```bash
docker pull ghcr.io/z-lab/paroquant:legacy
```

This image is required for every stress run below. We do **not** install
dependencies on the host.

### 1.3 Standard docker invocation

Every run uses this invocation template (substitute the inner bash script per
run):

```bash
docker run --rm --name <run_name> \
  --gpus all --ipc=host \
  -v /home/kim/paroquant:/app \
  -v /home/kim/.cache/huggingface:/root/.cache/huggingface \
  -w /app -e PYTHONPATH=/app \
  ghcr.io/z-lab/paroquant:legacy \
  bash -c '<commands>'
```

Two mounts matter:
- **`/home/kim/paroquant ↔ /app`** — exposes the live source tree and persists
  `output/`, `models/`, `stress_runs/` to the host.
- **`/home/kim/.cache/huggingface ↔ /root/.cache/huggingface`** — avoids
  re-downloading Qwen3-0.6B and calibration datasets every run.

After every run we `chown -R 1004:1004 output models stress_runs` inside the
container so files end up owned by the host user (`kim`, UID 1004).

### 1.4 Model used

All stress tests use **`Qwen/Qwen3-0.6B`** (28 layers, hidden 1024). It is the
smallest model in the Qwen3 family supported by ParoQuant and lets each
optimize pass finish in minutes on a single GPU.

---

## 2. Baseline sanity checks (before stress)

These confirm that the original ParoQuant pipeline produces sensible numbers
on Qwen3-0.6B before any stress-budget cuts.

### 2.1 FP16 perplexity (no quantization)

```bash
docker run --rm --gpus all --ipc=host \
  -v /home/kim/paroquant:/app \
  -v /home/kim/.cache/huggingface:/root/.cache/huggingface \
  -w /app -e PYTHONPATH=/app \
  ghcr.io/z-lab/paroquant:legacy \
  bash -c '
    python3 scripts/eval_ppl.py --model Qwen/Qwen3-0.6B --seqlen 2048 \
      2>&1 | tee output/benchmarks/fp16.log
  '
```

Expected: wikitext2 PPL ≈ 20.95, c4 PPL ≈ 25.43. This is the floor that
every quantized variant is compared against.

### 2.2 Stress-budget definition

Every stress run cuts the optimize-time budget aggressively relative to the
paper-recommended `experiments/optimize/4bit.sh`:

| knob | paper full | stress |
|---|---|---|
| epochs (per stage) | 10 | 1 |
| num_rotations | 8 | 2 (run1) / 8 (run7+) |
| train_size | 2048 | 32 |
| seqlen (calibration) | 1024 | 256 |
| validation_size | 64 | 8 |
| datasets | wikitext2 + c4 + redpajama | wikitext2 |

PPL evaluation always uses `--seqlen 2048` so the eval side matches the paper.

---

## 3. Stress test runs

Each run lives under `stress_runs/runN_<descriptor>/`. Logs and `SUMMARY.md`
files there contain raw results. Large artifacts (`.pt`, HF models) stay in
`output/` and `models/`.

### 3.1 Run 1 — Bit-width × ablation

**Purpose**: validate the full pipeline (optimize → pseudo_quant → eval_ppl)
and measure the sensitivity of PPL to bit-width and to ParoQuant's two
learnable components (channel-scales, rotation angles).

**Reproduction**: the exact docker commands for all seven cells (FP16, Naive
4-bit, PARO 4/3/2-bit, scaling-only, rotation-only) are checked in at
[`stress_runs/run1_bit_and_ablation/commands.sh`](stress_runs/run1_bit_and_ablation/commands.sh).
The header of each cell follows the template

```bash
python3 optimize.py \
  --model Qwen/Qwen3-0.6B \
  --params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6" \
  --epochs 1 1 \
  --group-size 128 --n-bit <BITS> --num-rotations 2 \
  --datasets wikitext2 --val-dataset pileval \
  --train-size 32 --validation-size 8 \
  --batch-size 4 --seqlen 256 \
  --cache-shards 1 \
  --output-dir ./output/<variant> \
  --resume --seed 0
python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
  --result-dir output/<variant>/Qwen3-0.6B \
  --output-path models/Qwen3-0.6B-<variant>
python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-<variant> --seqlen 2048
```

Variations:
- **Naive 4/3/2-bit** uses `--epochs 0 0 --num-rotations 1` (no learning).
- **Scaling-only** uses `--params "channel_scales:0.05" --epochs 1 --num-rotations 1`.
- **Rotation-only** uses `--params "angles:0.05" --epochs 1 --num-rotations 2`.

### 3.2 Run 2 — Naive low-bit baseline fill-in

**Purpose**: complete the bit-width comparison table by adding Naive 3-bit
and Naive 2-bit (Run 1 only measured Naive 4-bit).

Same template as Run 1's Naive branch with `--n-bit 3` and `--n-bit 2`. Outputs
go to `output/run2_naive_{3,2}bit/` and `models/Qwen3-0.6B-run2-naive-{3,2}bit/`.

Result interpretation: compute the PARO recovery rate per bit-width:
`(Naive PPL − PARO PPL) / (Naive PPL − FP16 PPL)`. The recovery rate grows as
bit-width shrinks (44% → 73% → 99%).

### 3.3 Runs 3-5 — 3-stage epoch asymmetry & cross-bit verification

**Purpose**: separate the channel-scaling stage and the angles stage into
their own training stages so we can give them different epoch counts.

The trick is to expand `--params` from 2-stage to 3-stage:

```bash
# Original 2-stage simultaneous:
--params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6"
--epochs 1 1

# 3-stage sequential (Es, Ea, Eft):
--params "channel_scales:0.05" "angles:0.05" "weight:1e-5,quantizer:1e-6"
--epochs Es Ea Eft
```

This change requires **no code edits** — `optimize.py` already supports an
arbitrary number of `--params` stages, each with its own learning rate dict
and epoch count.

The three runs sweep cells:
- **Run 3** — (1,1,1), (1,5,1), (5,1,1) at 4-bit — `output/run3_epoch_e<Es>_<Ea>_<Eft>/`
- **Run 4** — (10,1,1), (5,5,1) at 4-bit — `output/run4_epoch_e<Es>_<Ea>_<Eft>/`
- **Run 5** — (1,1,1) at **3-bit** to verify cross-bit — `output/run5_3bit_e1_1_1/`

Same `pseudo_quant.py` → `eval_ppl.py` chain after each optimize.

### 3.4 Run 6 — Train-size sweep on original 2-stage

**Purpose**: hold the original ParoQuant structure constant (2-stage
simultaneous, epochs (1, 1)) and vary calibration data quantity.

```bash
# Repeat for each TRAIN_SIZE in {128, 256}:
python3 optimize.py \
  --model Qwen/Qwen3-0.6B \
  --params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6" \
  --epochs 1 1 \
  --group-size 128 --n-bit 4 --num-rotations 2 \
  --datasets wikitext2 --val-dataset pileval \
  --train-size <TRAIN_SIZE> --validation-size 8 \
  --batch-size 4 --seqlen 256 \
  --cache-shards 1 \
  --output-dir ./output/run6_train_<TRAIN_SIZE> \
  --resume --seed 0
```

Outputs land in `output/run6_train_{128,256}/` and `models/Qwen3-0.6B-run6-train-{128,256}/`.
Compare against Run 1's `models/Qwen3-0.6B-PARO-pseudo` (train_size=32) for the
data-efficiency curve.

### 3.5 Run 7 — Givens vs Hadamard (new code added)

**Purpose**: directly compare ParoQuant's learned Givens rotation against a
fixed normalized Hadamard transform under identical optimize budget and group
sizes.

**Three new files** are added to the tree. The original ParoQuant files are
not modified — the new files live alongside them:

| File | Role |
|---|---|
| `paroquant/module_hadamard.py` | `HadamardQuantizedLinear` class: same interface as `PseudoQuantizedLinear` but replaces learned Givens with a fixed Sylvester-construction Hadamard matrix per group |
| `optimize_hadamard.py` | Hadamard-side optimize entry point. Identical layer-wise loop to `optimize.py`, but constructs `HadamardQuantizedLinear` and rejects `angles` from `--params` |
| `scripts/pseudo_quant_hadamard.py` | Loads Hadamard state dicts and bakes pseudo-quantized weights into a regular HF model for `eval_ppl.py` |

Givens side (one of three group sizes):

```bash
python3 optimize.py \
  --model Qwen/Qwen3-0.6B \
  --params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6" \
  --epochs 1 1 \
  --group-size <128|64|32> --n-bit 4 --num-rotations 8 \
  --datasets wikitext2 --val-dataset pileval \
  --train-size 32 --validation-size 8 \
  --batch-size 4 --seqlen 256 \
  --cache-shards 1 \
  --output-dir ./output/run7_givens_g<gs> \
  --resume --seed 0
python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
  --result-dir output/run7_givens_g<gs>/Qwen3-0.6B \
  --output-path models/Qwen3-0.6B-run7-givens-g<gs>
python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-run7-givens-g<gs> --seqlen 2048
```

Note: the Givens CUDA kernel only supports `group_size ∈ {64, 128}`; passing
32 raises `RuntimeError: Unexpected group_size: 32` from
[`kernels/paroquant_kernels/src/rotation.cu:198`](kernels/paroquant_kernels/src/rotation.cu#L198).
This is itself a finding.

Hadamard side (`optimize_hadamard.py` accepts the same flags except
`--num-rotations` is omitted and `angles` must be absent from `--params`):

```bash
python3 optimize_hadamard.py \
  --model Qwen/Qwen3-0.6B \
  --params "channel_scales:0.05" "weight:1e-5,quantizer:1e-6" \
  --epochs 1 1 \
  --group-size <128|64|32> --n-bit 4 \
  --datasets wikitext2 --val-dataset pileval \
  --train-size 32 --validation-size 8 \
  --batch-size 4 --seqlen 256 \
  --cache-shards 1 \
  --output-dir ./output/run7_hadamard_g<gs> \
  --resume --seed 0
python3 scripts/pseudo_quant_hadamard.py --model Qwen/Qwen3-0.6B \
  --result-dir output/run7_hadamard_g<gs>/Qwen3-0.6B \
  --output-path models/Qwen3-0.6B-run7-hadamard-g<gs>
python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-run7-hadamard-g<gs> --seqlen 2048
```

### 3.6 Run 8 — Outlier distribution analysis (post-hoc)

**Purpose**: per-layer correlation between outlier severity of the original
FP16 weights and the Frobenius reconstruction error of each method's
pseudo-quantized output.

**New script**: `scripts/outlier_analysis.py`. It loads three models (original
FP16, Givens g=128, Hadamard g=128) and writes a per-module CSV plus a summary
of correlations between kurtosis / max|W|/std / channel imbalance and the
delta of relative errors.

```bash
python3 scripts/outlier_analysis.py \
  --orig-model Qwen/Qwen3-0.6B \
  --givens-model models/Qwen3-0.6B-run7-givens-g128 \
  --hadamard-model models/Qwen3-0.6B-run7-hadamard-g128 \
  --output-csv stress_runs/run8_outlier_analysis/benchmarks/outlier_analysis.csv \
  --output-summary stress_runs/run8_outlier_analysis/benchmarks/SUMMARY.md
```

No retraining. Wall time is dominated by loading the three HF models (~1 min)
plus the per-layer numpy/torch computations (~2 min).

### 3.7 Run 9 — Speed × accuracy Pareto

**Purpose**: combine the PPL numbers from Run 7 with measured wall-time and
theoretical FLOPs for the rotation operation so each (method, group_size)
configuration becomes a point in (accuracy, speed) space.

**New script**: `scripts/benchmark_rotation_speed.py`. It loads each saved
layer-wise `.pt` from Runs 1 and 7, reconstructs the corresponding
`PseudoQuantizedLinear` / `HadamardQuantizedLinear`, and times the
`_pseudo_quantize(weight)` call. Outputs a CSV plus a Pareto analysis.

```bash
python3 scripts/benchmark_rotation_speed.py \
  --output-dir stress_runs/run9_speed_accuracy_pareto/benchmarks \
  --n-warmup 100 --n-iter 1000
```

The script iterates the six configurations (Givens at g=128/nr=2, g=128/nr=8,
g=64/nr=8; Hadamard at g=128, g=64, g=32) and reports median latency, peak
memory, and effective GFLOP/s.

---

## 4. Output layout

After running everything, the host tree looks like:

```
paroquant/
├── README_stress_test.md                          ← this file
│
├── paroquant/
│   ├── module.py                                  (original, untouched)
│   └── module_hadamard.py                         (new, run7)
│
├── optimize.py                                    (original, untouched)
├── optimize_hadamard.py                           (new, run7)
│
├── scripts/
│   ├── eval_ppl.py, pseudo_quant.py               (original)
│   ├── pseudo_quant_hadamard.py                   (new, run7)
│   ├── outlier_analysis.py                        (new, run8)
│   └── benchmark_rotation_speed.py                (new, run9)
│
├── output/                                        (layer-wise .pt files)
│   ├── stress/Qwen3-0.6B/                         run1 PARO 4-bit
│   ├── naive_quant/, paro_3bit/, paro_2bit/       run1 variants
│   ├── scaling_only/, rotation_only/              run1 ablations
│   ├── run2_naive_{3,2}bit/                       run2
│   ├── run3_epoch_e{1_1_1, 1_5_1, 5_1_1}/         run3
│   ├── run4_epoch_e{10_1_1, 5_5_1}/               run4
│   ├── run5_3bit_e1_1_1/                          run5
│   ├── run6_train_{128, 256}/                     run6
│   └── run7_{givens, hadamard}_g{32, 64, 128}/    run7
│
├── models/                                        (pseudo-quantized HF models)
│   └── Qwen3-0.6B-<variant>/                      one folder per cell above
│
└── stress_runs/                                   (logs + SUMMARY per run)
    ├── README.md                                  naming rules
    ├── SUMMARY2.md                                cumulative through run5
    ├── SUMMARY3.md                                cumulative runs 6-9
    ├── STRESS_TEST_FULL_REPORT.md                 SUMMARY1+2+3 combined
    └── run<N>_<descriptor>/
        ├── SUMMARY.md
        ├── commands.sh                            (run1 only, full reproduction)
        └── benchmarks/                            per-cell .log files + per-run SUMMARY.md
```

Each `output/<variant>/Qwen3-0.6B/` directory contains 196 `.pt` files
(28 layers × 7 linear modules) plus an `args.json` recording the exact
hyperparameters used.

---

## 5. Where the results live

Performance is reported in three layers of detail:

1. **Per-run quick view**: each `stress_runs/run<N>_<...>/benchmarks/SUMMARY.md`
   contains the PPL (and where applicable latency/memory/correlation) numbers
   for that run only.

2. **Cumulative summaries**: `stress_runs/SUMMARY2.md` (runs 1-5) and
   `stress_runs/SUMMARY3.md` (runs 6-9) give the per-phase context, hypotheses
   tested, findings, and limitations.

3. **Full report**: `stress_runs/STRESS_TEST_FULL_REPORT.md` is the consolidated
   document combining SUMMARY1 (run1 detailed record), SUMMARY2, and SUMMARY3.
   Use this as the single entry point if you want everything in one place.

---

## 6. Caveats and limitations

These apply to every result produced by this README's procedure:

- **Single seed** (`seed=0`). PPL differences below ~0.3 are within noise.
- **Pseudo-quantization**, not real INT4 inference. The latency numbers in
  Run 9 are FP16-simulated `_pseudo_quantize` calls, not the production
  `paroquant_kernels` INT4 GEMV/GEMM path.
- **Implementation asymmetry** in Run 7 / Run 9: Givens uses ParoQuant's
  custom CUDA kernel while Hadamard uses PyTorch matmul (cuBLAS). The
  comparison reflects best-available implementations, not pure algorithmic
  cost.
- **Stress budget**. Everything is run at ~1/100 of the paper-recommended
  budget (epochs 1 1, train 32 vs 10 10, train 2048). Givens is more
  learning-budget-dependent than Hadamard, so the stress regime structurally
  disadvantages Givens. Fair re-validation at full setting is left as future
  work.
- **Single model**. Only Qwen3-0.6B. No cross-architecture verification (no
  Llama / larger Qwen3 sizes).

For full discussion of these limitations and the corresponding thesis
adjustments, see `stress_runs/STRESS_TEST_FULL_REPORT.md`.
