#!/usr/bin/env bash
# Stress Run 1 — Bit-width × ParoQuant Ablation
# 모든 명령은 Docker 컨테이너(ghcr.io/z-lab/paroquant:legacy) 안에서 실행됨.
# 호스트 셸에서 그대로 복사 실행 가능하도록 docker run으로 감쌌음.
#
# 산출물:
#   output/<variant>/Qwen3-0.6B/*.pt    layer-wise state dicts
#   models/Qwen3-0.6B-<variant>/        pseudo-quantized HF model
#   output/benchmarks/<variant>.log     실행 로그

set -e

DOCKER_RUN=(docker run --rm --gpus all --ipc=host
  -v /home/kim/paroquant:/app
  -v /home/kim/.cache/huggingface:/root/.cache/huggingface
  -w /app -e PYTHONPATH=/app
  ghcr.io/z-lab/paroquant:legacy)

# ---------------------------------------------------------------
# 1. FP16 baseline (학습 없음, 원본 모델 직접 평가)
# ---------------------------------------------------------------
"${DOCKER_RUN[@]}" bash -c '
  python3 scripts/eval_ppl.py --model Qwen/Qwen3-0.6B --seqlen 2048 \
    2>&1 | tee output/benchmarks/fp16.log
'

# ---------------------------------------------------------------
# 2. Naive 4-bit (--epochs 0 0 → RTN 양자화만, 학습 0)
# ---------------------------------------------------------------
"${DOCKER_RUN[@]}" bash -c '
  python3 optimize.py \
    --model Qwen/Qwen3-0.6B \
    --params "channel_scales:0.05,angles:0.05" "weight:1e-5,quantizer:1e-6" \
    --epochs 0 0 \
    --group-size 128 --n-bit 4 --num-rotations 1 \
    --datasets wikitext2 --val-dataset pileval \
    --train-size 32 --validation-size 8 \
    --batch-size 4 --seqlen 256 \
    --cache-shards 1 \
    --output-dir ./output/naive_quant \
    --resume --seed 0 \
    2>&1 | tee output/benchmarks/naive_quant_build.log
  python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
    --result-dir output/naive_quant/Qwen3-0.6B \
    --output-path models/Qwen3-0.6B-naive \
    2>&1 | tee -a output/benchmarks/naive_quant_build.log
  python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-naive --seqlen 2048 \
    2>&1 | tee output/benchmarks/naive_quant.log
'

# ---------------------------------------------------------------
# 3-5. PARO stress {4,3,2}-bit
#   에피크 1 1 / num_rot 2 / 풀 2-stage 학습
# ---------------------------------------------------------------
run_paro_bit () {
  local nbit=$1
  local outdir=$2
  local modelpath=$3
  local log=output/benchmarks/${4}.log
  "${DOCKER_RUN[@]}" bash -c "
    python3 optimize.py \
      --model Qwen/Qwen3-0.6B \
      --params 'channel_scales:0.05,angles:0.05' 'weight:1e-5,quantizer:1e-6' \
      --epochs 1 1 \
      --group-size 128 --n-bit ${nbit} --num-rotations 2 \
      --datasets wikitext2 --val-dataset pileval \
      --train-size 32 --validation-size 8 \
      --batch-size 4 --seqlen 256 \
      --cache-shards 1 \
      --output-dir ./${outdir} \
      --resume --seed 0 \
      2>&1 | tee ${log}
    python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
      --result-dir ${outdir}/Qwen3-0.6B \
      --output-path ${modelpath} \
      2>&1 | tee -a ${log}
    python3 scripts/eval_ppl.py --model ${modelpath} --seqlen 2048 \
      2>&1 | tee -a ${log}
  "
}

run_paro_bit 4 output/stress     models/Qwen3-0.6B-PARO-pseudo paro_stress
run_paro_bit 3 output/paro_3bit  models/Qwen3-0.6B-PARO-3bit   paro_3bit
run_paro_bit 2 output/paro_2bit  models/Qwen3-0.6B-PARO-2bit   paro_2bit

# ---------------------------------------------------------------
# 6. Scaling-only (--params "channel_scales:0.05" 단일 stage / --num-rotations 1)
# ---------------------------------------------------------------
"${DOCKER_RUN[@]}" bash -c '
  python3 optimize.py \
    --model Qwen/Qwen3-0.6B \
    --params "channel_scales:0.05" \
    --epochs 1 \
    --group-size 128 --n-bit 4 --num-rotations 1 \
    --datasets wikitext2 --val-dataset pileval \
    --train-size 32 --validation-size 8 \
    --batch-size 4 --seqlen 256 \
    --cache-shards 1 \
    --output-dir ./output/scaling_only \
    --resume --seed 0 \
    2>&1 | tee output/benchmarks/scaling_only.log
  python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
    --result-dir output/scaling_only/Qwen3-0.6B \
    --output-path models/Qwen3-0.6B-scaling-only \
    2>&1 | tee -a output/benchmarks/scaling_only.log
  python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-scaling-only --seqlen 2048 \
    2>&1 | tee -a output/benchmarks/scaling_only.log
'

# ---------------------------------------------------------------
# 7. Rotation-only (--params "angles:0.05" 단일 stage / --num-rotations 2)
# ---------------------------------------------------------------
"${DOCKER_RUN[@]}" bash -c '
  python3 optimize.py \
    --model Qwen/Qwen3-0.6B \
    --params "angles:0.05" \
    --epochs 1 \
    --group-size 128 --n-bit 4 --num-rotations 2 \
    --datasets wikitext2 --val-dataset pileval \
    --train-size 32 --validation-size 8 \
    --batch-size 4 --seqlen 256 \
    --cache-shards 1 \
    --output-dir ./output/rotation_only \
    --resume --seed 0 \
    2>&1 | tee output/benchmarks/rotation_only.log
  python3 scripts/pseudo_quant.py --model Qwen/Qwen3-0.6B \
    --result-dir output/rotation_only/Qwen3-0.6B \
    --output-path models/Qwen3-0.6B-rotation-only \
    2>&1 | tee -a output/benchmarks/rotation_only.log
  python3 scripts/eval_ppl.py --model models/Qwen3-0.6B-rotation-only --seqlen 2048 \
    2>&1 | tee -a output/benchmarks/rotation_only.log
'
