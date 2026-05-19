# Stress Run 1 — Bit-width × ParoQuant Ablation

## Goal

ParoQuant 파이프라인(optimize → pseudo_quant → eval_ppl)이 끝까지 동작하는지 검증
하고, 동시에 양자화 비트 폭과 최적화 구성(스케일링/회전)이 PPL에 미치는 영향을
관찰. **모델 학습 품질이 아니라 파이프라인의 동작과 민감도를 측정**하기 위한
stress test이므로 모든 학습 예산을 의도적으로 축소.

## 환경

- 모델: `Qwen/Qwen3-0.6B` (28 transformer layers, hidden 1024)
- 호스트: 단일 NVIDIA GPU
- 실행: Docker 이미지 `ghcr.io/z-lab/paroquant:legacy` (CUDA 12.9.1, Python 3.12)
- 마운트:
  - `/home/kim/paroquant ↔ /app` (코드 + 산출물)
  - `/home/kim/.cache/huggingface ↔ /root/.cache/huggingface` (모델/데이터셋 캐시)
- 컨테이너는 root로 실행 후 마지막에 `chown -R 1004:1004 output models`로
  호스트 사용자 소유로 권한 복구

## 공통 stress 예산 (원본 → 축소)

| 항목 | 원본 (`4bit.sh`) | 본 stress run |
|---|---|---|
| epochs | `10 10` (2-stage) | `1 1` (PARO) / `0 0` (Naive) / `1` (단일-stage ablation) |
| num_rotations | 8 | 2 (PARO/rotation-only) / 1 (Naive/scaling-only) |
| train_size | 2048 | 32 |
| validation_size | 64 | 8 |
| seqlen (calib) | 1024 | 256 |
| batch_size | 4 | 4 |
| datasets (calib) | wikitext2 c4 redpajama | wikitext2 |
| val_dataset | pileval | pileval |
| group_size | 128 | 128 |
| cache_shards | 1 | 1 |

**PPL 평가**: 모든 변형에 대해 `seqlen=2048` (논문 표준)으로 wikitext2 + c4 측정.

## 실험 구성 7가지

| # | 이름 | n_bit | num_rot | --params (stage들) | epochs | 비고 |
|---|---|---|---|---|---|---|
| 1 | **FP16** | — | — | — | — | 원본 모델 |
| 2 | **Naive 4-bit** | 4 | 1 | `channel_scales:0.05,angles:0.05` / `weight:1e-5,quantizer:1e-6` | `0 0` | 양자화만, 학습 0 |
| 3 | **PARO stress 4-bit** | 4 | 2 | 위와 동일 | `1 1` | 본 stress의 표준 PARO |
| 4 | **PARO stress 3-bit** | 3 | 2 | 위와 동일 | `1 1` | |
| 5 | **PARO stress 2-bit** | 2 | 2 | 위와 동일 | `1 1` | |
| 6 | **Scaling-only** | 4 | 1 | `channel_scales:0.05` (단일 stage) | `1` | 회전·weight·quantizer 학습 X |
| 7 | **Rotation-only** | 4 | 2 | `angles:0.05` (단일 stage) | `1` | 스케일·weight·quantizer 학습 X |

전체 정확한 명령은 [`commands.sh`](commands.sh).

## 결과 (Qwen3-0.6B, seqlen=2048)

| # | 이름 | wikitext2 PPL | c4 PPL | Δwiki vs FP16 |
|---|---|---|---|---|
| 1 | FP16 | **20.95** | **25.43** | — |
| 2 | Naive 4-bit | 25.53 | 30.65 | +4.58 |
| 3 | PARO stress 4-bit | 23.53 | 28.23 | +2.58 |
| 4 | PARO stress 3-bit | 43.00 | 49.92 | +22.05 |
| 5 | PARO stress 2-bit | 11,491 | 10,225 | 붕괴 |
| 6 | Scaling-only 4-bit | 23.29 | 28.16 | +2.34 |
| 7 | Rotation-only 4-bit | 25.75 | 30.06 | +4.80 |

원본 raw 로그: [`benchmarks/`](benchmarks/).

## 발견

**비트 폭 stress (4→3→2)**
- 4-bit: 짧은 학습으로도 PARO가 naive 대비 회복 효과 있음 (25.53 → 23.53)
- 3-bit: PPL 2배 가량 증가. 정보 손실이 1 epoch · 32 샘플로는 수습 불가
- 2-bit: 완전 붕괴 (PPL 1만+). 풀 세팅이 필수임을 보여줌

**Ablation (스케일링 vs 회전, 4-bit)**
- **Scaling-only (23.29) ≈ 풀 PARO stress (23.53)**.
  stress 조건(1 epoch)에서는 채널 스케일링이 회복 효과의 거의 전부를 담당.
- **Rotation-only (25.75) ≈ Naive (25.53)**.
  회전 학습은 더 많은 epoch이 필요해서, 1 epoch만으로는 사실상 기여 0.
- ParoQuant 두 구성요소의 **학습 효율 비대칭성** 확인.

## 산출물 위치 (원본은 이동/복사하지 않음)

작은 로그만 본 archive 폴더에 복사함. 큰 산출물(`.pt`, HF 모델)은 원위치 보존
— 디스크 절약 + `--resume`로 재학습 가능.

| 변형 | layer-wise .pt | 변환된 HF 모델 |
|---|---|---|
| Naive 4-bit | `output/naive_quant/Qwen3-0.6B/` | `models/Qwen3-0.6B-naive/` |
| PARO 4-bit | `output/stress/Qwen3-0.6B/` | `models/Qwen3-0.6B-PARO-pseudo/` |
| PARO 3-bit | `output/paro_3bit/Qwen3-0.6B/` | `models/Qwen3-0.6B-PARO-3bit/` |
| PARO 2-bit | `output/paro_2bit/Qwen3-0.6B/` | `models/Qwen3-0.6B-PARO-2bit/` |
| Scaling-only | `output/scaling_only/Qwen3-0.6B/` | `models/Qwen3-0.6B-scaling-only/` |
| Rotation-only | `output/rotation_only/Qwen3-0.6B/` | `models/Qwen3-0.6B-rotation-only/` |

각 폴더당 약 857MB (.pt) + 1.2GB (HF model). 총 ~12GB. `output/<name>/` 안에는
`args.json`이 같이 저장돼 있어 정확한 하이퍼파라미터 재확인 가능.

## 미완료 / 알려진 한계

- **OOD 데이터셋(PTB) 평가는 미수행**. `scripts/eval_ppl.py`에 PTB 지원 추가가
  필요했으나 코드 수정이 거부되어 중단. 향후 진행 시 그 작업부터.
- 모든 PPL 차이는 한 random seed (seed=0) 결과. multi-seed로 분산 측정 안 함.
- `seqlen=2048` 평가는 표준이지만, calibration이 `seqlen=256`이라 train/test
  context 불일치. 풀 세팅(`seqlen=1024` 이상 calibration)과 직접 비교 불가.

## 향후 환경 분리 규칙

- **이 run의 산출물은 절대 덮어쓰지 않음**. 다음 실험은 새로운 prefix를 사용:
  - layer-wise: `output/run2_<설명>/` 형태
  - HF 모델: `models/Qwen3-0.6B-run2-<설명>/`
  - 로그/요약: `stress_runs/run2_<설명>/`
- 새 실험 시작 시 이 SUMMARY를 baseline으로 참조.
