# ParoQuant Stress-Test Full Report

`SUMMARY1` + `SUMMARY2` + `SUMMARY3` 통합본. 본 stress-test 시리즈 전체 (run1 ~ run9)
의 목적·세팅·결과·해석·한계를 시간 순으로 기록.

- **Part 1** — 초기 detailed run-1 기록 (`run1_bit_and_ablation/SUMMARY.md`에서 가져온
  최초 작성본). bit-width × ablation 7-cell 실험.
- **Part 2** — Cumulative summary through run 5 (`SUMMARY2.md`). 학습 구조 sweep, epoch
  비대칭, saturation, cross-bit 검증.
- **Part 3** — Givens vs Hadamard comparison (`SUMMARY3.md`). data axis, rotation method
  직접 비교, outlier 분포 분석, speed × accuracy Pareto.

각 Part는 원본 SUMMARY 그대로 보존되어 있고, 내부 헤더만 한 단계 demote하였다.

---

# Part 1 — Stress Run 1: Bit-width × ParoQuant Ablation

(원본: `stress_runs/run1_bit_and_ablation/SUMMARY.md`)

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

전체 정확한 명령은 [`run1_bit_and_ablation/commands.sh`](run1_bit_and_ablation/commands.sh).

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

원본 raw 로그: [`run1_bit_and_ablation/benchmarks/`](run1_bit_and_ablation/benchmarks/).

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

---

# Part 2 — Cumulative Summary through Run 5

(원본: `stress_runs/SUMMARY2.md`)

Qwen3-0.6B을 대상으로 ParoQuant 코드베이스에 대해 진행한 첫 번째 stress test
세션 전체 기록. 5개 phase(run1~run5)에 걸쳐 점진적으로 가설을 정제·검증.

## Phase 타임라인

| Run | Phase | 목적 | 셀 수 | 핵심 발견 |
|---|---|---|---|---|
| 1 | bit × ablation | 베이스라인 + 알고리즘 ablation | 7 | scaling-only ≈ full PARO, rotation-only ≈ naive |
| 2 | bit baseline fill | naive 3/2-bit 측정 | 2 | 회복률 4-bit 44% → 3-bit 73% → 2-bit 99% |
| 3 | 3-stage asymmetry | scaling vs rotation epoch 비대칭 | 3 | rotation epoch↑은 *손해*, heavy-scaling이 best |
| 4 | saturation + marginal | scaling saturation point, rotation marginal | 2 | Es=5에서 saturation, (5,5,1) = 모든 cell 중 최저 PPL |
| 5 | cross-bit verify | 가설을 3-bit에서 재현 | 1 | 3-bit에서도 sequential > simultaneous, 효과 *더 큼* |

## Phase 1 (run1) — Baseline 및 Algorithm Ablation

(위 Part 1과 중복되므로 결과 표만 압축)

| # | 구성 | wiki PPL | c4 PPL |
|---|---|---|---|
| 1 | FP16 | **20.95** | **25.43** |
| 2 | Naive 4-bit (epochs 0 0) | 25.53 | 30.65 |
| 3 | PARO 4-bit stress (epochs 1 1, 2-stage) | 23.53 | 28.23 |
| 4 | PARO 3-bit stress | 43.00 | 49.92 |
| 5 | PARO 2-bit stress | 11,491 | 10,225 |
| 6 | Scaling-only 4-bit (single stage) | 23.29 | 28.16 |
| 7 | Rotation-only 4-bit (single stage) | 25.75 | 30.06 |

## Phase 2 (run2) — Naive Baseline Fill-in

| 비트 | Naive PPL | PARO PPL | 회복률 (wiki) | 회복률 (c4) |
|---|---|---|---|---|
| 4 | 25.53 | 23.53 | **44%** | 46% |
| 3 | 103.42 | 43.00 | **73%** | 70% |
| 2 | 1,083,791 | 11,491 | **99%** | 99% |

회복률 = (Naive − PARO) / (Naive − FP16)

## Phase 3 (run3) — 3-stage Epoch Asymmetry Sweep

가설 A: *rotation은 scaling보다 더 많은 epoch이 필요*. 3-stage 분리 후 검증.

| Cell | (Es, Ea, Eft) | 의미 | wiki | c4 | 평균 |
|---|---|---|---|---|---|
| A | (1, 1, 1) | 대칭 ref | 23.07 | 27.92 | 25.50 |
| B | (1, 5, 1) | heavy-rotation | 23.37 | 27.97 | 25.67 |
| C | (5, 1, 1) | heavy-scaling | 22.71 | 27.70 | 25.21 |

**가설 A 폐기**, heavy-scaling이 정답. 새 가설 A': scaling은 epoch 의존, rotation은 data 의존.

## Phase 4 (run4) — Scaling Saturation + Rotation Marginal

| Cell | (Es, Ea, Eft) | wiki | c4 | 평균 |
|---|---|---|---|---|
| D | (10, 1, 1) | 22.89 | 27.53 | 25.21 |
| E | (5, 5, 1) | 22.90 | **27.38** | **25.14** |

Scaling은 Es ≈ 5에서 saturation. Cell E (5, 5, 1)가 최저 평균 PPL.

## Phase 5 (run5) — Cross-bit Verification

| 3-bit 구조 | wiki | c4 | 평균 |
|---|---|---|---|
| 2-stage (1, 1) simultaneous (run1) | 43.00 | 49.92 | 46.46 |
| 3-stage (1, 1, 1) sequential (run5) | 42.70 | 47.79 | **45.25** |
| Δ (sequential − simultaneous) | −0.30 | **−2.13** | **−1.21** |

가설 확정: sequential > simultaneous는 비트 폭 무관, 비트↓일수록 효과 더 큼.

## Part 2 종합 Thesis

> *"ParoQuant의 channel-scaling과 pairwise-rotation은 단순한 두 컴포넌트가 아니라
> **hierarchical 의존 관계**를 가진다. Scaling이 학습 자원(epoch)에 의존하고 빠르게
> (~5 epoch) 안정화되는 반면, rotation은 scaling이 안정된 후에야 추가 학습으로
> 의미 있는 기여를 한다."*

---

# Part 3 — Givens vs Hadamard Comparison (Runs 6-9)

(원본: `stress_runs/SUMMARY3.md`)

## Phase 타임라인

| Run | Phase | 목적 | 셀 수 | 핵심 발견 |
|---|---|---|---|---|
| 6 | α' train-size sweep | 원본 2-stage에서 calib data 양 stress | 2 (+ref) | 강한 단조 개선, saturate 없음. 데이터가 epoch보다 강력한 회복 수단 |
| 7 | Givens vs Hadamard PPL | 두 rotation 방법 직접 비교 (group_size sweep) | 6 (3 Givens × 3 Hadamard) | Hadamard가 모든 group_size에서 PPL 우위. Givens 커널은 g=32 미지원 |
| 8 | Outlier 분포 분석 | 196 module의 outlier 지표 vs 양자화 정확도 상관 | 1 (분석) | 95.9% Hadamard 우위. kurtosis r=−0.39 (paper 주장 반대) |
| 9 | Speed × Accuracy Pareto | wall-time + memory + 이론 FLOP 측정 | 6 (벤치마크) | 모든 Givens config가 Pareto에서 dominated. Givens가 FLOP 5× 적지만 5% 느림 |

**중간 코드 작업**: 원본 ParoQuant 코드 무수정. 신규 파일들로 Hadamard 변형·분석·벤치마크 추가
(`paroquant/module_hadamard.py`, `optimize_hadamard.py`, `scripts/pseudo_quant_hadamard.py`,
`scripts/outlier_analysis.py`, `scripts/benchmark_rotation_speed.py`).

## Run 6 — Train-size Sweep

| train_size | wiki PPL | c4 PPL | 평균 | Δ wiki vs ts=32 | Δ vs FP16 |
|---|---|---|---|---|---|
| 32 (ref) | 23.53 | 28.23 | 25.88 | — | +2.58 |
| 128 | 22.76 | 27.72 | 25.24 | −0.77 | +1.81 |
| 256 | **22.13** | **27.11** | **24.62** | −1.40 | +1.18 |

데이터 axis가 epoch axis보다 강력. ts=256에서 FP16 gap 54% 닫힘.

## Run 7 — Givens vs Hadamard PPL

| group_size | Givens (num_rot=8, paper) | Hadamard | Δ (H − G) |
|---|---|---|---|
| 128 | 23.33 | **22.80** | −0.53 |
| 64 | 22.66 | **22.64** | −0.02 (사실상 동률) |
| 32 | **(커널 미지원)** | **22.27** | — |

ParoQuant 커널은 g=32 미지원. Hadamard는 g=32에서 추가 회복.

## Run 8 — Outlier Distribution

| 지표 | 값 |
|---|---|
| 전체 module | 196 |
| Hadamard 오차 작음 | **188 (95.9%)** |
| kurtosis ↔ Δ_err Pearson r | **−0.390** (outlier 클수록 Hadamard 우위) |

ParoQuant의 "Givens가 outlier에 유리" 주장 stress 조건에서 정량 반박.

## Run 9 — Speed × Accuracy Pareto

| Config | group | num_rot | PPL | Latency (us) | Mem (MB) | FLOPs (M) | GFLOP/s |
|---|---|---|---|---|---|---|---|
| Givens g128 nr2 | 128 | 2 | 23.53 | 478.19 | 50.26 | 35.65 | 74.6 |
| Givens g128 nr8 | 128 | 8 | 23.33 | 493.06 | 50.28 | 111.15 | 225.4 |
| Givens g64 nr8 | 64 | 8 | 22.66 | 491.43 | 50.53 | 111.15 | 226.2 |
| **Hadamard g128** | 128 | – | 22.80 | **454.18** | 58.41 | 547.36 | **1205.2** |
| **Hadamard g64** | 64 | – | 22.64 | **453.17** | 58.64 | 278.92 | 615.5 |
| **Hadamard g32** | 32 | – | 22.27 | **453.62** | 59.13 | 144.70 | 319.0 |

모든 Givens config가 Pareto에서 dominated. Givens가 FLOP 5× 적은데 wall-time은 더 느림 (cuBLAS 활용률 격차).

## Part 3 추가 Thesis

> *"Stress 조건의 (정확도, wall-time, 메모리) 3축 비교에서 ParoQuant Givens rotation은 Hadamard transform 대비 두 축(정확도·wall-time)에서 dominated되고 메모리만 16% 우위. ParoQuant의 'low-FLOP' 알고리즘 주장은 *수치적으로* 사실 (Givens 5× 적은 FLOP)이지만 cuBLAS 최적화 Hadamard 대비 wall-time이 *오히려 느림*. 단, (a) pseudo-quantization FP16 측정에 한정, (b) ParoQuant의 진짜 deployment 이점인 INT4 custom 커널 비교는 본 stress test 범위 밖, (c) stress 조건은 학습 의존적인 Givens에 구조적으로 불리하므로 paper 주장의 *fair* 검증을 위해선 풀 setting 학습이 필요."*

## 종합 한계

- 단일 시드 (seed=0)
- pseudo-quantization FP16 측정, real INT4 inference 미측정
- Implementation 비대칭 (cuBLAS vs custom kernel)
- Stress 한정 (1/100 학습 예산), 풀 setting 미검증
- 단일 모델 (Qwen3-0.6B)

## 다음 실험 후보

1. 풀 setting 한 cell 재검증 (~6~10 시간)
2. Multi-seed 신뢰구간
3. 다른 module / 모델 (Llama 등)
4. Real INT4 inference benchmark (Hadamard INT4 커널 필요)
