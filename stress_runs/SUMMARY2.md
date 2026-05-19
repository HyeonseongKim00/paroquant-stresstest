# Stress Test Cumulative Summary (SUMMARY2)

Qwen3-0.6B을 대상으로 ParoQuant 코드베이스에 대해 진행한 오늘 하루의 stress test
전체 기록. 5개 phase(run1~run5)에 걸쳐 점진적으로 가설을 정제·검증.

## 공통 환경

- **모델**: `Qwen/Qwen3-0.6B` (28 transformer layers)
- **실행 환경**: Docker `ghcr.io/z-lab/paroquant:legacy` (CUDA 12.9.1)
- **공통 stress 예산** (별도 표기 없으면): train_size 32, seqlen 256, batch_size 4,
  num_rotations 2, group_size 128, datasets wikitext2, val_dataset pileval
- **평가**: wikitext2 + c4, seqlen 2048 (논문 표준), seed 0

## Phase 타임라인

| Run | Phase | 목적 | 셀 수 | 핵심 발견 |
|---|---|---|---|---|
| 1 | bit × ablation | 베이스라인 + 알고리즘 ablation | 7 | scaling-only ≈ full PARO, rotation-only ≈ naive |
| 2 | bit baseline fill | naive 3/2-bit 측정 | 2 | 회복률 4-bit 44% → 3-bit 73% → 2-bit 99% |
| 3 | 3-stage asymmetry | scaling vs rotation epoch 비대칭 | 3 | rotation epoch↑은 *손해*, heavy-scaling이 best |
| 4 | saturation + marginal | scaling saturation point, rotation marginal | 2 | Es=5에서 saturation, (5,5,1) = 모든 cell 중 최저 PPL |
| 5 | cross-bit verify | 가설을 3-bit에서 재현 | 1 | 3-bit에서도 sequential > simultaneous, 효과 *더 큼* |

---

## Phase 1 (run1) — Baseline 및 Algorithm Ablation

**stress 세팅 정의**: 풀 ParoQuant 대비 1/100 학습 예산.

| # | 구성 | wiki PPL | c4 PPL |
|---|---|---|---|
| 1 | FP16 | **20.95** | **25.43** |
| 2 | Naive 4-bit (epochs 0 0) | 25.53 | 30.65 |
| 3 | PARO 4-bit stress (epochs 1 1, 2-stage) | 23.53 | 28.23 |
| 4 | PARO 3-bit stress | 43.00 | 49.92 |
| 5 | PARO 2-bit stress | 11,491 | 10,225 |
| 6 | Scaling-only 4-bit (single stage) | 23.29 | 28.16 |
| 7 | Rotation-only 4-bit (single stage) | 25.75 | 30.06 |

**발견**:
- FP16 baseline 20.95 / 25.43 → 0.6B 모델로서 sane한 수치, 실험 모델 적합 확정
- 1 epoch stress에서도 PARO 4-bit가 naive 대비 +2 PPL 회복
- **Scaling-only(23.29) ≈ Full PARO stress(23.53)**, **Rotation-only(25.75) ≈ Naive(25.53)**
  → stress 조건에서 회복 효과의 거의 전부가 scaling에서 나옴

---

## Phase 2 (run2) — Naive Baseline Fill-in

run1에서 빠진 naive 3-bit, 2-bit 측정 → bit별 PARO 회복률 정량화.

| 비트 | Naive PPL | PARO PPL | 회복률 (wiki) | 회복률 (c4) |
|---|---|---|---|---|
| 4 | 25.53 | 23.53 | **44%** | 46% |
| 3 | 103.42 | 43.00 | **73%** | 70% |
| 2 | 1,083,791 | 11,491 | **99%** | 99% |

회복률 = (Naive − PARO) / (Naive − FP16)

**발견**:
- PARO의 절대 PPL은 비트 낮아질수록 무너지지만, naive 대비 *상대적 회복률*은 비례
  이상으로 증가
- Naive 2-bit는 PPL 100만 단위로 catastrophic. PARO가 99%까지 끌어내려도 절대 PPL이
  여전히 사용 불가 영역인 것뿐, 회복 *기제* 자체는 살아 있음
- 논문 narrative: "PARO는 catastrophic naive 대비 강한 회복 메커니즘, 효과는 bit↓일수록
  더 크다"

---

## Phase 3 (run3) — 3-stage Epoch Asymmetry Sweep

가설 A: *rotation은 scaling보다 더 많은 epoch이 필요*. 검증 위해 2-stage를 3-stage로
분리 (`channel_scales`만 stage 1, `angles`만 stage 2, `weight+quantizer` stage 3).

| Cell | (Es, Ea, Eft) | 의미 | wiki | c4 | 평균 |
|---|---|---|---|---|---|
| A | (1, 1, 1) | 대칭 ref | 23.07 | 27.92 | 25.50 |
| B | (1, 5, 1) | heavy-rotation | 23.37 | 27.97 | 25.67 |
| C | (5, 1, 1) | heavy-scaling | 22.71 | 27.70 | 25.21 |

비교: run1 PARO 4-bit 2-stage (1, 1) simultaneous = 23.53 / 28.23 = 25.88

**발견**:
- **가설 A 폐기**. Cell B (heavy-rotation)이 Cell A보다 wiki +0.30 *악화*
- Heavy-scaling Cell C가 wiki −0.36 *개선* → 정반대 결론
- **3-stage Cell A(25.50)가 2-stage(25.88)보다 좋음** → 구조 자체의 sequential 이점도 발견
- 새 가설 A': *stress 조건에서 scaling은 epoch에 의존, rotation은 calibration data에
  의존*. 작은 calibration으로 rotation을 더 학습하면 overfit

---

## Phase 4 (run4) — Scaling Saturation + Rotation Marginal

| Cell | (Es, Ea, Eft) | wiki | c4 | 평균 |
|---|---|---|---|---|
| D | (10, 1, 1) | 22.89 | 27.53 | 25.21 |
| E | (5, 5, 1) | 22.90 | **27.38** | **25.14** |

**기존 Cell C (5, 1, 1)와 합쳐 본 Scaling 곡선**:

| Es | wiki | c4 | 평균 |
|---|---|---|---|
| 1 | 23.07 | 27.92 | 25.50 |
| 5 | 22.71 | 27.70 | 25.21 |
| 10 | 22.89 | 27.53 | 25.21 |

**발견**:
- **Scaling은 Es ≈ 5에서 saturation**. Es 5 → 10에서 평균 PPL 변화 0
- Cell E (5, 5, 1) = 25.14가 모든 cell 중 **최저 평균 PPL**
- → 회전은 *scaling이 강할 때만* 추가 epoch에 의미 있게 반응. scaling이 약하면(Cell B)
  rotation epoch이 손해, scaling이 강하면(Cell E) marginal 기여
- **수정된 결론**: ParoQuant의 두 컴포넌트는 **hierarchical** 관계 — scaling을 먼저
  안정화시킨 후 rotation을 미세 보정

---

## Phase 5 (run5) — Cross-bit Verification

가설 검증: hierarchical 구조 우월성이 3-bit에서도 성립하는가?

| 3-bit 구조 | wiki | c4 | 평균 |
|---|---|---|---|
| 2-stage (1, 1) simultaneous (run1) | 43.00 | 49.92 | 46.46 |
| 3-stage (1, 1, 1) sequential (run5) | 42.70 | 47.79 | **45.25** |
| Δ (sequential − simultaneous) | −0.30 | **−2.13** | **−1.21** |

**4-bit와 비교**:

| 비트 | wiki 개선 | c4 개선 | 평균 개선 |
|---|---|---|---|
| 4-bit | −0.46 | −0.31 | −0.39 |
| 3-bit | −0.30 | **−2.13** | **−1.21** |

**발견**:
- **가설 확정**: sequential > simultaneous가 4-bit, 3-bit 모두에서 성립
- **추가 발견**: sequential의 우월성이 **bit↓일수록 더 큼**. 특히 c4(OOD-ish)에서 −2.13
  PPL 개선은 4-bit의 −0.31보다 한 자릿수 큼
- 직관: bit 낮을수록 양자화 손실↑ → scaling을 먼저 안정화시키지 않으면 rotation
  optimization이 noisy gradient에 휘둘려 망가지기 쉬움

---

## 종합 Thesis

> *"ParoQuant의 channel-scaling과 pairwise-rotation은 단순한 두 컴포넌트가 아니라
> **hierarchical 의존 관계**를 가진다. Scaling이 학습 자원(epoch)에 의존하고 빠르게
> (~5 epoch) 안정화되는 반면, rotation은 scaling이 안정된 후에야 추가 학습으로
> 의미 있는 기여를 한다. 따라서 ParoQuant의 원본 simultaneous 2-stage 구조보다
> **sequential 3-stage 구조 + scaling-heavy 비대칭 epoch 스케줄**이 더 효율적이며,
> 이 우월성은 4-bit·3-bit 모두에서 확인되고 비트 폭이 낮을수록 효과가 커진다."*

## 후속 실험 후보

- **Calibration dataset 효과** (run6 예정): 도메인 다양성이 stress 예산에서도 도움이
  되는가? wikitext2-only vs c4-only vs redpajama vs mixed
- **Group size 효과** (run7 예정): 128 → 64 → 32에서 PPL 회복량
- **Multi-seed 분산 측정**: 지금까지의 모든 결론을 ±σ 신뢰구간으로 확정
- **풀 setting 검증**: train_size 2048, epochs 10 10에서 hierarchical 가설 재현
