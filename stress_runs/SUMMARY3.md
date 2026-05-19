# Stress Test Cumulative Summary (SUMMARY3)

`SUMMARY2.md`(run1~run5)의 후속 기록. data axis, Givens vs Hadamard 비교, outlier
분포 분석, 그리고 두 method의 (accuracy, speed) Pareto 측정까지를 다룬다.
가장 큰 사건은 새 method(Hadamard)를 ParoQuant 프레임워크 안에 추가해 직접
PPL/속도 비교를 한 것.

## 공통 환경

- 모델: `Qwen/Qwen3-0.6B`
- 실행: Docker `ghcr.io/z-lab/paroquant:legacy`
- 평가: wikitext2 + c4, seqlen 2048

## Phase 타임라인

| Run | Phase | 목적 | 셀 수 | 핵심 발견 |
|---|---|---|---|---|
| 6 | α' train-size sweep | 원본 2-stage에서 calib data 양 stress | 2 (+ref) | 강한 단조 개선, saturate 없음. 데이터가 epoch보다 강력한 회복 수단 |
| 7 | Givens vs Hadamard PPL | 두 rotation 방법 직접 비교 (group_size sweep) | 6 (3 Givens × 3 Hadamard) | Hadamard가 모든 group_size에서 PPL 우위. Givens 커널은 g=32 미지원 |
| 8 | Outlier 분포 분석 | 196 module의 outlier 지표 vs 양자화 정확도 상관 | 1 (분석) | 95.9% Hadamard 우위. kurtosis r=−0.39 (paper 주장 반대) |
| 9 | Speed × Accuracy Pareto | wall-time + memory + 이론 FLOP 측정 | 6 (벤치마크) | 모든 Givens config가 Pareto에서 dominated. Givens가 FLOP 5× 적지만 5% 느림 |

**중간 코드 작업**:
- 새 파일 추가 (원본 ParoQuant 코드 무수정):
  - `paroquant/module_hadamard.py` — `HadamardQuantizedLinear` 클래스
  - `optimize_hadamard.py` — Hadamard용 학습 entry point
  - `scripts/pseudo_quant_hadamard.py` — Hadamard state_dict → HF 모델
  - `scripts/outlier_analysis.py` — run8용 분석 스크립트
  - `scripts/benchmark_rotation_speed.py` — run9용 측정 스크립트

**방법론 교정**:
- 초기 run7/8 narrative는 "Hadamard가 ParoQuant보다 좋다"로 잘못 프레임. user 지적으로 *"ParoQuant은 accuracy를 조금 양보하고 compute를 줄이는 trade-off 방법"*임이 확인됨 → run9에서 두 축 동시 측정으로 교정.

---

## Run 6 — α' Train-size Sweep on Original 2-stage Simultaneous

### 1. 목적
*"ParoQuant 원본 구조(2-stage simultaneous)에서 calibration 데이터 양만 늘렸을 때
어디까지 회복되는가."* run3~5의 3-stage 비대칭은 우리가 만든 파생 구조였기에,
원본 ParoQuant 자체의 데이터 효율 곡선을 측정.

### 2. 세팅
| 항목 | 값 |
|---|---|
| 양자화 | 4-bit, group 128, num_rot 2 |
| 구조 | 2-stage simultaneous (원본) |
| Epochs | (1, 1) 대칭 |
| Calibration | wikitext2, seqlen 256 |
| 변경 축 | `--train-size`만 |

### 3. 결과
| train_size | wiki PPL | c4 PPL | 평균 | Δ wiki vs ts=32 | Δ vs FP16 |
|---|---|---|---|---|---|
| 32 (ref) | 23.53 | 28.23 | 25.88 | — | +2.58 |
| 128 | 22.76 | 27.72 | 25.24 | −0.77 | +1.81 |
| 256 | **22.13** | **27.11** | **24.62** | −1.40 | +1.18 |

### 4. 해석
- train_size를 2배 늘릴 때마다 wiki PPL이 약 0.4~0.7 떨어짐. 단조 개선, **saturate 미관측**
- ts=256에서 FP16 gap 54% 닫힘. 원본 ParoQuant의 ts=2048까지 가면 외삽으로 거의 FP16 수준 추정
- **데이터 axis가 epoch axis보다 강력**: run3 (5,1,1) heavy-scaling 22.71 vs run6 (1,1)×ts256 = 22.13. 데이터 1/8 늘리는 게 epoch 5배 늘리는 것보다 효율적

### 5. 한계
- 256까지만 측정. 512 / 1024는 시간상 미실행
- 단일 시드
- Calibration · eval 같은 도메인 (둘 다 wikitext2)

---

## Run 7 — Givens vs Hadamard PPL Comparison

### 1. 목적
ParoQuant의 핵심 method(learned Givens rotation)와 기존 quantization 분야의 표준
(Hadamard transform)을 동일 프레임워크 안에서 직접 PPL 비교. group_size 축으로 sweep.

### 2. 세팅 + 코드 변경

세팅: 4-bit, 2-stage simultaneous, epochs (1, 1), train 32, seqlen 256.

**중요한 구현 결정**: 원본 ParoQuant 파일들(`paroquant/module.py`, `optimize.py`,
`scripts/pseudo_quant.py`)을 **수정하지 않고**, 새 파일들로 Hadamard 변형을 추가:

| 새 파일 | 역할 |
|---|---|
| `paroquant/module_hadamard.py` | `HadamardQuantizedLinear` 클래스 (Givens 자리에 고정 정규화 Hadamard 행렬 적용) |
| `optimize_hadamard.py` | Hadamard용 학습 entry point. angles 학습 stage 자동 skip |
| `scripts/pseudo_quant_hadamard.py` | Hadamard state_dict → HF 모델 |

Hadamard 구현은 PyTorch matmul + `torch.cat`으로 Sylvester 재귀 생성한 ±1/√N 행렬
사용. group_size는 2의 거듭제곱이어야 함.

### 3. 결과 (wikitext2 PPL)

| group_size | Givens (num_rot=8, paper) | Hadamard | Δ (H − G) |
|---|---|---|---|
| 128 | 23.33 | **22.80** | −0.53 |
| 64 | 22.66 | **22.64** | −0.02 (사실상 동률) |
| 32 | **(커널 미지원)** | **22.27** | — |

c4도 같은 경향 (Hadamard가 g=128에서 −0.18 우위).

### 4. 해석
- **g=128에서 Hadamard가 PPL 0.53 더 낮음**. ParoQuant 정확도 우위 주장 stress 조건에서 흔들림
- **g=64에서 두 방법 사실상 동률** — Givens 우위 영역이 좁음
- **ParoQuant 커널은 g=32 미지원** ([kernels/paroquant_kernels/src/rotation.cu:198](kernels/paroquant_kernels/src/rotation.cu#L198)). Givens는 더 fine-grained quantization으로 갈 수 없으나 Hadamard는 g=32에서 PPL 22.27까지 추가 회복

### 5. 한계 / 주의
- **결과가 ParoQuant 주장의 *반박*이라는 초기 해석은 잘못된 프레이밍**. ParoQuant의 trade-off는 *"정확도 약간 손해, 계산 큰 이득"*이므로 정확도만으로는 비교 불완전. Run 9에서 보정.
- Hadamard는 학습 안 함 (고정 rotation) → stress 조건이 Hadamard에 *덜 불리*함
- 단일 시드, 단일 비트

---

## Run 8 — Outlier Distribution Analysis

### 1. 목적
ParoQuant의 *"Givens가 outlier 균등화에 유리"* 주장을 layer 단위로 정량 검증.
196개 linear module의 outlier 지표와 양자화 오차의 상관 분석.

### 2. 세팅
- 학습 없음. run7의 g=128 산출물 사용
- 모듈별로 원본 FP16 weight에 outlier 지표 계산: kurtosis, max\|W\|/std, channel_imbalance
- 각 method의 relative Frobenius error 측정: ‖W_orig − W_quant‖_F / ‖W_orig‖_F
- Pearson correlation: outlier 지표 ↔ Δ_err (Hadamard error − Givens error)

### 3. 결과

| 지표 | 값 |
|---|---|
| 전체 module | 196 |
| Givens 오차 작음 | 8 (4.1%) |
| Hadamard 오차 작음 | **188 (95.9%)** |
| 평균 relative err: Givens | 0.1055 |
| 평균 relative err: Hadamard | **0.1031** |

**Outlier severity ↔ Δ_err 상관 (Pearson r)**:
| 지표 | r | 해석 |
|---|---|---|
| kurtosis | **−0.390** | outlier 클수록 *Hadamard*가 상대적으로 더 잘함 |
| max\|W\|/std | −0.155 | 약한 음의 상관 |
| channel_imbalance | −0.254 | 음의 상관 |

극단 사례:
- Hadamard 가장 우위: L16.k_proj (kurtosis 10.71, Hadamard 0.0081 더 정확)
- Givens 우위 모두: 초기 layer의 정상-분포 module (kurtosis < 2.5)

### 4. 해석
- ParoQuant의 outlier 처리 우위 주장, **stress 조건에서 정량적으로 반박**
- 우위 방향이 *반대* (outlier 심할수록 Hadamard 강함)
- Layer 단위: **k_proj 중·후반 layer에 outlier 집중**, 이 영역 모두 Hadamard 우위
- Givens 우위는 *비-outlier* 영역에 좁게 한정
- 가설: Givens random rotation pair는 1 epoch만으로 outlier-targeted 되지 못함. Hadamard는 학습 없이도 outlier를 균등 분산

### 5. 한계
- Frobenius weight error는 PPL 직접 측정 아님 (모델 forward 전체와 1:1 대응은 아니지만 강한 상관 가정)
- 단일 시드 (Givens random init 의존성)
- 풀 setting 미검증 (학습 budget 충분하면 Givens가 outlier-targeted 학습 가능성)

---

## Run 9 — Speed × Accuracy Pareto Benchmark

### 1. 목적
ParoQuant의 *진짜* trade-off (정확도 약간 손해 vs 계산 비용 큰 이득)를 직접 측정.
run7/8까지는 accuracy 한 축만 봤다는 user 지적을 반영한 교정 실험.

### 2. 세팅
- 측정 대상: `0.self_attn.q_proj` 한 module (1024×1024)
- 함수: `_pseudo_quantize(weight)` — rotation + quantize + inverse rotation
- 측정: warmup 100 iter, median over 1000 iter
- 환경: CUDA, FP16. Givens는 ParoQuant custom kernel, Hadamard는 PyTorch matmul

### 3. 결과 — 핵심 표

| Config | group | num_rot | PPL | Latency (us) | Mem (MB) | FLOPs (M) | GFLOP/s |
|---|---|---|---|---|---|---|---|
| Givens g128 nr2 | 128 | 2 | 23.53 | 478.19 | 50.26 | 35.65 | 74.6 |
| Givens g128 nr8 | 128 | 8 | 23.33 | 493.06 | 50.28 | 111.15 | 225.4 |
| Givens g64 nr8 | 64 | 8 | 22.66 | 491.43 | 50.53 | 111.15 | 226.2 |
| **Hadamard g128** | 128 | – | 22.80 | **454.18** | 58.41 | 547.36 | **1205.2** |
| **Hadamard g64** | 64 | – | 22.64 | **453.17** | 58.64 | 278.92 | 615.5 |
| **Hadamard g32** | 32 | – | 22.27 | **453.62** | 59.13 | 144.70 | 319.0 |

같은 group_size에서:
| g | Givens lat | Hadamard lat | Givens speedup | PPL gap (G−H) |
|---|---|---|---|---|
| 128 (nr=2) | 478.19us | 454.18us | **0.95×** | +0.73 |
| 128 (nr=8) | 493.06us | 454.18us | **0.92×** | +0.53 |
| 64 (nr=8) | 491.43us | 453.17us | **0.92×** | +0.02 |

Pareto frontier: **Hadamard g=64, g=32만 위. 모든 Givens config dominated.**

### 4. 해석
- **알고리즘 FLOP vs 실제 wall-time 역설**: Givens가 5× 적은 FLOP인데 실제로 5~8% 느림. 이론적 효율이 실제 효율로 자동 번역되지 않음
- **GPU 활용률**: Hadamard 1205 GFLOP/s vs Givens 74~226 GFLOP/s. cuBLAS dense matmul이 압도적
- **메모리만 Givens 미세 우위** (50MB vs 58MB, 16% 절감)
- ParoQuant의 *"낮은 FLOP"* 주장은 *수치적으로* 맞지만 *실제 wall-time 우위로 번역되지 않음*

### 5. 한계 (매우 중요)
- **Pseudo-quantization ≠ Real INT4 inference**. ParoQuant의 핵심 deployment 이점은 `kernels/paroquant_kernels/awq_inference_kernels/`의 INT4 GEMV/GEMM 커널인데 본 실험은 *측정 안 함*. Hadamard용 INT4 커널 없어 비교 불가
- **Implementation 비대칭**: Hadamard PyTorch matmul = cuBLAS 수년 최적화. Givens custom kernel = 개별 연구팀 작품. 알고리즘 비교가 아닌 *최선 구현 비교*
- **Stress 한정 결과**. Givens는 학습 의존적이라 stress가 *더 불리*. Full setting에서 Givens 정확도 회복 가능성 미검증
- 단일 module · 단일 모델 · 단일 시드

---

## 종합 Thesis 갱신 (SUMMARY2 → SUMMARY3)

SUMMARY2에서의 thesis:
> *"ParoQuant의 channel-scaling과 pairwise-rotation은 hierarchical 의존 관계. Stress 조건에서 sequential 학습 + 비대칭 epoch 스케줄이 simultaneous 대칭보다 효율적."*

SUMMARY3에서 추가된 thesis (Givens vs Hadamard 부분):
> *"Stress 조건의 (정확도, wall-time, 메모리) 3축 비교에서 ParoQuant Givens rotation은 Hadamard transform 대비 두 축(정확도·wall-time)에서 dominated되고 메모리만 16% 우위. ParoQuant의 'low-FLOP' 알고리즘 주장은 *수치적으로* 사실 (Givens 5× 적은 FLOP)이지만 cuBLAS 최적화 Hadamard 대비 wall-time이 *오히려 느림*. 단, 이 결론은 (a) pseudo-quantization FP16 측정에 한정되며, (b) ParoQuant의 진짜 deployment 이점인 INT4 custom 커널 비교는 본 stress test 범위 밖이다. 또한 (c) stress 조건은 학습 의존적인 Givens에 구조적으로 불리하므로, paper 주장의 *fair* 검증을 위해선 풀 setting 학습이 필요하다."*

## 다음 실험 후보 (우선순위)

1. **풀 setting 한 cell 재검증** — Givens nr=8 g=128에서 epochs (10, 10), train 2048로 학습 후 PPL 확인. 같은 wall-time이라면 결론 유지. 약 6~10시간.
2. **Multi-seed 신뢰구간** — 현재 결론들 모두 단일 시드. ±σ 측정 필요.
3. **다른 module/모델** — q_proj 외 다른 module, Llama 등 다른 model에서 재현.
4. **Real INT4 inference benchmark** — Hadamard INT4 커널 작성 후 ParoQuant INT4 커널과 비교. 큰 작업.

## 산출물 인덱스 (이번 세션)

```
stress_runs/
├── SUMMARY3.md                                          ← 본 문서
├── run6_train_size_sweep/benchmarks/                    SUMMARY + 2 logs
├── run7_givens_vs_hadamard/benchmarks/                  SUMMARY + 6 logs
├── run8_outlier_analysis/benchmarks/                    SUMMARY + outlier_analysis.csv
└── run9_speed_accuracy_pareto/benchmarks/               SUMMARY + timings.json

새 코드 (원본 ParoQuant 코드 무수정):
paroquant/module_hadamard.py
optimize_hadamard.py
scripts/pseudo_quant_hadamard.py
scripts/outlier_analysis.py
scripts/benchmark_rotation_speed.py

큰 산출물 (디스크 절약 위해 원위치 보존):
output/run6_train_{128, 256}/Qwen3-0.6B/
output/run7_{givens, hadamard}_g{32, 64, 128}/Qwen3-0.6B/
models/Qwen3-0.6B-run6-train-{128, 256}/
models/Qwen3-0.6B-run7-{givens, hadamard}-g{32, 64, 128}/
```
