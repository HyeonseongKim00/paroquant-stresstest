# Stress Test Runs

ParoQuant 코드베이스에 대해 진행한 stress test의 결과를 run 단위로 정리한 폴더.

각 run은 `runN_<설명>/` 하위에 다음을 포함:
- `SUMMARY.md` — 목적·세팅·결과·해석
- `commands.sh` — 재현 가능한 명령어
- `benchmarks/` — 원본 로그 사본 (작은 파일만)

큰 산출물(layer-wise `.pt`, HF 모델)은 디스크 절약을 위해 `output/`, `models/`
원위치에 보관하고 SUMMARY에 경로만 기록.

## 현재까지의 run

- [`run1_bit_and_ablation/`](run1_bit_and_ablation/SUMMARY.md) — bit-width
  ({4,3,2}) × ParoQuant ablation (full / scaling-only / rotation-only / naive)
  7가지 구성을 Qwen3-0.6B로 stress 평가.

## 새 run 추가 시 규칙

기존 run의 산출물을 덮어쓰지 않기 위해 새 실험은 새 prefix 사용:

| 종류 | 경로 형식 |
|---|---|
| layer-wise `.pt` | `output/run<N>_<설명>/Qwen3-0.6B/` |
| HF 모델 | `models/Qwen3-0.6B-run<N>-<설명>/` |
| 로그·요약 | `stress_runs/run<N>_<설명>/` |

예: run2에서 calibration 데이터셋을 바꾸는 실험이면
`output/run2_calib_c4/`, `models/Qwen3-0.6B-run2-calib-c4/`,
`stress_runs/run2_calib_dataset_sweep/`.
