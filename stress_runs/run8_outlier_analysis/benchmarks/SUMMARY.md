Run 8 - Outlier distribution vs quantization error
Original: Qwen/Qwen3-0.6B
Givens:   models/Qwen3-0.6B-run7-givens-g128
Hadamard: models/Qwen3-0.6B-run7-hadamard-g128

Total linear modules analyzed: 196
Avg relative error - Givens:   0.10550
Avg relative error - Hadamard: 0.10312
  -> Hadamard - Givens avg: -0.00238

Modules where Givens has lower err:   8 (4.1%)
Modules where Hadamard has lower err: 188 (95.9%)

Pearson correlation of outlier metrics with delta_err (= H_err - G_err):
  - kurtosis:          r = -0.390
  - max|W|/std:        r = -0.155
  - channel_imbalance: r = -0.254
  (positive r = high outlier severity correlates with Givens being relatively better)

Top 5 modules where Givens wins by most (high delta_err):
  L 2.mlp.gate_proj     : G=0.10152 H=0.10365 Δ=+0.00214 kurt=   0.70 max/std=10.22
  L 0.self_attn.o_proj  : G=0.09976 H=0.10167 Δ=+0.00191 kurt=   2.46 max/std=16.35
  L 2.self_attn.o_proj  : G=0.10182 H=0.10351 Δ=+0.00169 kurt=   1.16 max/std=12.14
  L 2.self_attn.k_proj  : G=0.10255 H=0.10406 Δ=+0.00151 kurt=   1.91 max/std=9.19
  L 0.self_attn.v_proj  : G=0.10059 H=0.10144 Δ=+0.00085 kurt=   0.34 max/std=6.49

Top 5 modules where Hadamard wins by most (low/negative delta_err):
  L16.self_attn.k_proj  : G=0.11249 H=0.10438 Δ=-0.00811 kurt=  10.71 max/std=34.82
  L27.mlp.down_proj     : G=0.10811 H=0.10066 Δ=-0.00745 kurt=   1.51 max/std=20.56
  L21.self_attn.k_proj  : G=0.11169 H=0.10425 Δ=-0.00744 kurt=   5.48 max/std=24.82
  L 8.self_attn.k_proj  : G=0.10988 H=0.10303 Δ=-0.00685 kurt=   7.13 max/std=24.93
  L23.self_attn.k_proj  : G=0.11028 H=0.10359 Δ=-0.00669 kurt=   2.37 max/std=11.15
