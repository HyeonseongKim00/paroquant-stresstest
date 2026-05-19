Run 9 - Speed x Accuracy Pareto for Givens vs Hadamard
Module benchmarked: 0.self_attn.q_proj (single representative)
Measurement: median over 1000 iterations of _pseudo_quantize, FP16
PPL: wikitext2 @ seqlen 2048 (from prior runs)

Config                  group  num_rot     PPL     lat_us   mem_MB   FLOPs(M)    GFLOP/s
----------------------------------------------------------------------------------------
givens_g128_nr2           128        2   23.53     478.19    50.26     35.652      74.56
givens_g128_nr8           128        8   23.33     493.06    50.28    111.149     225.43
givens_g64_nr8             64        8   22.66     491.43    50.53    111.149     226.18
hadamard_g128             128        -   22.80     454.18    58.41    547.357    1205.16
hadamard_g64               64        -   22.64     453.17    58.64    278.921     615.49
hadamard_g32               32        -   22.27     453.62    59.13    144.703     319.00

Pareto analysis (lower PPL AND lower latency = dominates):
  givens_g128_nr2: DOMINATED by ['hadamard_g128', 'hadamard_g64', 'hadamard_g32']
  givens_g128_nr8: DOMINATED by ['givens_g64_nr8', 'hadamard_g128', 'hadamard_g64', 'hadamard_g32']
  givens_g64_nr8: DOMINATED by ['hadamard_g64', 'hadamard_g32']
  hadamard_g128: DOMINATED by ['hadamard_g64', 'hadamard_g32']
  hadamard_g64: on Pareto frontier
  hadamard_g32: on Pareto frontier

Givens vs Hadamard at matched group_size:
  g=128: Givens(nr=2) vs Hadamard | Givens lat=478.19us, Hadamard lat=454.18us | Givens speedup=0.95x | PPL gap (Givens-Hadamard)=+0.73
  g=128: Givens(nr=8) vs Hadamard | Givens lat=493.06us, Hadamard lat=454.18us | Givens speedup=0.92x | PPL gap (Givens-Hadamard)=+0.53
  g=64: Givens(nr=8) vs Hadamard | Givens lat=491.43us, Hadamard lat=453.17us | Givens speedup=0.92x | PPL gap (Givens-Hadamard)=+0.02
