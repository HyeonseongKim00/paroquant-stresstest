Run 6 - Train-size sweep on original 2-stage simultaneous ParoQuant
Structure: 4-bit, 2-stage simultaneous, epochs 1 1, num_rotations=2, group_size=128, datasets=wikitext2
Eval: wikitext2 + c4 at seqlen 2048

[Reference run1 train_size=32]
  wikitext2 perplexity: 23.5276
  c4 perplexity: 28.2263

[Cell alpha-1: train_size=128]
wikitext2 perplexity: 22.755022048950195
c4 perplexity: 27.715476989746094

[Cell alpha-2: train_size=256]
wikitext2 perplexity: 22.125852584838867
c4 perplexity: 27.113134384155273
