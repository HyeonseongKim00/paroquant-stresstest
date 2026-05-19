Run 3 - Epoch asymmetry sweep (3-stage, 4-bit)
Model: Qwen/Qwen3-0.6B  |  seqlen=2048  |  group_size=128  |  num_rotations=2
Calibration: wikitext2, 32 samples x 256 tokens

[Cell A: (Es=1, Ea=1, Eft=1) symmetric reference]
wikitext2 perplexity: 23.07381820678711
c4 perplexity: 27.919641494750977

[Cell B: (Es=1, Ea=5, Eft=1) heavy-rotation]
wikitext2 perplexity: 23.367055892944336
c4 perplexity: 27.96910285949707

[Cell C: (Es=5, Ea=1, Eft=1) heavy-scaling control]
wikitext2 perplexity: 22.708803176879883
c4 perplexity: 27.703638076782227
