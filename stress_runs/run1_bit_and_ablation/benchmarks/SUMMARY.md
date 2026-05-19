Model: Qwen/Qwen3-0.6B  |  seqlen=2048  |  group_size=128

[FP16 baseline]
wikitext2 perplexity: 20.948335647583008
c4 perplexity: 25.426942825317383

[Naive 4-bit (no opt)]
wikitext2 perplexity: 25.532194137573242
c4 perplexity: 30.648290634155273

[ParoQuant stress 4-bit (epochs 1 1, num_rot 2)]
wikitext2 perplexity: 23.527652740478516
c4 perplexity: 28.22634506225586

[ParoQuant stress 3-bit]
wikitext2 perplexity: 42.99699020385742
c4 perplexity: 49.915889739990234

[ParoQuant stress 2-bit]
wikitext2 perplexity: 11490.9462890625
c4 perplexity: 10224.51953125

[Scaling-only 4-bit (1 epoch, num_rot 1)]
wikitext2 perplexity: 23.289655685424805
c4 perplexity: 28.16482162475586

[Rotation-only 4-bit (1 epoch, num_rot 2)]
wikitext2 perplexity: 25.748971939086914
c4 perplexity: 30.05504035949707
