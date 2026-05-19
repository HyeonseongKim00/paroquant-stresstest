Run 7 - Givens vs Hadamard PPL comparison across group sizes
Common: 4-bit, 2-stage simultaneous, epochs 1 1, train 32, seqlen 256, datasets wikitext2
Eval: wikitext2 + c4 at seqlen 2048

[givens, group_size=128]
wikitext2 perplexity: 23.329574584960938
c4 perplexity: 27.519521713256836

[givens, group_size=64]
wikitext2 perplexity: 22.6553955078125
c4 perplexity: 27.365427017211914

[givens, group_size=32]

[hadamard, group_size=128]
wikitext2 perplexity: 22.801342010498047
c4 perplexity: 27.3399658203125

[hadamard, group_size=64]
wikitext2 perplexity: 22.643278121948242
c4 perplexity: 27.46540641784668

[hadamard, group_size=32]
wikitext2 perplexity: 22.268381118774414
c4 perplexity: 27.169044494628906

