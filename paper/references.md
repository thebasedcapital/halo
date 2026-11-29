# References for hdet1-paper.md — verification notes

Each entry was verified by web search on 2026-07-09. In-text citation keys match Section 8 /
the References list of `paper/hdet1-paper.md`.

## Neural / LLM lossless compression

- **Bellard 2019 — NNCP.** F. Bellard, *Lossless Data Compression with Neural Networks*,
  2019-05-04. https://bellard.org/nncp/nncp.pdf — verified: LSTM/Transformer predictor +
  arithmetic coder, model trained online so encoder/decoder update identically.
- **Bellard 2021 — NNCP v2.** F. Bellard, *NNCP v2: Lossless Data Compression with
  Transformer*, 2021-01-03. https://bellard.org/nncp/nncp_v2.pdf — verified: Transformer-XL
  based, beats CMIX on enwik9; code https://bellard.org/nncp.
- **Bellard 2023 — ts_zip.** *ts_zip: Text Compression using Large Language Models.*
  https://bellard.org/ts_zip/ — verified: RWKV 169M v4 predictor, arithmetic coding; page
  documents GPU requirement and version-matching caveats for decompression.
- **Valmeekam et al. 2023 — LLMzip.** arXiv:2306.04050,
  https://arxiv.org/abs/2306.04050 — verified: LLaMA-7B + arithmetic coding, ~0.71 bits/char
  entropy bound estimates; authors Valmeekam, Narayanan, Kalathil, Chamberland, Shakkottai
  (Texas A&M).
- **Goyal et al. 2018 — DeepZip.** arXiv:1811.08162, https://arxiv.org/abs/1811.08162 —
  verified: RNN predictors + arithmetic coder on synthetic/text/genomic data.
- **Goyal et al. 2019 — DZip.** arXiv:1911.03572, https://arxiv.org/abs/1911.03572 —
  verified: general-purpose NN prediction + arithmetic coding, hybrid adaptive/semi-adaptive
  training.
- **Li et al. 2025 — LMCompress.** *Lossless data compression by large models*, Nature
  Machine Intelligence 7:794–799 (2025); arXiv:2407.07723,
  https://arxiv.org/abs/2407.07723 — verified: tokenize → large-model probabilities →
  arithmetic coding across text/image/audio/video.
- **Delétang et al. 2023 — Language Modeling Is Compression.** ICLR 2024;
  arXiv:2309.10668, https://arxiv.org/abs/2309.10668 — verified: Chinchilla 70B compresses
  ImageNet patches to 43.4% / LibriSpeech to 16.4%, beating PNG/FLAC. Author list shortened
  in the paper to "Delétang, Ruoss, et al." (12 authors; full list not re-verified
  individually).
- **Knoll — cmix.** https://github.com/byronknoll/cmix and
  https://www.byronknoll.com/cmix.html — verified: context-mixing compressor, PAQ lineage,
  LSTM byte-level mixer, ~1.17 bpb enwik8, 32 GB RAM class; Mahoney's Large Text Compression
  Benchmark at https://mattmahoney.net/dc/text.html.

## Massive activations / attention sinks

- **Sun et al. 2024.** *Massive Activations in Large Language Models*, arXiv:2402.17762,
  https://arxiv.org/abs/2402.17762 — verified: few fixed channels with values up to ~4 orders
  of magnitude above median (LLaMA2-7B dims 1415/2533; Mixtral-8x7B magnitude ~7000);
  function as bias terms; tied to attention concentration.
- **Xiao et al. 2023 — StreamingLLM.** *Efficient Streaming Language Models with Attention
  Sinks*, ICLR 2024; arXiv:2309.17453, https://arxiv.org/abs/2309.17453 — verified: attention
  sink phenomenon on initial tokens.

## Integer-only inference

- **Kim et al. 2021 — I-BERT.** *I-BERT: Integer-only BERT Quantization*, ICML 2021;
  arXiv:2101.01321, https://arxiv.org/abs/2101.01321 — verified: end-to-end integer-only BERT
  inference with integer approximations of GELU/Softmax/LayerNorm; graded by task accuracy.
- **Prato et al. 2020 — FullyQT.** *Fully Quantized Transformer for Machine Translation*,
  Findings of EMNLP 2020; arXiv:1910.10485, https://arxiv.org/abs/1910.10485 — verified:
  quantization-aware training of the full Transformer, BLEU-graded.

## Deterministic / reproducible inference

- **Thinking Machines Lab 2025.** *Defeating Nondeterminism in LLM Inference.*
  https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ — verified:
  batch-size dependence of reduction kernels as the root cause of serving-level
  nondeterminism; batch-invariant kernels give bit-identical outputs at measured throughput
  cost. Cited by lab name (individual author not verified from primary source).
- **arXiv:2506.09501 (2025).** *Understanding and Mitigating Numerical Sources of
  Nondeterminism in LLM Inference* ("Give Me FP32 or Give Me Death?").
  https://arxiv.org/abs/2506.09501 — verified: reproducibility fragile across batch size /
  GPU count / GPU type; FP32 reproducible, BF16 not; LayerCast pipeline. Cited without author
  names (not verified from the abstract page retrieved).

## Weight format

- **llama.cpp / ggml.** https://github.com/ggml-org/llama.cpp — verified: Q8_0 = blocks of
  32 int8 quants + one fp16 scale (`block_q8_0` in `ggml-quants.h`), symmetric scale-only
  dequantization `w = d * q`.

## Dropped / not cited

- No candidate reference from the assignment list failed verification outright; all were
  found. Author-level details that could not be confirmed from primary sources (individual
  authorship of the Thinking Machines post, full author lists for arXiv:2506.09501 and
  arXiv:2309.10668) were omitted rather than guessed.
