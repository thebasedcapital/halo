> **Title**
>
> The Monster in Dimension 507
>
> *Subtitle: A number was living inside a neural network — 3,000 times too big for the number system built to hold it. Finding it was the price of a compressor that has to be exactly right, forever.*

# The Monster in Dimension 507

## A number was living inside a neural network, three thousand times too big for the number system built to hold it. Finding it was the price of a compressor that has to be exactly right — forever.

The machine was certain. That was the unsettling part.

Given the same model and the same starting token, the reference implementation — llama.cpp, the workhorse everyone trusts — predicts token 28. The new engine, a transformer rebuilt from the ground up to run on nothing but integers, looked at the identical input and announced token 30065. Not a near-miss. Not a coin-flip tie that fell the other way. An answer from a different alphabet. Token thirty thousand and sixty-five, delivered with total confidence, and delivered *identically* on every run — the same magnificently wrong logits, stable enough to hash. Someone had built a machine for reproducing an error.

Inside the engine, instruments were screaming. Each of the network's thirty layers keeps a saturation counter — a tally of how many times a value slammed into the ceiling of its fixed-point range and got clamped. The counters read `[7, 28, 82, 203, 211, 232, ...]` and kept climbing, layer after layer, like a pressure gauge in a submarine movie, peaking at 993 before settling at 881 in layer 30. Sit with that number: 993 saturation events at a single layer of a network whose residual stream is only 576 channels wide. Channels weren't just clipping. They were hitting the rails repeatedly, politely, deterministically — more collisions at one layer than the layer has dimensions to collide.

The engineers — and we will get to who, exactly, the engineers were — did the responsible thing. They audited the scaling arithmetic of every kernel. The matrix-vector shifts. The normalization. The rotary embedding. The softmax fold. Every single kernel was individually correct.

That is the worst possible outcome of an audit. It means the bug lives in something you believe, not something you wrote.

---

### A compressor with no margin for error

To understand why anyone would rip floating point out of a neural network — an object made, notionally, of nothing else — you need to understand the most fragile compressor imaginable.

The scheme is called LLM arithmetic coding, and it is spectacular. A small language model — here, SmolLM2-135M-Instruct: 30 layers, a 576-dimensional residual stream, a 49,152-token vocabulary — assigns a probability to every possible next token. An arithmetic coder then charges you exactly $-\log_2 p$ bits for the token that actually occurs. Predict well, and text nearly vanishes. A 4,096-byte golden test block compresses to 467 bytes — 11.40% of raw, just under two bits per token. On a 20 KiB slice of enwik8, the Wikipedia benchmark corpus, `xz -9e` manages 7,564 bytes; this coder produces 3,316. On 100 KiB, with a bigger model backing the same idea: 10,984 bytes against xz's 33,016.

The catch is the decoder. To replay the arithmetic coder's interval subdivisions, the decoder must reproduce the encoder's probability tables *exactly* — bit for bit, all 49,152 entries, at every one of thousands of steps. If the decoder's probabilities differ from the encoder's by one unit in the last place — one ULP, the smallest possible floating-point disagreement — the decoder picks a different token, the context diverges, and every byte after that point is noise. No error message. No resync. The archive is garbage forever.

And a transformer forward pass is a few hundred million floating-point operations, every one an invitation for two machines to disagree. `-ffast-math` licenses the compiler to reassociate your arithmetic, so the sum changes with the optimization level. FMA units contract `a*b+c` into one differently-rounded operation, depending on the CPU and the compiler's mood. `libm` makes no cross-version, cross-platform bit-exactness promise for `expf`. GPUs will happily hand you a different reduction order on a different day.

Everyone who ships this kind of compressor handles the fragility by pinning hardware, or by shipping the probability tables alongside the data — which rather defeats the purpose. The team wanted something stranger and sturdier: a decoder that is a portable program with a spec, not a lab artifact. So: no floats anywhere on the decode-critical path. Not "mostly." Not "outside the hot loop." None. Fixed-point integer arithmetic with rounding and saturation *specified*, every transcendental function replaced by a lookup table whose bytes are committed to the repository and pinned by SHA-256. Integers don't have moods. If two machines run the same integer ops, they produce the same bytes, and there is nothing left to diverge.

The first design put the residual stream in int16, Q3.12 format: one sign bit, three integer bits, twelve fraction bits. Range ±8.0, resolution about 0.00024. Activations flow between normalization layers, the reasoning went; how big can they get?

Hold that thought.

---

### The audit that passed

On paper, the first complete integer forward pass was a thing of beauty. Q8_0 quantized weights multiplied against fixed-point activations with int64 per-block accumulators, an int128 scale multiply, a shift, round-to-even. RMSNorm with `__int128` mean-square accumulation and an integer square root. RoPE rotations from committed Q1.14 sine and cosine tables. Softmax through a committed 4,096-entry exp2 table. Every operation bounded, every rounding specified.

Then it ran, and predicted token 30065 where the reference predicted 28. Across three test prompts, agreement on the top-1 prediction: zero out of three.

The saturation counters climbing through thirty layers said something was too big. The clean kernel audit said the arithmetic handling those values was flawless. Which left one suspect nobody had interrogated: the assumption underneath the format itself — the belief, written into the design, that a normalized transformer keeps its activations small.

---

### The shadow pass

The break came from giving up on the integer code entirely.

Instead of staring at kernels, the team instrumented a plain fp32 reference forward pass — a shadow of the network in ordinary floating point — to print one number per layer: the maximum absolute value anywhere in the hidden state.

Layer 0: max |hidden| ≈ 40.

Already five times over the ±8 budget, and the probe was one layer in. By layer 2: ≈ 789. From layer 11 onward, the number stopped climbing and simply squatted there, layer after layer, like something that had moved in permanently:

**≈ 25,900.**

One residual channel — dimension 507 — carries a value of twenty-five thousand nine hundred in a network whose activation format saturates at eight. That is more than three thousand times out of range. And it isn't a loner: in the back half of the stack, between 447 and 525 of the 576 residual dimensions exceed the Q3.12 range.

This phenomenon has a name in the literature: **massive activations**. Sun et al. (2024, ["Massive Activations in Large Language Models"](https://arxiv.org/abs/2402.17762)) documented that transformers routinely maintain a handful of channels with values thousands of times larger than the median, functioning as a kind of implicit bias the model actively depends on. It is not a defect in the model. It is a fact about the model — one that everyone who has ever written "activations are small after normalization" in a design doc gets to learn personally.

The climbing saturation counters were never a kernel bug. They were the network trying to express dimension 507 and being told, hundreds of times per layer, that the largest number in the universe is 8.

The fix seemed obvious: widen the residual stream to int32 Q16.15 — range ±65,536, resolution 2⁻¹⁵. The BOS prediction became token 198. Which is still not llama.cpp's 28! But here the story quietly files away its ending: an *exact* fp32 forward pass over the same Q8_0 weights also says 198. The 28-versus-198 disagreement is a near-tie sitting inside llama.cpp's own quantization noise — its kernels re-quantize activations to Q8_0 internally, wobbling logits by an L∞ of about 0.22. Remember that number.

Top-1 agreement over 192 test steps jumped from 0-of-3 prompts to 164/192 — 85.416%. Progress. Also short of the ≥95% the project's quality gate demanded. And the saturation counters now read `[1, 3, 4, 5, ..., 24, 168]`. That 168 in the last layer was not an accident.

---

### Aftershocks

Dimension 507 was not one bug. It was a fault line, and the tremors ran through the whole network. What got the engine from 85.4% to done was a method, not a flash of insight: run the exact fp32-over-Q8_0 reference and the integer engine side by side, diff *every intermediate tensor*, and blame the first tensor where they diverge. Every divergence localized to a range violation or a table bug — never once to the audited wide-matvec arithmetic.

The hit list:

**The feed-forward network was clipping catastrophically.** Measured maxima: |gate| = 50.4866, |up| = 78.502, and the SiLU activation output reaching **3,157.13** — flowing through a format with range ±8. Dimension 507's greatest hits, now playing in the FFN.

**A failed fix proved the diagnosis.** An earlier experiment had widened only the FFN *output* path — and made things worse. The BOS top-1 became token 35507, because the wide path faithfully amplified an already-clipped input (an activation error of 1,420 became an FFN output error of 8,600 at layer 28), while the old narrow path's clamp had been accidentally hiding it. When making code more correct makes output worse, you don't have a bug; you have a stack of them.

**The post-FFN norm clipped at layers 28 and 29,** where its output hits 14.06 and 31.96 — at dimension 507, naturally. That was the 168 in the last layer's counter.

**An off-by-one in the SiLU table.** The lookup table has 4,096 entries, indices 0 through 4,095. For inputs in $[7.996, 8.0)$ — a four-thousandths-wide sliver at the very top of the range — the wide-path index computation produced 4096 and read one entry past the end of the table. Undefined behavior, silently returning whatever bytes happened to live there. The narrow code path guarded this; the wide one didn't. Found the same way as everything else: first divergent tensor.

**Attention wasn't safe either.** Over the 192-step run, the K vectors peak at |k| = 17.9 (layer 11), Q at 12.2, V at 10.9 — all beyond ±8.

**The final output norm reaches 23.5** — at dimension 199 this time, for variety — clipping the input to the LM head, the one tensor you would most like to be exact, since it directly makes the logits.

One design decision deserves mention because the team measured it instead of arguing about it. Widening the KV cache to int32 doubles its memory to about 189 MB at a 4,096-token context. They tried a compromise: int16 in Q5.10, range ±32, comfortably enough for that 17.9. It fixed the clipping and scored 182/192 — and the remaining misses were the format's own 2⁻¹⁰ quantization noise flipping near-tie predictions. Rejected on the numbers. Memory is cheaper than being wrong.

The final architecture puts everything on the decode path in int32 Q16.15 — residual, Q/K/V, attention context, KV cache, FFN gate/up/activation, LM head input. All three norm sites emit Q16.15. SiLU moved to a fresh 4,096-entry Q4.27 table (`silu_q4_27.bin`, sha `b8bf154f...`), softmax exp2 linearly interpolates its Q0.30 table on 23 fractional index bits, and attention's weighted average runs in int128. The saturation counters after all of this, across all 30 layers:

`[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]`

The most satisfying line of zeros this project ever printed.

---

### The twist

Final score against llama.cpp: 184 of 192 steps agree on the top prediction — 95.833%, over the gate. So what are the eight misses? Bugs still hiding somewhere?

A three-way comparison settled it: llama.cpp, the integer engine, and the exact fp32 forward pass over the same Q8_0 weights. The exact float reference agrees with llama.cpp on... 184 of 192. **The integer engine agrees with the exact float reference on 192 of 192.**

Read that again. Every remaining disagreement with llama.cpp — including three per-prompt BOS ties sitting at a logit gap of 0.095 — is llama.cpp disagreeing *with exact arithmetic*, courtesy of its own internal Q8_0 activation quantization and its documented ~0.22 logit wobble. It is not integer error. On the prediction the team watched most obsessively, the 198-versus-28 BOS tie, the integer engine's logit gap is 0.0561 and the exact reference's is 0.0551: the accumulated fixed-point error across 30 layers is about $10^{-3}$, sitting well inside the float baseline's 0.22 of noise.

In a precise, checkable sense, the integer engine is more correct than the float engine it replaced.

And compression — the metric you cannot sweet-talk — agrees. The 4,096-byte golden block: **467 bytes** from the integer engine versus **468 bytes** from the float llama.cpp-backed baseline. One byte better. Nobody is claiming the byte means much; the claim is what it rules out. This gate exists because determinism alone is fakeable — a coder driven by a random probability table is perfectly deterministic and perfectly useless. Compression ratio is the anti-fake gate: the broken 85.4% engine produced 1,233 bytes on this same block. You cannot compress 4,096 bytes of text into 467 with wrong logits. Physics does the code review.

---

### Proof you can compile

The determinism claim has teeth you can test with a compiler:

- **The build matrix.** The same archive suite built with gcc `-O0`, `-O2`, and `-O3 -ffast-math` produces byte-identical archives — all three golden hashes match across all cells. `-ffast-math` is the smoking gun: it explicitly frees the compiler to reorder and contract floating-point arithmetic, so if even one float operation sat on the decode path, the hashes would move. They don't.
- **UBSan.** An `-O0` UndefinedBehaviorSanitizer build runs the whole suite clean and produces the same three hashes. This cell alone took 4,435 seconds of compute, and it earns its keep: the SiLU table off-by-one *was* undefined behavior, the kind that works on your machine right up until it doesn't on someone else's.
- **The link audit.** `ldd` on the decode binary lists `libcrypto`, `libstdc++`, `libgcc_s`, `libc`, and `libm` — no llama, no ggml. (Yes, `libm` appears; it's standard link furniture. The decode-critical translation units contain zero `float` or `double` tokens — grep-audited — and the fast-math invariance above is the proof that no float math matters on the path.)
- **The tokenizer came along too.** A standalone GGUF BPE implementation matches `llama_tokenize` token-for-token on 18 of 18 test texts, including 100 KB of enwik8.
- **Old archives still work.** Blobs written by the float-era v1 codec decode byte-exactly under the new versioned spec (`det_spec_version` 2). Determinism engineering that breaks yesterday's archives is just corruption with a changelog.

---

### About those engineers

Here is the part the project feels obliged to disclose, briefly: this bring-up was executed by AI coding agents coordinating over an IRC channel, working from a spec with hard numeric gates. The dev note reads like a shift-change log between engineers with handles like GateBCloser and BackendSwap, and the fp32 range probe that cracked the dimension-507 case came out of that loop. This doesn't make the result more impressive — the method that won is the oldest one in the book: stop staring at code you believe in, build an exact reference, and blame the first tensor that diverges. What the agents contributed is that this loop is boring, and they cannot be bored. Diffing 30 layers of intermediate tensors against a reference, over and over, is exactly the kind of grind that debugging-by-patience rewards.

---

### What it isn't

The honest ledger, before anyone gets carried away:

- **It is still CPU-bound, but no longer scalar-slow.** The current AVX-512 VNNI path with a persistent thread pool measures about 56 encode / 49 decode tokens per second at four threads, while preserving the same bit-identical golden hashes. The 2x-vs-`xz -9e` archive result has also landed: a real byte-exact `llm-ac-det` `.halo` for `enwik8_100k` is 16,463 bytes vs 33,016 bytes for `xz -9e`.
- **It costs memory.** The int32 KV cache is ~189 MB at a 4,096-token context. Measured tradeoff, see above.
- **One model, one size.** Everything here is pinned to a single 135M-parameter model. Whether massive activations at 7B fit in Q16.15 is an open question nobody here has earned an opinion on.
- **The portability tax is real on longer inputs.** On a 20 KiB enwik8 slice, the deterministic profile emits 3,316 bytes where the project's best float pipeline with long prefix context emits 2,395 — 921 bytes, a 38.46% tax, in exchange for archives that don't care what machine opens them.
- **And the matrix is one column wide.** Every verified cell so far is x86-64 gcc. clang, ARM, and 32-bit are deliberately deferred — to you.

---

### The 3 a.m. archive

The reason to care about slow-but-perfect compression is that the natural user isn't a human waiting on a progress bar — it's an agent scheduling its own housekeeping. An agent's day produces exactly the payload this codec loves: high-entropy transcripts, notes, tool logs. So the deployment shape the project is building toward is boring on purpose: episodic memory compresses overnight as a background job (and on idle GPUs, once the integer kernels are ported — deterministic GPU reduction order is a solved problem if you're willing to specify it). Cold memory stays searchable without unpacking — the index answers queries reading under 1% of archive bytes. And distribution is one archive, one sha256: a thousand heterogeneous machines decode bit-identical bytes, which is the property that makes shared agent memory trustworthy at all. Pay compute once, off-peak; verify by hash forever. The 2.5-hour encode that looks absurd interactively is a rounding error at 3 a.m.

---

### Break it yourself

The entire claim is falsifiable with three hashes. If integer determinism survives contact with your silicon, these match; if they don't, you've found the most interesting bug of the month and the project wants it filed with your CPU model and compiler version.

```text
# model pin — SmolLM2-135M-Instruct, Q8_0 GGUF
sha256  5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83

# run the standalone conformance matrix (no llama.cpp needed)
tests/hdet1-golden/run_standalone_matrix.sh

# golden archive hashes — identical under gcc -O0, -O2, -O3 -ffast-math, and UBSan
G1  f37a840c81edc484616f3b35246812c08384716549c6845db2ec2ab0dd5614dc
G2  f44ed2c5548330274b0fc8aecf35bf90c4490bf5e733b6d629eed1dcc55a83f7
G3  da957baa88b6ab5efea4f8740342c99470557a1ce261103b7f85655cb94aefde
```

Run it on your ARM Mac. Run it under clang. Run it somewhere weird. Byte-exactness is not a property you can establish by trusting the authors — the community is the cross-hardware test matrix, and every machine that matches makes the spec a little more real.

The model still dreams in what it thinks are real numbers. It just turns out that if you're careful — about ranges, about rounding, about one channel carrying 25,900 where you budgeted for 8 — the dream survives being written down in integers. Exactly. Every time.
