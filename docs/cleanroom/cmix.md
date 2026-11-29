# Clean-room specification: cmix, fx-cmix, and fx2-cmix

```text
original bytes
  | optional enwik-specific reorder + reversible wiki stream transform
  | generic type segmentation + optional dictionary/case transform
  v
transformed bytes -----> mod-PPMd next-byte distribution ---------+
  |                         | direct prefix-conditioned bit p    |
  |                         +----> online byte LSTM <--------------+
  |                                     | bit p + expected byte
  +--> PAQ-derived hybrid ensemble      +----> FXCM inner mixers
  +--> FXCM text/wiki ensemble                         |
  +--> direct / word / indirect / match / bracket -----+
                                                        v
                                  three outer mixer layers (cmix v21)
                                                        |
                                  two-stage adaptive SSE calibration
                                                        |
                                      binary arithmetic-coded stream
```

## Scope, provenance, and clean-room boundary

This document describes mechanisms, equations, parameter values, experimental interventions, and implications for an independent MIT implementation. It deliberately contains no copied implementation, transition-table dump, dictionary, article-order table, or source-derived pseudocode transcription. No files in `/home/dell/Projects/halo` were edited. The HALO comparison was made by reading `native/halo_cm2.cpp`; that file was changing during the wider project, so the comparison describes the observed HCM2 interfaces, not a promise about later edits.

Repositories were cloned only under `/tmp/cleanroom-ReadCmix/`:

- cmix release **v21**, revision `c443679c0773b8ae5b05423827804063d82ae7a8`: the measured baseline and principal specification.
- cmix current master, revision `194af9cd133b8b741d2a53afca13ed0ca453c276`: inspected, but **not** used for measurements. Its README still says v21, while its LSTM implementation and build flags contain newer optimization experiments. A README version string alone is insufficient provenance.
- fx-cmix revision `2af9836d17c24134a6c8c8ea9b99d6c13c34b720`.
- fx2-cmix revision `04c5806f99b9b0fa8572be8c8063b4324ec405de`.
- fx2-cmix-transformer-v1: inspected for the documented Intel/AMD failure and precautions, not benchmarked.

Useful primary references: [cmix](https://github.com/byronknoll/cmix/tree/v21), [author's architecture discussion](https://www.byronknoll.com/cmix.html), [fx-cmix](https://github.com/kaitz/fx-cmix), [fx2-cmix](https://github.com/kaitz/fx2-cmix), [Hutter Prize](http://prize.hutter1.net/), [transformer descendant](https://github.com/astOwOlfo/fx2-cmix-transformer-v1), and [its writeup](https://github.com/astOwOlfo/fx2-cmix-transformer-v1/blob/main/writeup.md).

**Interpretation of numbers:** algorithm dimensions, thresholds, and constants below are source-observed parameters, not benchmark results. Timing and compressed-size claims appear in the measurement section and come from this investigation's own runs. No published enwik9 size or runtime is treated as a measurement here. Analytic storage/operation formulas are labeled as such.

This is not a byte-compatible reimplementation specification for every PAQ specialist. The large hybrid contains many format-specific contexts and opaque preoptimized tables; their entire expressive content cannot be reconstructed from the small ablations. The implementable new mechanisms for HALO are specified independently below; table-dependent reproduction limitations are explicit rather than hidden behind a claim of equivalence.

## 1. Byte and bit data flow

The coded stream is the output of a reversible preprocessor, not necessarily the original file. A partial byte is represented by the sentinel-prefixed binary tree node `u`, initially 1, updated by `u <- 2u + observed_bit`; after eight observations the completed byte is available and `u` resets to 1. Bits are coded most significant first.

A byte predictor emits nonnegative masses `q[b]` over allowed bytes. At a partial-byte prefix, let `S` be the bytes consistent with that prefix and `S1` its subset whose next bit is one. Its bit probability is

`p(1 | prefix) = sum(q[b], b in S1) / sum(q[b], b in S)`.

If the denominator is zero the adapter returns 1/2. It also finds the largest-mass compatible byte; this is the **prefix-conditioned expected byte**, not necessarily the unconditional byte argmax. Conditioning after each observed bit is essential. The LSTM distribution is computed only once per completed byte, but supplies eight different conditional bit predictions.

After an observed bit, the outer mixers and SSE learn from their just-issued predictions. At a byte boundary, histories/context hashes and byte models advance, PPMD supplies its next-byte distribution, the byte mixer trains/predicts, and then FXCM advances with the fresh LSTM conditional prediction and expected byte. FXCM is intentionally updated after the byte mixer rather than with the other bit models. Removing the byte-mixer object without preserving this scheduling would accidentally disable FXCM updates and invalidate a no-LSTM experiment.

Vocabulary is collected by scanning the transformed file first. For transformed streams of at least 10,000 bytes, a 256-bit presence mask is stored. Smaller streams assume the full byte alphabet. The compressed header contains a five-byte transformed length, with a dictionary-use flag in its top bit, followed where applicable by the 32-byte mask. Thus this is a single prediction pass but not a strictly streaming, no-lookahead compressor. The vocabulary mask is side information, not a learned prior.

The arithmetic coder uses a 32-bit inclusive interval and a 16-bit nonextreme probability `1 + floor(65534*p)`. Byte renormalization emits the common most significant interval byte. Prediction/update order is part of the format.

## 2. Model inventory and adaptation

### 2.1 The two PAQ-derived branches are distinct ensembles

cmix v21 does not simply run paq8px once and mix its answer with an LSTM. It embeds:

1. A custom PAQ8/paq8px/paq8pxd hybrid, instantiated at internal memory level 11.
2. FXCM, a separate highly text/wiki-aware PAQ-family branch.

Both expose numerous internal prediction features, not just their final compressed-bit probability. The hybrid allocates a facade vector of `1552 + 28 + 11 = 1591` outputs; FXCM allocates `439 + 1 - 2 - 7 = 431`. These are channel capacities, not a claim that every channel is independently informative or active for every file. The outer mixer can reuse a weak branch's useful subpredictors even when its final answer is inferior.

The prize forks are **not** this same inventory at faster compiler settings: both fx-cmix and fx2-cmix omit the separate general-purpose PAQ hybrid and center their statistical ensemble on FXCM, retaining selected bracket, word, match and indirect experts plus PPMD and a smaller one-layer LSTM. Their outer network is two layers, with fx2 using 23 first-layer context-selected mixers and one final mixer. Consequently the v21 ablation byte counts below must not be presented as measured fx2-cmix results.

The hybrid's main inventory is:

- Contiguous byte contexts through high orders, plus a case-folded alphabetic context, order-zero and order-one stationary bit maps, and separate last-byte run maps.
- Multi-candidate contiguous matches with mismatch recovery, and sparse matches.
- Sparse/skipped-byte and distance-to-symbol contexts.
- Fixed-record/stride discovery, columns, previous-row bytes, and byte-pair recurrence.
- Word hashes, previous words, line-leading characters, case and whitespace masks; text parsing and stemming.
- Nesting/quote/bracket structure and XML structure.
- Indirect successor histories: what followed earlier occurrences of a context.
- A dynamic Markov-chain forest.
- Executable instruction/address contexts and linear-prediction contexts.
- Specialized binary/palette/grayscale/RGB(A) image, JPEG, and audio paths. Detected data types can select specialized routes and avoid running the entire generic route.
- Its own context-selected integer logistic mixers and type-specific adaptive probability maps before facade export.

The generic route combines contiguous order maps, run maps, matches, sparse maps, record, word, nesting, indirect, DMC, XML, text, executable, and linear prediction. Image/audio early exits are therefore not merely an extra probability blended into an unchanged generic ensemble.

**Core update family.** A context table entry stores a small bit-history state, plus run information and a fingerprint/replacement policy. The state maps to a probability; observing a bit both adapts the state-to-probability estimate and changes the discrete history state. Runs add confidence in the last byte seen in the same context, but only while its prefix is compatible. Stationary maps use adaptive averaging with a saturating count; nonstationary maps use a fixed-rate correction. Inner mixers take stretched probabilities and additional count/state/run features; a correctly calibrated probability and a confidence feature are not interchangeable.

The PAQ hybrid's classic state-map reciprocal scale is generated by `floor(16384/(2n+3))` for count `n` up to 1023. FXCM's count-map reciprocal table instead uses `floor(4096/(n+2))`, with its final entry forced to 1. The low ten packed bits hold count; the upper bits hold a finer probability than the exported 12-bit prediction. These are not identical learners despite similar class names.

**Cost:** per bit, memory-dependent state lookups plus several inner dot products and updates; large sparse structures dominate reserved memory. On short files, allocation, zeroing and dictionary priming can dominate amortized compression time. HALO should not infer an efficient memory layout from cmix's total compression ratio.

### 2.2 FXCM structural and linguistic prediction

FXCM uses separately budgeted context maps rather than putting all contexts into one identically sized table. Three bucket organizations reserve 32, 64, or 128 bytes; they hold respectively fewer or more bit-history trees per hashed byte context. The observed arrays contain 8 small-map slots, 6 medium-map slots, and 18 large-map slots. This allows frequently reused low-cardinality contexts and huge lexical contexts to have different collision/locality policies.

Its contexts include ordinary byte histories; first-character, bracket and quote stacks; wiki links and HTTP links; table cells and columns; templates and parameter separators; paragraphs, lists, sentences, and HTML/XML tags; partial dictionary indices; recovered plaintext words, stems, and word types. Predictors can switch contexts or be omitted according to current syntax. In math, preformatted and nowiki regions, natural-language predictors are restricted rather than blindly trusting word boundaries.

The reverse word transform runs **inside the model**. The arithmetic coder still processes codeword bytes, but another history buffer receives reconstructed text. This distinction permits a dictionary transform to reduce coded length without destroying the stemmer's input. In generic cmix v21 the dictionary is read from the externally supplied dictionary path; fx2's self-contained pipeline learns its reverse map when the dictionary has itself been decoded.

There are four conceptually distinct lexical histories:

- The coded/undecoded word stream.
- A sentence-level reconstructed/stemmed stream retaining words.
- A paragraph stream excluding conjunctions, articles, gender pronouns/labels, and conjunctive adverbs.
- A more selective stream additionally excluding adpositions and manner adverbs.

Word buffers hold up to 256 entries. Conjunctions can reset or shift sentence contexts; template arguments, tags and links can remove spans from selected streams. The goal is to preserve content-word relationships when intervening grammatical material changes. This is not a probabilistic language parser: it is deterministic stemming/type recognition plus manually selected histories. An independently authored stemmer or a public-domain linguistic rule set is needed; do not copy its GPL word lists.

**Generated state tables.** FXCM builds multiple 256-state machines from bounded `(zero_count, one_count)` pairs. Pair admissibility is symmetric: for larger count `x` and smaller count `y`, require `y < 5` and `x < B[y]`. Some low-total mixed pairs receive two states distinguishing the last outcome. Enumerate increasing total count, then increasing one count. A transition increments the observed count, caps/discounts the opposite count (leave counts at most 2 unchanged; larger counts are capped at `D-1`), and if necessary reduces the pair until admissible. For smaller count at least 2, reduce it by one and proportionally reduce the larger count using nearest-integer scaling; otherwise decrement the larger count. A zero selects the first destination state and a one selects the last duplicate state. The six observed parameter sets `(B[0..4]; duplicate-total-bound; D)` are:

- `(28,28,31,29,23; 4; 17)`
- `(32,28,31,28,21; 5; 6)`
- `(31,27,30,27,24; 4; 27)`
- `(33,31,31,24,20; 4; 33)`
- `(28,29,30,30,23; 3; 22)`
- `(28,29,33,23,23; 6; 14)`

This is a compact generator description, not copied tables. Individual maps choose different machines. State-associated probability starts from the smoothed ratio `(3*n1+1)/(3*n0+3*n1+2)`. Its fixed-rate fine accumulator adaptation corresponds approximately to a `1/8192` correction before 12-bit export. Other stationary maps use hit-count adaptation. Per-map scaling supplies stretched probability, centered probability, count/state confidence, and run channels; a single repeated bias replaces many redundant bias channels before outer export.

**Match detail:** FXCM indexes candidate occurrences using minimum lengths 5, 7 and 9, retains four positions per hash entry, and ranks normal matches above delta/recovery states, then by length and recency. After a one-byte mismatch it can preserve a backup and resume if following bytes agree; a further recovery mismatch discards that backup. A separate sparse matcher uses skipped positions. This differs from merely resetting an exact-match length to zero.

**Inner mixing:** ten first-stage FXCM mixers feed two final mixers. Weights start at 129 in the fixed-point representation. The ten primary mixers have different context counts and scales; their context choices include recovered dictionary index and the LSTM's prefix-conditioned expected byte. The LSTM bit logit is also injected directly. Inner gradient error is proportional to `(4096*y - prediction)*multiplier/4`, saturated to signed 16-bit and gated to zero inside a symmetric threshold. After a byte with no recent prediction failures, that threshold is raised; after failures, it is reduced. The result is refined by APMs using partial byte, history, failure masks and character-class streams. APM learning slows at later byte positions. The external facade exports selected intermediate probabilities and the final branch output.

**Cost:** dictionary decoding and stemming per word; syntax parsing per byte; random-access context maps and inner mixer updates per bit. This is a large algorithmic investment, not evidence that adding one bracket hash to HCM2 reproduces FXCM.

### 2.3 Standalone bracket predictor

Track opener/closer pairs `()`, `{}`, `[]`, `<>`, single quotes and double quotes. Maximum active stack depth is 10, distance range is 200. For each opener and distance, maintain `(close_hits, opportunities)`, initialized to `(1,256)`. Its next closer mass is their ratio; the other 255 bytes share remaining mass uniformly. At each continuation increment opportunities and, on closure, hits. Halve both if opportunities exceeds 100,000. Pop on closure or distance expiry; otherwise advance distance. Drop the oldest frame if stack capacity is exceeded. Convert the resulting byte masses to a conditional next-bit prediction. Additional direct and nonstationary models predict from the stack-derived context, using a context stack limit 15.

**Mixer inputs:** bracket byte distribution converted to one bit probability, plus a direct and an indirect stack-context probability. **Cost:** constant bit conditioning, per-byte stack operations, and a `256 x 200` count-pair array; analytical count storage is 409,600 bytes for two 32-bit counters, before container overhead. HCM2 has nesting hashes but not this explicit distance-conditioned closer hazard model.

### 2.4 Standalone direct, indirect, word and match models

These are in addition to the two PAQ branches.

**Direct averaging:** each byte-context/prefix pair starts at `p=1/2`, count 0. On observation increment count until limit `L`; then apply `p <- p + (y-p)/(count + delta)`, using the saturated count thereafter. Ordinary direct models use `L=30`, `delta=0`. Contexts are byte orders 0, 1, 2, 3, with order 3 using a hash table capped at 100,000 entries. A word-conditioned direct table has 500,000 entries. A hash collision probes up to 20 consecutive slots; unresolved collision replaces the last examined slot and resets its 256 prefix estimates/counts. Dense contexts cost 256 floating estimates plus 256 byte counts each; this is intentionally memory-heavy.

**Shared indirect state maps:** use a shared `256*8,000,000`-byte state buffer. Each model has its own 256-element probability vector and a deterministic seeded offset. Byte hash chooses a 257-byte region and partial byte chooses a state location. On bit `y`, update the model-local probability for the current state by `(y-p)/delta`, then advance the state. Word models use `delta=200`, double-indirect models `delta=400`, bracket state model `delta=300`. Model offsets come from a C PRNG seeded with `0xDEADBEEF`; this is reproducible only within a specified runtime implementation, not across every standard library.

The outer nonstationary table is an opaque 256-state two-transition table with initial state probabilities 1/2. Its generator/training provenance is not supplied in the examined source. It must not be copied into HALO. The generated bounded-count state family described above or HCM2's existing independent state machine supplies a clean-room alternative, but cannot honestly be called an exact recreation of this particular table.

**Word contexts:** case-folded alphanumeric/codeword hashes and previous-word hashes are combined in 18 sparse subsets; a second set supplies 6 match models, plus direct and run-state models for the prior-word case. Word-hash recurrence uses base `997*16`, and the rolling current-word variant retains 28 bits; another rolling hash uses base `263*32`. Sparse combinations use successive multipliers starting at 256, then products of 29,31,37,41,43. Contexts distinguish current token material and prior completed tokens rather than applying stemming here; stemming belongs to the PAQ/FXCM branches.

**Double indirect:** maintain a lookup from a bounded recent-byte context to a rolling sequence of bytes previously following that context. The currently selected table value becomes the prediction context. Eleven parameter combinations span one- through six-byte histories, with reduced bits per byte for larger orders. Thus the model learns 'what follows this recurring context' as a separate history, not simply an ordinary n-gram.

**Standalone matches:** ten byte-context families use order/precision `(0,8),(1,8),(2,8),(7,4),(11,3),(13,2),(15,2),(17,2),(20,1),(25,1)`; capacity is min(context cardinality, 20,000,000) positions each. Six additional word-context match tables cap at 10,000,000. Shared history is 100,000,000 bytes. A candidate predicts its next byte and has an adaptive correctness estimate indexed by matched **bit count**, saturated at 255. Initial correctness at length `k` is `1/2+(k+1/2)/512`; update by adaptive averaging with count limit 200 and delta 1/2. A correct bit increases length, a mismatch resets it. At a byte boundary, if fewer than eight bits have matched, fetch the most recent position for the context; otherwise advance the current occurrence. Longest-match/32 becomes a mixer selector. This outer matcher is simpler than the FXCM mismatch-recovery matcher.

**Mixer inputs:** one bit probability per standalone model, not whole byte distributions except the byte adapter. **Cost:** generally one state lookup per bit and one context update per byte; match index arrays and dense direct arrays dominate storage.

## 3. PPMD: byte prediction, not a standalone second archive

The mod-PPMd component is configured with maximum order **25**, memory parameter **14,000 MiB**, and cutoff/restoration enabled. That reservation is not measured RSS: the allocator reserves a huge byte pool and only touched pages become resident. fx descendants can map this pool to disk to satisfy a RAM limit; generic cmix v21 uses RAM.

Maintain a suffix-linked trie of observed byte contexts. A context stores successor symbols, frequencies, escape statistics and links to longer contexts. Predict starting at the longest available context and back off, excluding symbols already assigned probability at higher orders. At each level assign conditional mass to unmasked successors; propagate escape mass to the next suffix. A binary context uses a specialized learned success/escape estimator rather than treating its one successor as a general multinomial.

To obtain a complete byte distribution, accumulate the escape-weighted contributions in a high-resolution integer space starting from `0xFFFFFF00` total remaining mass. A successor receives `floor(remaining*frequency/total)+1`; an escape replaces remaining mass by its conditional share. At export, floor each byte mass at 1, zero disallowed vocabulary bytes, and normalize. This one distribution feeds both a direct conditional-bit predictor and the LSTM's dense auxiliary input.

Important adaptation constants/rules observed in this mod-PPMd variant:

- General successor hit increments frequency and total by **4**. The most probable successor is kept near the start of the state list by local reordering.
- A binary estimator uses a 14-bit scale: reduce its success estimate by `floor((old+64)/128)` each opportunity, then add 128 on a hit; a binary successor's hit frequency saturates at 196.
- General successor frequencies trigger rescale above **124**: move the hit to the front, halve frequencies with an order-dependent rounding term, discard zero-frequency successors, halve escape mass with upward rounding, and possibly convert a one-symbol survivor to binary form.
- The secondary escape estimator has 23 rows by 32 feature contexts; its adaptive sum/shift counters are initialized from row value `8*row+5`, initial shift 3 and count 7. On a hit it subtracts the mean escape estimate when that estimate exceeds 2 and advances its adaptation counter; on an escape it adds the unmasked symbol-frequency total. Its shift schedule depends on whether the mean exceeds 40, 280 and 1020; the reset counter is `5*2^shift`.
- State-count quantization is exact at small counts, then grows bin widths progressively; it is generated, not a necessary copied lookup table. Binary context choice also uses suffix alphabet size, previous success, symbol-class flags and run history.
- Context creation/frequency inheritance use the frequency in the successful lower context, so 'increment every order by one' is **not** an equivalent update rule. Pool exhaustion invokes cutoff/restoration rather than silently allocating unbounded memory.

PPMd's allocator, successor-inheritance heuristics and initial escape coefficients are a substantial algorithm in their own right. A clean-room PPM implementation should define its own fully specified backoff/smoothing policy if HALO does not need mod-PPMd stream compatibility. The experiment removing PPMD measures the entire expert, including the dense information it supplies to the neural model; it does not isolate its direct bit channel from its LSTM contribution.

**Cost:** at most the configured context depth plus successor scans per byte, and a 256-symbol distribution export; prefix conditioning per coded bit. Memory is a large context/state pool, not neural weights. An efficient HALO design would use bounded packed offsets/arenas and a measured pool budget rather than adopting this enormous default.

## 4. Online LSTM, exactly where it learns and mixes

### 4.1 Dimensions and inputs

cmix v21 uses **two layers of 200 cells**, BPTT horizon **100 bytes**, base learning rate **0.03**, recurrent-error clipping bound **10**. fx-cmix and fx2-cmix instead use **one 200-cell layer** with horizon **128**, same base rate and clip bound. Do not transfer the transformer's published approximate parameter count for fx2 to cmix's larger two-layer network.

Let `V` be the number of allowed transformed bytes and `C=200`. The neural model receives at each completed byte:

- The observed byte as a sparse one-hot input (implemented as a symbol-specific weight selection).
- A dense `V`-component vector equal to twice the average distribution of the external byte experts. In the examined configuration the only such expert is PPMD, so this input is **2 times PPMD's distribution**.
- The layer's previous hidden state.
- For upper layers, the current hidden state of the layer below.
- A bias input.

The one-hot byte and PPMD distribution are different input blocks, not two encodings of the same teacher label. The standalone bracket byte model is registered in the bit-model list and does **not** contribute to the byte mixer's dense input average.

### 4.2 Forward equations

For each layer form three independent affine vectors from the inputs above: forget gate, candidate content and output gate. Each vector is RMS-normalized across cells, not mean-centered layer normalization:

`r = 1 / sqrt(mean(a_i^2) + 1e-5)`

`z_i = gamma_i * (r*a_i) + beta_i`.

Then use coupled input/forget gates:

`f = sigmoid(z_forget)`, `g = tanh(z_candidate)`, `o = sigmoid(z_output)`

`cell_new = f*cell_old + (1-f)*g`

`hidden_new = o*tanh(cell_new)`.

The output layer reads the concatenation of all layers' current hidden states and a constant bias. It produces V logits and a softmax distribution. Initial output weights are zero, hence the initial neural distribution is uniform. Gate weights start uniform in `[-sqrt(3/V), +sqrt(3/V)]`; forget affine bias entries are set to 1; normalization gains start at 1 and offsets at zero. Cell and hidden states start zero. Random initialization uses the constructor's seeded PRNG sequence; the preceding models also consume random values, so changing construction order changes weights even if the seed is unchanged.

### 4.3 Online update equations and schedule

After receiving byte `b`, update the output classifier from the previous byte's saved prediction. With previous concatenated hidden vector `h`,

`W_out[k] <- W_out[k] - 0.03 * (q_old[k] - [k=b]) * h`.

This is ordinary per-byte SGD, **not Adam**. The recurrent stack is trained separately by truncated backpropagation once each horizon cycle, backwards through 100 saved time steps and from upper layer to lower. Output-weight snapshots from the corresponding time steps seed the recurrent error; replacing them by the latest output matrix changes training.

For the coupled cell, derivative paths include both `f*cell_old` and `(1-f)*g`; in particular the forget derivative is proportional to `cell_old-g`. The gate RMS-normalization derivative projects out the component parallel to the normalized vector. Normalization gain and offset gradients accumulate with the recurrent weight gradients. At the end of each time-step backward pass, clip recurrent cell error, stored recurrent hidden error and the cross-layer hidden error to [-10,10]. The examined implementation does not simply globally clip the accumulated parameter-gradient norm.

At the end of a horizon block, use Adam-like moment updates for recurrent affine weights and normalization parameters:

`m <- 0.025*m + 0.975*G`

`v <- 0.9999*v + 0.0001*G^2`

For block counter `t`, capped at 3000, use

`alpha(t) = 0.003 / sqrt(1 + 5e-5*t)`

`theta <- theta - alpha(t) * (m/(1-0.025^t)) / sqrt(v/(1-0.9999^t) + 1e-6)`.

The epsilon is **inside** the square root. Gradients are accumulated over the horizon, not averaged. The moment decay continues after the step counter saturates, but bias correction and learning rate use the capped counter. The horizon ring is initially zero-filled, so the first cycle-boundary backward pass includes initial history state; a from-scratch implementation should define this warmup explicitly rather than relying on uninitialized contents.

Both encoder and decoder repeat the same online learning from the same already-known bytes. There are no externally pretrained LSTM weights in the measured release. Dictionary priming calls only the bit-model pretraining path: it does not train this LSTM, PPMD, outer floating mixers or SSE.

### 4.4 Outputs and cost

The LSTM contributes one prefix-conditioned bit probability to the outer first-layer mixer, and its logit is forwarded as an auxiliary skip connection to later mixer layers. Its bit probability and prefix-conditioned expected byte also enter **FXCM's internal** model/mixer contexts. Thus a no-LSTM ablation changes more than one outer input; it removes a neural probability and a learned context signal.

Analytic parameter counts (including normalization gains/offsets):

- Two-layer cmix stack: `3C*(4V+3C+2) + V*(2C+1) + 12C`.
- One-layer fx stack: `3C*(2V+C+1) + V*(C+1) + 6C`.

For full-byte `V=256`, these evaluate to 1,080,656 and 480,456 learned scalars respectively. Actual V is file-dependent and must be determined after preprocessing. Memory exceeds four bytes per parameter because recurrent weights have gradients and two moments, recurrent activations are saved for a full horizon, and cmix v21 saves a history of output matrices. Analytically, output snapshots alone occupy `4*100*V*401` bytes in cmix v21. They are training state, not bytes charged to the archive.

Dense forward and recurrent-backward work is quadratic in cell width and linear in V, and runs once per byte rather than once per bit. This still makes it expensive, especially because decompression performs training too. The measured runtime difference below is the relevant speed evidence; a transformer's published wallclock attribution is not substituted for an ablation here.

## 5. Outer mixer and final SSE

### 5.1 cmix v21 outer mixing

Each input probability is clipped to `[1e-4, 1-1e-4]` and stretched by logit. Context selects a separate weight vector for each mixer. A neuron's raw output is a dot product of its base inputs plus outputs of earlier neurons in the same layer; only after mixing does the logistic convert the logit to probability.

There are three outer layers:

- First layer: context-selected projections over the complete expert/facade vector. Contexts include current bit prefix, recent bytes, lower-precision byte histories, newline distance (capped at 99), longest match, dictionary-codeword state, coarse average agreement of selected branch/LSTM outputs, and several compact character-class/interval histories.
- Second layer: all first-layer outputs plus skip-connected final FXCM, final PAQ and LSTM logits. Contexts include global state, partial byte, recent bytes, longest match, dictionary state and interval histories. Several contexts are duplicated with different learning rates, allowing distinct adaptation time scales.
- Third layer: a single global neuron over both earlier layers plus auxiliary skip connections.

Every neuron directly minimizes its own bit cross entropy; there is no gradient backpropagation through outer mixer layers. Neurons earlier in a layer also feed later neurons of that same layer. This triangular dependency is easy to miss if the design is summarized as ordinary feed-forward layers.

Weights start zero. Each mixer retains at most 10,000 context vectors; unseen contexts after the cap use a shared fallback vector. For mixer total update count `s`, selected-vector count `s_c`, and largest vector count `s_max`, the learning multiplier is

`d = 0.9/(1e-7*s+0.8)^0.8 * (1.5-s_c/s_max)`.

Update each active weight by `-d*eta*(sigmoid(logit)-y)*input`. Increment the counters, and every 1024 updates to a selected vector multiply its weights by `1-3e-6`. First-layer eta values span 0.00005 to 0.005; second layer includes 0.00001 through 0.005; third layer uses 0.0003. Thus increasing layer count is not the only difference from HCM2: learning-rate diversity, skip/triangular connections and selected features also differ.

**fx2 difference:** fx2 removes the third outer layer, drops several indirect/match experts and mixer contexts, removes the regularizer, and uses a piecewise global decay: 1.0 before 1,000,000 bit updates, 0.7 before 5,000,000, 0.3 before 25,000,000, then 0.2. It skips a tiny update when the unscaled absolute step is below `5e-12` and that mixer has earlier-neuron inputs. It reallocates computation toward richer FXCM contexts rather than simply increasing every part of cmix.

### 5.2 Two-stage SSE calibration

cmix's final SSE is not the SIMD instruction set. It is secondary symbol estimation: a pair of piecewise-linear probability remappers, each followed by a learned interpolation with another prediction in stretched space.

Use a 15-bit internal probability for the **zero** outcome. Each remapper has seven knots; locate adjacent knots with uniform probability-space subdivision and interpolate. Knot values include an internal 8192 offset and are initialized to a linear ramp. The first map uses zero additional ramp offset; the second uses 8192. Two currently active adjacent knots are updated so their difference remains unchanged while the interpolated prediction moves toward the observed zero-outcome target. Adaptation strengths are 106/32768 and 127/32768 respectively. Therefore the update shifts the active segment rather than independently applying equal-rate regression to every knot.

Context ingredients are partial-byte node, preceding byte, short history of whether prior bytes were at least 0x40, and coarse confidence buckets of the incoming probability. The first map uses 128 history states and 256 partial-byte nodes; the second uses 32 history states, with 255 nonzero prefix indices. Each has three confidence classes (near either probability extreme or interior). Pairwise blending contexts differ: the first uses four confidence classes, eight coarse prior-byte classes and a compact prefix grouping; the second uses three confidence classes, one history bit, the prior byte and the raw prefix.

Before/after calibration and mixing, apply stretched-domain sharpening/flattening gains relative to 8192. The observed gains, in processing order, are 10240, 7935, 9592, 8092 for the first branch and 8200, 7677, 8202 for the second branch. Pairwise blend weights start at 7649 and 2561; learning multipliers are 6202 and 8320, scaled by 32768 in the weight update. The pairwise gradient is proportional to output error times the difference of the two stretched inputs. These are distinct learners from a simple arithmetic average of several calibrated probabilities.

The prefix-compaction table in the first blending context is an opaque fixed table in this release; it is not necessary to copy it. A new implementation can use raw prefix or an independently defined quantizer, but must measure that design rather than claiming stream equivalence. The second remapper's prefix index is simply zero for sentinel indices 0/1 and otherwise node minus one.

**Cost:** constant-time accesses per bit, but very large dense tables. Analytic map counts are `3*128*256*256` and `3*32*256*255`, each holding seven 16-bit knots; blending-vector counts are `4*256*8*79` and `3*2*256*256`, each holding a 32-bit weight. These constants explain why merely saying 'SSE is cheap' is misleading: arithmetic is cheap, storage initialization is not.

## 6. Preprocessing and enwik specialization

### 6.1 Generic segmentation

cmix scans for text, executable and image/audio types. Blocks carry type plus original length, optionally format information. If over 95% of a segment is detected as text, the segment is treated as text. A text block with no dictionary stores a flag and its raw text. With a dictionary, try a word transform; if transformed text does not save at least 50 bytes, store the original instead. This is a precompression byte-count guard, not a guarantee of better final compressed size.

`-n` still adds an ordinary default-block type/length wrapper. It is 'no transforms or type detection', not literally arithmetic-coding the unwrapped input. This distinction is kept in the ablation labels.

### 6.2 Dictionary word transform and capitalization

Dictionary entries are lowercase alphabetic words ranked by dictionary order. Use a mixed-radix code over high bytes, reserving 80 one-byte words, then 3840 two-byte words, then longer three-byte ranges. The first 80 words use bytes 0x80..0xCF; the next block uses first byte 0xD0..0xFF and a final 0x80..0xCF byte. For longer words, distinguish an additional codeword continuation by whether the second byte exceeds 0xCF. Dictionary rank and the continuation alphabets determine the code algorithmically; a copied lookup array is unnecessary.

Lowercase the spelling before dictionary lookup. Encode an initial capital using marker 0x40; an all-uppercase run using 0x07; terminate that uppercase mode with 0x06 when followed immediately by lowercase. Escape literal marker bytes, the escape marker 0x0C itself, the quote marker 0x08, and bytes at least 0x80. Mixed-case words are split at case-pattern changes, rather than losing the exact capital pattern. `&quot;` has its own compact marker treatment. If the full word is absent and longer than seven letters, look for a dictionary suffix of at least seven letters, longest first; only if none exists look for a similarly long prefix. Preserve the remaining literal letters.

The dictionary also primes **bit experts** before the file: feed a default-block header and the dictionary with newlines replaced by spaces. Both sides must possess exactly the same dictionary. The dictionary is not embedded in a generic `-c dictionary input output` archive. Consequently, short-file payload comparisons must disclose this external prior and its excluded size. A dictionary transform ablation also affects priming and reconstructed-word contexts unless those factors are separately held fixed.

A useful independent HALO design is to generate its own dictionary from the archive's earlier decoded data or encode a corpus-derived dictionary in-band. Reusing cmix's dictionary would violate this assignment's clean-room artifact boundary and would hide a large side-information cost on these tiny inputs.

### 6.3 enwik preprocessing is separate from generic `-c`

The standalone enwik pipeline splits the XML wrapper/prefix, complete-page main body and suffix. It reorders complete articles, applies a reversible Wikipedia-specific stream transform, then concatenates transformed main body and preserved wrapper parts. Inverse processing restores the wiki transform, restores page order, and reattaches the wrapper. Generic cmix `-c` does **not** automatically run article reordering.

The wiki transform separates repeated XML page metadata from prose, delta-codes page IDs, shortens recurring tag scaffolding, packs timestamps into year/day/time components, normalizes selected escaped HTML/entity representations reversibly, and moves selected language/interwiki material into a tail. Store tail lengths so the inverse knows its boundaries. fx2 implements the wiki stream processing in a single traversal rather than repeated large temporary passes.

The article permutation in fx2 was generated by: obtain article text embeddings; reduce them to one dimension using t-SNE; sort; cluster that coordinate with k-means; restore original numeric order within each cluster; reverse the resulting order; manually move some article classes to the end. The recorded embedding dimension is 1024. The embedding model is an offline **ordering tool**, not a decoder dependency. The resulting order table is data and is not copied here.

In the studied enwik dataset, page IDs let the inverse sort pages back into original order; an arbitrary tar/repository corpus does not automatically have this property. General archive reordering requires an explicitly transmitted inverse permutation or another reversible canonical-order contract. A semantic embedding service is also inconsistent with a zero-dependency runtime unless it is only an optional encoder-side training tool.

The measurements below intentionally omit article ordering and the standalone wiki stream transform. A 200 KB prefix is not the full enwik9 input expected by that specialized preprocessor. Claiming an article-reorder gain from this experiment would be unsupported.

## 7. Determinism and the fx2-cmix-T Intel/AMD issue

**Transformer scope:** fx2-cmix-T replaces the online LSTM with an offline-trained byte transformer, still conditioned on PPMD's next-byte distribution. The documented architecture has approximately six million parameters, combines linear-attention-style layers with sliding-window attention, and uses quantized four-bit weights/eight-bit activations for efficient integer matrix products. The trained weights are included in the submission; decoding does not require GPUs. It is explicitly specialized to enwik9 training data, unlike a fresh online LSTM that can adapt to arbitrary input. These are source-observed design properties, not new measurements or a claim that the transformer would improve either tiny eval input without training. Its pretrained weights and training data are not part of this clean-room deliverable.

An arithmetic decoder requires the same quantized probability at every bit, not merely similar loss on average. A small floating difference can cross a 16-bit probability boundary, change decoded bytes, change online training, and permanently desynchronize the stream.

The transformer descendant explicitly documents an Intel/AMD incompatibility from approximate reciprocal and reciprocal-square-root instructions (`RCPPS`/`RSQRTPS`). Compiler fast-math can introduce them for divisions and square roots. Their approximation results are not guaranteed identical across CPU vendors. Its prescribed `-mrecip=none` and build-time rejection of those instructions are specific remedies for that failure, not proof that all remaining floating operations are universally reproducible.

Its writeup also documents two independent correctness hazards inherited from the model stack:

- Rounding an allocation pointer upward for alignment without reserving alignment padding leaves the last indexed bytes outside the allocation. Heap-layout differences then turn a context table into nondeterministic data.
- Unmapping and remapping a PPM memory pool at an unspecified address invalidates absolute pointers into that pool. A fixed-address mapping or offset-based representation is necessary if state must retain pointer identity.

These reports were inspected in source/documentation; cross-vendor reproduction was not performed here. An initial strict build used Clang 22.1.8 with `-O3 -march=x86-64 -ffp-contract=off` and no fast-math. After its paired baseline exceeded a tool deadline, the main complete ablation series used the same release with `-Ofast -march=native -mrecip=none -ffp-contract=off`. Both force standard integer headers needed by this release on the current toolchain. The native series deliberately trades broader floating reproducibility for speed, while suppressing the documented approximate reciprocal instructions. Neither build is certified cross-libm/cross-PRNG/cross-vendor deterministic.

For an independent HALO implementation define, as part of the bitstream algorithm: PRNG output sequence, float or fixed-point evaluation order, contraction/FMA policy, rounding and denormal behavior, transcendental approximations, table initialization, reset/warmup order, signed-overflow behavior, and byte-order serialization. Integer neural inference/updates or fully specified software math can improve portability, but neither is validated by these cmix ablations. HCM2's existing integer logistic and update path is an asset; do not casually replace it with unspecified host floating arithmetic.

## 8. Experimental protocol and attribution limits

The topic-specific instruction limits expensive experiments to `b3_novel.txt` and a 200 KB enwik slice, overriding the broader shared-set suggestion to also use a B4 slice. No B4 ablation is claimed. Inputs:

| Input | Bytes | SHA-256 |
|---|---:|---|
| `/tmp/hcm-eval/b3_novel.txt` | 300,278 | `0bb22486f6a2c543454f20e830cbfc20a562b28f342209ddfce7aeb0d22d7efe` |
| first 200,000 bytes of `/tmp/hcm-eval/enwik8_3m` | 200,000 | `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229` |

The host identifies as Intel Xeon W-2223, four physical cores/eight logical CPUs. It was shared with other workers; at most two of this investigation's heavy processes ran simultaneously. Single-run wall times are not stable microbenchmarks or isolated-core speed ratios. GNU time records user/system CPU and maximum resident pages in each raw log.

Initial strict build command: `make cmix CC=clang++ LFLAGS='-std=c++11 -O3 -march=x86-64 -ffp-contract=off -include cstdint -include cstdlib -DNDEBUG'` in the pinned v21 clone. The forced headers fix missing transitive standard declarations on this toolchain. Two initial build attempts failed (the release's compiler variable is CC rather than CXX, and current headers no longer provide all required integer declarations transitively); neither produced a benchmark row. An unoptimized build of current master was also made during initial discovery but was not measured. The strict full B3 run finished, but the following enwik run in that job was interrupted at its 3600-second job deadline; incomplete outputs are excluded.

The complete native series uses a separate `/tmp/cleanroom-ReadCmix/cmix-fast` executable built from the same instrumented v21 source list with `-std=c++14 -Ofast -march=native -mrecip=none -ffp-contract=off -include cstdint -include cstdlib -DNDEBUG`. The compiler accepts these flags, warning that `-Ofast` is deprecated in favor of `-O3 -ffast-math` and that the explicit contraction setting overrides its default. Neither source mechanisms nor ablation gates differ between strict and native builds. Archive bytes can differ with flags, so the two series are not mixed when calculating marginal fractions.

The two local runtime ablation gates are used only in `/tmp`:

- **Full:** `cmix -c dictionary/english.dic INPUT OUTPUT`. Both gates absent.
- **No LSTM:** same command, set `CMIX_NO_LSTM=1`. Keep the neural object and construction/RNG/layout unchanged, but replace each byte distribution by uniform mass on the permitted vocabulary and skip its training/inference. Prefix conditioning and the FXCM update call still execute. Therefore this removes neural prediction/expected-byte information without accidentally removing the FXCM branch.
- **No PPMD:** same command, set `CMIX_NO_PPMD=1`. Do not construct the PPM pool; export uniform permitted-byte masses in place of PPMD at every byte. Both its direct bit channel and its dense guidance into LSTM become uninformative. Other objects/channels remain.
- **No preprocessing:** `cmix -n INPUT OUTPUT`, no dictionary argument. This disables type detection/transforms and dictionary priming; the ordinary default-block wrapper remains. It is deliberately a **whole preprocessing/prior package** ablation, not a controlled estimate of dictionary substitution alone.
- **No LSTM and no PPMD:** full command with both environment gates set. This completes a two-expert factorial comparison while retaining preprocessing/prior and the rest of the model stack.

The comparison binary is paq8px v217, revision `c84f576fc2c522194cd320743708652a154daf6b`, available as `/tmp/cmprobe/paq8px/build/paq8px`. It was run with `-8 INPUT OUTPUT`, with no LSTM or text-pretraining flag. An initial output-first invocation was rejected by this version; it did not create an archive and is excluded. An explicit OUTPUT path is used literally by this version, rather than acquiring its default extension; recorded file sizes were taken from those exact paths after the successful runs.

The cmix payloads depend on the **411,996-byte external dictionary**. Those dictionary bytes are excluded from cmix's output file size, as is its executable. The paq archive contains its own normal filename/header overhead. A payload win on these small inputs is therefore not automatically a fair self-contained storage win. To compare self-contained deployment, account for an independently generated/embedded dictionary or amortize its cost explicitly.

For input `d`, define payload advantage `A(d)=B_paq(d)-B_full(d)` and removed-component penalty `D_i(d)=B_without_i(d)-B_full(d)`. The requested fraction is reported as the **leave-one-out marginal ratio** `D_i/A` when A is positive. If A is zero or negative, a positive 'fraction of cmix's advantage' does not exist. Marginal ratios are not additive causal shares: PPMD guides the LSTM, neural expected bytes choose FXCM contexts, and preprocessing changes the entire symbol sequence and cold-start state. No unique allocation of those interactions can be inferred from these removals.

This study does not measure an isolated outer-mixer, SSE, PAQ-hybrid, FXCM, stemmer, or article-order removal. Their individual fractions are **unidentified**, not zero. Published full-enwik9 improvements and the transformer descendant's published speed attribution are not substituted for missing measurements.


### Strict-build observations (separate diagnostic series)

| Variant | B3 bytes | B3 wall s | B3 user+system CPU s | enwik200k bytes | enwik wall s | enwik user+system CPU s |
|---|---:|---:|---:|---:|---:|---:|
| paq8px -8 comparator | 34,129 | 97.58 | 80.42 | 40,701 | 110.98 | 58.66 |
| strict full cmix | 32,435 | 3103.82 | 1422.23 | **not completed** | not a valid completed run | not a valid completed run |
| strict no LSTM | 32,639 | 2267.96 | 963.06 | 34,793 | 1107.78 | 636.48 |

On B3 the strict-build payload advantage over paq8px is 1694 bytes; removing LSTM costs 204 bytes, or 12.04% of that advantage. This is only 0.63% of the full cmix payload, for a 459.17 CPU-second difference (32.3% of full CPU time). The wall-time difference is not a controlled scheduler-isolated result. This already demonstrates why 'neural model is important' and 'neural model is worth its cost for HALO' are different questions.

The B3 transformed stream is 227,201 bytes with 202 permitted byte values, read from the completed archive header. The enwik transformed stream is 119,282 bytes with 205 permitted values. Those dimensions imply respectively 929,402 and 937,805 LSTM parameters for the two-layer cmix configuration; these counts are analytic consequences of measured vocabulary sizes, not weight-file sizes. Disabling LSTM does not change transformed bytes or the vocabulary.


### Native-build ablation table (primary complete series)

All sizes below are complete output-file sizes. Times include startup, preprocessing, priming, model construction and finalization. CPU means user plus system time from GNU time.

| Variant | B3 bytes | B3 wall s | B3 CPU s | enwik200k bytes | enwik wall s | enwik CPU s |
|---|---:|---:|---:|---:|---:|---:|
| paq8px -8 | 34,129 | 97.58 | 80.42 | 40,701 | 110.98 | 58.66 |
| cmix full | **32,440** | 1102.48 | 947.36 | **34,724** | 634.71 | 606.86 |
| cmix no LSTM | 32,639 | 650.34 | 641.21 | 34,793 | 512.97 | 459.39 |
| cmix no PPMD | 32,566 | 1049.16 | 887.52 | 34,775 | 594.91 | 566.56 |
| cmix no preprocessing/prior | 33,989 | 636.25 | 628.02 | 40,776 | 467.38 | 448.11 |
| cmix no LSTM and no PPMD | 32,679 | 629.93 | 578.27 | 34,801 | 434.54 | 428.05 |

The full payload advantage over paq8px is **1689 bytes (4.95%) on B3**, and **5977 bytes (14.69%) on enwik200k**. Full cmix's CPU time is respectively 11.78 and 10.35 times the comparator's; this is an end-to-end short-file cost, not a neural-only timing.

| Removed part | B3 byte penalty | Fraction of B3 cmix advantage | B3 CPU saved | enwik byte penalty | Fraction of enwik cmix advantage | enwik CPU saved |
|---|---:|---:|---:|---:|---:|---:|
| LSTM prediction + expected-byte guidance | +199 | **11.78%** | 306.15 s / 32.32% | +69 | **1.15%** | 147.47 s / 24.30% |
| PPMD direct prediction + neural guidance | +126 | **7.46%** | 59.84 s / 6.32% | +51 | **0.85%** | 40.30 s / 6.64% |
| transforms + external dictionary prior/priming | +1549 | **91.71%** | 319.34 s / 33.71% | +6052 | **101.25%** | 158.75 s / 26.16% |

The preprocessing row exceeding 100% on enwik is meaningful: without that package cmix is **75 bytes worse** than paq8px. On B3, no-preprocessing cmix remains **140 bytes better**. These numbers are not evidence that article ordering caused the difference: article ordering was not run.

Peak resident sizes in these native cmix runs span 17,430,916 to 18,766,684 KiB. In particular full B3 peaks at 18,742,864 KiB and no-PPMD B3 at 18,766,684 KiB. The virtually reserved PPM pool is not the dominant resident cost on these tiny inputs; omitting it does not produce an observed RSS reduction. Most large tables are retained in all controls, and this is not a tuned small-file configuration.

### Interaction-aware split for the two byte experts

Removing LSTM and PPMD together costs **239 B on B3** and **77 B on enwik**, respectively **14.15%** and **1.29%** of the cmix-over-paq payload advantage. Individual leave-one-out penalties sum to 325 B and 120 B instead: there is **86 B / 43 B of complementarity** between the two experts. Each benefits from the other's presence, so summing their full-model marginal gains double-counts that interaction.

An explicitly chosen symmetric allocation is the two-player Shapley value: average an expert's marginal effect when the other expert is present and when it is absent. Holding preprocessing and every other subsystem fixed, this gives:

| Expert | B3 allocated bytes | Fraction of total cmix advantage | enwik allocated bytes | Fraction of total cmix advantage |
|---|---:|---:|---:|---:|
| LSTM | 156 | **9.24%** | 47.5 | **0.79%** |
| PPMD | 83 | **4.91%** | 29.5 | **0.49%** |
| Joint | 239 | **14.15%** | 77 | **1.29%** |

Fractional allocated bytes are averages of integer-sized archives, not partial physical output bytes. This allocation is principled for this two-expert comparison, but does not assign their interactions with preprocessing, FXCM or outer mixing. In particular it does not make the preprocessing marginal additive with these shares.


Raw experiment artifacts: `/tmp/cleanroom-ReadCmix/runs/` (paq and strict series), `/tmp/cleanroom-ReadCmix/runs-fast/` (native series), and the original measurement driver `/tmp/cleanroom-ReadCmix/run_measure.py`. Each successful run has a command/input-hash/size/wall-time JSON record and a raw GNU-time log. The native summary with CPU/RSS is `runs-fast/summary.json`.


## 9. What the measured changes mean

```text
Observed HCM2                         cmix/fx mechanism not present
----------------------------------    ------------------------------------
integer bit contexts + match experts  whole-byte PPM backoff distribution
word/token/JSON/nesting hashes         decoded+stemmed content-word streams
integer gated mixer hierarchy         neural byte expert + expected-byte gate
several SSE/APM contexts               dictionary/case transform + shared prior
                                      distance-conditioned closer hazard

Unchanged design principle: probability -> bit arithmetic coder -> exact bytes.
```

The original HCM2 already has stationary and nonstationary context maps, byte orders, sparse/indirect contexts, word and case-folded hashes, nesting/indentation/column/JSON contexts, several mismatch-tolerant match experts, context-gated logistic mixing, and final adaptive probability maps. Describing any of those generic concepts as a missing cmix invention would overstate the gap. The meaningful gaps are byte-level experts, reverse-transform-aware linguistic contexts, explicit preprocessing/prior design, and how existing predictions are selected/recombined.

**Do not add every cmix subsystem just because it exists.** On native B3, PPMD accounts for only a 126-byte leave-one-out penalty, while the online LSTM accounts for 199 bytes. The preprocessing/prior package accounts for 1549 bytes. The corresponding enwik PPMD penalty is only 51 bytes, whereas the preprocessing/prior package accounts for 6052 bytes. These are measured deltas inside cmix, not HCM2 transplant gains.

Charging the measured 411,996-byte dictionary once changes full cmix's native B3 storage from 32,440 to 444,436 bytes and enwik storage from 34,724 to 446,720 bytes, before executable overhead. The dictionary can be amortized across many files or generated in-band, but these tiny-file payload wins do not themselves establish a self-contained archive win.

The strongest actionable lesson is therefore to investigate **small independently generated corpus-local reversible transforms and better lexical context selection before adopting a million-parameter online learner or a very large PPM pool**. A full-dictionary prior can be an excellent compression aid and still be a poor zero-dependency product choice.


## 10. Ranked HALO opportunities

The expected-gain column is a **planning estimate**, not an HCM2 measurement and not a confidence interval. Positive cmix deletion penalties need not transfer to another mixer's feature space, and should not be added together.

| Rank | What observed HCM2 lacks | Expected gain [estimate], grounded in this study | Difficulty and cost |
|---:|---|---|---|
| 1 | A deliberately designed reversible case/word transform with an explicit prior budget | Best demonstrated envelope is the whole package's 1549 B/B3 and 6052 B/enwik marginal. An independent corpus-local variant may capture only part, or none, of that; charging a fixed external dictionary destroys the observed standalone win. No claim of an isolated case-transform gain. | Medium. Need escaping, exact inverse, deterministic dictionary construction/cost, and measuring the final coded size rather than raw transform savings alone. |
| 2 | Reconstructed/plaintext stemmed content-word streams alongside coded-byte contexts | Numeric gain **unidentified**. The large package effect motivates the experiment, but does not isolate stemming. Expected gain cannot honestly be stated as a percentage from these ablations. | Medium/high. Independently authored word typing and parser state; bounded buffers; avoid duplicating HCM2's existing word hashes. More promising than merely multiplying n-gram count. |
| 3 | A compact independent PPM/backoff byte expert, usable directly and as neural guidance | Planning target: roughly low hundreds of bytes on B3 and tens on this enwik slice; measured cmix marginals are 126 B and 51 B. HCM2 gain could be larger or smaller; not a hard ceiling. | High for a robust bounded implementation; moderate if restricted to a simpler independently specified PPM policy. Do not adopt a 14,000-MiB default. Native cmix removal saves about 6–7% CPU here. |
| 4 | An explicit distance-conditioned closing-delimiter hazard expert | Numeric gain **unidentified**; implementation is sufficiently small to test independently. Existing nesting hashes do not learn exactly the same event. | Low/medium. Bounded stack plus opener-distance counts, one byte-distribution adapter; analytic count storage around 0.4 MB. |
| 5 | Online byte LSTM and its expected-byte selector into statistical experts | Planning target: low hundreds of bytes on B3 and tens on this slice, consistent with measured 199 B and 69 B marginals. Worth considering only if substantially reduced training cost or gains on much longer streams justify it. | Very high. Roughly 0.93 million trainable scalars on these transformed vocabularies, BPTT, moments/snapshots, deterministic math and decode-time training. Costs 24–32% of full cmix CPU for a 0.20–0.61% payload effect here. |
| 6 | cmix-specific triangular/skip-connected outer mixing, learned pairwise SSE blending, and richer semantic selector contexts | Numeric gain **unidentified**. HCM2 already has the core mixer/APM concepts, so this is a controlled adaptation/selection experiment, not a missing-algorithm emergency. | Medium/high. Must control total feature count, cache cost, reset and quantization policy. cmix's final SSE alone analytically reserves 444,219,392 B before overhead. |
| 7 | Complete-article semantic ordering plus a reversible Wikipedia metadata stream transform | **No estimate from these inputs.** Not a generic code/JSON feature, and not measured on a truncated wiki prefix. | High encoder complexity and format specialization. General archives must charge/store inverse order; offline embeddings should not become a zero-dependency decoder requirement. |

For HCM2 specifically, the direct PPM and delimiter-hazard experts can enter the existing integer mixer through independently quantized byte-to-bit conditioning. A recurrent learner would additionally need a well-defined update schedule and deterministic initialization; the clean-room implementation should preserve HCM2's integer probabilistic interface rather than importing floating behavior accidentally.

### Evidence limits that must remain attached to the recommendation

- Only two short inputs were measured, with cold starts and a fixed English prior. No conclusion is established for the full B4 tar, full enwik8/enwik9, binaries, images, or repository-version archives.
- No FXCM-only, stemmer-only, mixer-only, or SSE-only ablation was run. Their separate gains remain unknown.
- The whole preprocessing ablation confounds substitution, type routing, dictionary availability, dictionary priming, vocabulary and reverse-decoded contexts by design. It identifies a valuable package, not a unique subcomponent.
- The time difference between full and no-LSTM includes downstream changes in FXCM/mixer behavior and shared-host scheduling. CPU time is more informative than wall time here, but not a pure profiler attribution.
- The source contains opaque optimized state/prefix tables; none are reproduced. The specified independently generatable alternatives are not asserted to match those tables bit for bit.
- All benchmark runs use GPL code only in the isolated reader workspace. The deliverable is this prose/math specification; no implementation, learned weights, dictionary or order table is licensed or proposed for copying into HALO.


## 11. Exercised reconstruction evidence and handoff

Both **native full-baseline** archives were decompressed using the same binary and dictionary. The process returned zero and the restored files were byte-identical to their originals:

| Input | Decode wall s | Exact byte comparison | Restored SHA-256 |
|---|---:|---|---|
| B3 | 897.99 | pass | `0bb22486f6a2c543454f20e830cbfc20a562b28f342209ddfce7aeb0d22d7efe` |
| enwik200k | 459.15 | pass | `20486802c948015c70e06b26ccd97cb8ae3f69b8c6731cf4c0a4d42481f54229` |

Records are `runs-fast/decode-b3.json`, `decode-enwik200k.json` and their GNU-time logs; the reproducer is `/tmp/cleanroom-ReadCmix/roundtrip_measure.py`. Other ablation rows are completed **compression** measurements; they were not separately roundtrip-tested. No cross-CPU experiment was performed. No HALO build, test, formatter or benchmark was run, and no HALO file was edited.

For an implementer, this document is the artifact to retain. The clones, binaries and raw logs remain isolated reader-side evidence; the original GPL sources, dictionaries, tables and trained model files are not implementation inputs for HALO.

