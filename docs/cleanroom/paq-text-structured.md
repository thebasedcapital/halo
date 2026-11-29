# Clean-room specification: PAQ text and structured-data experts

```text
                  paq8pxd                                      HALO HCM2 (read-only)
input -> detect/segment -> type streams -> optional WRT       input -> byte/bit contexts
                                      |                                 |
                      +---------------+--------------+        word / key / column / nesting
                      |                              |                   |
             transformed bytes               reconstructed words        |
                      |                              |                   |
             byte/match/record/XML     word / language / sentence        |
                      +---------------+--------------+                   |
                       parallel context-map features         shared hashed bit histories
                                      |                                 |
                       context-selected mixer bank             gated mixer bank
                                      |                                 |
                       mixer of mixers -> SSE/APM              APM -> arithmetic coder
```

## Scope and clean-room boundary

This document describes mechanisms and original implementation recipes, not compatible reimplementations of the original archive formats. It contains no copied compressor source or state/linguistic lookup tables. An implementer should use HALO's own hash, state estimator, mixer and arithmetic coder; the useful transfer is what information to condition on, when it changes, and which experts the measurements justify. Exact experimental results are distinguished from estimates. Constants in mechanism descriptions are observed algorithm parameters, not performance measurements.

All third-party source, local instrumentation and measurement artifacts are isolated under `/tmp/cleanroom-ReadPaqText/`. Nothing under `/home/dell/Projects/halo` was edited. HALO `native/halo_cm2.cpp` was inspected read-only; its already-present features are explicitly accounted for below.

Sources inspected:

* [paq8pxd](https://github.com/kaitz/paq8pxd), revision `0536bacf89d8582d815c3c8c60ee74bd98117ca4`: text predictor, general predictor, word/word-info, multilingual text, XML, nested and record experts, context-map feature generation, WRT transform and stream dispatch.
* [paq8gen](https://github.com/GotthardtZ/paq8gen), revision `45fec5ea318765c68c04960ee36baa9d322d50cf`: normal, line and match models; filter pipeline; mixer dispatch. This is a genomic branch, **not** a general-language-enhanced PAQ8 variant.
* [lpaq8 distribution](https://mattmahoney.net/dc/lpaq8.zip), containing the common source for ordinary and `WIKI` builds. Its introductory comments describe LPAQ1 and are not an accurate complete description of LPAQ8; the actual predictor and macro-selected contexts were inspected.
* [Mahoney's compressor catalogue](https://mattmahoney.net/dc/) for family provenance and the distinction between LPAQ8's GPL core and LPAQ9m's separately supplied closed dictionary preprocessor.

## 1. Architecture and expert routing

### paq8pxd

The front end identifies typed blocks and sends blocks of similar type to solid streams. Among the relevant classes are normal text, text containing zero/control bytes, UTF-8 text, large text, text deliberately left without WRT, archive/container headers and generic data. TAR recognition is separate from language modeling. Consequently, a result on a TAR is an **end-to-end parser/stream/model result**, not the score of a JSON model applied directly to an uninterpreted byte sequence.

Text streams use a dedicated text predictor. It runs byte contexts, multiple match predictors, sparse matches, word, XML, nested, indirect, DMC, record and multilingual text experts. Slow mode omits PPM, chart and LSTM experts; extreme mode enables them. The measurement mode below is slow, not extreme. Generic streams still use word, record and structural experts where enabled, but their routing and mixer contexts differ. Some binary/header types explicitly produce zero features from XML and nesting.

A particularly important data path is **parallel interpretation of dictionary-coded bytes and decoded words**. The compressor need not abandon semantic word contexts just because it is coding compact dictionary references. An online WRT decoder recognizes reference completion, reconstructs the original word, feeds the semantic text model, and maintains a reconstructed-text history for original-text column information. The byte predictor simultaneously sees the compact reference bytes and their position within the reference.

Type selection is not a learned per-token neural gate. It is deterministic detection plus separate expert sets and mixer-context selection. In the text predictor, XML parser state is passed into word and multilingual text processing, allowing markup and content to affect word-history treatment. Word processing itself retains different histories for ordinary text, PDF text, mathematical sections, preformatted sections and HTML markup.

### paq8gen

The complete live prediction ensemble is normal byte contexts + line contexts + a multi-candidate match predictor. There is no stemming model, natural-language word model, XML parser, JSON parser or Markdown parser in this branch. The line expert distinguishes sequence-like alphabetic lines, FASTA name lines beginning with `>`, and other lines. It also tracks column modulo three, reflecting codon structure. Treat any code/JSON improvement as a line/column/context-mixing result, not evidence for language semantics.

The source contains a separate challenge-specific genomic alphabet transformation and deinterleaving utility with dataset-specific assumptions. That utility is not a general text dictionary preprocessor and is not recommended for HALO. The normal filter path mainly detects text and applies reversible line-ending handling when applicable.

### LPAQ family

The relevant minimum is a small ensemble of byte contexts, a folded word context, match prediction, a context-selected single-layer mixer and secondary probability estimation. LPAQ8 has an eighth bias input and considerably more tuning than the LPAQ1 overview suggests. `WIKI` changes context shapes, state-map limits, learning rates, lookup-table allocation, match handling and SSE conditioning together. Therefore ordinary-vs-`WIKI` is a **bundle comparison**, not an ablation isolating stemming, words or dictionaries. Neither build has the PAQ8PXD XML parser or its multilingual sentence machinery.

The LPAQ9m catalogue entry explicitly separates a closed dictionary preprocessor from the core. Its presence must not be generalized to every LPAQ-family tool.

## 2. Shared model-to-mixer contract

A byte-boundary parser computes whole-byte context identities. Each context is then refined by the prefix of the current byte while bits are coded most-significant first. After observing each bit, the selected bit-history state and its probability estimator are updated before the next prediction. Encoder and decoder perform the same deterministic state evolution.

PAQ8PXD's common context map emits **three features per active context**:

1. A stretched adaptive probability estimate derived from the bit-history state.
2. A separate state-derived confidence/determinism feature. This is not another independent probability observation.
3. A signed prediction of the last byte associated with that context, conditioned on the current prefix matching that byte; magnitude depends on repetition count and whether the context has seen a differing byte.

A disabled/unavailable context contributes three zero features. The observed run counter starts at 2 for a new byte, becomes 1 after a different byte, and increases by 2 on repeats up to 254. The byte value and counter are stored with the context. The context map updates each distinct state-to-probability entry once per bit even if multiple contexts currently use the same state. Its fixed-rate state-probability update, in real-valued notation ignoring integer rounding, is

`q <- q + (y - q) / 16384`.

The stored accumulator has finer precision than the emitted 12-bit probability. A clean implementation should preserve fine accumulator precision even if its probability interface differs. State initialization derives a smoothed ratio from the state's represented zero/one counts, using pseudo-count transformation `3*n + 1` on both counts. No original state-transition or confidence lookup table is required for HALO: retain HALO's existing estimator and generate any new confidence feature from its own counts.

The critical distinction from adding dozens of almost-identical contexts is the **complementary features**: calibrated frequency, determinism/state shape, and same-context byte run. **HCM2 already emits three channels for every hashed context: linear probability, determinism-gated stretch, and a checksum-checked per-context byte-run prediction. This is not missing.** PAQ8PXD's state-derived feature and calibration differ, but no new three-channel architecture is justified by this study. New semantic/class/geometry contexts should reuse HCM2's existing channels and run infrastructure.

PAQ8PXD combines one input vector through many context-selected first-layer mixers, then a final mixer and secondary estimation. Examples of selectors include partial-byte value, successful byte-context order and bit position, coarse recent character classes, word/column-derived context, uppercase/punctuation distances and XML state. Thus an expert may help twice: by providing probability features and by supplying a selector for a different weighting regime.

Per-model removal experiments below use the project's blank-model mechanism: they remove the model's features, its model-specific mixers and any side-state it normally maintains. They are end-to-end subsystem ablations, **not** attribution of one isolated probability input. The class-output ablation is narrower: all word-state updates remain live and only the collapsed-class map's 21 mixer features are zeroed.

## 3. Word, syntax and structured-data components

### 3.1 Folded word histories and keyed indirect associations

**Predicts from.** A running folded word prefix; several completed words; first word/character of a line; recent punctuation; numeric prefix and previous number; word gap; original and transformed column; and the word that preceded a colon or equals sign.

**Update rules.** The ordinary word expert has five independently retained parser-history objects for ordinary text, PDF text, mathematical material, preformatted material and HTML markup, sharing probability maps. It folds ASCII uppercase to lowercase while retaining an uppercase-distance signal. Its word length is saturated at 45. The conventional alphabetic word history keeps up to seven completed predecessor words; punctuation and domain-specific markup can reset, shift or selectively omit parts of that history. Numbers are tracked separately, rather than being merged into the alphabetic history. A first-word-of-line descriptor is cleared on newline.

A useful source-code mechanism is the **key-to-following-word association**. A completed word followed by `:` or `=` becomes a key descriptor. A table indexed by the current completed word records the contemporaneous key descriptor. Later contexts combine a prefix, its previous associated key and current punctuation/line state. The table and word-last-occurrence table each have 65,536 entries; a short check value is also maintained for word reuse. This is more than simply appending a long byte prefix: it associates semantically related tokens after their surrounding bytes have diverged.

Original independent HALO recipe: maintain `(key-hash, recent-value-token-hash)` at assignment/key-value boundaries, and predict the current token prefix using both the current key and the last key associated with that token. Use a collision-checked bounded table; update only at completed-token boundaries. Feed a fallback context without the association so a bad collision cannot dominate. This is a proposed HALO design, not a claim that PAQ has a full JSON object-path parser.

**Mixer inputs.** Main map: 62 contexts; collapsed-class map: seven; small coarse-class map: one. With three features per context, the word component reserves **210 inputs**. Context families span prefix+preceding words, prefix+assignment key, first-line token, number/key relationships, punctuation shape, word reuse distance, word/column relationships, prior-line characters and morphological information. Not every family is active in every parser state.

**Cost.** Whole-byte processing updates parser hashes, word/number/line descriptors and bounded lookup tables. Bit work is proportional to the active 70 contexts, plus their input contributions to every live mixer. The large maps request memory proportional to the compression level; the main map's requested size is 16 times the base memory unit, and the two smaller maps each use one base unit. The five parser histories do **not** imply five equally large independent probability maps.

**HALO comparison.** HCM2 already has folded word unigram/bigram/trigram, second-previous-word combinations, a line-leading token, camel/snake split identifiers, position-in-word and JSON key+value-prefix contexts. Do not advertise these as missing. More distant sparse word histories, keyed indirect word association, independently retained histories across markup/text regions, and richer class-run histories are the additional mechanisms.

### 3.2 Collapsed character-class history

**Predicts from.** The sequence of character categories rather than literal characters or fixed byte positions. Decimal digits share a symbol; ASCII uppercase letters share another; lowercase/dictionary-word letters share another; bytes at least 128 share an extended category; other punctuation retains its own byte identity.

**Exact update.** If the current category equals the previous category and is digit, uppercase or lowercase, do not append a duplicate category. Otherwise append it to a rolling two-word history. Thus `fooBar123` produces a compact sequence of lower/upper/lower/digit runs, while punctuation transitions remain explicit. Retain at least twelve categories for the largest context. Whether the latest character was collapsed is also included as a context discriminator.

**Mixer inputs.** Seven context families use the last 2, 4, 6, 8 or 12 categories, plus two hybrids combining a shorter category sequence with the last two or three literal bytes. They contribute **21 features** through the shared three-feature context-map contract. In this implementation the group-history map is gated off when there have been no spaces in the line and no live dictionary transform.

**Cost.** Constant-time category update per byte, seven additional map contexts per bit, one base memory unit. It is much cheaper than full linguistic parsing. The gating also means a compact whitespace-free JSON document does not necessarily receive the same benefit as indented JSON or prose.

**HALO comparison.** HCM2's character-class context is a fixed-width rolling pattern, not this run-collapsed 12-category history. They are complementary: collapse makes the structure robust to identifier and numeric field lengths. This is a directly implementable difference without an external dictionary or language tables.

### 3.3 Multi-line and record geometry

**Predicts from.** Byte-aligned column in previous lines/records, multiple rows above, line length and changes in line length, local horizontal/vertical matches, and spacing/padding transitions.

**Word-model line state.** Track three preceding newline positions and read the character at the same column from each corresponding line, returning a neutral missing value beyond the prior line's length. Maintain transformed and reconstructed-text columns separately under WRT. Combine the immediate prior-line byte with a flag indicating that the previous character matched the preceding character in the prior line. Contexts can therefore distinguish a still-matching indentation or identifier prefix from a coincidental same-column letter. Other contexts include column, prior line length, original-text column and multiple above-line characters.

**Record-length discovery.** Maintain four last positions for every byte, two candidate strides and confidence counts. A candidate stride must exceed one and repeat across consecutive equal-byte occurrence gaps; for strides at most 32 require another equal gap; for strides at most 10 additionally check two more repetitions. Increase the matching candidate's confidence or replace the weaker candidate. Accept when confidence exceeds `max(0, 12 - floor(log2(stride)))`. Suppress selected obvious doubled-stride alternatives and the special three-byte ambiguity after a probable RGB-like record length. Accepted stride defaults to 2 until evidence appears.

At position `p`, column is `p mod stride`. Read bytes one through four strides above, plus adjacent columns. Contexts combine stride, column, the above byte(s), recent literal bytes and bounded indirect associations of neighboring bytes. Padding state watches a run of at least three spaces or zero bytes followed by another byte; preserve the transition location, padding value and a transition count saturated at 31. Reset that transition count at a record boundary. Padding-aware contexts are active only for strides above 8. A separate coarse column bucket divides the record into at most 32 regions.

**Mixer inputs.** Record maps contain 28 ordinary contexts in five differently sized maps, plus stationary/indirect features and three record-specific mixer selector families. The declared maximum is 110 inputs; text routing suppresses the numeric/image-style extrapolation feature branch and actually emits fewer inputs there. The maps of 3 contexts each request 32 KiB, 16 KiB, 128 KiB and 64 KiB; the 16-context map is the level-scaled part. Auxiliary structures include byte-position arrays, a 65,536-entry pair-position array and indirect maps.

**Cost.** Constant bounded work per byte for stride evidence plus map work per bit. Very short strides and padding in binary records may be detected even when unrelated to JSON. Do not equate a positive record-model ablation with a proof of schema recognition.

**PAQ8GEN's smaller line alternative.** Maintain current and previous newline positions, a running whole-line hash, column modulo three and line type (sequence/name/other). Alphabetic or low-control first byte means sequence; `>` means name. For non-sequence lines, add above-byte contexts and a prior-line contiguous-prefix match capped at 16. Add line-type/column contexts with literal suffixes of different lengths, and modulo-three contexts with zero-, one- and two-byte suffixes. There are **17 map contexts / 119 mixer inputs**, with run and byte-history statistics enabled. Its two line-specific selector sets have 384 and nine alternatives. The map gets 32 times its base memory unit. Full removal below drops both its probability features and its line-specific selector sets.

**HALO comparison.** HCM2 already has immediate-prior-line byte+column and prior-line byte+recent-byte contexts. What it lacks is multi-row geometry, match-continuation state across lines, learned fixed record stride and padding-aware field boundaries. Column information alone is not missing.

### 3.4 XML/HTML state and content typing

**Predicts from.** The current syntactic state, current and recent tag identities, estimated nesting level, attribute identity/index, content type and recent bytes.

**State machine.** Eight states: outside markup; tag name; between attributes; attribute name; quoted attribute value; content; CDATA; comment. `<` starts a tag; name parsing accepts letters, underscore, colon and high bytes, with hyphen/dot/digits allowed after the first name character. `</` marks an end tag. `/>` marks an empty tag. `>` enters content or ends an end/empty tag. Quote delimiters enter/leave an attribute value. `<!-- ... -->` and `<![CDATA[ ... ]]>` have independent terminating states.

A 32-entry recent-tag ring stores folded name hashes, lengths, level, end/empty flags, content descriptor and four rotating attribute descriptors. This is **not** a standards-compliant validating XML stack. Tag and attribute name/value hashes fold ASCII case and use multiplication by 8416 before adding the folded byte; content hashing uses multiplier 15952. Initial indentation step is 2; observed changes in whitespace run length revise it. Line-ending width is tracked as one or two. The parser also retains four-byte histories for each syntactic state, giving a within-state byte pattern even when intervening tag/content bytes differ.

Content flags accumulate evidence for text, digits, date/time shapes, URL/link material and a few document-specific numeric formats. A numeric byte sets the numeric flag; URL evidence recognizes an HTTP-style scheme; text evidence becomes active after sufficient ASCII content. For an independent HALO implementation, use algorithmic recognizers for date/time and URLs rather than importing the source's masks or tables.

**Mixer inputs.** Four contexts / **12 features**. One is a state-specific parser descriptor. The other three combine state, tag level/identity, previous tag and content flags; these extra contexts are skipped if the parser has been outside markup for 256 bytes. The map request is one-quarter of the PAQ8PXD base memory unit at the measured low level. XML state also affects the text/word expert and predictor selector, so deleting the expert has effects beyond 12 numbers.

**Cost.** Constant-time byte parser plus a bounded walk over the 32-tag history when finding an earlier applicable tag. Four map contexts per bit. Much smaller probability-table footprint than the word model.

**JSON and Markdown caveat.** No dedicated JSON grammar expert or Markdown parser was found in the inspected models. JSON benefits indirectly from word/assignment/nesting/numeric/class/record contexts. Markdown benefits through text words, line-leading tokens, punctuation, links and preformatted-like geometry; MediaWiki-specific heading/link/template handling is not the same thing as Markdown support. HCM2's explicit JSON key history is already more directly JSON-aware than this XML expert.

### 3.5 Nesting and punctuation recurrence

The nesting expert is a deliberately cheap non-validating structural summary, not a bracket stack. Add/subtract different weights for parentheses (31), square brackets (11), angle brackets (23) and braces (17); retain punctuation/quote accumulators and recent vowel/consonant/space/digit categories. Some punctuation changes a second accumulator, quotes/equality runs supply additional parity information, and a run with no recognized punctuation resets the structural accumulator after 300 bytes. Twelve contexts / **36 features** combine these summaries and recent classes; a 512-way mixer selector uses the recent category stream. Requested map memory at the measured level is half a base unit.

HCM2 already tracks bracket depth, top opener, double-quoted string/escape state and indentation. PAQ8PXD's signed recurrence hash distinguishes mixtures of bracket types without a stack, while its punctuation/class history supplies different information. It is **not inherently a better JSON parser**; it does not share HCM2's clear escaped-string distinction. The measured removal determines whether this cheap diversity helps alongside the rest.

### 3.6 Language, morphology and sentence roles

The multilingual text expert maintains separate English/French/German stemmer views plus an unknown-language view. At each completed word, run all three recognizers, shift a 64-word recognition mask and update recognition counts. Require at least four recognized words; favor the previous language when scores tie. Retain eight words per language, four sentence segments, four sentences and two paragraphs. This expert's map has 37 contexts / **111 features** and it supplies eight additional mixer selectors with 1,024 to 8,192 alternatives.

Alphabetic words include apostrophe/hyphen and high bytes. Store folded spelling hashes and derived stem/word-type hashes. English morphology is a modified Porter2 family with prefixes, superlatives, exceptions and coarse grammatical labels; French and German use language-specific suffix/region rules. Do **not** import the original exception, abbreviation, common-word or gender tables. For a clean-room HALO experiment, independently implement a documented standard stemmer from a permissible specification, or initially use suffix-shape and token-category features without lexical exceptions. That substitution is a new design and is not what the subsystem ablation measures.

Track current/previous word lengths; first letter; distance since uppercase, digit, punctuation, newline and bracket; recent whitespace pattern; compact vowel/letter/punctuation classes; quote length; first word of current/previous segment; most recent verb/noun/capitalized word; topic word after `:`; and the most recent occurrence position of a word via a 65,536-entry table. Quotes expire after 31 completed words, and a nesting summary expires after 512 bytes with no new bracket. Period/question/exclamation close a sentence; comma/semicolon/colon close a segment; blank lines start a paragraph. Abbreviation recognition can prevent a period from closing a sentence.

Numeric state retains prior numeric values, lengths and direction/difference summaries. A proposed following number is based on previous-number plus a small step derived from the trend bits; an expected-digit context is used only while the observed prefix agrees. Decimal lengths saturate at 19, capitalization and digit ages at 255, letter age at 31 and punctuation age at 63. These caps bound the number of selector regimes.

**Cost.** Three recognizers per completed word, extra word/sentence caches and a large 16-base-unit probability map. It is the most semantically elaborate relevant expert but not automatically the best investment for JSON/code. A subsystem removal includes number/line/punctuation contexts inside this model, so it cannot by itself prove that stemming or grammar labels help. HCM2 lacks stemming and sentence-role state, but a source/JSON-focused priority should be justified by finer ablations before recreating the language machinery.

## 4. Dictionary preprocessing and synchronized semantics

PAQ8PXD's XWRT-derived transform scans a block/stream, constructs a dynamic word dictionary and replaces selected words with variable-length references. Dictionary words are at least two bytes; word scanning is bounded at 48 bytes. Default command-line minimum frequency is 19. The dynamic dictionary selection can lower the frequency threshold for long words (length at least seven) in its internal-default path; a nonzero command-line threshold overrides that distinction in the ordinary dynamic path. Optional external dictionaries are supported but were not supplied in the measurements.

Frequent entries receive the shorter reference classes. Within a reference-length class, entries are lexically sorted. The high-byte alphabet has four groups of sizes **64, 32, 16, 16**. A terminating symbol comes from the first group; symbols from the other groups encode higher mixed-radix digits, permitting one- through four-byte references. Capacity is generated by summing the products for the four reference lengths, rather than shipping a copied coding table. Dictionary words themselves are serialized into the stream and their cost is included in output size.

Case is factored into control markers: first-uppercase, all-uppercase, escape and UTF-uppercase. Reserved literal bytes are escaped. Unknown words are emitted literally, with optional shorter-prefix matching; multi-space runs can be replaced by dictionary entries where available. Newline handling and optional Wikipedia-specific transformation are distinct from ordinary word replacement. The `-w` Wikipedia transform is not part of the default experiment.

The key architectural insight is **semantic synchronization**: a completed dictionary reference reconstructs the word and updates semantic context once, while coding still predicts individual reference bytes. This permits compact IDs and long-range word context at the same time. A proposed HALO implementation should explicitly include reference position/length and decoded token identity in its own synchronized model state. No external dictionary is required for a dynamic dictionary design, but dictionary transmission, escape rules, exact spelling/case restoration and the small-file break-even point must all be accounted for.

Dictionary pruning experiments below use the exposed minimum-frequency option, not a claim of a perfectly isolated bypass of every WRT operation: a huge threshold removes learned frequent-word entries, while transform headers/case/escape behavior and routing may still remain. This distinction matters when assigning gains.

## 5. LPAQ details relevant to an independent design

LPAQ8 folds ASCII lowercase to uppercase for its word hash. For a letter, update a 32-bit accumulator as `h <- (2*h + folded-byte)*191` modulo 2^32. At a nonletter, save a multiplied previous-word value and reset the current word accumulator. The current-word context combines the current prefix with that saved prior-word value. The previous-word multiplier is **509** normally and **241** under `WIKI`; partial-byte hash mixing also differs (**37** versus **47**). This is a tiny bounded previous-word/prefix mechanism, not stemming.

Ordinary LPAQ8 initially examines a 32,772-byte buffer: no high bytes means text; otherwise an `MZ` signature enables executable treatment. `WIKI` uses a shorter initial buffer. Text, binary and executable modes use different adaptation limits. Ordinary mode's six main state-map count limits are 320/240/140/124/124/112 for its corresponding model channels; its first limit is also type-adjusted (320 text, 64 default, 7 executable). The WIKI configuration instead uses substantially higher limits for most channels. These are coupled tuning choices, not a justification to raise all HALO limits.

The predictor has byte/partial-byte contexts, one word channel, match channel and bias. Mixer updates are gated for small error: threshold **8** ordinary versus **11** WIKI in 12-bit probability units. The ordinary update uses smaller channel-specific steps than WIKI, while bias adapts at its own rate. It selects among **1,280** eight-input weight vectors, including a distinct regime around the later bits of a byte and match/order evidence. Secondary estimation uses one 24-bin map with order-1 context and another with failure/bit-position conditioning; exact blending differs by build. HALO already has gated mixers, adaptive state-map limits, bit-prefix conditioning and APM refinement, so none of these is an entirely missing architecture.

An independent implementer should first try the cheap word-prefix/previous-word interaction and the class/line experts, not reproduce the original hand-tuned integer hash arithmetic or state tables. HCM2 already has a stronger version of much of this small ensemble. The LPAQ comparison principally establishes the speed/ratio tradeoff of a much smaller expert set.

## 6. Closed-tool boundary and availability

EMMA was treated only as a potential executable black box; it was not decompiled or disassembled. The [Encode.su EMMA thread](https://encode.su/threads/2459-EMMA-Context-Mixing-Compressor) returned HTTP 403. An [independent benchmark mirror](https://github.com/WangXuan95/Image-Compression-Benchmark/tree/main/codec/EMMA) lists Windows `emma_c.exe` / `emma_d.exe`; its provenance file points to `https://globalcompetition.compression.ru/assets/files/compressors/EMMA.7z`. Fetching that distribution returned HTTP 406. `command -v wine` found no runtime on this Linux host. No usable native EMMA executable was obtained; therefore there is no EMMA result, no inferred model inventory and no fabricated ablation. This is a tool-availability blocker, not evidence about compression quality. No closed LPAQ9m preprocessor was reverse engineered.

## 7. Measurement method and reproducibility

```text
                      input bytes     selected ablations
B3 novel                 300,278      full file
B4 docs/JSON TAR        3,287,040      first 1,000,000 bytes
B3 versions TAR         5,847,040      whole-tool comparison
enwik8 prefix           3,000,000      whole-tool comparison
```

The B4 slice is the first **1,000,000 bytes**, not 1 MiB, and deliberately includes any TAR header/padding occurring in that prefix. SHA-256: `0f9691ed0d1156caa652980a5f1c50f68dfeb211548bdf9804f5224839ebb9fb`. Input identity for all full files is recorded in `/tmp/cleanroom-ReadPaqText/inputs/metadata.json`.

The reproducible harness is `/tmp/cleanroom-ReadPaqText/measure.py`; raw command lines, exit statuses, output bytes, wall seconds and child CPU seconds are in `runs/measurements.jsonl`; each run has a separate text log. Sizes include the complete tool-produced archive/file, including headers and transmitted dictionaries. Output filenames and input paths are fixed within each run. These tools have different framing, so differences of a few bytes must not be interpreted as model-only coding gains.

Builds used GCC/G++ on this host. PAQ8PXD used its O3/native-CPU CMake setup with single-thread compression, slow mode and memory level 4 (`-s4 -t1`). The checkout needed local Linux portability/build fixes: declare the file-offset type through a compile definition, force the intrinsic header, enable its required pthread/MT declarations, and include omitted ZIP shrink/reduce/implode support sources in CMake. These repairs do not intentionally change the text algorithms. PAQ8GEN used O3/native-CPU, level 4; its local instrumentation can remove the line model. LPAQ8 used O2, signed-wrap semantics and disabled strict aliasing, level 6; the WIKI binary uses the same source with `-DWIKI`. The old LPAQ source required pointer-width alignment/address-XOR repairs on this 64-bit host.

At most two heavy processes were allowed concurrently. No repeated-run timing statistics or isolated-host throughput claims are made; the host was shared. Wall time is useful for the practical cost on this machine, while child CPU time helps separate scheduling noise. Ablation times include instrumentation overhead. A subsystem removal also changes allocation and mixer width/selector count; the narrow class-output ablation retains state updates and dimensions.

The huge-threshold dictionary experiment uses `-q1000000000`; ordinary runs supply no external dictionary and no Wikipedia transform. It is labeled dictionary pruning rather than “all preprocessing off.” Full original-file comparisons and slice ablations use the same settings within each tool. `WIKI` is explicitly a coupled configuration comparison.

Corpus composition was measured with Python's TAR reader. Full B4 contains 89 regular members: 40 Markdown files (1,453,117 payload bytes), 35 JSONL files (1,271,480 bytes) and 14 JSON files (508,592 bytes). The first-million-byte B4 slice is **JSONL-only**, covering 27 complete 36,328-byte JSONL members and 2,624 bytes of the next, for 983,480 member-payload bytes; the rest is TAR framing/padding. It does not sample Markdown or XML. Full B3 versions has 720 regular members, with C++/headers, JSON, Markdown and text. Therefore slice ablations support claims about repetitive JSONL/container traffic, not a standalone claim about Markdown or XML gains.

## 8. Measured whole-tool comparisons

Each numeric cell is **archive bytes / wall seconds / child CPU seconds**. Only successful completed compression runs appear as numeric output sizes. These are fresh measurements from this investigation, not published benchmark numbers.

| Tool/configuration | B3 novel, 300,278 B | B4 full, 3,287,040 B | B3 versions full, 5,847,040 B | enwik8, 3,000,000 B |
|---|---:|---:|---:|---:|
| PAQ8GEN level 4 | 41,993 / 47.962 / 17.460 | 7,450 / 562.100 / 190.303 | 48,166 / 868.924 / 346.870 | 673,285 / 313.100 / 158.850 |
| LPAQ8 level 6 | 44,472 / 1.326 / 0.580 | 10,194 / 6.646 / 3.224 | 57,337 / 9.811 / 5.534 | 663,447 / 9.952 / 4.946 |
| LPAQ8-WIKI level 6 | 44,341 / 0.719 / 0.349 | 10,445 / 5.137 / 2.664 | 58,071 / 10.209 / 5.224 | 656,971 / 5.898 / 3.529 |
| PAQ8PXD slow level 4 | 35,733 / 215.855 / 71.420 | timed out at 900.235 wall s, 309.884 CPU s | full run cancelled; bounded slice used | bounded slice used |
| EMMA | unavailable | unavailable | unavailable | unavailable |

PAQ8PXD's B4 timeout left a partial archive; its partial byte count is deliberately **not** a compression result. The full-file batch was stopped after showing that the large-input runs were too slow for efficient ablation; common bounded slices are used below. This is within the assignment's small-slice allowance, and the table does not silently mix full and sliced input sizes.

LPAQ8-WIKI changes archive size relative to ordinary LPAQ8 by **-131 B** on novel code/JSON, **+251 B** on B4, **+734 B** on versioned source and **-6,476 B** on enwik8. It is not a uniformly better setting for structured data. PAQ8GEN improves substantially on LPAQ8 for highly repeated source/JSON TARs but loses to it on this enwik8 prefix. More specialized line contexts do not guarantee better natural-language compression.

### PAQ8GEN line subsystem ablation

| Configuration | B3 novel bytes | Delta | Wall s / CPU s | B4 JSONL slice bytes | Delta | Wall s / CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Complete ensemble | 41,993 | unchanged reference | 47.962 / 17.460 | 451 | unchanged reference | 88.692 / 50.377 |
| Line expert and its selector sets removed | 43,391 | +1,398 | 19.044 / 10.041 | 529 | +78 | 70.183 / 35.439 |

This is a real source-code benefit from a genomic branch's line machinery, but HCM2 already owns some of its simplest above-byte/column contexts. The measured 1,398-byte and 78-byte effects are **not** transferable expected gains for HALO. The entire line subsystem includes line hashing, line types, modulo-three contexts, above-byte matches and its selectors; this experiment does not isolate any one of them.

The reconstructed B3 novel and B4 slice matched their original SHA-256 for PAQ8GEN baseline and no-line runs, ordinary LPAQ8 and WIKI LPAQ8. Detailed reconstruction results are in `/tmp/cleanroom-ReadPaqText/reconstructed/checks.jsonl`. Initial pre-portability-fix LPAQ attempts crashed with empty outputs and are retained in the raw log for audit, but excluded from all tables above; the reported LPAQ runs use the repaired 64-bit executables.

### Common bounded slices for slow-tool comparison

Each cell remains **bytes / wall s / CPU s**; input bytes are identical across tools in a column.

| Tool | First 1,000,000 B of B3 versions TAR | First 300,000 B of enwik8 |
|---|---:|---:|
| PAQ8PXD slow level 4 | 38,104 / 358.801 / 207.836 | 64,873 / 116.962 / 73.890 |
| PAQ8GEN level 4 | 44,282 / 71.776 / 49.919 | 72,147 / 20.242 / 14.161 |
| LPAQ8 level 6 | 48,258 / 1.672 / 0.908 | 73,163 / 0.618 / 0.388 |
| LPAQ8-WIKI level 6 | 48,234 / 1.924 / 0.966 | 73,103 / 0.719 / 0.400 |

The B3 slice SHA-256 is `17d4b49033c3f124e17003dacf6bb42cca6eceb68b0476224e3705e4b682c35b`; the enwik8 slice SHA-256 is `11f09c9fa72b74b4fd0c8c1596a3d84d122574db23280b29acd1ded1d8400c2b`. PAQ8PXD beats the other measured tools on both of these slices, at a substantial computational cost. No HCM2 gain is inferred simply by subtracting scores from different input lengths.

### Common B4 JSONL slice comparison

| Tool | Bytes for first 1,000,000 B | Wall s | CPU s |
|---|---:|---:|---:|
| PAQ8PXD slow level 4 | 859 | 213.551 | 123.415 |
| PAQ8GEN level 4 | 451 | 88.692 | 50.377 |
| LPAQ8 level 6 | 1,301 | 1.023 | 0.676 |
| LPAQ8-WIKI level 6 | 1,338 | 2.123 | 0.813 |

The very small archives make container/dictionary overhead a large fraction of the result. PAQ8GEN is 408 bytes smaller than PAQ8PXD here, despite losing by 6,260 bytes on novel code/JSON. This slice strongly rewards exact repetition and simple geometry, not necessarily richer semantics.

## 9. Key PAQ8PXD ABLATION TABLE

“Delta” is bytes **added** when removing the component; positive means the complete ensemble compressed better. Both input and compression level/thread setting stay unchanged. Wall/CPU times are seconds, one run each.

| Removed/disabled component | B3 novel bytes | Delta B | Wall s / CPU s | B4 JSONL slice bytes | Delta B | Wall s / CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Nothing: reference ensemble | 35,733 | 0 | 215.855 / 71.420 | 859 | 0 | 213.551 / 123.415 |
| Word subsystem | 36,754 | +1,021 | 93.295 / 50.697 | 859 | 0 | 167.767 / 92.814 |
| Multilingual text/sentence subsystem | 36,020 | +287 | 99.841 / 54.455 | 864 | +5 | 173.595 / 96.949 |
| XML subsystem | 35,737 | +4 | 130.426 / 68.146 | 859 | 0 | 190.677 / 112.638 |
| Record subsystem | 35,750 | +17 | 115.102 / 60.406 | 867 | +8 | 163.787 / 98.116 |
| Nesting/punctuation subsystem | 35,803 | +70 | 116.260 / 65.291 | 864 | +5 | 162.434 / 107.246 |
| Only collapsed-class probability outputs zeroed | 35,970 | +237 | 122.327 / 68.299 | 859 | 0 | 161.771 / 110.928 |
| Frequent-word dictionary entries pruned, huge `-q` | 35,856 | +123 | 152.689 / 92.594 | 930 | +71 | 365.873 / 268.541 |

Interpretation grounded in this table:

* **Words matter on novel code/JSON**: deleting the broad word subsystem costs 1,021 bytes (2.857% of the reference archive), but none on this extremely repetitive JSONL slice. This does not establish that any particular missing HCM2 context accounts for all of that benefit.
* **The small collapsed-class experiment has a clear source-code signal**: 237 bytes (0.663%) from only seven category-history contexts, with no change in model state or mixer dimensions. It provides a much cleaner engineering target than rebuilding a complete natural-language subsystem.
* **The language/sentence model's 287-byte source effect is real but not evidence for stemming alone**. That subsystem also contains number, line, case, punctuation and topic contexts. Its B4 effect is only five bytes.
* **XML, record and nesting are not the principal source/JSON win** in this ensemble: source losses are four, 17 and 70 bytes respectively. Five/eight-byte slice differences should not be presented as large gains merely because the compressed denominator is small.
* **Dictionary pruning modestly worsens source size and noticeably worsens this tiny JSONL archive**. It also increases CPU time from 71.420 to 92.594 seconds on source and from 123.415 to 268.541 seconds on the JSONL slice. Successful word replacement reduces work presented to the bitwise model; dictionary preprocessing is not necessarily a net speed penalty.
* Do not sum these ablation deltas: the components overlap and interact through shared side-state, selectors, hashes and learned weights. The class ablation is contained within the word subsystem, and the dictionary choice changes the effective byte sequence.

The source-code baseline was measured under heavier scheduling contention than several ablation runs; compare child CPU seconds rather than claiming wall-time speedups from 215.855 to 93.295 seconds as pure model cost. Even CPU-time differences include changed mixer/input count and different transformed-byte work.

PAQ8PXD baseline reconstructions on B3 novel and the B4 slice, plus the source collapsed-class-output ablation, matched the original SHA-256. Other PXD subsystem ablation archives were compressed successfully but were not individually reconstructed; their deterministic model changes were symmetric by construction, not independently losslessness-tested in every configuration.

### Supplementary XML-rich text ablations

The first 300,000 bytes of enwik8 use the identical prefix as the bounded tool comparison above.

| PAQ8PXD configuration | Bytes | Delta B | Wall s | CPU s |
|---|---:|---:|---:|---:|
| Reference | 64,873 | 0 | 116.962 | 73.890 |
| XML subsystem removed | 64,952 | +79 | 89.291 | 72.170 |
| Multilingual text/sentence subsystem removed | 65,360 | +487 | 68.602 | 60.328 |
| Word subsystem removed | 65,636 | +763 | 65.323 | 56.819 |

Even on this XML-containing prefix, word/text machinery contributes more than the specialized XML expert. XML's 79-byte effect is genuine in this run but cannot be extrapolated to arbitrary HTML, heavily nested schema documents or larger prefixes. The larger text/sentence effect still does not isolate linguistic stemming from its many nonlinguistic contexts. These supplementary ablation archives were not separately reconstructed.

## 10. Ranked HALO targets: missing mechanism, estimated gain and difficulty

```text
Source/code priority                     Repetitive JSONL priority
collapsed class runs                     line/record geometry and compact tokens
        |                                             |
sparse/keyed word associations           semantic XML/grammar: little evidence
        |
multi-line continuation geometry

Unchanged: HCM2's state estimator, 3-channel contexts, per-context runs,
           word bi/trigrams, split identifiers, JSON key history, mixers/APMs.
```

**Estimate policy.** No HALO implementation was built or benchmarked in this assignment. The numeric ranges below are **[estimate] planning hypotheses**, relative to a HALO compressed novel-code archive, deliberately reduced from or near the observed subsystem sensitivities because HCM2 already overlaps much of the machinery. They are not measured confidence intervals, proven upper bounds or additive promises; any change can regress. Where JSON transfer is unquantifiable, that is stated instead of inventing a percent.

| Rank | What HCM2 lacks or has only partially | Expected gain [estimate] | Ablation grounding | Difficulty and original implementation direction |
|---|---|---|---|---|
| 1 | Run-collapsed, long character-category history | **0–0.7% on novel code; no gain demonstrated on this JSONL slice** | Narrow output-only removal costs 237 B / 0.663% on novel code, 0 B on JSONL | **Low.** Keep a compact category-run history; introduce the short and long history contexts plus literal/category hybrids using HCM2's own maps. Preserve literal punctuation; collapse only the letter/digit categories. No lexical tables or dependencies. |
| 2 | More distant sparse word context and key-to-word indirect association | **0–1% on novel code; JSON benefit unproven here** | Entire word subsystem costs 1,021 B / 2.857% on novel code, 0 B on JSONL; much of that subsystem already overlaps HCM2 | **Medium.** Extend completed-token history beyond the existing two predecessors; keep a bounded association from completed token to recent `:`/`=` key. Test these separately instead of importing all word-model contexts. |
| 3 | Multiple previous-line geometry and a continuation flag for a still-matching previous-line prefix | **0–1% on novel code; potentially useful but not numerically transferable to JSON** | PAQ8GEN line removal costs 1,398 B on novel code and 78 B on JSONL; HCM2 already has the basic above-byte contexts | **Low to medium.** Track another two newline boundaries and prefix-match length; condition on agreement above and actual prior-line length. Do not blindly import genomic modulo-three typing. |
| 4 | Dynamic token dictionary synchronized with semantic contexts | **0–0.4% on novel code; JSON end-to-end gain unquantified** | PXD huge-threshold pruning costs 123 B / 0.344% on code and 71 B on the 859-B JSONL archive; it more than doubles JSONL CPU work | **High.** Reversible two-pass dynamic token collection, transmitted dictionary, escapes/case handling and online decoded-token state. Must include dictionary cost and a break-even decision. This is a potential speed/ratio tool, not a reason to add an external dictionary. |
| 5 | Selected punctuation/number/segment features from the larger text expert | **0–0.8% on novel code; little JSON evidence** | Broad text removal costs 287 B / 0.803% on code and 5 B on JSONL; it also costs 487 B on the XML-containing prefix | **Medium for a few mechanical features; high for full language machinery.** Start with segment-first token, explicit prior numeric value/length and case/punctuation distances. There is no isolated evidence here for rebuilding three language stemmers, grammatical roles or exception dictionaries. |
| 6 | Diversity from a cheap signed bracket/punctuation recurrence summary | **0–0.2% on novel code; tiny JSON effect** | Nest removal costs 70 B / 0.196% on novel code and 5 B on JSONL | **Low**, but low priority because HCM2 already has a better explicit bracket/string representation. A recurrence hash may complement rather than replace that representation. |
| 7 | Learned fixed record stride and padding transition geometry | **0–0.05% on novel code; small absolute JSON effect** | Record removal costs only 17 B on code and 8 B on JSONL | **Medium.** Candidate-stride confidence plus bounded same-column contexts; defer unless another fixed-record corpus justifies the complexity. Current evidence does not support making this a major source/JSON subsystem. |
| 8 | Tag/attribute-aware XML history | **0–0.02% on novel code; approximately 0–0.2% on similar XML-rich text; not a JSON model** | XML removal costs 4 B on code, 0 B on JSONL, 79 B on the XML-containing 64,873-B reference | **Medium.** Small deterministic parser and recent-tag cache. Useful as an XML-specific option, not the primary route to winning code/JSON. No standards-complete validating XML parser is needed for probabilistic contexts. |

The high-value negative conclusion is as important as the positive one: **do not port a giant language model suite merely because it exists in a stronger compressor.** In this evidence set the cleanest cheap source-code feature is category-run history; rich word context is useful, but its novel part must be separated from what HALO already owns. For the highly repeated JSONL slice, adding most of the heavyweight semantic experts does nothing or only a few bytes, while compact tokens and line geometry have clearer absolute effects.

### Things explicitly not missing

HCM2 already has folded word-prefix/bigram/trigram contexts, sparse byte contexts, immediate-prior-line columns, a first token of the line, indentation, double-quote/escape state, bracket depth/top opener, JSON key/value-prefix context, camel/snake identifier segments, number-format shape, multiple match lengths, per-context last-byte runs, gated context-selected mixers and several APM refinements. Recreating those under PAQ terminology is duplicate work. Its mixer bank already selects on partial-byte prefix, previous byte/bit position, recent classes, match evidence and a combined byte-prefix selector. This study does not establish that adding all of PXD's word/language-specific selector sets would pay for itself.

A full JSON object-path/schema model or Markdown fence/parser expert was **not** found in these references. Such a HALO design could be researched independently, but attributing it to these sources or attaching these ablation gains to it would be false.

## 11. Evidence limits and hand-off

* All listed archive sizes and times were measured here. The raw record keeps failed early LPAQ portability attempts and the PXD full-B4 timeout; tables exclude failed/partial outputs.
* Only the explicitly named reconstruction checks were exercised. Full-file LPAQ/GEN outputs and every model-removal configuration were not all independently decoded.
* One shared-host run per configuration cannot resolve tiny size effects into generalization claims or produce stable wall-clock speedups. Byte counts are deterministic for these fixed configurations; timings are contention-sensitive.
* The B4 ablation slice is JSONL-only and extremely repetitive. No isolated Markdown compression claim is justified, even though full B4 contains Markdown.
* Word/text removals alter multiple features and selector sets. Stemmer-specific gain, individual sparse-word gain, XML content-type gain and record-stride-only gain were not isolated.
* The WIKI build is a coupled configuration, not a dictionary or stemming ablation.
* EMMA is the unresolved external prerequisite: no usable native executable; forum HTTP 403, distribution HTTP 406, Windows-only mirror, no Wine runtime. No closed binary was decompiled or disassembled.
* Deliverable: `local://cleanroom-paq-text-structured.md`. Reproduction artifacts: `/tmp/cleanroom-ReadPaqText/measure.py`, `runs/measurements.jsonl`, per-run logs and `reconstructed/checks.jsonl`. GPL sources and local instrumentation remain outside HALO. No HALO build/test/lint/formatter was run and no HALO file was edited.
