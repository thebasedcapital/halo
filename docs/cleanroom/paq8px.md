# paq8px: clean-room mechanism specification for HALO

```text
bytes / nested container members
       |
       v
format scan -> reversible transform -> typed blocks + block metadata
                                      |                  |
                                      v                  v
                               content predictor   block predictor
                                      |
     +--------------------------------+--------------------------------+
     | normal | match | sparse | indirect | words/lines | text | DMC ... |
     +--------------------------------+--------------------------------+
                                      | probability-derived features
                                      v
                         3-layer, context-selected mixer
                          | first -> middle -> final |
                          +------ difference skip ---+
                                      |
                           slow APM / fast APM1 branches
                                      |
                            two high-precision post maps
                                      |
                              binary arithmetic coder
```

## Scope and provenance

This is an algorithm/mechanism specification, not a compatible implementation or a transcription of GPL source. The implementer does not need to read the inspected code. No source, lexical dictionaries, opcode tables, probability tables, or state-transition tables are reproduced here. Math describes independently implementable operations; constants are observations of the inspected version. In particular, hand-tuned classifiers and language lexicons are identified rather than silently presented as universally derivable algorithms.

Inspected upstream: <https://github.com/hxim/paq8px>, commit `c84f576fc2c522194cd320743708652a154daf6b`, v217. Existing checkout `/tmp/cmprobe/paq8px` was copied to `/tmp/cleanroom-ReadPaq8px/paq8px`. All GPL modifications, builds, test archives, and measurement scripts are confined to that workspace. Nothing was written under the HALO repository. HALO's `native/halo_cm2.cpp` was read as the comparison implementation.

The baseline is Release, native CPU enabled, assertions disabled, bundled zlib enabled, GCC 16.2.1, `-O3`, floating-point contraction disabled, no fast math, upstream IPO enabled. The active CPU/SIMD choice and program-reported allocation are retained in individual run logs. Measurements are end-to-end archive bytes, not arithmetic payload alone. No optional text dictionaries, pretrained weights, or training flags are used. `-8` **does not enable LSTM**; `-8L` does.

### Reading this specification

- `b` is the next bit position, 0 = MSB and 7 = LSB.
- `c0` is the current byte's already-known prefix with a leading 1; it starts at 1.
- `c1,c2,...` are previous complete bytes, newest first; `c4` in implementation terminology is the packed last four bytes, newest in the low byte.
- `H(tuple)` means a deterministic, domain-separated hash. Independent implementations should choose their own well-tested integer hash. Hash bit widths and context contents matter; reproducing the upstream multiplication constants does not provide a useful clean-room advantage.
- `S(p)` is approximately `256 ln(p/(4096-p))`, clamped to [-2047,2047]. `Q(z)` is its logistic inverse on the 12-bit probability scale. Tables can be generated from these functions, or an independent deterministic fixed-point approximation. Do not import upstream tables.
- Integer shifts in the fixed-point formulas round downward; saturation is stated when used.

## 1. Architecture, segmentation, and update order

### 1.1 Segmentation and reversible preprocessing

The compressor first detects special formats, then partitions remaining generic spans into text and binary. Detection is content-based, not filename-extension-based. Special-format recognizers cover executables, images, audio, archives, encoded/compressed streams, and related wrappers. These have specialized ensembles outside the text/code/JSON emphasis of this report. JSON is **not** recognized by a dedicated JSON grammar model in this version: it normally enters the text ensemble. Source code also normally enters text; embedded binary or mistaken executable patterns can select another path.

Text recognition uses strict UTF-8 validation, additionally rejecting ASCII control bytes except TAB/CR/LF and rejecting DEL. One exception allows a NUL immediately after a printable ASCII byte, to handle zero-terminated strings. Track an integer invalidity score: a valid completed character multiplies it by 255/256 with truncation; an invalid sequence does the same decay and adds 256, then resets the UTF-8 automaton. At score >= 8*256, terminate/reset the candidate. The last position with score zero is the clean text endpoint. A text fragment embedded in binary must have at least 1024 clean bytes; a smaller trailing/error-containing candidate can qualify at 128 bytes. A span that is entirely valid text may be accepted regardless of length. CRLF-only text has a distinct type and a reversible EOL transform; LF-only/mixed-EOL text remains the ordinary text type.

TAR has a reversible container transform: collect member headers, model them as `TARHDR`, recursively segment each member's data, and reconstruct checksums/padding during inverse transformation. Header blocks set RecordModel's period to 512. It is important that this is a container-layer benefit, not evidence of a better text predictor. The B4 experiment uses an exact prefix of a TAR and therefore can have different detection outcomes from the complete archive; consult its retained segmentation logs rather than assuming that the whole prefix is transformed as one complete TAR.

Each block carries type, size, and optional format information. Metadata itself is compressed by a separate predictor, not the content model. The block predictor uses five ContextMap2 contexts (four bit-history features plus two byte-history features each), three mixer selectors (previous type/history, parsing state/bit position, prefix), and its own ensemble. Text and generic content predictors share model instances/history but use distinct mixers and distinct final calibration tables. This makes model preservation across type changes significant.

`-forcebinary` bypasses detection and uses one generic block; `-forcetext` bypasses detection and uses one text block. Neither is a clean single-component ablation: each changes segmentation, model selection, calibration, and possible transforms together.

### 1.2 Per-bit timing

A prediction is made before consuming the target bit. The content ensemble runs NormalModel first (so its hashes/order exist), MatchModel next, then optional LSTM and the other models. After mixing, SSE refines the probability and the arithmetic coder codes one bit. Only then advance `c0`, bit position, byte history, miss history, and loss. Registered predictors update their previously selected cells after this shared advance. At byte boundaries the completed byte is available to run histories and parsers. Do not train on a target bit before predicting it.

At level `l`, the basic memory unit is `M=65536*2^l` bytes; at -8, M=16 MiB. History storage is `min(8M,256 MiB)` in the inspected implementation. Most model sizes are based on M, but some important maps are fixed-size. An independent HALO adaptation should budget by actual corpus size instead of adopting all of -8's multi-gigabyte allocation.

## 2. Shared probability machinery

### 2.1 AdaptiveMap / StateMap

Each cell occupies 32 bits: high 22 bits are a probability P, low 10 bits an update count n. Its 12-bit output is P>>10. With target bit y:

`P <- P + floor((y*2^22-P)*floor(2^30/(n+2))/2^30)`

`n <- min(n+1,limit)`.

Generic maps start at P=2^21,n=0. StateMapPair, used by NormalModel's direct low orders, starts at half probability with count 5 and keeps a slow and a fast copy: limits 1023/16 for order 0 and 1023/32 for order 1. Bit-history StateMaps initialize to `(3*n1+1)/(3*n0+3*n1+2)` using the history state's represented counts, rather than waiting to learn from 1/2. Mature-trend states receive special priors described below. StateMap has a separate probability cell for each **feature position** and history state; two context models sharing the same history-state byte do not necessarily share the same adaptive calibration.

Cost: four bytes per context/state cell, one reciprocal-table multiply/update per used cell per bit. Limits determine effective memory, not allocation.

### 2.2 The 256-state history automaton: generation versus tuning

State zero is empty. States 1..30 distinguish all possible bit histories of lengths 1..4. Beyond that the representation stores a pair of discounted counts, and for short mixed histories also distinguishes the most recent bit. The allowed domain is symmetric: let a=max(n0,n1), d=min(n0,n1). The classical PAQ generator admits a < [42,41,13,6,5][d] for d=0..4. For total count <=4 allocate the binomial number of sequence states; for larger totals allocate two states when both counts are nonzero and total<16, otherwise one. Enumerate by total count and then by n1 to produce state IDs. This construction yields the familiar compact state space rather than a 16x16 Cartesian count grid.

The historical construction updates the observed count, discounts the opposite count logarithmically once it exceeds 2, then reduces an unrepresentable pair approximately proportionally until it lies in the domain. A published generator is available in the older PAQ8L distribution: <https://github.com/JohannesBuchner/paq/blob/master/paq8l/paq8l.cpp>. Its opposite-count discount uses the integer logarithm (roughly 16*log2(count)) divided by 6, minus 1. This citation explains the origin; it is **not a claim that unmodified PAQ8L generation recreates v217**.

The inspected v217 does **not** generate its transition/group/priority tables at runtime or ship a corresponding generator. It ships a tuned fixed table. In particular the strong-trend portion has hand-adjusted fallback transitions; state IDs 145/146 are explicitly treated as unused by the group/priority tuning, and 253..255 restart. Exact byte-for-byte regeneration of those tuned choices is not claimed here. Reproducing a long table would violate the clean-room rule and would be the wrong route for a new MIT design. Recreate the above count/short-sequence mechanism and tune an independently generated table, not the GPL table.

One exact and easily missed runtime rule: when a proposed transition reaches a state >=205 and advances by at least four state IDs, accept it with probability 1/2, otherwise retain the old state. This probability is **constant**, not a progressively smaller Morris-counter probability. For state groups 205..252, the StateMap prior heuristically assigns the dominant count `29+2^k`, k=floor((state-205)/4), then applies the three-times-count plus one smoothing. Those exponential priors are not literal expected numbers of identical bits needed to traverse the automaton. Initial count for these priors is `min((smoothed_n0+smoothed_n1)>>3,1023)`; ordinary states begin with count zero.

There are also tuned 32-way history group and eviction-priority mappings. Their roles are (1) coarsening history confidence for byte-history prediction and (2) retaining valuable hash entries. They are **not extra probabilities**. A clean independent design can generate a grouping from sign, uncertainty, count magnitude, and short-sequence identity and a priority from represented evidence, rather than importing these hand-tuned tables. This is a design substitution, not an assertion of v217 equivalence.

Randomness is deterministic and encoder/decoder synchronized. The generator starts at zero; each use replaces a 64-bit state r by `(r+1)*0x9e3779b97f4a7c15 mod 2^64` and returns the requested high bits. Independent implementations may choose their own deterministic generator provided its call schedule is identical in encoder and decoder.

### 2.3 ContextMap2: compressed histories with seven possible features

A table is divided into nominal 64-byte buckets. Actual packed storage is seven entries of 9 bytes = 63 bytes: a 16-bit fingerprint and seven bytes of history per entry. Hash index and checksum come from different portions of the context hash. Entries are move-to-front. Protect the two newest entries; on a full bucket compare older entries' evidence priorities, probabilistically widening the eviction candidate set from the oldest toward newer entries using thresholds 1,4,8,16 on consecutive 6-bit random fields. Indirect-history buckets without evidence priority use oldest-entry replacement. This is a recency/evidence compromise, not plain lowest-count or plain LRU eviction.

The byte's bit tree is split after 0, 2, and 5 known bits. Root slot stores the first three history-state bytes (bits 0/1), a saturating run length 1..255, and the last three **distinct** bytes. The next two slots each store seven state bytes for three levels of the prefix tree. Thus an established byte context requires three hash lookups per byte, not one lookup per bit. Prefixes share entries within the small tree.

On completing a byte equal to the newest distinct byte, increment run count to 255. Otherwise shift the three distinct-byte candidates and reset run count to one. During the first three context occurrences, defer allocating the later tree slots: reconstruct their bit states in temporary storage from known recent bytes. When enough observations arrive, replay those bytes into the permanent later slots, respecting the relevant 2-bit/5-bit prefix. This avoids polluting memory with deep nodes for single-use contexts, while still producing predictions during the deferred phase.

Every CM2 context supplies four base features (zero if the history is empty). Let p be its 12-bit StateMap output, z=S(p)*scale/256, and uncertain=(n0>0 and n1>0):

1. z, divided by two again for a history with only one observation.
2. `(p-2048)*scale/512`.
3. z only when one represented bit count is zero, else zero.
4. `[p*I(n0=0) - (4095-p)*I(n1=0)]*scale/1024`.

Default scale is 64; TextModel/WordModel use 74 in text blocks. The base StateMap count limit is 511, with 256 state values separately calibrated per context position. `order` is the number of nonempty context histories, not necessarily the longest matching n-gram.

Optional run feature: if the newest byte's prefix matches c0, a StateMap uses `(runCount, prefix-stage, whether last two distinct bytes differ, predicted next bit)`. Prefix-stage is 0 at bit0,1 at bit1,2 at bits2..4,3 at bits5..7. Output S(p) is shifted by 1+uncertainty. If only the second byte candidate matches, use the bit-history uncertainty and its predicted bit, shifting by 2+whether candidates two/three differ. Otherwise append zero. The run map has 4096 contexts per model-context position, limit127. Its initial odds compare a small opposite count (1+uncertainty) with `(runCount+1)*12`, swapping by predicted bit, and start with saturated adaptation count.

Optional byte-history features: take the next bit of each of the last three distinct bytes. Pack a four-bit history symbol that records whether zero,one,two,or three observations are available (a leading marker plus the available bit pattern). Then query two adaptive maps:

- `(uncertainty, historySymbol, bitPosition)`: 256 entries per feature position.
- `(32-way stateGroup, historySymbol, bitPosition)`: 4096 entries per position.

Each emits S(p)/4. Both limits are511, initially half probability/count0. These features can learn alternating/distinct follower patterns that a single last-byte run predictor misses. CM2 adds 4,5,6,or7 mixer inputs per context depending on enabled run/byte-history flags. The direct per-context StateMaps occupy `(256+4096+256+4096)*4 = 34,816` bytes at full configuration, in addition to the hash table and context bookkeeping.

Cost: O(number of configured contexts) work per bit, approximately three table accesses per established byte/context, and up to four adaptive map updates per bit/context. Features are reused across mixer selectors, not recomputed per neuron.

### 2.4 Other map forms and recurrent indirect context

- **Classic ContextMap**, still used by RecordModel: same 0/2/5 split and compact hash entries, but only one last byte plus run statistics, no two CM2 byte-history features. Limit1023 StateMap; four bit-history features plus one direct signed logarithmic run feature = five inputs. New-context deeper updates are deferred until a repeated observation can seed them.
- **StationaryMap**: direct table of (n0,n1) 16-bit counts per context and bit-tree node. Probability `(2*n1+1)/(2*(n0+n1)+2)`. Increment the observed count; if either overflows16 bits, halve both. Emit scaled logit, linear p-1/2, and a deterministic-history-only logit. Storage is `4*2^contextBits*(2^inputBits-1)` bytes.
- **LargeStationaryMap**: hashed stationary probability/count cells, seven fingerprinted entries per bucket, 42 bytes/bucket. Uses the AdaptiveMap update with limit1023; zero storage is XOR-coded to mean half probability. Emits logit, linear p-1/2, and deterministic-history confidence inferred from probability and count. Three inputs.
- **SmallStationaryContextMap**: 16-bit probability, initially32767. Update `P += (y*65536-P+2^(rate-1))>>rate`; emit scaled logit and linear probability. Two inputs. Direct bit-tree layout as above.
- **IndirectMap**: one byte history state per direct bit-tree node, updated by the finite-state automaton, calibrated through its own 256-cell StateMap, then emits logit and linear probability. Two inputs. Its constructor's apparent limit argument is not used to change the inspected internal StateMap's1023 limit.
- **IndirectContext**: a table of small shift registers, selected by a previous context. First append the observed symbol/bit to the **previously selected** register; then select the register for the next context. Keep the last contextBits bits, optionally retaining a leading occupancy marker when contextBits is smaller than the storage type. This produces the sequence of outcomes after past occurrences of a context, not merely the sequence of immediately preceding source symbols.
- **LargeIndirectContext**: the same follower-history concept using a fingerprinted hash table when direct indexing is too large. The stored payload is a short sequence of follower bytes; it is subsequently part of another probabilistic context, not itself a final predicted probability.
- **ResidualMap**, used on generic/binary paths: maintain a 256-bin residual histogram for each predictor/context, represented as 16-bit cumulative counts. Residual index is `(192+actualByte-prediction) mod256`. For a partial target prefix, sum counts in the two compatible residual half-intervals to obtain the next-bit probability with additive smoothing. Two scaled inputs. Increment all cumulative entries at/above the residual and halve the whole cumulative vector at total65535. This is a learned error distribution around a numeric byte predictor, not a point estimate directly fed as a bit.

## 3. Content model inventory and exact structural parameters

### 3.1 NormalModel

Nine byte contexts: orders1,2,3,4,5,6,8,11,14. Rolling hashes include a normalized block-type identity; TEXT/TEXT_EOL are normalized with generic data for these byte hashes. Image plane and some audio types have special normalization outside this report. Each order uses CM2 run+byte-history features (63 inputs). Direct order0 and order1 each supply slow/fast probability and logit features (8 more inputs). Total71.

At a byte boundary update all order hashes longest-first from the preceding order hash, current byte, order number and normalized type. Query context histories; published order is `max(0, nonemptyCount-2)`, capped naturally at7. Memory at -8: CM2 nominal512 MiB; direct maps have255 and255*256 contexts, two four-byte cells each.

Seven mixer selectors are specified in section4. HALO already has high-order byte contexts; the transferable difference is the richer follower/bit-history feature bank and the slow/fast low-order pair, not simply adding order14.

### 3.2 MatchModel

Maintain at most four active candidates. At each byte boundary, seek histories of lengths9,7,5 in that order, using the NormalModel rolling hashes. Each hash slot stores recent source positions; verify actual bytes before registering a candidate, deduplicate by position, and fill only unused candidate slots. A new candidate's length is rebased to `matchedLength-5+1`; saturation is65535. Ranking prefers an active exact match, then a mismatch/delta candidate, then longer evidence, then recency.

A mismatch of a bit backs up the candidate's old position/length and enters delta mode for the remaining bits of that byte. After that byte, retain a pre-recovery candidate and test whether the sequence resumes one byte past the substitution. If it does, restore the old length/position and remain in recovery mode until three bytes establish stability. A further mismatch during recovery discards the backup. This specifically targets one-byte substitutions; it is not an arbitrary edit-distance search.

Inputs (24 total): two signed confidence functions of length (linear capped32 and integer-log capped65535), three StateMaps supplying two features each, two CM2 contexts with run features (10), one LargeStationaryMap (3), and one recurrent StationaryMap (3). The three StateMaps key respectively on:

- compressed match length (28 bins), predicted bit, bit position;
- expected byte, bit position, previous byte;
- in delta mode, expected byte and current partial prefix.

For length>16, dense length is `12+(min(length-1,63)>>2)`; for1..16 it is length-1. Match-mode classes distinguish no match, delta, pre-recovery, recovery and four length bins (`min(length>>2,3)`), then include expected-bit and disagreement among active candidates to make a 20-way selector. The direct recurrent map retains six outcomes per `(matchMode,bitPosition)`; its context includes the occupancy marker and the mode/bit fields. The large stationary context includes expected byte,prefix,last3bytes,mode. Two bytewise CM2 contexts combine expected/recent byte,previous byte,and the8-way coarse match mode.

Main memory: position table gets M/4 entries (not bytes), CM2 gets M, plus a fixed2^20-bucket stationary table (42 MiB), three StateMaps of448,524288,65536 entries, and the recurrent map. Candidates are constant-size. Search costs up to three hash probes plus bounded backward comparisons per byte, and O(4) candidate work per bit.

HALO already has multiple candidates, verified matches, substitution tolerance and a predicted-byte calibration. Do not describe all approximate matching as missing there.

### 3.3 SparseMatchModel

Four match searches, tried in a move-to-front order:

| ignored newest bytes | stride | required sample count | bit mask |
|---:|---:|---:|---:|
|0|1|5|0xDF|
|1|1|4|0xFF|
|0|2|4|0xDF|
|0|1|5|0x0F|

Ignore-case matching via0xDF and low-nibble matching are approximate **search keys**; the predicted byte is still a complete stored byte. Hash each sampled history, verify the masked history, rebase length so1 means just-accepted, and continue until a required masked bit fails. Only predict after one subsequent byte confirms the match. Maximum length65535; position table is M bytes.

Emit three signed confidence terms plus one hashed stationary map and three direct stationary maps =15 inputs. The latter model expected-byte/recent-byte, prefix residuals, recent outcome history, and recent byte history. Two selectors use search-configuration ID plus bit position/length, and search ID plus log length plus expected-prefix mismatch. This is the most obvious missing **class** of match search in the inspected HCM2: byte-mask/stride tolerance is different from substitution recovery after an exact search.

### 3.4 SparseModel and SparseBitModel

SparseModel text path uses exactly three CM2 contexts with all seven features: newest+third byte, newest+fourth byte, and second byte alone. Binary path expands to31 contexts: single bytes at lags3..8, adjacent pairs at lags2..9, gap-two pairs, combinations of lags1/3/5 and2/4/6, remote pairs1/6 and3/6, pairs1/5 and4/8, plus a history of four-byte-lag equality and zero flags. Text has no mixer selector; generic has one1024-way selector combining block position modulo4 with eight recent equality/zero flags. Allocation4M nominal. HALO has two sparse byte contexts but not this breadth or the statistical features.

SparseBitModel uses six fixed selected-bit masks of the previous four bytes on text: `00f0f0ff`, `dfdfdfe0`, `ffc0ffc0`, `e0ffffe0`, `00e0e0e0`, `e0e0e0e0` (hex). These are small algorithm parameters, not a copied probability table. Generic adds masks selecting high5bits of two/three/four recent bytes and the low nibble of four bytes. Four CM2 base features per context, no run/history extras, hence24 text inputs /40 generic inputs. AllocationM/4 nominal. No mixer selectors.

### 3.5 IndirectModel and ChartModel

IndirectModel: direct histories after the last1byte, last2bytes, top5bits of last3bytes, top4bits of last4bytes, and lowercase last2bytes. Store four follower bytes for one-byte and lowercase-two-byte keys, two follower bytes for the other direct keys. Additional hashed follower histories use exact last3bytes, lowercase last3bytes, and last4bytes. Update a key's history when its following byte arrives, not when the key itself arrives. Generate21 text contexts /27 binary contexts, each with four CM2 features plus run feature:105/135 inputs (some upstream comments give stale counts). Text combines newest byte with several prefixes of its follower history, two-byte contexts with one/two followers, nibble-class contexts with followers, lowercase follower prefixes1..4, and the large-context followers alone or joined to short recent-byte prefixes. Allocation2M nominal plus direct arrays and a fixed large indirect table. No selectors.

ChartModel is a tiny content-addressed memory preceding CM2. For text, categorize each byte into lowercase,uppercase,digit,space/NUL,control,punctuation-low,punctuation-high,non-ASCII. Maintain an8-slot chart; choose the slot by the middle byte's class in the last-three-byte context and replace it with the current last-three bytes. From **each** slot generate three contexts: stored triple, current class triple+stored low two bytes, and current newest class+stored outer bytes. Add two follower-history contexts (one-byte and two-byte keys) =26 CM2 contexts and104 base inputs. Binary uses three selected3-bit planes,24 slots, and additional sparse indirect contexts:87 CM2 contexts,348 inputs. CM2 allocation4M nominal. No selectors. This is a higher-order indirect/chart mechanism absent from HCM2's short follower arrays.

### 3.6 CharGroupModel

Map digits to a single category, uppercase to another, lowercase to another, all non-ASCII to128; preserve other bytes. Collapse repeated digit/uppercase/lowercase categories, but not arbitrary repeated punctuation. Retain12 collapsed categories. Seven CM2 contexts cover last12/8/6/4/2 groups, last7groups+last2raw bytes, last5groups+last3raw bytes. Domain-separate collapsed versus non-collapsed current updates. Seven features per context =49 inputs, allocationM/2 nominal, no selectors. It captures syntax shape across identifiers of differing lengths; HCM2's finite recent class mask does not collapse variable-length runs.

### 3.7 WordModel, including its LineModel

Two independent parser states are maintained: normal input and simple PDF text extraction. For ordinary text/code/JSON use the normal parser. PDF recognizes `BT`/`ET`, array markers, parentheses, and escapes; when inside a PDF string, run the PDF word parser and skip line predictions rather than mixing raw PDF operators into words.

Word-token parser: lowercase ASCII letters; text-block bytes>=128 are letters; digits are word characters and a decimal point after a digit is accepted as part of a number. Keep a current word token and four previous word tokens, current expression and four previous expressions, current/previous punctuation-gap tokens, last key before ':'/'=', and an opener/quote state. Word/expression lengths clip45. Word hashes ignore punctuation; gap hashes preserve it, normalizing detected newlines to a space. Pure expressions are words separated by a single space/newline with quotes/apostrophes tolerated; other delimiters reset the expression chain. Repeated identical delimiters/whitespace do not repeatedly shift previous-word tokens. Sentence-ending punctuation can clear previous-word context. There is a specific '+' followed by line break hyphenation correction.

Track a65536-entry last-position/checksum table for completed words/numbers. A partial token can therefore be flagged as a previously complete word and assigned a recency bin `min(20, integerLog(pos-lastPos+120)>>4)`. Uppercase distance clips63, letter-gap distance16. Maintain up to5 uninterrupted alphanumeric bytes ignoring gaps, eight byte-class history symbols, a3-bit lexical-class stream, a4-bit high-nibble stream, and a4-byte morphology stream. Morphology distinguishes e/other vowel/y/consonant/th/digit0/other digit/decimal point/non-ASCII and punctuation classes.

Text has46 token/morphology context positions, plus21 line positions; generic has33 token positions plus21 line positions. The last five text token contexts use run but not byte-history features; all other active word/line contexts use both extras. Upstream allocation constants reserve469 text input slots and378 generic slots, but actual text emission is459 due to those five run-only contexts; comments claiming462/371 are not the formulas in this revision. Treat allocated capacity and emitted feature count separately. Word CM2 nominal memory16M; the short follower table has2^18 buckets and two-byte values.

Token context families, sufficient to construct an independent bank without copying hash-call order:

- Five uninterrupted letters/digits; expression orders3 and5.
- Current gap + keyword; current word+last character+keyword.
- Current word and recency; previous word+current gap+recency; 1KiB region+word.
- Short-word morphology and last1..4 letters, conditioned on word length, complete-word possibility, and capitalization.
- Current word+PDF state; word+gap; word+previous gap+last character; previous word+gap+last character; word pairs/triples; alternating previous words and gaps.
- Text-only skip-word combinations using current word with prior words at distances2,3,4, and selected triples joining prior1/2/3/4.
- Opener plus word length/case/complete flag and byte class; opener+last character+recency; opener+word.
- Category history alone, +last byte, +last2bytes; nibble history at12/16bits; lexical class history alone,+last byte,+bytes2/3; short lexical+nibble mixture.
- Text-only word length/gap/uppercase morphology and five follower-history contexts keyed by the current token: two follower bytes+word morphology; latest follower+last byte(s); follower(s)+category history.

**Line submodel (21 contexts)**: update newline positions for the last four lines, hash current and previous line prefixes, remember first character class and first word of the current line. Text newline is LF or NUL; generic uses NUL unless a fixed record length is supplied. At column col, read same-column byte N and preceding-column byte NW from previous line, plus same-column bytes from two/three lines back. Detect an uninterrupted prefix match against the previous line, clipped16; stop it at the first mismatch. Generate contexts from current-line prefix; N+prefix-match length; N/NW agreement+last byte with/without column; prior line length+column+above/last-character or last-class; repeated above byte when line lengths agree; three above bytes when within all three line extents; previous-line hash+column/class; previous/current-line hashes; column+space flag; column+last byte; column+lexical mask; column+previous-line length; first-character class+column/case; and line-local order0/order1 contexts keyed by newline position, first character, and first word. Conditional unavailable-above contexts append zero features, not a fictitious above byte.

The main WordModel selector is `(clamp(nonemptyContexts-(67-31),0,31)>>1)*8+b`, range128. This order includes line contexts and is therefore **not** simply word order. Its state also conditions SSE. Cost is many hashes per byte and up to67 CM2 contexts per bit, which is substantially more than HCM2's small word bank. HALO already has first-word/column/above-byte contexts and JSON key tracking; the missing portion is the larger token-gap-expression/word-distance bank and multi-line matching, not awareness that words or JSON keys exist.

### 3.8 TextModel: linguistic and layout features

Independent of WordModel, this model maintains word caches of8 entries per language (Unknown,English,French,German), four segments, four sentences, two paragraphs, a65536-entry recent-word-position table, and per-byte last positions. A word consists of letters, apostrophes, hyphens, and high bytes. Lowercase for hashing. Each completed word is copied to language-specific stemmers, which update full-word hash, stem hash, and morphological part-of-speech/type flags. Count recognized words over the last64 words using a bitmask. A language needs at least4 recognized words; ties are biased to the previously selected language. This does not use an LSTM or embeddings by default.

The language processors implement region/suffix-based English/French/German stemming with language exceptions and lexical/POS lists. Those lists are data, not a novel compression algorithm; they are not included here and must not be harvested from the GPL source. An independent implementation can use published stemming specifications and independently licensed lexicons. Exact reproduction of all v217 linguistic classifications is intentionally not claimed. Optional `T` training loads external `english.dic`/`english.exp` and may load `english.emb`; none of it is enabled in these measurements. Embedding bytes in default selectors are zero/untrained, so do not attribute the measured -8 score to a pretrained semantic model.

Parser states: unknown,reading-word,possible-hyphenation,was-abbreviation,after-comma,after-quote,after-abbreviation,expect-digit. Maintain word lengths/gap,first letter, first character of line, distances to uppercase/letter/digit/punctuation/newline/nesting,32-bit whitespace and capitalization masks, punctuation-order mask, current nesting hash, last two numbers and their digit lengths/hashes/comparison history, recent category/morphology masks, quote length, and latest topic word before ':'. Uppercase distance clips255, letter distance31, digit distance255,punctuation distance63,column255. Nesting resets after512 bytes without a nesting delimiter. Quote word count clears above31. Number length clips19.

On word completion increment segment/sentence word counts; preserve first word of each. Remember most recent verb/noun/capitalized word and distances in words. Period/question/exclamation complete a sentence (unless recognized as abbreviation); comma/semicolon/colon complete a segment. Blank lines start a paragraph. Colon stores the preceding word as a topic descriptor. Bracket hash is additive with weights31,11,17,23 for round,square,curly,angle brackets and corresponding negative closing weights. Numerical state stores comparison of consecutive numbers in2bits and clipped log2 absolute differences in2bits; a repeated stable difference can predict the next decimal digit by checking that the current digit prefix agrees with the expected number. These flags condition contexts rather than force the output byte.

There are28 CM2 contexts, each with7 features =196 inputs, nominal allocation16M. They cover parser-state context; current+previous whole/stem words and skip words; preceding verb; segment first words; column and punctuation/capitalization distances; whitespace/case/character-category masks; number history; word recency; topic descriptor+word or number length; nesting; sentence-start/verb/previous-word-length flags; first-letter and short-word morphology; language+word+embedding. The feature bank is larger than the minimal raw word hashing in HCM2; however linguistic complexity should only be adopted if ablations on the intended repository corpus justify it. It contributes **ten** mixer selectors, detailed below. Its order is `max(nonemptyContexts-13,0)` (0..15), and its coarse letter/punctuation mask and first letter are exported to SSE.

### 3.9 RecordModel

Period discovery uses recurrence of the same byte at equal distances for at least three intervals (four for short periods), with extra fifth/sixth-back checks when distance<=10. Keep two competing period candidates and evidence counts. Accept a candidate when count exceeds `max(0,12-floor(log2(period)))`; avoid confusing3-byte image structure and obvious double-period aliases. A recognized fixed format can override discovery (TAR headers512, DBF supplied record width, DEC16). Once a period is selected, col=position modulo period and a32-way relative-column bin are available.

Look above by one,two,three,four periods; track last four positions of each byte and last occurrence of each two-byte word. Maintain follower histories indexed by combinations of current byte,N,NW and adjacent-above bytes. Detect fields padded with spaces/NULs from three equal padding bytes followed by a different byte, retain transition position, padding byte, and clipped31 transition count. This is guarded away from very short record widths to avoid interpreting small integer high bytes as text padding.

Map bank: classic ContextMaps with3+3+3+16 contexts; direct stationary maps6; small stationary maps4; indirect maps3. The25 classic contexts combine recurrence distance,period,column,above-byte tuples,padding transitions,and indirect follower histories. Text only uses a subset of the numeric stationary/indirect maps, but the mixer reserves the157-input maximum. Three mixer selectors: period/bit/column; above-byte prefix residual+relative column; current partial character group+relative column. CM memory2M plus small fixed classic maps of32KiB,16KiB,64KiB. No standalone LineModel class is used: the line-aware mechanism above lives inside WordModel, whereas RecordModel handles inferred fixed-width structure.

### 3.10 DMC forest, NestModel, XMLModel

**DMC**: ten online dynamic-Markov graphs: eight resettable fast models and two persistent slow models. Each begins with256 byte-prefix trees of255 nodes, linked so a completed byte selects the next order1 tree. A node stores two next-state links, counts and a history state. Both counts age by63/64 each bit, and the observed bit adds1024 count units. When an outgoing edge has enough evidence and the destination has sufficiently larger evidence, split/clone the destination in proportion to edge mass; redirect only that edge. Cloning threshold starts at2,32,64,4,128,8,256,16,1024,1536 for the10 models, slowly increases by1/2048 per clone, and caps8192. Initial counts are2048 for fast models and512 for the two slow models. Per-node probability comes from both raw smoothed counts and a calibrated history StateMap (limit256), blended5:3 in logit space. The two slow predictions are emitted separately; fast predictions are paired for stability: six total inputs, no selectors. Fast graphs reset only after full capacity plus accumulated rejected-split evidence exceeds a size threshold; slow graphs never reset. Node budget is M divided by model-specific divisors6,10,11,7,12,8,13,9,2,2 plus the base graph; capacity is capped to keep links in28bits. Memory is node-count times node-size, **not** merely M. Missing in HALO: adaptive graph structure/cloning, not another fixed hash order.

**NestModel**:12 CM2 contexts, run feature only =60 inputs, M nominal,no selectors. Maintains weighted bracket balance, punctuation/quote state, vowel/consonant/digit/space class histories with and without category-run collapse, and a letter-stream hash. Punctuation alters small integer accumulators; LF resets some accumulators;300 bytes without a recognized punctuation reset all. Contexts combine balance,letter hash,log distance,class histories,punctuation accumulators,and last byte. This is heuristic syntax context, not a correct code/JSON parser. HCM2 already has a bounded bracket stack and quote/escape tracking, so replacing them with a weighted balance alone is not an obvious improvement.

**XMLModel**:4 CM2 contexts,run-only =20 inputs, M/4 nominal,no selectors. Maintain32 recent tags, four attributes per tag, tag/attribute name and value hashes, tag depth, empty/end-tag flags, indentation/tab/EOL state, whitespace runs, and per-parser-state byte histories. States are none,tag-name,tag,attribute-name,attribute-value,content,CDATA,comment. One state-specific context changes meaning with the parser; three common contexts combine current/previous tag names,depth,types/end-tag flags,content classification and recent bytes. Content heuristics recognize numeric,date/time,URL/link,coordinates,temperature,ISBN-like forms. This is specialized markup context, **not** a JSON string/key parser.

### 3.11 Generic-only models reached by binary spans

The generic ensemble adds SparseModel's larger bank, expanded SparseBit/Chart/Indirect variants, numeric LinearPredictionModel, two SimilarityModels, and ExeModel. These can be selected for TAR headers and binary islands even when the overall corpus is mostly text.

LinearPredictionModel has three32-tap online least-squares byte predictors using lags1,2,3; four simple extrapolators `2W-WW`, `3W-3WW+WWW`, `2WW-W4`, `2WWW-W6`; residual histograms conditioned on a15/16 moving error average and block-position parity. Seven ResidualMaps=>14 inputs,no selectors. Numeric residual models are not involved in ordinary TEXT blocks.

SimilarityModelPair compares the newest byte against many preceding offsets and maintains absolute-error EMAs at rates1/64 and7/64. Each model uses the two best offsets, a best fixed record period, above-row values and horizontal/vertical extrapolations, then feeds residual histograms and8 CM2 contexts. Slow/fast record-width limits1024/512 subject to the lookback bound. Each model has two selectors (column confidence+match confidence;column confidence+perfect-record flag),92 inputs. Time is linear in the examined offset window **per byte**, so this is much more expensive than ordinary fixed-order hashing.

ExeModel is a heuristic x86/x64 instruction parser with recent instruction cache, prefix/opcode/ModRM/SIB/displacement/immediate states and twenty CM2 contexts plus one indirect map:142 reserved inputs. On generic blocks it emits predictions only while the parse is considered valid; forced EXE blocks boost map scale from64 to128. It always appends six selectors, including parser-state history. The model runs last so absent prediction inputs leave zero padding. No opcode tables are copied into this specification; an independent implementation should use the public ISA grammar if this path is desired. It is not a priority for ordinary repository text without a favorable ablation.

## 4. Mixer: architecture, training, and every selector family

### 4.1 Architecture and arithmetic

Each model appends numeric features once. Context selectors choose different weight vectors over that **same** input vector. Input layer has one selected neuron per selector. Middle layer receives all input-layer outputs, plus optional promoted LSTM logit, and has the same selectors. Final layer has one globally selected weight vector over all middle outputs, the difference `(inputOutput-middleOutput)` for each selector, and promoted input(s). The difference skip weights begin at zero; the remaining initial weights are128(input),4096(middle),8192(final), all signed16-bit.

The dot product sums products in pairs, shifting each pair by8 before accumulation. Multiply by per-layer scale and shift16, then clamp the resulting logit to[-4095,4095]. Squash for the layer's own supervised prediction. Train every layer toward the observed bit independently; this is **not back-propagation through the mixer**. With 12-bit error e=4096*y-p, update only if |e| exceeds56 on input/middle or6 on final. A layer's rate starts at `8*2^18-1`; decrement by1 per bit down to its floor. Text floors are5,3,1 units, generic floors7,3,2. Text dot-product scale factors are940,130,60; generic980,130,90.

For exact fixed-point training: compute scaled error `E=(e*(rate>>2))>>16`; for each input x, saturate2x to16bits, multiply by E and take signed high16bits, add1 saturating, shift right1, and add to the weight with signed16-bit saturation. All layers see their own saved prediction, not the final SSE probability. Inputs are bounded[-2047,2047], inter-layer logits[-4095,4095], difference skip[-8190,8190]. Pad feature vectors to SIMD width with zeros.

Text reserves24 selectors /45,236 weight-vector contexts; generic35 selectors /74,316 contexts. LSTM adds one selector with2048 contexts and a promoted input. First-layer memory is roughly `2*contexts*paddedInputCount`; middle about `2*contexts*padded(selectorCount+promotedCount)`; final `2*padded(2*selectorCount+promotedCount)`. Work per bit is O(inputs*selectors + selectors^2), including training. This matters: changing model feature count affects the cost of every selected first-layer neuron.

### 4.2 NormalModel selectors: seven

1. 64 contexts: normal evidence order*8+bit position.
2. 1024: previous byte, whether b>5, and whether the current prefix is all zeros/all ones.
3. 256: c0.
4. 512: evidence order, previous-byte top2bits, first-bit flag, equality of last two bytes, coarse block family (generic/text/executable/other).
5. 256: second previous byte.
6. 256: third previous byte.
7. 1536: bit-position-dependent combination of top bits of recent bytes and target prefix. For b>0 use min(b,5),top3bits of c1/c2,and target prefix's top2bits; at b=1 fill unknown prefix bits with c3>>1. At b=0 use c1's top nibble,c2's top2bits,c3's top bit,and c4's top bit.

### 4.3 Match, sparse match, word, record, sparse selectors

- Match:20-way match mode (no-match/delta/pre-recovery/recovery or length-bin+predicted-bit+candidate disagreement).
- SparseMatch:256 = searchID*64+b*8+min(7,length);8192 = searchID*2048+min(7,log2(length+1))*256+(c0 XOR expected prefix).
- Word:128 = half of the clipped word/line evidence order, paired with b.
- Record:1024 = if period>2 then b*128+normalized column else0;512 = high nibble of (above byte XOR current prefix left-aligned) plus32-way relative column;352 =11-way current-prefix character group*32+relative column.
- Generic Sparse only:1024 = (block position mod4)*256+eight recent zero/equality flags.

### 4.4 TextModel selectors: ten

The following are hashed down to the specified widths except the first. All word-related distances/case tests are based on the parser state defined above; comparisons mean that the most recent uppercase/digit/punctuation lies inside the specified word/span.

1. 128: text evidence order*8+b.
2. 2048: language-vowel/consonant/unknown classification of last byte, low8bits of letter/punctuation/space mask,c0.
3. 2048: log2(currentWordLength+1),c0,flags for digit in word+gap,uppercase in previous word,punctuation in word+gap,uppercase in current word.
4. 4096: low10bits of letter/punctuation/space mask,current prefix character group,uppercase in current/previous word.
5. 4096: low9 whitespace bits,current prefix character group,uppercase-current,uppercase-previous,punctuation-before-current/punctuation-in-gap/punctuation-before-previous flags.
6. 2048: first letter when current length<4, min(6,current length),c0.
7. 2048: previous word's first and last letters,min(4,current length),whether punctuation is newer than last letter.
8. 4096: min(4,current length),current prefix character group,current uppercase flag,and a nesting/short-word-first-letter descriptor.
9. 8192: current prefix character group plus two most recent5-bit ASCII category groups (runs of the main letter/digit groups are collapsed).
10. 2048: current prefix character group,previous word's embedding low byte,language,parser state. Embedding is not trained/loaded in baseline.

The11-way partial-byte group is a hand-tuned classifier of already-known byte prefixes, not the same as full-byte ASCII classes. The source uses a254-entry fixed tree lookup; it has no provided generation procedure. For a new independent implementation generate a prefix classifier from the classes of all possible byte completions (letters,digits,space,brackets,etc.), merging mixed/ambiguous nodes. Do **not** copy its tree table. Exact class identities matter only to bitstream equivalence, which is not the goal here.

### 4.5 Generic-only similarity and executable selectors

Each SimilarityModel contributes96-way `(columnQuality*32 + matchQuality)` and6-way `(columnQuality*2 + perfectRecordFlag)` selectors. columnQuality is0 for column error<=1,1 when below three times the record mean,else2; matchQuality is0 at perfect similarity,else1+min(30,score/1024). Two models =>four selectors.

Exe contributes three1024-way selectors: parser-context*4+coarse flags; parser-state*64+b*8+inside-instruction flag*4+coarse flags; low9bits of the instruction break context+all-zero-prefix flag. Three8192-way hashed selectors use current opcode/state/previous opcode;state,b,opcode,bytes consumed; and state,low2prefix bits,b,opcode category mask,branch/addressing/instruction-active flags. A four-outcome historical bit pattern keyed by parser context contributes coarse flags. The exact public ISA parser can be independently designed; copying the upstream instruction-class tables is neither necessary nor recommended.

## 5. SSE and final probability refinement

The -8 final predictor is not a single APM or a serial chain of identical-rate maps. It has parallel slow-count and fast-fixed-rate branches, then two high-precision count maps.

### 5.1 APM / APM1 primitives

APM stores `steps` points for each context, 32bits each. Initialize point j to Q(((2j+1)*4096/(2*steps))-2048),count6. To predict, stretch p and linearly interpolate neighboring points across the stretch interval. **Update only the nearer point**, not both, using the AdaptiveMap recurrence and cap1023 (255 in one LSTM APM). Typical steps20 or24.

APM1 stores33 16-bit points at stretched positions128*(j-16), initially16*Q(position). Interpolate with the low7 fractional stretch bits. After observation update **both neighboring points at the same rate**, not interpolation-weighted rates. Its target is `y*65536 + y*2^rate -2y`; each stored point moves by `(target-point)>>rate`. Text rates7,6,6; generic7,7,7. It has fixed short memory rather than the count-growing memory of APM.

### 5.2 Miss context

Keep a32-bit shift register recording whether the previous final prediction's most likely bit disagreed with the bit actually seen: miss = (`P31>>30`) != y. Thus the threshold is one half, not a low-probability surprise threshold. Byte-align this history to the current bit position. Coarsen to three flags: the immediately preceding bit missed; at least one of the preceding other7 bits missed; at least one bit in the preceding complete byte missed. Call this3-bit value m. Changing the final predictor changes future miss contexts, so the SSE-removal ablation is necessarily a feedback intervention, not just a stateless last-stage subtraction.

### 5.3 Text path

Four slow APMs see the mixer probability p:

- a0:32768 contexts,20points: c0 + low4 text mask + m.
- a1:65536 contexts,24points: hash(b,low2 miss flags,last2bytes,text mask's high4bits).
- a2:65536 contexts,24points: hash(c0,expected match byte,4-way match-length class).
- a3:65536 contexts,24points: hash(c0,last2bytes,first letter of current word).

A = average(p,a1,a2,a3),round nearest by adding2 before dividing4.

Three APM1s:

- f0(A):256*257 contexts,rate7. Key combines expected match byte0..256 with coarse WordModel evidence order,match-length class,and half the TextModel evidence order.
- f1(a0):65536 contexts,rate6; hash(c0,last3bytes).
- f2(a0):65536 contexts,rate6; hash(c0,last4bytes).

B=average(a0,f0,f1,f2). Final probability=average(PostA(A,b),PostB(B,b)). Each post map has8 contexts, one per bit position. Note a0 is **not** part of A's average; it seeds B's fast refinements.

### 5.4 Generic path

Slow maps a0,a1 have256 contexts each; a0 has20points and a1 has24. a2,a3 have65536 contexts and24points. Keys respectively: match-length class+b+miss flags;normal order+match length+b;c0+previous byte;c0+the high nibbles of previous two bytes. A=average(p,a1,a2,a3).

Fast maps: f0(A),rate7,256*257 contexts keyed by expected match byte and (miss flags,normal order,match length); f1(a0),rate7,65536 contexts using miss flags,match length,coarse WordModel order,c0; f2(a0),rate7,65536 contexts using low2 miss flags,half-bit-position,previous byte,half WordModel order. B=average(a0,f0,f1,f2). PostA is selected by normal evidence order0..7;PostB by match mode0..7. Average their31-bit outputs.

### 5.5 APMPost: lifting a12-bit bottleneck

For each 12-bit input probability value j and small external context, keep two32-bit counts in one64-bit cell. Initialize n0=floor((4096-j)/2),n1=floor(j/2). Return

`P31 = floor(2^31*(2*n1+1)/(2*n0+2*n1+2))`.

Increment the observed count; if either count overflows32bits halve both. There is no ordinary fixed adaptation rate. This starts near the identity map with roughly2048 pseudo-observations, then refines high-traffic bins with much greater certainty than a12-bit probability can represent. Each8-context map is256KiB; the text and generic paths have two each. No further adaptive stage follows the final average. Arithmetic coding uses31-bit probabilities, with nonzero endpoints ensured by smoothing; unlike HCM2's16-bit probability, it can assign far less than1/65536 to a nearly impossible bit.

Cost of text SSE: seven interpolation maps per bit plus two post-map lookups/divisions and their updates; four slow APMs total21,495,808bytes, three APM1s total12,993,024bytes, post pair524,288bytes (arithmetic totals derived from observed dimensions, not RSS measurements). Allocation occurs in a shared SSE object for multiple block families, so process allocation is larger than the active text branch alone.

## 6. Optional LSTM (-8L only)

No LSTM is active at -8. Adding L creates a separate online neural predictor per main content family, mixed with conventional models. Default2 layers,200 hidden units each,horizon100,byte alphabet256. It is a coupled-input/forget LSTM: for each layer compute forget f,cell candidate g,output gate o; input gate is1-f; cell becomes f*oldCell+(1-f)*g and hidden=o*tanh(cell). Layer0 inputs its previous hidden state; higher layers also input the current lower layer's hidden state. Each component adds a byte-symbol embedding and bias to the recurrent linear transform, applies RMS normalization with learned scale/offset, then sigmoid or tanh. Softmax over all256bytes reads concatenated hidden states from **all** layers.

Sigmoid/tanh are bounded rational approximations, not platform libm transcendental calls: tanh uses x*(27+x^2)/(27+9*x^2), clipped at +/-2.975; sigmoid uses half of1+tanh(x/2), clipped at +/-5.95. Recurrent weights initially zero,component embeddings and output matrix Xavier-like uniform random,bias0 except forget bias1,gamma1,beta0. All floats use reproducible build options. This is a floating-point portability obligation absent from a strictly integer CM design.

Train by cross-entropy and truncated BPTT. Sequence length begins4 and grows toward100. Start with12 completed training sequences per growth step; after each growth to length L, require12+(L-1) sequences. Keep hidden/cell states across truncated sequence boundaries. Optimize on completing a sequence. Despite its class name, the inspected optimizer has **no first-moment accumulator**: it is RMS-scaled gradient descent with second moment v=beta2*v+(1-beta2)*g^2 and update `w -= baseRate*schedule*g/(sqrt(v)+1e-6)`. Reset accumulated gradient to zero after update. beta2 starts0 and grows as `1-1/(((iteration-1)/2)+1)` until iteration4095,then caps1-1/2048. Learning-rate schedule starts1,decays inverse-square-root with coefficient0.00040,and floors0.30. When sequence length grows, second-moment state is rescaled by newLength/oldLength.

Base rates by component; each pair is layer0/higher-layer:

| component | symbol embedding | bias | recurrent matrix | RMS scale | RMS offset |
|---|---|---|---|---|---|
| forget | .0175/.0175 | .005/.007 | .050/.014 | .001/.012 | .011/.011 |
| candidate | .003/.007 | .002/.002 | .00175/.00175 | .002/.002 | .002/.002 |
| output gate | .0225/.0125 | .013/.013 | .0125/.007 | .012/.013 | .012/.013 |

Softmax output weight/bias rate.018. Parameter count for two200-unit layers is773,456 (derived from component/output dimensions); memory also includes gradients,second moments,and horizon activations. Upstream documentation quotes roughly24MB per instantiated content-family LSTM; measured allocation remains in logs.

Convert byte distribution to bit prediction by summing probability mass among bytes compatible with c0, then taking the next-bit1 half divided by total. At a completed byte, train with its identity and compute a new distribution. Four mixer inputs:raw logit,linear p-1/2,and half-strength logits of two APM-calibrated neural predictions. Those APM contexts are(c0,low8missbits),65536*24points,limit255; and(expected neural byte,certainty endpoint flag,b),4096*24points,limit1023. Promote the raw neural logit directly into middle/final mixer layers. Add a2048-way selector `(b,expected neural byte)`.

Per-byte neural work is O(layers*hidden^2 + alphabet*layers*hidden) forward/backward, in addition to all normal CM work. The -8L experiment is an **addition**, not a removal ablation, and cannot be compared to -8 on memory alone.

## 7. Experimental evidence

The completed ablation tables and ranked HALO recommendations are in sections9 and10. Raw result metadata and archives are retained in `/tmp/cleanroom-ReadPaq8px/results/`; these are experimental GPL artifacts, not material to import into HALO.

### 7.1 Protocol and intervention meaning

Inputs are `/tmp/hcm-eval/b3_novel.txt` (300,278 bytes) and bytes[0:1,000,000] of `/tmp/hcm-eval/b4_docs_json_corpus.tar`. MB here is decimal, not MiB. The exact B4 slice SHA256, computed during creation, is `0f9691ed0d1156caa652980a5f1c50f68dfeb211548bdf9804f5224839ebb9fb`. The pinned novel fixture manifest SHA256 is `0bb22486f6a2c543454f20e830cbfc20a562b28f342209ddfce7aeb0d22d7efe`.

The local probe accepts `PAQ_ABLATE=<name>`. For named model removals it zeros that component's mixer features while leaving its parser, histories, map updates, selector values, and allocated input positions intact. It also masks promoted features when applicable. This deliberately measures the **incremental information in direct predictions**, conditional on retaining the side-channel state used by other models. It is not a memory-saving implementation removal, and it does not remove downstream uses of Match/Text/Word order or expected bytes. Thus a small Match-removal delta does not imply Match's expected byte is unimportant to SSE. Timings of zeroed models still include computation and should not be read as savings from deleting the model. All such modifications are research-only and change the experimental bitstream.

`bytehistory` zeros only the two CM2 byte-history features; `runstats` zeros only CM2's optional run feature; `bitfeatures` zeros CM2's four ordinary history features. These leave the internal maps and order computation active. They do not affect RecordModel's older ContextMap or unrelated stationary/run inputs. `skip` sets the input-to-middle difference skip to zero in the final mixer. `sse` bypasses the entire content SSE and converts p12 to31-bit midpoint `(p12+1/2)*2^19`; `post` bypasses only the two high-precision APMPost maps with the same midpoint conversion. These interventions can change subsequent most-likely-bit miss flags. Neither means that the mixer suddenly has an intrinsically31-bit estimate.

The standard-option comparisons are `-7`, `-8 -forcebinary`, `-8 -forcetext`, and `-8L`, all against `-8`. Each command uses `paq8px OPTIONS INPUT OUTPUT.paq8px217`. `-7` changes table budgets **and** generic similarity lookback (6144 versus8192), not just one universal memory knob. Force modes change block detection and all consequences of the selected ensemble. LSTM is an added model and a direct promoted input.

Wall time is from the invoking process's monotonic clock; CPU time is the child process's user+system usage. Each row is a fresh process, so it includes allocator initialization, scanning, transformation, compression and process teardown. No multirun medians or confidence intervals are claimed. The machine is shared; at most two compressor runs are scheduled concurrently by this reader. Positive size delta means worse compression when disabled. Results are not additive; correlated models and retrained mixer weights can substitute for one another.

### 7.2 Capacity and implementation-cost ledger

These are arithmetic from inspected dimensions, **not measured marginal RSS or timings**. Text reserves1,322 model-input slots and24 selected neurons; generic reserves2,057 and35. Their middle/final dimensions follow section4. LSTM adds four input slots, one selector, and one promoted skip input. The actual number of nonpadding text features can be lower than capacity because WordModel's run-only contexts and RecordModel's text path omit features.

| component | text feature capacity | CM nominal budget at -8 | main additional cost |
|---|---:|---:|---|
| Normal |71|512 MiB| order0/1 slow+fast direct cells |
| Match |24|16 MiB| multi-position table,42 MiB hashed stationary map, three StateMaps |
| SparseMatch |15|none|16 MiB positions,2^17 hashed stationary buckets,direct stationary histories |
| Sparse |21|64 MiB| three hash contexts per byte |
| SparseBit |24|4 MiB| six selected-bit contexts |
| Chart |104|64 MiB|26 contexts plus tiny chart and follower arrays |
| Record |157 maximum,134 on text|32 MiB plus112 KiB| period discovery,older ContextMap and direct maps |
| CharGroup |49|8 MiB| seven category-sequence contexts |
| Text |196|256 MiB|28 contexts, linguistic/layout parser,10 mixer selectors |
| Word/Line |469 reserved,459 emitted on text|256 MiB|67 contexts,token and line histories |
| Indirect |105|32 MiB|21 contexts plus direct/hashed follower tables |
| DMC |6|none| ten12-byte-node graphs,cloning/updates |
| Nest |60|16 MiB|12 contexts,small parser accumulators |
| XML |20|4 MiB| four contexts,32-tag cache |

The nominal CM allocation is multiplied by63/64 for the packed table bytes in this revision, excluding all probability maps and bookkeeping. For a new implementation the useful target is not these large budgets but **bytes saved per additional feature/context and per selected neuron**. Most HCM2 inputs are already inexpensive and domain-specific; adding a PAQ-sized entire ensemble without incremental evidence would be poor engineering.

### 7.3 Precision notes for independent implementations

HCM2 currently has37 hashed contexts (orders1..8 plus29 structured/discovered contexts), three features per context (linear probability, deterministic-only logit, and run), four exact-search/substitution-tolerant match models, five first-layer selectors and matching middle selectors, a difference skip into a top mixer, and five fixed-rate APMs. It already contains lowercase/word trigrams, split identifiers, first-line token/column, indentation,nesting,string/escape state,JSON key/value-prefix contexts,numeric-format shape,and order1/2/3 follower histories. Claims that these concepts or a3-layer mixer are wholly absent would be incorrect.

Differences that remain real are: unconditionally exposed history logits and richer one-sided confidence features; multiple distinct follower-byte histories with their learned bit patterns; sequence-aware nonstationary state priors rather than Cartesian count buckets; masked/stride match search; richer token-gap-expression/multi-line histories; adaptive Markov graph cloning; collapsed syntax-class sequences; evidence-order/linguistic selector banks; slow-count **and** fixed-fast APM branches; and high-precision post-mapping. Higher order11/14 is also absent from the currently inspected HCM2's fixed order list, but adding it alone is not a substitute for the better history feature bank.

Two implementation details worth preserving accurately: the StateMap initial count for a very mature prior can exceed a particular map's configured learning limit, because the prior initializer clamps to1023 rather than that limit; and a `ContextMap2` capacity argument is a maximum number of byte contexts, not an alphabet count. Similarity's -8 lookback is8192bytes. DMC nodes occupy12bytes; each graph allocates `min(floor(M/divisor)+65280,2^28)` nodes. The three generic OLS predictors solve every4bytes,forget covariance at161/162,and use diagonal regularization0.001.

### 7.4 Additional format/coder details

Before accepting a reversible transform, the encoder locally inverse-transforms it and compares with the original input; failure or unconsumed transformed bytes rejects the transform and emits an ordinary generic block. CRLF text transformation removes CR only before LF, preserves standalone CR, and inverse transformation inserts CR before every LF; it is therefore selected only when newline classification and comparison permit it.

The block metadata model's five context positions use: no history,last type,last two types,second-last type,last three types while predicting a new type; while predicting size/info bytes, use field-byte position,already consumed bytes,and zero/one/two/three preceding type histories. The fifth context omits byte-history extras, so it emits28 actual inputs inside a30-input capacity plus bias. Its three selectors have ranges(1+number of block types),144,256: previous type or a special type-field value; nine field positions*zero-prefix flag*bit position; and a hash of field position+last two types. Its mixer scale factors are10240,4096,3072 with default learning floors6,2,1. It has a32KiB nominal CM2 table and no content SSE; its12-bit output is shifted left19 for the coder.

The arithmetic coder has a32-bit inclusive interval, uses31-bit probabilities to split it, emits equal leading **bits**, and applies E3 midpoint-underflow rescaling with a deferred carry-bit count. This differs from HCM2's byte-renormalizing coder. Nearly certain high-precision probabilities are only useful if the coder's interval renormalization can exploit them; widening a probability type alone without considering interval precision is not the whole change.

Hardware observed with `lscpu`: Intel Xeon W-2223, four physical cores/eight logical CPUs, x86-64, AVX2 and AVX-512 available. No CPU affinity or exclusive-core reservation was applied. This is why both CPU and wall time are recorded instead of treating wall time as an isolated algorithm benchmark.

## 8. Independent HALO implementation contract

The goal is a new MIT mechanism, not paq8px compatibility. Keep HCM2's existing deterministic bitstream version frozen; a new predictor/coder configuration needs a separately identified format/version. Do not transplant GPL classes, their state IDs, their data tables, or lexical/opcode dictionaries.

Recommended interfaces for an independent implementation:

1. A byte-context builder yields a fixed, domain-separated set of keys once per completed byte.
2. A history store returns an evidence record for each key/prefix: HCM2's own count state, run length, and optionally a three-distinct-follower palette. Preserve the current lookup/update order because collisions are part of deterministic encoder/decoder behavior.
3. A feature extractor exposes unconditional logit, linear probability, one-sided confidence, run prediction, and two learned follower-bit predictions separately. Use fixed arrays; do not allocate per bit.
4. An independent history-confidence grouping can be generated from count total, which bit is dominant, whether either count is zero, and a quantized probability ratio. This replaces the *role* of PAQ's tuned group table without copying it.
5. A context-selected mixer consumes those features. HCM2 already has the first/middle/difference-skip topology; preserve it initially so gains from new features are measurable, rather than changing everything at once.
6. Add slow-count and fast-fixed-rate calibration branches behind a stable interface. A final high-precision count map needs an appropriate coder precision/version, not just a cast from16 to32bits.

For a follower palette: on completing a byte after a context, increment its same-byte run or shift a new distinct byte into a three-entry palette. At each next-bit prediction, form a small availability-marked bit pattern from those palette bytes and query a per-feature adaptive table conditioned on bit position and coarse uncertainty. This is the mechanism to independently implement; there is no need for PAQ's hash packing, state numbers, or copied tables. Encoder and decoder must use the same palette update order and occupancy rules. This addition is separable from adding all PAQ text models.

For syntax-shape contexts: collapse consecutive identifier-letter/digit class runs before hashing a short category history. Use HCM2's already maintained camel/underscore identifier segments, JSON keys, quote/escape state, and opener stack rather than replacing them with PAQ's weaker heuristic parser. Gap tokens should preserve punctuation sequences while normalizing whitespace/newlines explicitly. Multi-line contexts require recording several prior line starts/lengths, not assuming fixed-width records.

For sparse match search: add one or a small number of independent masked/stride search hashes alongside HCM2's exact match hashes. Verify candidates using the selected mask/stride, then model the full next byte and subsequent correctness. Do not interpret a masked match as certainty about masked-out bits. The four observed PAQ search patterns in section3.3 are algorithm parameters, not a requirement to reproduce PAQ's table layout.

### 8.1 What is intentionally not an exact-clone specification

This report specifies the model architecture, data movement, update mechanisms, dimensions, selector families, calibration formulas, and active defaults. The exceptions are explicitly identified upstream hand-tuned **data** without a generation procedure: the final v217 transition/group/priority choices, partial-byte category classifier, stemmer lexical/POS exceptions, and executable opcode classifications. It gives independent generation/replacement routes for their algorithmic roles. Exact v217 bitstream compatibility would require these datasets or equivalent exhaustive definitions, which is neither HALO's clean-room goal nor claimed by this report. The masked ablations evaluate the inspected upstream version; expected benefit of independently redesigned replacements must be tested in HALO rather than assumed equal.

### 8.2 Experimental corpus limitation

The novel fixture begins with JSON-like repository-history records and includes unique IDs/timestamps. The initial B4 TAR members are JSONL files using a repeated record template with changing `row` and `shard` fields. Thus the decimal1MB prefix is an especially easy redundancy/substitution test. Its400-byte baseline is not evidence that arbitrary1MB of documents or JSON compresses to400bytes. The full B3 TAR baseline measured37,295bytes from5,847,040input bytes; wall3,341.087s,CPU1,615.277s. The first full-set baseline batch reached its enclosing3,600s deadline while starting the next archive, so its incomplete next output is not a measurement.

### 8.3 Reproducibility artifacts

- Original probe: `/tmp/cleanroom-ReadPaq8px/release/paq8px`.
- Primitive probe: `/tmp/cleanroom-ReadPaq8px/release/paq8px-primitives`; script `run_primitives.py`; results `results/primitives.jsonl`.
- Completed remaining full-set baselines: `run_full_remaining.py`, `results/full-remaining.jsonl`.
- Constant-key probe: `/tmp/cleanroom-ReadPaq8px/release/paq8px-fastprobe`.
- First batch script/results: `run_ablations.py`, `results/measurements.jsonl`.
- Resumable per-input batches: `run_remaining.py novel` and `run_remaining.py b4slice`, writing `results/remaining-*.jsonl`.
- Complete-set baseline batch: `run_full_baselines.py`, `results/full-baselines.jsonl`.
- Every successful row has its exact argv, input size, output size, process exit status, wall/CPU time, and log path. Incomplete outputs from the enclosing deadline are preserved but excluded.

The first probe performed string comparisons in hot ablation predicates. The resumed probe replaces these with a once-selected constant integer key and adds separate WordModel line/token masks; it does not intentionally change any unmasked probability logic. Consequently absolute runtimes across these instrumentation revisions are not a clean speed comparison. A fresh baseline for the constant-key probe is measured with both inputs and kept separate. LTO linking for the resumed build was explicitly serialized (`-flto=1`), and compilation used one job while another compressor was running.

## 9. Completed measured ablations

**79 successful compression runs** were recorded, including repeated reference baselines, the complete shared evaluation set, the model/option matrix, and primitive-specific interventions. All reported rows exited0. Two enclosing first-batch deadlines interrupted in-progress subsequent runs; partial outputs are excluded, and all required matrix cases were subsequently completed.

Novel means the entire300,278-byte `b3_novel.txt`. B4 means the exact decimal1,000,000-byte prefix specified above. Size deltas are against34,129 and400bytes respectively. Positive delta means removal hurts. Times are seconds, `wall/CPU`; do not infer model deletion speedups from prediction-masking experiments.

Probe labels: **O** original string-predicate instrumentation; **K** constant-key instrumentation; **P** primitive-specific instrumentation. Their unmasked baselines have identical measured byte counts on both inputs. Timings across probe versions and changing host load are not a controlled performance comparison. The O baseline was34,129bytes at177.165/102.865s on Novel and400bytes at893.626/314.580s on B4; K/P reference rows below retain the later timing context.

### 9.1 Full model/option matrix

| Intervention | Novel bytes | Delta B | Novel seconds wall/CPU | B4 slice bytes | Delta B | B4 seconds wall/CPU |
|---|---:|---:|---:|---:|---:|---:|
| Baseline -8 (K) | 34,129 | +0 | 123.789/84.017 | 400 | +0 | 269.534/231.848 |
| Normal predictions off (O) | 34,169 | +40 | 280.345/106.838 | 399 | -1 | 638.217/292.866 |
| Match predictions off (O) | 34,195 | +66 | 180.987/98.124 | 407 | +7 | 485.797/277.570 |
| Word+Line predictions off (O) | 35,084 | +955 | 159.180/89.948 | 404 | +4 | 453.150/256.593 |
| Word token bank off (K) | 34,804 | +675 | 87.413/83.274 | 401 | +1 | 219.798/215.415 |
| Line bank off (K) | 34,374 | +245 | 95.652/86.039 | 402 | +2 | 233.866/218.783 |
| TextModel predictions off (O/K) | 34,376 | +247 | 150.608/91.519 | 398 | -2 | 201.537/199.258 |
| Collapsed CharGroup off (K) | 34,531 | +402 | 84.436/81.673 | 399 | -1 | 200.832/198.705 |
| IndirectModel off (K) | 34,241 | +112 | 81.944/79.958 | 402 | +2 | 215.335/212.201 |
| ChartModel off (K) | 34,234 | +105 | 83.098/81.836 | 399 | -1 | 265.524/221.100 |
| SparseModel off (K) | 34,128 | -1 | 82.089/76.726 | 399 | -1 | 207.925/205.820 |
| SparseBitModel off (K) | 34,128 | -1 | 78.288/77.323 | 399 | -1 | 235.185/223.158 |
| SparseMatch off (K) | 34,141 | +12 | 86.639/84.464 | 402 | +2 | 209.185/206.789 |
| RecordModel off (K) | 34,142 | +13 | 47.684/47.440 | 413 | +13 | 126.613/125.963 |
| NestModel off (K) | 34,209 | +80 | 88.434/80.604 | 402 | +2 | 203.466/199.110 |
| XMLModel off (K) | 34,139 | +10 | 92.328/84.199 | 399 | -1 | 189.960/187.456 |
| DMC predictions off (K) | 34,170 | +41 | 83.086/80.722 | 400 | +0 | 250.193/207.527 |
| CM2 follower-bit extras off (K) | 34,182 | +53 | 102.585/81.032 | 394 | -6 | 228.714/222.132 |
| CM2 run feature off (K) | 34,341 | +212 | 67.770/66.962 | 405 | +5 | 172.126/170.647 |
| CM2 four base features off (K) | 35,375 | +1246 | 72.234/71.240 | 418 | +18 | 129.999/129.347 |
| Mixer difference skip off (K) | 34,312 | +183 | 81.875/79.128 | 405 | +5 | 150.060/149.150 |
| All content SSE bypassed (K) | 34,233 | +104 | 107.203/81.254 | 752 | +352 | 201.812/196.117 |
| Only APMPost bypassed (K) | 34,131 | +2 | 99.469/86.539 | 563 | +163 | 218.046/212.110 |
| Generic linear predictor off (K) | 34,129 | +0 | 81.635/80.329 | 400 | +0 | 136.677/135.977 |
| Generic similarity off (K) | 34,129 | +0 | 71.813/71.066 | 400 | +0 | 132.324/131.662 |
| Generic executable predictor off (K) | 34,129 | +0 | 67.186/66.298 | 399 | -1 | 148.375/147.154 |
| -8 -forcebinary (K) | 34,612 | +483 | 132.291/130.918 | 368 | -32 | 241.447/240.198 |
| -8 -forcetext (K) | 34,129 | +0 | 77.923/77.103 | 372 | -28 | 131.939/131.298 |
| -7 (K) | 34,129 | +0 | 72.412/71.625 | 400 | +0 | 137.920/137.217 |
| -8L (K) | 33,858 | -271 | 222.700/218.962 | 403 | +3 | 433.816/431.472 |

`wordtokens` masks the first46/33 CM2 context positions on text/generic paths; `line` masks the last21. Parser state and WordModel evidence order remain active, as with other model masks. The generic-only models do not run at all in Novel's single TEXT block; their zero Novel deltas are expected, not evidence that those models do nothing on binary data.

### 9.2 Primitive-specific interventions

The unconditional-logit mask removes only CM2's first base feature. The one-sided mask removes only its fourth feature, leaving the linear probability and deterministic-only logit intact—the latter two are the closest analogue to HCM2's existing non-run feature pair. Fast-low-order masks only the four direct features from NormalModel's fast order0/order1 estimates. Fixed8 disables all mixer learning-rate decay, retaining the initial rate in every layer. Slow/fast APM bypasses return the incoming12-bit probability without table updates, retaining the rest of the SSE branch structure and final post maps.

| Intervention | Novel bytes | Delta B | Novel seconds wall/CPU | B4 slice bytes | Delta B | B4 seconds wall/CPU |
|---|---:|---:|---:|---:|---:|---:|
| Baseline -8 (P) | 34,129 | +0 | 59.046/58.653 | 400 | +0 | 143.554/142.790 |
| Unconditional CM2 logit off | 34,163 | +34 | 49.983/49.729 | 396 | -4 | 136.107/135.429 |
| One-sided CM2 probability off | 34,264 | +135 | 49.557/49.318 | 400 | +0 | 138.702/137.958 |
| Fast low-order features off | 34,138 | +9 | 63.119/62.454 | 400 | +0 | 138.907/138.192 |
| No mixer rate decay (fixed8) | 34,137 | +8 | 51.483/51.226 | 396 | -4 | 138.937/138.223 |
| Slow count APMs bypassed | 34,184 | +55 | 50.128/49.879 | 399 | -1 | 133.773/133.082 |
| Fast APM1s bypassed | 34,133 | +4 | 51.935/51.648 | 402 | +2 | 140.243/139.415 |

### 9.3 Complete shared evaluation-set baseline

All four shared fixtures were compressed in runs performed for this assignment. These are PAQ measurements; HALO's assignment-supplied baseline was not rerun or relabeled as a measurement here.

| Input | Input bytes | paq8px -8 bytes | Wall seconds | CPU seconds | Probe |
|---|---:|---:|---:|---:|---|
| b3_novel.txt | 300,278 | 34,129 | 123.789 | 84.017 | K |
| b4_docs_json_corpus.tar | 3,287,040 | 6,211 | 839.059 | 738.485 | K |
| b3_halo_versions_small.tar | 5,847,040 | 37,295 | 3,341.087 | 1,615.277 | O |
| enwik8_3m | 3,000,000 | 559,713 | 728.737 | 715.963 | K |

The complete B4 and B3 TAR byte counts independently agree with the reference values supplied in the assignment. No new HALO implementation or transfer gain was measured.

### 9.4 What the ablations actually establish

- On Novel, WordModel's direct predictions are the largest individual model contribution measured:955bytes. Token-only675 plus Line-only245 is920, not955; the35-byte interaction is an observed reminder that these gains are not additive.
- Collapsed CharGroup contributes402bytes on Novel. This is a much stronger low-complexity signal here than DMC41, sparse masked matching12,XML10,or Record13.
- The whole CM2 base bank contributes1,246bytes, but this does **not** mean that an unconditional logit alone is worth1,246. Its isolated contribution is34; the extra one-sided probability feature contributes135. HCM2 already has a linear probability and deterministic-only logit.
- CM2's learned run feature contributes212bytes, versus53 for the two extra follower-bit features. On this B4 prefix the follower-bit features actually hurt by6bytes; automatically adding the entire CM2 feature set everywhere is not justified by these two inputs.
- SSE is crucial to the extremely redundant B4 prefix: bypassing it increases400 to752bytes; bypassing only APMPost increases400 to563. Novel's corresponding losses are104 and2bytes. The high-precision stage principally helps near-certainty here, not general novel-text prediction.
- Slow-count APMs contribute55bytes on Novel, fast APM1s only4, fast low-order features9, and mixer rate decay8. These are secondary to word/gap/class modeling on this corpus.
- LSTM adds271bytes of savings on Novel (0.794% of the -8 archive) but makes B4 larger by3bytes. Its recorded CPU times are218.962/431.472s versus K baselines84.017/231.848s. This is not a favorable first zero-dependency engineering target.
- The default segmentation is not automatically optimal: forcing one text block leaves Novel unchanged and saves28bytes on the B4 prefix; forcing generic saves32bytes on B4 but loses483 on Novel. These options change more than a classifier bit.
- Level7 and level8 produce identical byte counts on both small inputs. These measurements do not justify importing level8's entire memory budget into HALO.

### 9.5 Exercised versus unverified

Exercised: Release builds; actual upstream compression with all named feature masks/options; exact input/output byte sizes; process timings and exit statuses; source-based architecture inspection. Not exercised: independent archive decompression tests, cross-architecture floating-point reproducibility, any MIT reimplementation, or any effect on HALO's compressor. The compressor's own reversible-transform comparison is part of its normal compression path, not an independently added roundtrip test. No HALO build, test, lint, formatter, or source edit was performed.

## 10. Ranked list: what HCM2 lacks, expected gain [estimate], difficulty

The **measured evidence column** is PAQ leave-one-out loss, not a HALO gain. The **transfer estimate** is an engineering opportunity range anchored to those observations, not a statistical confidence interval or a guaranteed upper bound. A transfer can regress and must be rejected if its HALO ablation does not win. Ranges deliberately start at zero because overlap with HCM2's existing contexts is substantial. Percentages refer to PAQ's34,129-byte Novel baseline, not an unmeasured future HALO output.

| Priority | Missing or incomplete HCM2 mechanism | Measured PAQ evidence | Expected transfer gain [estimate] | Difficulty / cost |
|---:|---|---|---|---|
|1| Run-collapsed syntax-class histories joined to recent raw bytes |402B Novel, -1B B4 | target0–402B Novel-scale (up to1.178%); negligible B4 evidence | Low; a tiny collapsed history plus a few independent hashed contexts |
|2| Token-gap-expression, keyword/section, word-distance and skip-word context bank |675B token-only Novel;955B including lines | target0–675B Novel-scale for token bank, not additive with other word features | Medium; reuse HCM2's existing words,JSON keys,identifier segments; add gap/expression/recency state selectively |
|3| Several-line alignment, above-byte agreement and line-prefix match contexts |245B Novel,2B B4 | target0–245B Novel-scale | Medium; HCM2 already has basic column/above-byte contexts, so only richer multi-line relationships are new |
|4| Separate one-sided probability-confidence feature |135B Novel,0B B4 | target0–135B Novel-scale | Low; no new history lookup, but another mixer input per selected context; use HCM2's own counts/state |
|5| Better run priors and confidence granularity, not “a run model” in general |212B Novel,5B B4 when the whole PAQ run feature is removed | less than the full212B opportunity is a reasonable target; exact missing-prior-only gain unmeasured | Low/medium; HCM2 already has learned runs, but clips its run-count context at31 and starts uncalibrated contexts at half probability |
|6| Selected layout/morphology/topic features from TextModel |247B Novel,-2B B4 with10 selector side channels retained | target0–247B Novel-scale for carefully selected new signals; full linguistic clone not justified | Medium for lightweight layout; high for three language stemmers and lexical exceptions |
|7| Longer follower histories and chart-selected contexts |112B Indirect,105B Chart on Novel;2/-1B B4 | target0–112B or0–105B Novel-scale per independently tested bank; do not sum them | Medium; HCM2's existing order1/2/3 follower arrays already cover part of the concept |
|8| Small slow-count calibration branch alongside existing fixed-fast APMs |55B Novel,-1B B4 from slow APM bypass | target0–55B Novel-scale; uncertain on B4 | Low/medium; start with a small context set, not PAQ's tens of megabytes |
|9| High-precision count-based final refinement and compatible coder precision |2B Novel,163B B4 from PAQ APMPost bypass | little expected on novel text; potentially useful on extreme redundancy, but **do not transfer the163B number directly** | Medium; changes coder/bitstream precision and must be versioned |
|10| Three-distinct-follower-bit feature maps |53B Novel,-6B B4 | target0–53B Novel-scale; risk of redundant-data regression | Medium; add palette/history occupancy and two compact adaptive maps only where evidence supports them |
|11| Unconditional history logit |34B Novel,-4B B4 | target0–34B Novel-scale | Low; cheap, but much less measured value than the one-sided feature |
|12| Adaptive DMC state-graph cloning |41B Novel,0B B4 | small Novel gain, no demonstrated B4 gain | High memory/complexity for this payoff; low priority |
|13| Masked/stride approximate match **search** |12B Novel,2B B4 | target0–12B Novel-scale on these fixtures | Medium; a few extra hashes, but little evidence here compared with existing HCM2 substitution recovery |
|14| Inferred record-period feature bank |13B Novel,13B B4 | small gain; relatively more relevant to headers/structured records than novel JSON | Medium; HCM2 has line contexts but no equivalent general period detector |
|15| Online LSTM with promoted neural prediction |271B saved Novel;3B lost B4; large CPU increase | modest Novel-only opportunity, not a first implementation target | High; floating-point determinism, online BPTT, extra model state and compute |

Deprioritized by the measured evidence: adding the full ordinary Sparse/SparseBit banks (both removals improved each input by1byte), XML specialization (10B Novel and a1B B4 improvement when removed), generic-only numeric/executable machinery for normal text, fast low-order duplication (9B), or mixer decay tuning (8B). HCM2's three-layer/difference-skip architecture is **already present**; the183B PAQ skip-removal loss argues for keeping that design, not claiming it as missing.

### 10.1 High-precision transfer caveat

PAQ's internal estimate is12-bit before APMPost, whereas HCM2 already codes16-bit probabilities. For1,000,000 perfectly predicted bytes, a16-bit minimum error probability alone has an idealized loss of about22bytes (derived from `1,000,000*(-log2(1-1/65536))`, not a measured HALO loss). PAQ's163-byte post-map ablation therefore cannot be interpreted as163bytes available merely by widening HCM2. A new post map could additionally improve calibration, but that gain is unmeasured here. This distinction prevents the strongest B4 result from becoming an unjustified HALO promise.

### 10.2 Recommended first experiment

Start with collapsed syntax-class contexts and selected word-gap/expression contexts, plus the separate one-sided confidence feature, while leaving HCM2's existing mixer/coder unchanged. Measure each independently and together on the pinned fixtures. Preserve JSON-key,identifier-segment,quote/escape,and opener-stack features already in HCM2. Only then consider multi-line contexts and precision/calibration changes. This sequence follows the measured Novel signal and avoids the high-cost LSTM/DMC/linguistic-data route.

## References for independent algorithm work

- Inspected upstream and revision: <https://github.com/hxim/paq8px/commit/c84f576fc2c522194cd320743708652a154daf6b>.
- PAQ family overview and historical public descriptions: <https://mattmahoney.net/dc/paq.html>.
- Historical count-state generator (reader provenance only; do not copy code/tables): <https://github.com/JohannesBuchner/paq/blob/master/paq8l/paq8l.cpp>.
- Independently published region-based stemming specifications: <https://snowballstem.org/texts/r1r2.html>, <https://snowballstem.org/algorithms/english/stemmer.html>, <https://snowballstem.org/algorithms/french/stemmer.html>, <https://snowballstem.org/algorithms/german/stemmer.html>. These provide public algorithm descriptions, not a claim of equivalence to every PAQ lexical exception or permission to import its data.

All experimental scripts, masks and GPL binaries stay under `/tmp/cleanroom-ReadPaq8px/`. The clean-room deliverable is this written specification.
