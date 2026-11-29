# HVM1: frozen integer compression-model virtual machine

Status: normative version 1. HVM1 is an independent clean-room, MIT-licensed
context-mixing VM. It does not execute ZPAQL or claim ZPAQ compatibility.

```
serialized HVM1 program --verify(size, caller budgets)--> bounded model state
                               | reject before model/history allocation
input bytes --> history features --> integer expression bytecode
                                      | hashes / weight-set selectors
                                      v
              hash + StateMap + run + match --> gated mixers --> five SSEs
                                                                  |
                                                          P(bit=1), u16
                                                                  |
                                                        arithmetic coder
```

## 1. Compatibility contract and scope

A program contains **all model-varying expressions and parameters**. An HVM1
decoder MUST execute any valid HVM1 program, including ones created after that
decoder was released. Unsupported versions and unknown instructions MUST be
rejected, never approximated. The standalone `encode`/`decode` interpreter
executes bytecode without model recognition. Codec 17 MAY use an audited,
byte-identical native implementation only after canonical program hashing and
the complete caller-budget verification in section 9. No external dictionaries
or host-dependent model behavior are permitted.

HVM1 deliberately has a **fixed primitive topology**, not a general CPU. There
are 32 hashed contexts, two match models, four first-layer mixers, four middle
mixers, one top mixer, five secondary estimators, and a frozen text-history
feature generator. Programs freely change hashes, selectors, mixer learning
parameters, match bounds, and final blending. This is sufficient to carry new
context models without changing decoders. New primitive kinds or a different
number/topology of components require another VM version; HVM1 does not claim
unbounded architectural extensibility. Programs cannot issue I/O, allocate,
call the host, recurse, branch, or loop.

Section 9 defines `.halo` codec 17 and binds its model reference to the arithmetic
stream inside the container's payload integrity mechanism. Changing a program
generally changes the meaning of the same arithmetic payload. The four bytes
`HCM1` identify **coder framing only**; they do not substitute for a model
reference. `hcm1_program()` is the exact HCM1-compatible program described below.

## 2. Integer and state semantics

* `u8`, `u16`, `u32`, `u64` are unsigned 8/16/32/64-bit integers. Unsigned addition,
  multiplication and left shift wrap modulo 2^width. Narrowing drops high bits.
* `i16`, `i32`, `i64` use two's-complement interpretation. Arithmetic right shift
  is floor division by 2^shift, including for negative values; `/` on signed
  operands truncates toward zero. No floating point is permitted in model or
  coder execution. Probability-table generation is integer-only.
* Bytecode operates exclusively on `u64`. Both shift counts are masked with 63;
  right shifts are logical. `less` is unsigned. Comparisons produce exactly 0
  or 1. The `hash` permutation wraps after each multiplication.
* Mixer weights wrap as `u32` and are reinterpreted as `i32` after every update;
  signed overflow is never used. Dot products and learning products are `i64`.
  All verified parameter ranges keep these products representable.
* `clamp(x,lo,hi)` saturates inclusively. Bit-history buckets saturate at 15;
  run counts at 255; match length at 65535; nesting depth and number length at
  255. Other explicit saturations are specified by Appendix A.
* Raw size N MUST be less than 2^31. Model positions are mathematical unsigned
  integers in this range, not host pointer widths. A decoder whose address space
  cannot hold the verified memory bound MUST reject before allocating.
* All state is reset for each payload. Tables are zero except where Appendix A
  specifies initialization. `rng=0x9e3779b9`, `c0=1`, `bitpos=0`, `node=1`,
  `pr=32768`, match expected bits=-1, counting-indent=true; all feature snapshot
  registers initially contain zero. There is no host-random seed.

## 3. State declarations and exact topology

Let B start at 12 and increase while B<20 and 2^(B+2)<N. Let Q=2^B and let S be
the serialized program size. A declaration is a tuple `(F,Qc,Nc,Sc)` defining
`F + Qc*Q + Nc*N + Sc*S` bytes. These are logical storage reservations, including
workspace. All 14 declarations MUST occur in this order with these exact values;
changing one is malformed, not a request to resize a primitive.

| Index | State | F | Qc | Nc | Sc |
|---:|---|---:|---:|---:|---:|
|0|integer squash/stretch/reciprocal ROM|147454|0|0|0|
|1|control + history + maximum coder output + program workspace|65568|0|17|4|
|2|two-way shared nibble table|0|256|0|0|
|3|32 state maps, 256 u32 entries each|32768|0|0|0|
|4|32 run maps, 64 u32 entries each|8192|0|0|0|
|5|run table, 16Q u32 entries|0|64|0|0|
|6|order-zero map, 65536 u32 entries|262144|0|0|0|
|7|two match tables (4Q u32 each), two 256-entry state maps|2048|32|0|0|
|8|four 104-input first mixers, sets 192/256/2048/512|1251328|0|0|0|
|9|four 5-input middle mixers, same set counts|60160|0|0|0|
|10|one 9-input, one-set top mixer|36|0|0|0|
|11|expected-byte StateMap, 524288 u32 entries|8388608|0|0|0|
|12|five APMs, 246272 contexts *33 u32 entries|32507904|0|0|0|
|13|indirect1[256], indirect2[65536], indirect3[65536], u16|262656|0|0|0|

The memory bound is the **sum of these declarations**, not a guess from input
size or a claimed constant in the program. Reservation 1 covers the fixed
control object, stack, temporary table declaration vectors and program storage;
its `4*S` covers decoded instructions (each logical 9-byte serialized instruction
can occupy a 16-byte host record), and serialization/parsing workspace. Its
`17*N+32` covers raw history/output plus an encoder buffer of at most `16*N+32`.
The coder renormalizes at most twice per bit: the pre-bit interval has at least
2^24 states and a split of probability at least 1/65536 has at least 256 states.
Physical allocator bookkeeping and the caller's already-owned input/program
objects are outside this logical VM reservation. Implementations requiring more
logical state MUST NOT exceed the bound silently.

Primitive definitions and exact loop/tie/update semantics are frozen by
Appendix A. In particular:

* A nibble slot is a check byte plus 15 bit-history states. Lookup uses the high
  B+4 bits and the adjacent slot (`index xor 1`). Both checks are tested in that
  order; on collision the smaller sum of the two buckets in node 1 is evicted,
  with ties choosing the first slot. Its 16 bytes are cleared before setting the
  check. Retained references alias: the 32 lookups/updates MUST be sequential.
* Every context contributes `(p-32768)>>4`, deterministic-only stretch(p), and
  run stretch(p). A state is deterministic iff nonzero and one nibble is zero.
  The shared RNG advances only when the state bucket-growth mask is nonzero.
* StateMap entries pack a 22-bit probability and a 10-bit count. Initial entries
  are `0x80000000`, limit=1023. The reciprocal is floor(131072/(2*n+3)).
* Run entries pack check:16, byte:8, count:8. Lookup never clears on collision;
  byte update changes the previously selected entries before selecting new ones.
* Match tables have four ways, most recent first. Verification checks at most
  `match_verify_limit` bytes **per candidate per model**, not an unbounded suffix.
  Equal verified lengths preserve the more recent candidate. A mismatch advances
  both sides, quarters confidence, and increments misses rather than immediately
  discarding the candidate. `match_minimum[0/1]` and max misses are parameters.
* The first layer consumes 104 inputs, the middle layer four outputs plus bias,
  and the top four middle outputs, four clamped residuals, and bias. Bias=256.
  Selectors choose both corresponding first and middle weight sets. Top's first
  four weights are always initialized to 16384; its remaining five use parameter
  8's initial weight. All other weights use their own parameter initial weight.
* The five APMs have context counts 256,65536,49152,65536,65792 and 33 knots per
  context. All see the same top probability; they are not chained. They update
  only the nearer knot, with ties selecting the upper knot. SSE and APM are the
  same primitive here. Final probability is the weighted six-estimate sum,
  rounded by adding half the sum of blend weights before integer division, then
  saturated to [1,65535].

Parameters, serialized in this order:

* Nine `(rate:u32, gate:u32, initial_weight:i32)` tuples: first layer 0..3,
  middle 4..7, top 8. Rate 0..256, gate 0..65536, weight -65536..65536.
* Six blend weights, each 0..256; their sum MUST be positive.
* `apm_rate` 1..31; two match minima 1..match_verify_limit; max misses 0..255;
  match verification limit 1..65535.

## 4. Bytecode and features

Each of four entry points is a straight-line stack program of at most 4096
instructions. Stack depth is at most 64 and MUST be zero on return. The stack
is freshly empty on entry. An instruction is an opcode byte and a u64 argument.
Unless explicitly used below, the argument MUST be zero.

|Opcode|Mnemonic|Stack effect / meaning|
|---:|---|---|
|0|constant|push argument|
|1|feature|push snapshot feature[argument], argument<32|
|2|add|pop b,a; push a+b|
|3|multiply|pop b,a; push a*b|
|4|bit_xor|pop b,a; push a xor b|
|5|bit_or|pop b,a; push a or b|
|6|bit_and|pop b,a; push a and b|
|7|shift_left|pop b,a; push a<<(b and 63)|
|8|shift_right|pop b,a; push a>>(b and 63)|
|9|minimum|pop b,a; push min(a,b)|
|10|less|pop b,a; push a<b|
|11|equal|pop b,a; push a==b|
|12|select|pop no,yes,condition; push condition!=0 ? yes : no|
|13|hash|pop x; push mix64(x), defined in Appendix A|
|14|store_hash|pop x; hash[argument]=x, argument<32|
|15|store_selector|pop x; selector[argument]=x modulo sets[argument], argument<4|

Selector set counts are `[192,256,2048,512]`. Only `predict` may store selectors
and it MUST store all four exactly once. `init` and `update_byte` MUST store all
32 hashes exactly once and may not store selectors. `update_bit` may store any
hash zero or more times, in order, but no selector. It may be empty. All stores
are to model registers, never memory supplied by the archive.

Feature indices, u64 unless the named history register is narrower:

|Index|Feature|Meaning|
|---:|---|---|
|0..2|last8,hist2,hist3|most recent 24 bytes, newest byte in low bits; initially zero padded|
|3|position|number of complete bytes known|
|4..6|word,previous_word,previous_word2|case-folded word hashes|
|7|lower4|u32 of four most recent ASCII-case-folded bytes|
|8|line_token|first completed word of current line|
|9|class_history|last eight character classes, 24 bits|
|10|follow3|u16 of bytes following the previous 3-byte-context occurrence|
|11..12|number_length,before_number|digit count and byte preceding this digit run|
|13|byte|most recently completed byte|
|14|column_before|position minus line_start before this byte's newline reset|
|15..16|column,above|column after newline reset, and byte at that column of prior line (or zero)|
|17..18|indirect1,indirect2|u16 followers of the current last one/two-byte context|
|19..20|depth,opener|nesting depth and retained opener at min(depth,32)-1 (zero at depth zero)|
|21|in_string|double-quote string flag|
|22..23|indent,counting_indent|current leading space/tab count and still-leading flag|
|24..25|json_key,value_hash|last colon-associated string hash and current value prefix hash|
|26|alnum|ASCII letters/digits/underscore or byte>=128|
|27..28|c0,bit_position|1-prefixed partial byte and next bit index 0..7|
|29|match_set|agreement and selected match-confidence selector, in 0..191|
|30..31|c1,c2|last and penultimate complete bytes|

The text-history generator is specified by `byte_update` in Appendix A, with
hash assignment expressions replaced by program execution. It is intentionally
byte-oriented, not locale-aware Unicode parsing. Character classes are whitespace
(space/tab)=0, newline/CR=1, digit=2, uppercase=3, lowercase=4, quote/apostrophe/
backtick=5, high byte=6, other=7. ASCII case folding adds 32 to A..Z only.
The word multiplier is 0x2f0f3d51; string multiplier is 0x9e3779b97f4a7c15;
value-prefix multiplier is 0xc2b2ae3d27d4eb4f. Escape handling, nesting retention,
line transitions, indirect table update-before-read, and JSON separators MUST
follow that listing in order. Feature snapshots 0..26 update once after the
complete history update, before `update_byte` bytecode. Features 27..31 update
immediately before `predict` bytecode. Other entries see retained snapshots;
`update_bit` sees the snapshot used for the bit just coded.

## 5. Entry points and exact execution order

1. **init:** allocate/initialize declared primitive state after verification.
   Execute init bytecode to set hashes. For i=0..31 select slots with
   `lookup(mix64(hash[i]+0x9e3779b97f4a7c15))`. Select run entries, node=1,
   then execute the prediction sequence below. This happens only for N>0.
2. **predict:** append 32 context triples, order-zero stretch, two long-match
   inputs, two short-match inputs, two expected-byte-map inputs, and bias. Compute
   match_set by Appendix A; update snapshots 27..31; execute predict bytecode.
   Run first mixers, middle mixers and top mixer, in ascending component order;
   query five APMs in declaration order; blend six estimates. Cache all selected
   StateMap/APM/mixer indices and input vectors for the following update.
3. **update_bit(y):** train context maps, shared bit histories and active run
   maps in context order; order-zero; long then short match; active expected-byte
   map; first mixers 0..3; middle 0..3; top; APMs 0..4. Execute update_bit bytecode.
   Then append y to c0 and increment bitpos. At bitpos=8 execute step 4, reset
   c0=1 and bitpos=0. At bitpos=0 or 4 reselect all slots sequentially with
   `lookup(mix64(hash[i]+c0*0x9e3779b97f4a7c15))`. Set node to c0 for bitpos<4,
   else `(1<<(bitpos-4)) | (c0 & ((1<<(bitpos-4))-1))`. Predict the next bit,
   including after the last output bit (this final prediction is part of the
   frozen state transition and work bound).
4. **update_byte:** the completed byte MUST already be in history. Update runs
   using their previously selected entries; shift byte history; update text
   features in Appendix A's order; snapshot features; execute update_byte
   bytecode; update long then short match model; select new run entries. Return
   to step 3, not directly to predict.

Bits are coded most significant first. History reads MUST never include unknown
future bytes. Match lookups use previously completed bytes only. Native pointers
in Appendix A are notation for references to declared table entries/history.

## 6. Serialization

All multibyte integers are little-endian with no padding. Signed weights are
serialized as their u32 bit pattern. No optional fields, extensions, checksums,
host sizes, alignment bytes or trailing bytes are permitted.

```
4 bytes             ASCII HVM1
u32                 table_count = 14
repeat table_count  u64 fixed_bytes; u32 bytes_per_bucket;
                    u32 bytes_per_input_byte; u32 bytes_per_program_byte
repeat 9            u32 rate; u32 gate; i32 initial_weight
repeat 6            u32 blend_weight
u32                 apm_rate
repeat 2            u32 match_minimum
u32                 match_max_misses
u32                 match_verify_limit
repeat 4            # init, predict, update_bit, update_byte
  u32               instruction_count (0..4096)
  repeat count      u8 opcode; u64 argument
```

Thus `S = 160 + 20*14 + 4*4 + 9*sum(instruction_count)`.
The built-in HCM1 program has instruction counts `[96,146,0,547]` and S=7557.
Its initialization writes `mix64(i+1)` into hash i. Its per-byte expressions are
listed in Appendix B, and its predict selectors are match_set, c0,
`c1*8+bitpos`, `(class(c1)*8+class(c2))*8+bitpos`. First mixer parameters are
`(32,896,4096)`, middle `(128,96,8192)`, top `(64,96,0)`, blend `[2,1,2,3,2,2]`,
APM rate=5, match minima=[32,5], max misses=16, verification cap=65535.

## 7. Verification and hostile-archive budgets

The caller supplies independent memory, work-per-byte, initialization-work,
serialized-program-size and output-size budgets. An archive MUST NOT be allowed
to raise them. Defaults in the C++ API are policy defaults, not format limits.

Before allocating model tables, history, or coder output, the decoder MUST:

1. Bound serialized program size before parsing. Enforce table count and the
   instruction-count limits before allocating decoded instruction vectors.
   Program parsing itself is bounded by the caller's program-size budget. At
   deserialization, check the declarations' N=0 memory reservation before
   constructing dynamic program storage; the final raw-size check still occurs
   when an actual payload is supplied.
2. Validate magic, exact length, every declaration, parameter ranges, opcode,
   reserved operands, feature indices, store destinations, stack effects and
   required outputs. No unexecuted malformed instructions are allowed.
3. Parse N and require N<2^31 and N<=output budget. Reject unsupported address
   space. Compute all products/sums with checked u64 arithmetic; overflow rejects.
4. Compute M as the sum of declarations. Require M<=memory budget.
5. Compute the following **conservative abstract-work certificate**, including
   internal primitive loops, and require it fits both work budgets.

One work unit is one bytecode instruction (including its bounded stack and
dispatch work), or one primitive scalar integer operation, comparison, or table
read/write. These are abstract VM costs, not CPU instructions or timing claims.
Every unit expands to bounded constant host work; no unit conceals a
data-dependent loop. Primitive allowances below conservatively count their
scalar operations; expression bytecode is charged separately:

|Primitive schedule|Bound|
|---|---:|
|all bit prediction and learning, including 32 contexts, StateMaps, RNG, 9 mixers, 5 APMs, match length-bucket loops, two possible coder renormalizations and nibble lookups|131072 per bit|
|byte feature update, run entries, snapshot and match bookkeeping|16384 per byte|
|one match candidate's verification and branch/index overhead|16*L+64|
|one byte in a match hash's minimum-context loop|32|
|one bytecode instruction|1|
|initialization (fills, APM knots, ROM generation, bytecode)|8*M+2000000+I_init|

For entry instruction counts I and verification cap L:

```
W_byte = 8*131072 + 16384
       + 8*I_predict + 8*I_update_bit + I_update_byte
       + 2 models * 4 ways * (16*L + 64)
       + 32*(minimum_long + minimum_short)
W_init = 8*M + 2000000 + I_init
W_total <= W_init + N*W_byte
```

The 131072-bit allowance contains at most 445 mixer inputs processed in both
prediction and update, each with constant work; 32 state/run pipelines; the
constant-size probability/selector machinery; at most 16 iterations in each
match length bucket; and 64 slot lookups per byte. It does **not** hide suffix
scans: the potentially dominant 8*L match verification iterations are explicitly
charged separately. No primitive has an input-dependent loop outside these
bounds. Table construction iterates by declared capacity and is charged to
initialization. The eight-work-units-per-reserved-byte allowance covers zero
fills, per-entry StateMap setup, and APM knot construction (at most 32 scalar
operations per four-byte entry); it conservatively also charges unused output
workspace. Initial prediction is included in the additional 2000000-unit
allowance.
The final post-output prediction is included in the eight bit steps per byte.
`verify` exposes M,W_byte,W_init; a caller may also check the total-work bound
using checked arithmetic. Verification does not allocate model-sized state.

A valid program exceeding a caller budget MUST be rejected before model-sized
allocation, rather than slowed down, silently downgraded, or executed partly.
Output bytes are untrusted until the embedding archive's integrity check passes.
The standalone coder does not authenticate data or detect every corrupt payload.

## 8. Arithmetic coder interface and payload

Predict returns p=P(bit=1)*65536 in [1,65535]. Encode/decode consume exactly one
bit before invoking update_bit with that bit. The interval is inclusive u32
`[x1,x2]`, initially `[0,0xffffffff]`:

```
mid = x1 + u32((u64(x2-x1)*p)>>16)
bit 1: x2=mid
bit 0: x1=mid+1
while high_byte(x1)==high_byte(x2):
    encoder emits high_byte(x2)
    x1 = u32(x1<<8); x2 = u32((x2<<8)|255)
encoder finish: emit high_byte(x1), x1<<=8, four times
```

Decoder reads four big-endian bytes into x, chooses bit 1 iff x<=mid, and
renormalizes identically while shifting in another byte. A missing arithmetic
byte MUST reject (no synthetic zero padding). The payload is ASCII `HCM1`,
canonical unsigned LEB128 N, one byte B, then arithmetic bytes. An empty input
has no arithmetic bytes. B MUST equal the function in section 3. LEB128 is at
most ten bytes, cannot overflow u64, and cannot have a redundant zero terminal
byte. Nonempty arithmetic bodies contain at least four bytes. Payload framing
is byte-identical to native HCM1 for hcm1_program(); no HCP1 priming is defined.

## 9. HALO codec 17: `hvm`

Codec 17 is named `hvm`. Solid references use `solid-hvm-v1`. Existing codec 15
`cm`, codec 16 `cm-primed`, HCM1/HCP1 arithmetic streams and HVM1 program
serialization remain unchanged.

```
HVC1 | kind:u8 | model reference | HCM1 arithmetic stream
                    |
             reconstruct program
                    |
         verify(N, caller budgets) --reject--> no predictor/history allocation
                    |
             canonical SHA-256
                    |
         audited builtin? --yes--> native HCM1
                    |
                    no
                    v
               interpreter
```

All lengths are canonical unsigned LEB128 as in section 8. All other multibyte
integers are little-endian. The model-reference kind is:

* **0 BUILTIN:** exactly 32 bytes, SHA-256 of the canonical serialized HVM1
  program. Resolve only in the frozen registry below. Unknown hashes MUST reject
  with an unknown-builtin error; they cannot trigger network or file lookup.
* **1 PATCH:** 32-byte builtin hash, patch-byte-count LEB128, then exactly that
  many patch bytes. Resolve the hash first; apply the patch to a fresh copy of
  that program, never to shared registry state. The patch format below permits
  parameter and expression changes, not changes to state declarations/topology.
* **2 EMBEDDED:** serialized-program-byte-count LEB128, then the complete canonical
  serialized HVM1 program. Its full byte count is stored and charged. There is
  no implied registry lookup or deduction of its cost from compression metrics.

The next bytes after the reference are the section-8 arithmetic stream. There
is no separate stream length: the container chunk bounds it. Container payload
SHA-256 covers the reference and arithmetic bytes together; the decoded chunk
hash and file hashes retain their existing meanings.

### 9.1 Frozen builtin registry and native equivalence

The initial registry has exactly one program: `hcm1_program()`, with the 7,557-byte
serialization specified in section 6. Registry entries bind immutable program
bytes to their SHA-256, not a mutable model name. Its audited native equivalent
is `halo::cm`'s unprimed HCM1 implementation. A future registry addition MUST
publish another immutable canonical program; it MUST NOT reinterpret an existing
hash.

```
hcm1 SHA-256 = 489acf9141aae31eb54be491a6ff8762621ef880fc9785a405c319f5804028b1
```

The complete reference envelope occupies 37 bytes for BUILTIN, 44 bytes for a
one-parameter PATCH (APM rate 5 → 4), and 7,564 bytes for an
EMBEDDED hcm1 program. These counts include HVC1 and the kind, but exclude the
arithmetic stream. The implementation pins this hash independently of the
program builder and rejects a registry/serialization mismatch.

After resolving a reference, including PATCH and EMBEDDED, the decoder MUST parse
the arithmetic raw size and table bits, and run the complete section-7 verifier
with caller budgets before allocating predictor tables, history, or output.
Program parsing and patch workspace are bounded by `program_bytes`; patch entry
counts and instruction counts are checked before instruction-vector allocation.
The patch length and reconstructed canonical program length must each fit
`program_bytes`. The initial builtin is verified before copying it for a patch.
The caller may lower budgets; an archive cannot raise them.

Only then compute SHA-256 of the reconstructed canonical serialization. If it
equals an audited builtin, execution MAY use that builtin's native implementation;
otherwise it MUST execute the interpreter. Native dispatch does not bypass
memory, output, work-per-byte, or initialization-work checks. An unchanged PATCH
or a byte-identical EMBEDDED builtin therefore has the same native semantics as
BUILTIN. Arbitrary valid carried programs remain supported by the interpreter.

### 9.2 Compact declarative patch format

```
u8 operation_count (0..42)
repeat operation_count, strictly increasing key:
  u8 key
  if key < 38:
    u32 replacement_parameter_bits
  else:
    LEB128 instruction_count (0..4096)
    repeat instruction_count:
      u8 opcode
      u64 argument
```

Parameter keys 0..26 enumerate the nine mixer tuples in section-6 order:
`rate, gate, initial_weight` for each mixer. Weights use their signed i32 bit
patterns. Keys 27..32 are the six blend weights; key 33 is APM rate; keys 34..35
are the two match minima; key 36 is max misses; key 37 is verification limit.
Keys 38..41 replace an entire `init`, `predict`, `update_bit`, or `update_byte`
expression program, respectively. Even an empty replacement is charged for its
key and instruction count. Expressions must retain the verifier's required
outputs and stack constraints.

Duplicate, descending, unknown or redundant keys, trailing bytes, invalid
instructions/parameters, budget violations and malformed lengths MUST reject.
A zero-operation patch is valid and names the unchanged builtin. Every applied
patch MUST pass the same verifier as an embedded program; there is no privileged
patch execution path. This representation keeps single scalar changes compact
while allowing arbitrary valid replacement expressions.

### 9.3 Encoder policy (nonnormative)

`pack --codec auto` never selects codec 17; `--codec hvm` emits the BUILTIN
reference explicitly. Authored PATCH and EMBEDDED programs are decodable by any
conforming reader.

An automatic PATCH search was measured and removed. Two variants, an APM rate of 4
and halved mixer rates, were tried on solid groups of at least 256 KiB. Counting the full
HVC1 envelope, they lost to plain codec 15 on both pinned corpora: B3 43,031 and
43,245 B versus 42,864 B, and B4 6,995 and 7,110 B versus 6,960 B. Two interpreted
passes cost 169 s on B3 and 117 s on B4, more than a default pack. A future search
should only be reintroduced with evidence that it wins.

## Appendix A. Frozen primitive and scheduling algorithms (normative)

The following C++20 integer listing is part of this specification, not a link
to mutable implementation. The type/overflow rules in section 2 take precedence
where host syntax is merely notation. `Program`, `Feature`, `Op` and `Entry`
refer exactly to the fields/enumerations above. Standard min/max/clamp,
fixed-width integers and vector indexing have their ordinary mathematical
meanings. Storage addresses are not part of the format. Components MUST NOT
be reordered or updates fused across aliasing references. Allocation mechanics,
headers, comments and namespace spellings are nonnormative; all numerical
algorithms, initial values, lookup ordering and state transitions are normative.

```cpp
#include "halo_vm.hpp"

#include <bit>
#include <limits>
#include <string>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace halo::vm {
namespace {

// ---------------------------------------------------------------------------
// Logistic domain. Probabilities are 16-bit (P(bit=1) * 65536, in [1, 65535]);
// the stretch domain is ln(p / (1 - p)) * 256, clamped to +-kStretchMax.
// Both tables are built with integer arithmetic only.

constexpr int kStretchMax = 3071;

constexpr std::array<int, 49> kSquashKnots = {
    1, 1, 1, 2, 3, 5, 8, 13, 22, 36, 60, 98, 162, 267, 439, 720, 1179,
    1921, 3108, 4971, 7812, 11955, 17625, 24743, 32768, 40793, 47911, 53581, 57724, 60565, 62428, 63615, 64357,
    64816, 65097, 65269, 65374, 65438, 65476, 65500, 65514, 65523, 65528, 65531, 65533, 65534, 65535, 65535, 65535,
};

int squash_slow(int d) {
    d = std::clamp(d, -kStretchMax, kStretchMax);
    const int shifted = d + 3072;
    const int k = shifted >> 7;
    const int frac = shifted & 127;
    const int v = kSquashKnots[k] + (((kSquashKnots[k + 1] - kSquashKnots[k]) * frac) >> 7);
    return std::clamp(v, 1, 65535);
}

struct Tables {
    std::array<std::uint16_t, 2 * kStretchMax + 1> squash{};
    std::array<std::int16_t, 65536> stretch{};
    std::array<std::uint32_t, 1024> reciprocal{};

    Tables() {
        for (int d = -kStretchMax; d <= kStretchMax; ++d) squash[d + kStretchMax] = static_cast<std::uint16_t>(squash_slow(d));
        int next = 0;
        for (int d = -kStretchMax; d <= kStretchMax; ++d) {
            const int bucket = squash_slow(d);
            for (int j = next; j <= bucket; ++j) stretch[j] = static_cast<std::int16_t>(d);
            next = std::max(next, bucket + 1);
        }
        for (int j = next; j < 65536; ++j) stretch[j] = kStretchMax;
        for (int n = 0; n < 1024; ++n) reciprocal[n] = static_cast<std::uint32_t>(131072 / (2 * n + 3));
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

inline int squash(int d) {
    d = std::clamp(d, -kStretchMax, kStretchMax);
    return tables().squash[d + kStretchMax];
}

inline int stretch(int p16) { return tables().stretch[p16]; }

inline std::uint64_t mix64(std::uint64_t x) {
    x ^= x >> 31;
    x *= 0x7fb5d329728ea185ULL;
    x ^= x >> 27;
    x *= 0x81dadef4bc2dd44dULL;
    x ^= x >> 33;
    return x;
}

// ---------------------------------------------------------------------------
// Adaptive probability per context: 22-bit probability + 10-bit hit count.
// The update rate is 1/(n+1.5) until the count reaches `limit`.
class StateMap {
public:
    StateMap(std::size_t contexts, std::uint32_t limit) : t_(contexts, (1U << 31)), limit_(limit) {}

    int p(std::size_t cx) {
        cx_ = cx;
        return static_cast<int>(t_[cx] >> 16);
    }

    void update(int y) {
        std::uint32_t& e = t_[cx_];
        const std::uint32_t n = e & 1023;
        const std::int64_t p22 = e >> 10;
        const std::int64_t target = y ? (1 << 22) - 1 : 0;
        const std::int64_t next = p22 + (((target - p22) * tables().reciprocal[n]) >> 16);
        e = (static_cast<std::uint32_t>(next) << 10) | (n < limit_ ? n + 1 : n);
    }

private:
    std::vector<std::uint32_t> t_;
    std::uint32_t limit_;
    std::size_t cx_ = 0;
};

// Bit history: a nonstationary (n0, n1) pair in one byte. Each count is a
// 4-bit bucket; buckets 0-8 are exact and higher buckets are log-spaced
// (10, 12, 16, 24, 32, 48, 64) and advanced with probability 1/width from a
// deterministic generator, so long-deterministic contexts stay separable from
// merely frequent ones. Observing a bit roughly halves the opposite count.
constexpr std::array<std::uint8_t, 16> kHalvedBucket = {0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 11, 12, 13};
constexpr std::array<std::uint8_t, 16> kBucketStepMask = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 3, 7, 7, 15, 15, 0};

inline std::uint8_t next_state(std::uint8_t s, int y, std::uint32_t& rng) {
    int n0 = s >> 4;
    int n1 = s & 15;
    auto grow = [&rng](int bucket) {
        if (bucket >= 15) return bucket;
        const std::uint32_t mask = kBucketStepMask[bucket];
        if (mask == 0) return bucket + 1;
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        return (rng & mask) == 0 ? bucket + 1 : bucket;
    };
    if (y) {
        n1 = grow(n1);
        n0 = kHalvedBucket[n0];
    } else {
        n0 = grow(n0);
        n1 = kHalvedBucket[n1];
    }
    return static_cast<std::uint8_t>((n0 << 4) | n1);
}

// ---------------------------------------------------------------------------
// Gated linear mixer in the stretch domain with selectable weight sets.
// Weights are 16.16 fixed point; `rate` scales the error step, and updates are
// skipped when |error| < `gate` so the flood of near-certain bits on redundant
// data does not drag well-trained weights around.
class Mixer {
public:
    Mixer(int inputs, int sets, int rate, int gate, int init_weight)
        : n_(inputs), rate_(rate), gate_(gate), w_(static_cast<std::size_t>(inputs) * sets, init_weight) {}

    int mix(const int* x, int set) {
        x_ = x;
        base_ = static_cast<std::size_t>(set) * n_;
        std::int64_t dot = 0;
        for (int i = 0; i < n_; ++i) dot += static_cast<std::int64_t>(x[i]) * w_[base_ + i];
        const int out = static_cast<int>(std::clamp<std::int64_t>(dot >> 16, -kStretchMax, kStretchMax));
        pr_ = squash(out);
        return out;
    }

    void update(int y) {
        if (x_ == nullptr) return;
        const std::int64_t err = (static_cast<std::int64_t>(y) << 16) - pr_;
        if (err < gate_ && err > -gate_) return;
        const std::int64_t step = err * rate_;
        for (int i = 0; i < n_; ++i) {
            w_[base_ + i] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(w_[base_ + i]) +
                static_cast<std::uint32_t>((static_cast<std::int64_t>(x_[i]) * step) >> 22));
        }
    }

    // Sets input `i`'s weight in every weight set (non-uniform initialization).
    void set_input_weight(int i, int weight) {
        for (std::size_t base = 0; base < w_.size(); base += static_cast<std::size_t>(n_)) w_[base + static_cast<std::size_t>(i)] = weight;
    }

private:
    int n_;
    std::int64_t rate_;
    std::int64_t gate_;
    std::vector<std::int32_t> w_;
    const int* x_ = nullptr;
    std::size_t base_ = 0;
    int pr_ = 32768;
};

// Secondary estimation: refines a probability by context with 33 interpolated
// buckets. Entries are 22-bit so updates keep moving down to ~1/65536.
class Apm {
public:
    Apm(std::size_t contexts, int rate) : t_(contexts * 33), rate_(rate) {
        for (std::size_t c = 0; c < contexts; ++c) {
            for (int j = 0; j < 33; ++j) t_[c * 33 + j] = static_cast<std::uint32_t>(squash(j * 192 - 3072)) << 6;
        }
    }

    int p(int pr, std::size_t cx) {
        const int s = std::clamp(stretch(pr), -3071, 3071) + 3072;
        const int lo = s / 192;
        const int w = s % 192;
        idx_ = cx * 33 + lo;
        w_ = w;
        const std::uint64_t mixed = static_cast<std::uint64_t>(t_[idx_]) * (192 - w) + static_cast<std::uint64_t>(t_[idx_ + 1]) * w;
        return std::clamp(static_cast<int>((mixed / 192) >> 6), 1, 65535);
    }

    void update(int y) {
        const std::int64_t target = y ? (1 << 22) - 1 : 0;
        const std::size_t near = w_ < 96 ? idx_ : idx_ + 1;
        t_[near] = static_cast<std::uint32_t>(t_[near] + ((target - static_cast<std::int64_t>(t_[near])) >> rate_));
    }

private:
    std::vector<std::uint32_t> t_;
    int rate_;
    std::size_t idx_ = 0;
    int w_ = 0;
};

// ---------------------------------------------------------------------------
// Hashed nibble-bucket table: each slot holds a check byte and 15 bit histories
// (one per node of a nibble's binary tree). Two-way set associative.
class HashTable {
public:
    explicit HashTable(int bits) : bits_(bits), slots_(std::size_t{1} << bits) {}

    std::uint8_t* lookup(std::uint64_t hash) {
        const std::size_t i0 = static_cast<std::size_t>(hash >> (64 - bits_));
        const std::size_t i1 = i0 ^ 1;
        const auto check = static_cast<std::uint8_t>((hash >> 8) | 1);
        if (slots_[i0][0] == check) return slots_[i0].data();
        if (slots_[i1][0] == check) return slots_[i1].data();
        auto priority = [](const std::array<std::uint8_t, 16>& slot) { return (slot[1] >> 4) + (slot[1] & 15); };
        auto& victim = priority(slots_[i0]) <= priority(slots_[i1]) ? slots_[i0] : slots_[i1];
        victim.fill(0);
        victim[0] = check;
        return victim.data();
    }

private:
    int bits_;
    std::vector<std::array<std::uint8_t, 16>> slots_;
};

// ---------------------------------------------------------------------------
// Match model: predicts the byte following the most recent occurrence of the
// current context; `min_len` selects how much context a candidate needs.
// A mismatch does not drop the candidate: both sides advance (a substitution),
// confidence decays, and the candidate is dropped only after repeated misses
// or when the hash finds a longer verified match. Versioned data is mostly
// small substitutions, so this resumes prediction right after an edit.
class MatchModel {
public:
    MatchModel(int bits, int min_len, int max_misses, std::uint32_t verify_limit)
        : bits_(bits), min_len_(min_len), max_misses_(max_misses), verify_limit_(verify_limit),
          table_((std::size_t{1} << bits) * kWays, 0), sm_(4 * 32 * 2, 1023) {}

    // Called at each byte boundary with the history so far (pos = bytes known).
    void update_byte(const std::uint8_t* buf, std::size_t pos) {
        if (ptr_ != 0) {
            if (!miss_in_byte_ && buf[ptr_] == buf[pos - 1]) {
                if (len_ < 65535) ++len_;
                if (misses_ > 0 && len_ >= 16) misses_ = 0;
            } else {
                ++misses_;
                len_ >>= 2;
            }
            if (misses_ > max_misses_) {
                ptr_ = 0;
                len_ = 0;
                misses_ = 0;
            } else {
                ++ptr_;
            }
        }
        miss_in_byte_ = false;
        if (pos >= static_cast<std::size_t>(min_len_)) {
            std::uint64_t h = 0;
            for (int i = 1; i <= min_len_; ++i) h = (h + buf[pos - i] + 1) * 0x9E3779B97F4A7C15ULL;
            const std::size_t bucket = static_cast<std::size_t>(mix64(h) >> (64 - bits_)) * kWays;
            if (ptr_ == 0 || misses_ > 0 || len_ < static_cast<std::uint32_t>(min_len_)) {
                // Take the longest verified candidate; ties go to the most recent.
                std::uint32_t best_ptr = 0;
                std::uint32_t best_len = 0;
                for (int way = 0; way < kWays; ++way) {
                    const std::uint32_t candidate = table_[bucket + way];
                    if (candidate == 0 || candidate >= pos || candidate == ptr_) continue;
                    std::uint32_t n = 0;
                    while (n < verify_limit_ && n < candidate && buf[candidate - 1 - n] == buf[pos - 1 - n]) ++n;
                    if (n > best_len) {
                        best_len = n;
                        best_ptr = candidate;
                    }
                }
                if (best_len >= static_cast<std::uint32_t>(min_len_) && (ptr_ == 0 || best_len > len_)) {
                    ptr_ = best_ptr;
                    len_ = best_len;
                    misses_ = 0;
                }
            }
            if (table_[bucket] != pos) {
                for (int way = kWays - 1; way > 0; --way) table_[bucket + way] = table_[bucket + way - 1];
                table_[bucket] = static_cast<std::uint32_t>(pos);
            }
        }
        predicted_ = ptr_ != 0 ? buf[ptr_] : 0;
    }

    static int length_bucket(std::uint32_t len) {
        if (len < 16) return static_cast<int>(len);
        int bucket = 16;
        for (std::uint32_t v = len >> 4; v > 1 && bucket < 31; v >>= 1) ++bucket;
        return bucket;
    }

    // Appends inputs; returns the expected bit (or -1 when no prediction).
    int predict(int c0, int bitpos, int* inputs, int& n) {
        expected_ = -1;
        if (ptr_ != 0 && !miss_in_byte_ && ((predicted_ + 256) >> (8 - bitpos)) == c0) expected_ = (predicted_ >> (7 - bitpos)) & 1;
        if (expected_ < 0) {
            inputs[n++] = 0;
            inputs[n++] = 0;
            set_ = 0;
            return -1;
        }
        const int bucket = length_bucket(len_);
        const int misses = std::min<int>(misses_, 3);
        set_ = misses ? 1 + std::min(bucket, 14) : 16 + std::min(bucket, 15);
        const int p = sm_.p(static_cast<std::size_t>((misses * 32 + bucket) * 2 + expected_));
        inputs[n++] = stretch(p);
        inputs[n++] = ((expected_ ? 1 : -1) * std::min(bucket * 96, kStretchMax)) >> misses;
        return expected_;
    }

    void update_bit(int y) {
        if (expected_ >= 0) {
            sm_.update(y);
            if (y != expected_) miss_in_byte_ = true;
        }
    }

    // Mixer weight-set selector in [0, 32).
    int set() const { return set_; }
    int expected() const { return expected_; }
    int predicted() const { return predicted_; }

private:
    int bits_;
    int min_len_;
    std::uint32_t max_misses_;
    static constexpr int kWays = 4;
    std::uint32_t verify_limit_;
    std::vector<std::uint32_t> table_;
    StateMap sm_;
    std::uint32_t len_ = 0;
    std::uint32_t ptr_ = 0;
    std::uint32_t misses_ = 0;
    bool miss_in_byte_ = false;
    int predicted_ = 0;
    int expected_ = -1;
    int set_ = 0;
};

// ---------------------------------------------------------------------------

constexpr int kNumHashed = 32;
constexpr int kNumInputs = 104;
constexpr int kSharedTableExtraBits = 4;

class Predictor {
public:
    explicit Predictor(int table_bits, const Program& program)
        : program_(program), table_(table_bits + kSharedTableExtraBits),
          order0_(256 * 256, 1023),
          long_match_(table_bits, program.match_minimum[0], program.match_max_misses, program.match_verify_limit),
          short_match_(table_bits, program.match_minimum[1], program.match_max_misses, program.match_verify_limit),
          mix_match_(kNumInputs, 64 * 3, program.mixers[0].rate, program.mixers[0].gate, program.mixers[0].initial_weight),
          mix_c0_(kNumInputs, 256, program.mixers[1].rate, program.mixers[1].gate, program.mixers[1].initial_weight),
          mix_c1_(kNumInputs, 256 * 8, program.mixers[2].rate, program.mixers[2].gate, program.mixers[2].initial_weight),
          mix_class_(kNumInputs, 64 * 8, program.mixers[3].rate, program.mixers[3].gate, program.mixers[3].initial_weight),
          middle_{
              Mixer(5, 64 * 3, program.mixers[4].rate, program.mixers[4].gate, program.mixers[4].initial_weight),
              Mixer(5, 256, program.mixers[5].rate, program.mixers[5].gate, program.mixers[5].initial_weight),
              Mixer(5, 256 * 8, program.mixers[6].rate, program.mixers[6].gate, program.mixers[6].initial_weight),
              Mixer(5, 64 * 8, program.mixers[7].rate, program.mixers[7].gate, program.mixers[7].initial_weight),
          },
          top_(9, 1, program.mixers[8].rate, program.mixers[8].gate, program.mixers[8].initial_weight),
          emap_(256 * 8 * 256, 1023),
          apm_c0_(256, program.apm_rate),
          apm_c1_(65536, program.apm_rate),
          apm_match_(64 * 3 * 256, program.apm_rate),
          apm_c2_(65536, program.apm_rate),
          apm_byte_(257 * 256, program.apm_rate) {
        maps_.reserve(kNumHashed);
        run_maps_.reserve(kNumHashed);
        for (int i = 0; i < kNumHashed; ++i) {
            maps_.emplace_back(256, 1023);
            run_maps_.emplace_back(64, 1023);
            slots_[i] = nullptr;
        }
        run_bits_ = table_bits + kSharedTableExtraBits;
        runs_.assign(std::size_t{1} << run_bits_, 0);
        // The top layer starts by passing middle outputs through; skip terms start at zero.
        for (int i = 0; i < 4; ++i) top_.set_input_weight(i, 1 << 14);
    }

    int p() const { return pr_; }

    void update(int y, const std::uint8_t* buf, std::size_t pos) {
        // Learn from the bit just coded.
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint8_t& state = slots_[i][node_];
            maps_[i].update(y);
            state = next_state(state, y, rng_);
            if (run_active_[i]) run_maps_[i].update(y);
        }
        order0_.update(y);
        long_match_.update_bit(y);
        short_match_.update_bit(y);
        if (emap_active_) emap_.update(y);
        mix_match_.update(y);
        mix_c0_.update(y);
        mix_c1_.update(y);
        mix_class_.update(y);
        for (auto& middle : middle_) middle.update(y);
        top_.update(y);
        apm_c0_.update(y);
        apm_c1_.update(y);
        apm_match_.update(y);
        apm_c2_.update(y);
        apm_byte_.update(y);

        execute(Entry::update_bit);
        c0_ = (c0_ << 1) | y;
        ++bitpos_;
        if (bitpos_ == 8) {
            byte_update(buf, pos);
            c0_ = 1;
            bitpos_ = 0;
        }
        if (bitpos_ == 0 || bitpos_ == 4) {
            for (int i = 0; i < kNumHashed; ++i) {
                slots_[i] = table_.lookup(mix64(hashes_[i] + static_cast<std::uint64_t>(c0_) * 0x9E3779B97F4A7C15ULL));
            }
        }
        node_ = bitpos_ < 4 ? c0_ : ((1 << (bitpos_ - 4)) | (c0_ & ((1 << (bitpos_ - 4)) - 1)));
        predict();
    }

    void start() {
        execute(Entry::init);
        for (int i = 0; i < kNumHashed; ++i) {
            slots_[i] = table_.lookup(mix64(hashes_[i] + 0x9E3779B97F4A7C15ULL));
        }
        lookup_runs();
        node_ = 1;
        predict();
    }

private:
    const Program& program_;
    std::array<std::uint64_t, static_cast<std::size_t>(Feature::count)> features_{};
    std::array<int, 4> selectors_{};

    void execute(Entry entry) {
        std::array<std::uint64_t, 64> stack;
        std::size_t n = 0;
        for (const auto& ins : program_.code[static_cast<std::size_t>(entry)]) {
            const auto a = ins.argument;
            switch (ins.op) {
            case Op::constant: stack[n++] = a; break;
            case Op::feature: stack[n++] = features_[a]; break;
            case Op::hash: stack[n - 1] = mix64(stack[n - 1]); break;
            case Op::store_hash: hashes_[a] = stack[--n]; break;
            case Op::store_selector: {
                constexpr std::uint64_t sets[] = {192, 256, 2048, 512};
                selectors_[a] = static_cast<int>(stack[--n] % sets[a]); break;
            }
            case Op::select: {
                const auto no = stack[--n]; const auto yes = stack[--n];
                stack[n - 1] = stack[n - 1] ? yes : no; break;
            }
            default: {
                const auto right = stack[--n]; auto& left = stack[n - 1];
                switch (ins.op) {
                case Op::add: left += right; break;
                case Op::multiply: left *= right; break;
                case Op::bit_xor: left ^= right; break;
                case Op::bit_or: left |= right; break;
                case Op::bit_and: left &= right; break;
                case Op::shift_left: left <<= (right & 63); break;
                case Op::shift_right: left >>= (right & 63); break;
                case Op::minimum: left = std::min(left, right); break;
                case Op::less: left = left < right; break;
                case Op::equal: left = left == right; break;
                default: throw std::runtime_error("invalid HVM1 opcode");
                }
            }
            }
        }
    }

    // One table shared by every hashed context (the context id is part of each
    // hash), so dense contexts get room that sparse ones would waste.
    HashTable table_;
    std::vector<StateMap> maps_;
    std::array<std::uint8_t*, kNumHashed> slots_{};
    // Run model: per context, the last byte seen there and its repeat count.
    std::vector<std::uint32_t> runs_;
    std::vector<StateMap> run_maps_;
    std::array<std::uint32_t*, kNumHashed> run_entries_{};
    std::array<std::uint32_t, kNumHashed> run_checks_{};
    std::array<bool, kNumHashed> run_active_{};
    int run_bits_ = 12;
    std::uint32_t rng_ = 0x9E3779B9U;

    void lookup_runs() {
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint64_t h = mix64(hashes_[i] ^ 0x5bd1e9955bd1e995ULL);
            run_entries_[i] = &runs_[static_cast<std::size_t>(h >> (64 - run_bits_))];
            run_checks_[i] = static_cast<std::uint32_t>(h & 0xffff);
        }
    }

    void update_runs(std::uint8_t c) {
        for (int i = 0; i < kNumHashed; ++i) {
            std::uint32_t& e = *run_entries_[i];
            const std::uint32_t count = e & 255;
            if ((e >> 16) == run_checks_[i] && count != 0 && ((e >> 8) & 255) == c) {
                if (count < 255) ++e;
            } else {
                e = (run_checks_[i] << 16) | (static_cast<std::uint32_t>(c) << 8) | 1;
            }
        }
    }
    std::array<std::uint64_t, kNumHashed> hashes_{};
    StateMap order0_;
    MatchModel long_match_;
    MatchModel short_match_;
    Mixer mix_match_;
    Mixer mix_c0_;
    Mixer mix_c1_;
    Mixer mix_class_;
    // Middle layer: each first-layer selector also picks a weight set over all
    // first-layer outputs; the top layer combines middle outputs and skip terms.
    std::array<Mixer, 4> middle_;
    Mixer top_;
    StateMap emap_;
    bool emap_active_ = false;
    Apm apm_c0_;
    Apm apm_c1_;
    Apm apm_match_;
    Apm apm_c2_;
    Apm apm_byte_;
    std::array<int, kNumInputs> inputs_{};
    std::array<int, 5> first_outputs_{};
    std::array<int, 9> top_inputs_{};


    static int char_class(int c) {
        if (c == ' ' || c == '\t') return 0;
        if (c == '\n' || c == '\r') return 1;
        if (c >= '0' && c <= '9') return 2;
        if (c >= 'A' && c <= 'Z') return 3;
        if (c >= 'a' && c <= 'z') return 4;
        if (c == '"' || c == '\'' || c == '`') return 5;
        if (c >= 128) return 6;
        return 7;
    }

    int c0_ = 1;
    int bitpos_ = 0;
    int node_ = 1;
    int pr_ = 32768;
    std::uint64_t last8_ = 0;
    std::uint64_t word_ = 0;
    std::uint64_t prev_word_ = 0;
    std::size_t line_start_ = 0;
    std::size_t prev_line_start_ = 0;
    std::size_t prev_line_len_ = 0;
    std::array<std::uint16_t, 256> indirect1_{};
    std::vector<std::uint16_t> indirect2_ = std::vector<std::uint16_t>(65536, 0);
    std::array<std::uint8_t, 32> openers_{};
    int depth_ = 0;
    bool in_string_ = false;
    bool escape_ = false;
    int indent_ = 0;
    bool counting_indent_ = true;
    std::uint64_t hist2_ = 0;  // bytes 9..16 back
    std::uint64_t prev_word2_ = 0;
    std::uint32_t lower4_ = 0;
    std::uint64_t line_token_ = 0;  // first word of the current line
    bool line_token_done_ = false;
    std::uint32_t class_hist_ = 0;
    std::vector<std::uint16_t> indirect3_ = std::vector<std::uint16_t>(65536, 0);
    int number_len_ = 0;
    std::uint8_t before_number_ = 0;
    std::uint64_t hist3_ = 0;  // bytes 17..24 back
    std::uint64_t string_hash_ = 0;
    std::uint64_t last_string_ = 0;
    std::uint64_t json_key_ = 0;
    std::uint64_t value_hash_ = 0;

    void byte_update(const std::uint8_t* buf, std::size_t pos) {
        const std::uint8_t c = buf[pos - 1];
        update_runs(c);
        hist3_ = (hist3_ << 8) | (hist2_ >> 56);
        hist2_ = (hist2_ << 8) | (last8_ >> 56);
        last8_ = (last8_ << 8) | c;
        const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 128 || c == '_';
        if (alnum) {
            const std::uint8_t lower = (c >= 'A' && c <= 'Z') ? static_cast<std::uint8_t>(c + 32) : c;
            word_ = (word_ + lower + 1) * 0x2F0F3D51ULL;
        } else if (word_ != 0) {
            if (!line_token_done_) line_token_ = word_;
            prev_word2_ = prev_word_;
            prev_word_ = word_;
            word_ = 0;
            line_token_done_ = true;
        }
        if (c == '\n') {
            line_token_ = 0;
            line_token_done_ = false;
        }
        lower4_ = (lower4_ << 8) | ((c >= 'A' && c <= 'Z') ? c + 32U : c);
        class_hist_ = ((class_hist_ << 3) | static_cast<std::uint32_t>(char_class(c))) & 0xffffff;
        if (c >= '0' && c <= '9') {
            if (number_len_ == 0) before_number_ = static_cast<std::uint8_t>(last8_ >> 8);
            if (number_len_ < 255) ++number_len_;
        } else {
            number_len_ = 0;
        }
        {
            // Indirect order 3: what followed the previous occurrence of the 3 bytes before c.
            const auto key_prev = static_cast<std::size_t>(mix64((last8_ >> 8) & 0xffffff) >> 48);
            indirect3_[key_prev] = static_cast<std::uint16_t>((indirect3_[key_prev] << 8) | c);
        }
        const std::uint64_t last3 = last8_ & 0xffffff;
        const std::uint16_t follow3 = indirect3_[static_cast<std::size_t>(mix64(last3) >> 48)];
        const std::size_t column_before = pos - line_start_;
        if (c == '\n') {
            prev_line_start_ = line_start_;
            prev_line_len_ = pos - line_start_;
            line_start_ = pos;
        }
        const std::size_t column = pos - line_start_;
        const std::uint8_t above = column < prev_line_len_ ? buf[prev_line_start_ + column] : 0;

        // Indirect: what followed the previous occurrences of the last one/two bytes.
        const auto prev1 = static_cast<std::uint8_t>(last8_ >> 8);
        const auto prev2 = static_cast<std::uint16_t>(last8_ >> 8);
        indirect1_[prev1] = static_cast<std::uint16_t>((indirect1_[prev1] << 8) | c);
        indirect2_[prev2] = static_cast<std::uint16_t>((indirect2_[prev2] << 8) | c);
        const auto last2 = static_cast<std::uint16_t>(last8_);
        // Sparse: skip the most recent byte(s).

        // Structure: bracket nesting and string state (code, JSON), indentation.
        const bool was_in_string = in_string_;
        if (in_string_) {
            if (escape_) escape_ = false;
            else if (c == '\\') escape_ = true;
            else if (c == '"') in_string_ = false;
        } else if (c == '"') {
            in_string_ = true;
        } else if (c == '{' || c == '[' || c == '(') {
            if (depth_ < 32) openers_[depth_] = c;
            if (depth_ < 255) ++depth_;
        } else if ((c == '}' || c == ']' || c == ')') && depth_ > 0) {
            --depth_;
        }
        const std::uint8_t opener = depth_ > 0 ? openers_[std::min(depth_, 32) - 1] : 0;
        if (c == '\n') {
            indent_ = 0;
            counting_indent_ = true;
        } else if (counting_indent_ && (c == ' ' || c == '\t')) {
            ++indent_;
        } else {
            counting_indent_ = false;
        }

        // JSON: the most recent key and the bytes of its value so far.
        if (!was_in_string && in_string_) {
            string_hash_ = 0;
        } else if (was_in_string && !in_string_) {
            last_string_ = string_hash_;
        } else if (in_string_) {
            string_hash_ = (string_hash_ + c + 1) * 0x9E3779B97F4A7C15ULL;
        }
        if (!in_string_ && c == ':') {
            json_key_ = last_string_;
            value_hash_ = 0;
        } else if (!in_string_ && (c == ',' || c == '}' || c == ']' || c == '\n')) {
            value_hash_ = 0;
        } else {
            value_hash_ = (value_hash_ + c + 1) * 0xC2B2AE3D27D4EB4FULL;
        }

        auto put = [this](Feature f, std::uint64_t v) { features_[static_cast<std::size_t>(f)] = v; };
        put(Feature::last8, last8_); put(Feature::hist2, hist2_); put(Feature::hist3, hist3_);
        put(Feature::position, pos); put(Feature::word, word_); put(Feature::previous_word, prev_word_);
        put(Feature::previous_word2, prev_word2_); put(Feature::lower4, lower4_);
        put(Feature::line_token, line_token_); put(Feature::class_history, class_hist_);
        put(Feature::follow3, follow3); put(Feature::number_length, number_len_);
        put(Feature::before_number, before_number_); put(Feature::byte, c);
        put(Feature::column_before, column_before); put(Feature::column, column);
        put(Feature::above, above); put(Feature::indirect1, indirect1_[c]);
        put(Feature::indirect2, indirect2_[last2]); put(Feature::depth, depth_);
        put(Feature::opener, opener); put(Feature::in_string, in_string_); put(Feature::indent, indent_);
        put(Feature::counting_indent, counting_indent_); put(Feature::json_key, json_key_);
        put(Feature::value_hash, value_hash_); put(Feature::alnum, alnum);
        execute(Entry::update_byte);
        long_match_.update_byte(buf, pos);
        short_match_.update_byte(buf, pos);
        lookup_runs();
    }

    void predict() {
        int n = 0;
        // Per context: linear probability, determinism-gated stretch, and the run model.
        for (int i = 0; i < kNumHashed; ++i) {
            const std::uint8_t state = slots_[i][node_];
            const int p = maps_[i].p(state);
            const int st = stretch(p);
            const int n0 = state >> 4;
            const int n1 = state & 15;
            const bool deterministic = state != 0 && (n0 == 0 || n1 == 0);
            inputs_[n++] = (p - 32768) >> 4;
            inputs_[n++] = deterministic ? st : 0;
            const std::uint32_t run = *run_entries_[i];
            const auto run_byte = static_cast<int>((run >> 8) & 255);
            run_active_[i] = (run >> 16) == run_checks_[i] && (run & 255) != 0 && ((run_byte + 256) >> (8 - bitpos_)) == c0_;
            if (run_active_[i]) {
                const int expected = (run_byte >> (7 - bitpos_)) & 1;
                inputs_[n++] = stretch(run_maps_[i].p(static_cast<std::size_t>(std::min<std::uint32_t>(run & 255, 31) * 2 + expected)));
            } else {
                inputs_[n++] = 0;
            }
        }
        const int c1 = static_cast<int>(last8_ & 0xff);
        inputs_[n++] = stretch(order0_.p(static_cast<std::size_t>(c1 * 256 + c0_)));
        const int expected = long_match_.predict(c0_, bitpos_, inputs_.data(), n);
        short_match_.predict(c0_, bitpos_, inputs_.data(), n);

        const bool long_active = long_match_.expected() >= 0;
        const bool any_match = long_active || short_match_.expected() >= 0;
        const int match_expected = long_active ? expected : short_match_.expected();
        // Agreement between the two candidates: 0 = at most one predicts, 1 = they disagree, 2 = they agree.
        const bool both = long_active && short_match_.expected() >= 0;
        const int agreement = both ? (long_match_.predicted() == short_match_.predicted() ? 2 : 1) : 0;
        const int match_set = agreement * 64 + (long_active ? long_match_.set() : short_match_.set()) * 2 + (match_expected > 0 ? 1 : 0);
        // Which predicted bytes tend to be right after which previous byte.
        emap_active_ = any_match;
        if (any_match) {
            const int byte = long_active ? long_match_.predicted() : short_match_.predicted();
            const int p = emap_.p(static_cast<std::size_t>((byte * 8 + bitpos_) * 256 + c1));
            inputs_[n++] = stretch(p);
            inputs_[n++] = (p - 32768) >> 4;
        } else {
            inputs_[n++] = 0;
            inputs_[n++] = 0;
        }
        inputs_[n++] = 256;

        const int c2 = static_cast<int>((last8_ >> 8) & 0xff);
        features_[static_cast<std::size_t>(Feature::c0)] = c0_;
        features_[static_cast<std::size_t>(Feature::bit_position)] = bitpos_;
        features_[static_cast<std::size_t>(Feature::match_set)] = match_set;
        features_[static_cast<std::size_t>(Feature::c1)] = c1;
        features_[static_cast<std::size_t>(Feature::c2)] = c2;
        execute(Entry::predict);
        const auto& selectors = selectors_;
        first_outputs_[0] = mix_match_.mix(inputs_.data(), selectors[0]);
        first_outputs_[1] = mix_c0_.mix(inputs_.data(), selectors[1]);
        first_outputs_[2] = mix_c1_.mix(inputs_.data(), selectors[2]);
        first_outputs_[3] = mix_class_.mix(inputs_.data(), selectors[3]);
        first_outputs_[4] = 256;
        for (int k = 0; k < 4; ++k) {
            const int middle = middle_[k].mix(first_outputs_.data(), selectors[k]);
            top_inputs_[k] = middle;
            top_inputs_[4 + k] = std::clamp(first_outputs_[k] - middle, -2 * kStretchMax, 2 * kStretchMax);
        }
        top_inputs_[8] = 256;
        const int mixed = squash(top_.mix(top_inputs_.data(), 0));

        const int expected_byte = any_match ? (long_active ? long_match_.predicted() : short_match_.predicted()) : 256;
        const std::array<int, 6> estimates = {
            mixed,
            apm_c0_.p(mixed, static_cast<std::size_t>(c0_)),
            apm_c1_.p(mixed, static_cast<std::size_t>(c0_ | (c1 << 8))),
            apm_match_.p(mixed, static_cast<std::size_t>(match_set * 256 + c0_)),
            apm_c2_.p(mixed, static_cast<std::size_t>((((c2 << 8) | c1) * 0x9E3779B1U ^ static_cast<unsigned>(c0_)) & 0xffff)),
            apm_byte_.p(mixed, static_cast<std::size_t>(expected_byte * 256 + c0_)),
        };
        std::int64_t sum = 0;
        std::int64_t total = 0;
        for (int k = 0; k < 6; ++k) {
            sum += static_cast<std::int64_t>(estimates[k]) * program_.blend[k];
            total += program_.blend[k];
        }
        pr_ = std::clamp(static_cast<int>((sum + total / 2) / total), 1, 65535);
    }
};

// ---------------------------------------------------------------------------
// 32-bit binary arithmetic coder with 16-bit probabilities.
class Encoder {
public:
    explicit Encoder(std::vector<std::uint8_t>& out) : out_(out) {}

    void code(int y, int p16) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(p16)) >> 16);
        if (y) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000U) == 0) {
            out_.push_back(static_cast<std::uint8_t>(x2_ >> 24));
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 255;
        }
    }

    void flush() {
        for (int i = 0; i < 4; ++i) {
            out_.push_back(static_cast<std::uint8_t>(x1_ >> 24));
            x1_ <<= 8;
        }
    }

private:
    std::vector<std::uint8_t>& out_;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
};

class Decoder {
public:
    Decoder(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {
        for (int i = 0; i < 4; ++i) x_ = (x_ << 8) | next();
    }

    int code(int p16) {
        const std::uint32_t xmid = x1_ + static_cast<std::uint32_t>((static_cast<std::uint64_t>(x2_ - x1_) * static_cast<std::uint32_t>(p16)) >> 16);
        const int y = x_ <= xmid;
        if (y) x2_ = xmid;
        else x1_ = xmid + 1;
        while (((x1_ ^ x2_) & 0xff000000U) == 0) {
            x1_ <<= 8;
            x2_ = (x2_ << 8) | 255;
            x_ = (x_ << 8) | next();
        }
        return y;
    }

private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint32_t x1_ = 0;
    std::uint32_t x2_ = 0xffffffffU;
    std::uint32_t x_ = 0;

    std::uint32_t next() {
        if (pos_ == size_) throw std::runtime_error("truncated HVM1 arithmetic body");
        return data_[pos_++];
    }
};


```

## Appendix B. Built-in HCM1 expression program (normative)

The following builder lists the exact postfix instruction streams; all constants
are hexadecimal u64 and all feature arguments use section 4 indices.

```cpp
Program hcm1_program() {
    Program p;
    p.tables = expected_tables();
    for (int i = 4; i < 8; ++i) p.mixers[i] = {128, 96, 8192};
    p.mixers[8] = {64, 96, 0};
    p.code[0] = {
        {Op::constant, 0x1ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x0ULL},
        {Op::constant, 0x2ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1ULL},
        {Op::constant, 0x3ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x2ULL},
        {Op::constant, 0x4ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x3ULL},
        {Op::constant, 0x5ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x4ULL},
        {Op::constant, 0x6ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x5ULL},
        {Op::constant, 0x7ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x6ULL},
        {Op::constant, 0x8ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x7ULL},
        {Op::constant, 0x9ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x8ULL},
        {Op::constant, 0xaULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x9ULL},
        {Op::constant, 0xbULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xaULL},
        {Op::constant, 0xcULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xbULL},
        {Op::constant, 0xdULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xcULL},
        {Op::constant, 0xeULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xdULL},
        {Op::constant, 0xfULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xeULL},
        {Op::constant, 0x10ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xfULL},
        {Op::constant, 0x11ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x10ULL},
        {Op::constant, 0x12ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x11ULL},
        {Op::constant, 0x13ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x12ULL},
        {Op::constant, 0x14ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x13ULL},
        {Op::constant, 0x15ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x14ULL},
        {Op::constant, 0x16ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x15ULL},
        {Op::constant, 0x17ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x16ULL},
        {Op::constant, 0x18ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x17ULL},
        {Op::constant, 0x19ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x18ULL},
        {Op::constant, 0x1aULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x19ULL},
        {Op::constant, 0x1bULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1aULL},
        {Op::constant, 0x1cULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1bULL},
        {Op::constant, 0x1dULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1cULL},
        {Op::constant, 0x1eULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1dULL},
        {Op::constant, 0x1fULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1eULL},
        {Op::constant, 0x20ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1fULL},
    };
    p.code[1] = {
        {Op::feature, static_cast<std::uint64_t>(Feature::match_set)},
        {Op::store_selector, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c0)},
        {Op::store_selector, 0x1ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x8ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::bit_position)},
        {Op::add, 0x0ULL},
        {Op::store_selector, 0x2ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x20ULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x9ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0xaULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0xdULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x1ULL},
        {Op::constant, 0x2fULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x3aULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x2ULL},
        {Op::constant, 0x40ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x5bULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x3ULL},
        {Op::constant, 0x60ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x7bULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x4ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x22ULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x27ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::constant, 0x60ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x5ULL},
        {Op::constant, 0x7fULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c1)},
        {Op::less, 0x0ULL},
        {Op::constant, 0x6ULL},
        {Op::constant, 0x7ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x20ULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x9ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0xaULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0xdULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x1ULL},
        {Op::constant, 0x2fULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x3aULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x2ULL},
        {Op::constant, 0x40ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x5bULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x3ULL},
        {Op::constant, 0x60ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x7bULL},
        {Op::less, 0x0ULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x4ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x22ULL},
        {Op::equal, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x27ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::constant, 0x60ULL},
        {Op::equal, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x5ULL},
        {Op::constant, 0x7fULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::c2)},
        {Op::less, 0x0ULL},
        {Op::constant, 0x6ULL},
        {Op::constant, 0x7ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::add, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::bit_position)},
        {Op::add, 0x0ULL},
        {Op::store_selector, 0x3ULL},
    };
    p.code[3] = {
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x1ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x400000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x1ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x2ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x800000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x2ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x3ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0xc00000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x3ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x2ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x4ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x1000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x4ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x3ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x5ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x1400000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x5ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x4ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x6ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x1800000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x6ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x5ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x7ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x1c00000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x7ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x6ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x2000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x7ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist2)},
        {Op::constant, 0xffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0xcULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x3000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0xcULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x8ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist2)},
        {Op::constant, 0x10ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x4000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x10ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x9ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist2)},
        {Op::constant, 0x14ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist3)},
        {Op::constant, 0xffffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x5000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x14ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xaULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist2)},
        {Op::constant, 0x18ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::hist3)},
        {Op::constant, 0xa5a5a5a5ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x6000000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x20ULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x18ULL},
        {Op::less, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::position)},
        {Op::constant, 0x28ULL},
        {Op::shift_left, 0x0ULL},
        {Op::constant, 0x0ULL},
        {Op::select, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xbULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::word)},
        {Op::feature, static_cast<std::uint64_t>(Feature::alnum)},
        {Op::constant, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::select, 0x0ULL},
        {Op::constant, 0x30ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x5400000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xcULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::word)},
        {Op::constant, 0x9e3779b97f4a7c15ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::previous_word)},
        {Op::add, 0x0ULL},
        {Op::constant, 0x5800000000000000ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xdULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::above)},
        {Op::constant, 0x10ULL},
        {Op::shift_left, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::column)},
        {Op::constant, 0xffULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x5c00000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xeULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::above)},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x6000000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0xfULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::feature, static_cast<std::uint64_t>(Feature::indirect1)},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x6400000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x10ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::indirect2)},
        {Op::constant, 0x10ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x6800000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x11ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0x8ULL},
        {Op::shift_right, 0x0ULL},
        {Op::constant, 0xffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x6c00000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x12ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0x10ULL},
        {Op::shift_right, 0x0ULL},
        {Op::constant, 0xffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x7000000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x13ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::depth)},
        {Op::constant, 0x3fULL},
        {Op::minimum, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::opener)},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::in_string)},
        {Op::constant, 0x10ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::constant, 0x18ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x7400000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x14ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::indent)},
        {Op::constant, 0x3fULL},
        {Op::minimum, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::counting_indent)},
        {Op::constant, 0x6ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x7800000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x15ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::word)},
        {Op::feature, static_cast<std::uint64_t>(Feature::previous_word)},
        {Op::constant, 0x9e3779b97f4a7c15ULL},
        {Op::multiply, 0x0ULL},
        {Op::add, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::previous_word2)},
        {Op::constant, 0xc2b2ae3d27d4eb4fULL},
        {Op::multiply, 0x0ULL},
        {Op::add, 0x0ULL},
        {Op::constant, 0x7c00000000000000ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x16ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::lower4)},
        {Op::constant, 0x8000000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x17ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::line_token)},
        {Op::feature, static_cast<std::uint64_t>(Feature::column_before)},
        {Op::constant, 0x3fULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x32ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::constant, 0x2aULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x8400000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x18ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::class_history)},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::constant, 0x18ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x8800000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x19ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::last8)},
        {Op::constant, 0xffffffULL},
        {Op::bit_and, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::follow3)},
        {Op::constant, 0x18ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x8c00000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1aULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::number_length)},
        {Op::constant, 0xfULL},
        {Op::minimum, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::before_number)},
        {Op::constant, 0x8ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::byte)},
        {Op::constant, 0x10ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_or, 0x0ULL},
        {Op::constant, 0x9000000000000000ULL},
        {Op::bit_or, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1bULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::line_token)},
        {Op::constant, 0x9e3779b97f4a7c15ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::word)},
        {Op::add, 0x0ULL},
        {Op::constant, 0x9800000000000000ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1cULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::line_token)},
        {Op::feature, static_cast<std::uint64_t>(Feature::indent)},
        {Op::constant, 0x3fULL},
        {Op::minimum, 0x0ULL},
        {Op::constant, 0x32ULL},
        {Op::shift_left, 0x0ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::constant, 0x9c00000000000000ULL},
        {Op::bit_xor, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1dULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::json_key)},
        {Op::constant, 0x9e3779b97f4a7c15ULL},
        {Op::multiply, 0x0ULL},
        {Op::feature, static_cast<std::uint64_t>(Feature::value_hash)},
        {Op::add, 0x0ULL},
        {Op::constant, 0xa000000000000000ULL},
        {Op::add, 0x0ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1eULL},
        {Op::constant, 0xb000000000000000ULL},
        {Op::hash, 0x0ULL},
        {Op::store_hash, 0x1fULL},
    };
    return p;
}

```
