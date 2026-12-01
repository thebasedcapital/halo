#include "halo_deflate_replay.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace halo::deflate_replay {
namespace {
using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;
constexpr std::size_t kBudget = 256u * 1024u * 1024u;
constexpr std::size_t kBlocks = 1048576;
constexpr std::size_t kTokens = 32u * 1024u * 1024u;
constexpr std::array<unsigned, 29> kLengthBase{3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
constexpr std::array<unsigned, 29> kLengthExtra{0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
constexpr std::array<unsigned, 30> kDistanceBase{1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
constexpr std::array<unsigned, 30> kDistanceExtra{0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};

[[noreturn]] void fail() { throw std::runtime_error("invalid HALO deflate replay"); }
void need(bool condition) { if (!condition) fail(); }
void byte(Bytes& out, unsigned value, std::size_t limit = kBudget) {
    need(out.size() < limit);
    out.push_back(static_cast<std::uint8_t>(value));
}
void append(Bytes& out, View data, std::size_t limit = kBudget) {
    need(out.size() <= limit && data.size() <= limit - out.size());
    out.insert(out.end(), data.begin(), data.end());
}
void var(Bytes& out, std::size_t n, std::size_t limit = kBudget) {
    do {
        const auto low = n & 127;
        n >>= 7;
        byte(out, static_cast<unsigned>(low | (n ? 128 : 0)), limit);
    } while (n);
}
struct Reader {
    View data;
    std::size_t pos = 0;
    unsigned u8() { need(pos < data.size()); return data[pos++]; }
    std::size_t number() {
        std::size_t result = 0;
        for (unsigned shift = 0; shift <= 28; shift += 7) {
            const auto b = u8();
            const auto low = b & 127;
            need(low <= (kBudget >> shift));
            result |= std::size_t(low) << shift;
            need(result <= kBudget);
            if (!(b & 128)) { need(!shift || low); return result; }
        }
        fail();
    }
    View take(std::size_t n) {
        need(n <= data.size() - pos);
        const auto result = data.subspan(pos, n);
        pos += n;
        return result;
    }
    void end() const { need(pos == data.size()); }
};
struct Bits {
    View data;
    std::size_t pos = 0;
    std::size_t base = 0;
    unsigned get(unsigned n) {
        need(n <= 16 && pos <= data.size() * 8 && n <= data.size() * 8 - pos);
        if (n == 0) return 0;
        const std::size_t byte_off = pos >> 3;
        const unsigned bit_off = static_cast<unsigned>(pos & 7);
        pos += n;
        if (byte_off + 4 <= data.size()) {
            std::uint32_t w = 0;
            std::memcpy(&w, data.data() + byte_off, 4);
            return (w >> bit_off) & ((1u << n) - 1u);
        }
        unsigned result = 0;
        std::size_t cur = pos - n;
        for (unsigned i = 0; i < n; ++i, ++cur)
            result |= unsigned((data[cur >> 3] >> (cur & 7)) & 1u) << i;
        return result;
    }
    unsigned peek9() const noexcept {
        const std::size_t byte_off = pos >> 3;
        const unsigned bit_off = static_cast<unsigned>(pos & 7);
        if (byte_off + 4 <= data.size()) {
            std::uint32_t w = 0;
            std::memcpy(&w, data.data() + byte_off, 4);
            return (w >> bit_off) & 511u;
        }
        unsigned w = data[byte_off];
        if (byte_off + 1 < data.size()) w |= unsigned(data[byte_off + 1]) << 8;
        if (byte_off + 2 < data.size()) w |= unsigned(data[byte_off + 2]) << 16;
        return (w >> bit_off) & 511u;
    }
    unsigned padding() const { return static_cast<unsigned>((8 - (base + pos) % 8) % 8); }
};
struct BitWriter {
    Bytes data;
    std::size_t pos = 0;
    std::size_t limit;
    View expected;
    explicit BitWriter(std::size_t max_bytes, View compare = {}) : limit(max_bytes), expected(compare) {
        need(limit <= std::numeric_limits<std::size_t>::max() / 8);
    }
    void put(unsigned value, unsigned n) {
        need(n <= 16 && (n == 16 || !(value >> n)));
        need(pos <= limit * 8 && n <= limit * 8 - pos);
        while (n > 0) {
            const unsigned bit_off = static_cast<unsigned>(pos & 7);
            if (bit_off == 0) byte(data, 0, limit);
            const unsigned take = std::min(n, 8u - bit_off);
            const unsigned mask = (1u << take) - 1u;
            data.back() |= static_cast<std::uint8_t>((value & mask) << bit_off);
            value >>= take;
            pos += take;
            n -= take;
            if (!expected.empty() && (pos & 7) == 0) {
                const std::size_t idx = (pos >> 3) - 1;
                need(idx < expected.size() && data.back() == expected[idx]);
            }
        }
    }
    void raw(View source, std::size_t start, std::size_t count) {
        need(start <= source.size() * 8 && count <= source.size() * 8 - start);
        for (std::size_t i = 0; i < count; ++i)
            put((source[(start + i) / 8] >> ((start + i) % 8)) & 1, 1);
    }
};
struct Huffman {
    std::array<unsigned, 16> count{}, first{}, offset{};
    std::array<unsigned, 288> sorted{}, codes{};
    std::array<std::uint8_t, 288> lengths{};
    std::array<std::uint16_t, 512> fast{};
    unsigned symbols = 0;
    void build(std::span<const std::uint8_t> lens, bool empty = false, bool single = true) {
        need(lens.size() <= lengths.size());
        symbols = static_cast<unsigned>(lens.size());
        count.fill(0);
        fast.fill(0);
        std::copy(lens.begin(), lens.end(), lengths.begin());
        unsigned maximum = 0;
        for (auto n : lens) {
            need(n <= 15);
            if (n) { ++count[n]; maximum = std::max(maximum, unsigned(n)); }
        }
        if (!maximum) { need(empty); return; }
        int remaining = 1;
        for (unsigned n = 1; n <= 15; ++n) {
            remaining = remaining * 2 - static_cast<int>(count[n]);
            need(remaining >= 0);
        }
        need(!remaining || (single && maximum == 1 && count[1] == 1));
        unsigned code = 0, index = 0;
        for (unsigned n = 1; n <= 15; ++n) {
            code = (code + count[n - 1]) << 1;
            first[n] = code;
            offset[n] = index;
            index += count[n];
        }
        auto next = first;
        auto slot = offset;
        for (unsigned s = 0; s < symbols; ++s) if (lens[s]) {
            const unsigned l = lens[s];
            auto value = next[l]++;
            unsigned reversed = 0;
            for (unsigned n = 0; n < l; ++n) { reversed = (reversed << 1) | (value & 1); value >>= 1; }
            codes[s] = reversed;
            sorted[slot[l]++] = s;
            if (l <= 9u) {
                const auto entry = static_cast<std::uint16_t>((l << 9u) | s);
                const unsigned step = 1u << l;
                for (unsigned idx = reversed; idx < 512u; idx += step) fast[idx] = entry;
            }
        }
    }
    unsigned read(Bits& bits) const {
        if (bits.pos + 9 <= bits.data.size() * 8) {
            const auto entry = fast[bits.peek9()];
            if (entry) {
                bits.pos += entry >> 9u;
                return entry & 511u;
            }
        }
        unsigned code = 0;
        for (unsigned n = 1; n <= 15; ++n) {
            code = (code << 1) | bits.get(1);
            if (code >= first[n] && code - first[n] < count[n])
                return sorted[offset[n] + code - first[n]];
        }
        fail();
    }
    void emit(BitWriter& bits, unsigned symbol) const {
        need(symbol < symbols && lengths[symbol]);
        bits.put(codes[symbol], lengths[symbol]);
    }
};
const std::pair<Huffman, Huffman>& fixed() {
    static const auto value = [] {
        std::pair<Huffman, Huffman> result;
        std::array<std::uint8_t, 288> lit{};
        for (unsigned i = 0; i < lit.size(); ++i) lit[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        std::array<std::uint8_t, 32> dist{};
        dist.fill(5);
        result.first.build(lit);
        result.second.build(dist);
        return result;
    }();
    return value;
}
struct Header { bool final = false; unsigned kind = 0, stored = 0; Huffman lit, dist; };
Header header(Bits& bits) {
    Header h;
    h.final = bits.get(1) != 0;
    h.kind = bits.get(2);
    need(h.kind != 3);
    if (!h.kind) {
        bits.get(bits.padding());
        h.stored = bits.get(16);
        need((h.stored ^ bits.get(16)) == 65535);
    } else if (h.kind == 1) {
        h.lit = fixed().first;
        h.dist = fixed().second;
    } else {
        const auto nl = bits.get(5) + 257, nd = bits.get(5) + 1, nc = bits.get(4) + 4;
        need(nl <= 286);
        constexpr std::array<unsigned, 19> order{16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
        std::array<std::uint8_t, 19> cl{};
        for (unsigned i = 0; i < nc; ++i) cl[order[i]] = static_cast<std::uint8_t>(bits.get(3));
        Huffman tree;
        tree.build(cl, false, false);
        std::array<std::uint8_t, 318> lens{};
        unsigned count = 0;
        while (count < nl + nd) {
            const auto symbol = tree.read(bits);
            if (symbol < 16) lens[count++] = static_cast<std::uint8_t>(symbol);
            else {
                unsigned run = 0;
                std::uint8_t value = 0;
                if (symbol == 16) { need(count != 0); value = lens[count - 1]; run = bits.get(2) + 3; }
                else if (symbol == 17) run = bits.get(3) + 3;
                else { need(symbol == 18); run = bits.get(7) + 11; }
                need(run <= nl + nd - count);
                std::fill_n(lens.begin() + count, run, value);
                count += run;
            }
        }
        need(lens[256]);
        h.lit.build(std::span(lens).first(nl));
        h.dist.build(std::span(lens).subspan(nl, nd), true);
    }
    return h;
}
void validate_match(View raw, std::size_t& pos, unsigned length, unsigned distance) {
    need(distance && distance <= 32768 && distance <= pos && length <= raw.size() - pos);
    for (unsigned i = 0; i < length; ++i) need(raw[pos + i] == raw[pos + i - distance]);
    pos += length;
}
void copy_match(Bytes& out, unsigned length, unsigned distance, std::size_t limit, View dictionary) {
    need(distance && distance <= 32768 && distance <= out.size() + dictionary.size() && length <= limit - out.size());
    for (unsigned i = 0; i < length; ++i) {
        const auto value = distance > out.size() ? dictionary[dictionary.size() - (distance - out.size())]
                                                 : out[out.size() - distance];
        byte(out, value, limit);
    }
}

// Shared, bounded RFC 1951 parser. The optional program omits literal bytes:
// those are already available in the separately compressed inflated payload.
Inflated parse(View data, std::size_t limit, Bytes* program = nullptr,
               std::size_t recipe_limit = kBudget, View dictionary = {},
               bool stop_at_limit = false) {
    // Only compressed positions count bits; the caller's output limit is bytes.
    need(data.size() <= std::numeric_limits<std::size_t>::max() / 8);
    dictionary = dictionary.last(std::min<std::size_t>(dictionary.size(), 32768));
    Bits bits{data};
    Inflated result;
    std::size_t blocks = 0, tokens = 0;
    const auto block_limit = program ? kBlocks : std::max(kBlocks, data.size());
    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto token_limit = program ? kTokens :
        std::max(kTokens, limit > max_size - block_limit ? max_size : limit + block_limit);
    bool final;
    do {
        need(++blocks <= block_limit);
        const auto start = bits.pos;
        const auto h = header(bits);
        final = h.final;
        if (program) {
            const auto n = bits.pos - start;
            need(n >= 3 && n <= 8192);
            var(*program, n, recipe_limit);
            BitWriter packed((n + 7) / 8);
            packed.raw(data, start, n);
            append(*program, packed.data, recipe_limit);
        }
        if (!h.kind) {
            const std::size_t room = limit - result.bytes.size();
            if (stop_at_limit && h.stored >= room) {
                for (std::size_t i = 0; i < room; ++i) byte(result.bytes, bits.get(8), limit);
                result.consumed = bits.pos / 8;
                return result;
            }
            need(h.stored <= room);
            for (unsigned i = 0; i < h.stored; ++i) byte(result.bytes, bits.get(8), limit);
        } else {
            std::size_t run = 0;
            for (;;) {
                need(tokens < token_limit);
                ++tokens;
                const auto symbol = h.lit.read(bits);
                if (symbol < 256) {
                    byte(result.bytes, symbol, limit);
                    ++run;
                    if (stop_at_limit && result.bytes.size() >= limit) {
                        result.consumed = bits.pos / 8;
                        return result;
                    }
                    continue;
                }
                need(symbol <= 285);
                if (program) { var(*program, run, recipe_limit); byte(*program, symbol - 256, recipe_limit); }
                run = 0;
                if (symbol == 256) break;
                const auto index = symbol - 257;
                const auto le = bits.get(kLengthExtra[index]);
                const auto ds = h.dist.read(bits);
                need(ds < 30);
                const auto distance = kDistanceBase[ds] + bits.get(kDistanceExtra[ds]);
                if (program) {
                    if (kLengthExtra[index]) byte(*program, le, recipe_limit);
                    var(*program, distance, recipe_limit);
                }
                const unsigned mlen = kLengthBase[index] + le;
                if (stop_at_limit && mlen >= limit - result.bytes.size()) {
                    const unsigned take = static_cast<unsigned>(limit - result.bytes.size());
                    copy_match(result.bytes, take, distance, limit, dictionary);
                    result.consumed = bits.pos / 8;
                    return result;
                }
                copy_match(result.bytes, mlen, distance, limit, dictionary);
            }
        }
    } while (!final);
    const auto padding = bits.get(bits.padding());
    if (program) byte(*program, padding, recipe_limit);
    result.consumed = bits.pos / 8;
    return result;
}
Bytes replay(View raw, View program, std::size_t compressed_size) {
    need(raw.size() <= kBudget && program.size() <= kBudget && compressed_size <= kBudget);
    Reader p{program};
    BitWriter bits(compressed_size);
    std::size_t pos = 0, blocks = 0, tokens = 0;
    bool final;
    do {
        need(++blocks <= kBlocks);
        const auto n = p.number();
        need(n >= 3 && n <= 8192);
        const auto packed = p.take((n + 7) / 8);
        if (n % 8) need(!(packed.back() >> (n % 8)));
        Bits hb{packed, 0, bits.pos};
        const auto h = header(hb);
        need(hb.pos == n);
        final = h.final;
        bits.raw(packed, 0, n);
        if (!h.kind) {
            need(h.stored <= raw.size() - pos);
            for (unsigned i = 0; i < h.stored; ++i) bits.put(raw[pos++], 8);
        } else {
            for (;;) {
                need(++tokens <= kTokens);
                const auto run = p.number();
                need(run <= raw.size() - pos);
                for (std::size_t i = 0; i < run; ++i) h.lit.emit(bits, raw[pos++]);
                const auto tag = p.u8();
                need(tag <= 29);
                if (!tag) { h.lit.emit(bits, 256); break; }
                const auto index = tag - 1;
                const auto le = kLengthExtra[index] ? p.u8() : 0;
                need(le < (1u << kLengthExtra[index]));
                const auto distance = p.number();
                need(distance && distance <= 32768);
                const auto ds = static_cast<unsigned>(std::upper_bound(kDistanceBase.begin(), kDistanceBase.end(), distance) - kDistanceBase.begin() - 1);
                h.lit.emit(bits, index + 257);
                bits.put(le, kLengthExtra[index]);
                h.dist.emit(bits, ds);
                bits.put(static_cast<unsigned>(distance - kDistanceBase[ds]), kDistanceExtra[ds]);
                validate_match(raw, pos, kLengthBase[index] + le, static_cast<unsigned>(distance));
            }
        }
    } while (!final);
    need(pos == raw.size());
    bits.put(p.u8(), static_cast<unsigned>((8 - bits.pos % 8) % 8));
    p.end();
    need(bits.data.size() == compressed_size);
    return std::move(bits.data);
}

struct Params { unsigned level = 6, window = 15, memory = 8, strategy = 0, framing = 0, flavor = 0; };
struct Token { unsigned literal = 0, length = 0, distance = 0; };
struct Config { unsigned good, lazy, nice, chain; };
constexpr std::array<Config, 10> kConfig{{{0,0,0,0},{4,4,8,4},{4,5,16,8},{4,6,32,32},{4,4,16,16},{8,16,32,32},{8,16,128,128},{8,32,128,256},{32,128,258,1024},{32,258,258,4096}}};
unsigned length_index(unsigned length) {
    if (length == 258) return 28;
    return static_cast<unsigned>(std::upper_bound(kLengthBase.begin(), kLengthBase.end() - 1, length) - kLengthBase.begin() - 1);
}
unsigned distance_index(unsigned distance) {
    return static_cast<unsigned>(std::upper_bound(kDistanceBase.begin(), kDistanceBase.end(), distance) - kDistanceBase.begin() - 1);
}
void emit_tokens(BitWriter& out, const std::vector<Token>& tokens, const Huffman& lit, const Huffman& dist) {
    for (const auto& t : tokens) {
        if (!t.length) lit.emit(out, t.literal);
        else {
            const auto li = length_index(t.length), di = distance_index(t.distance);
            lit.emit(out, li + 257);
            out.put(t.length - kLengthBase[li], kLengthExtra[li]);
            dist.emit(out, di);
            out.put(t.distance - kDistanceBase[di], kDistanceExtra[di]);
        }
    }
    lit.emit(out, 256);
}

// Length-limited canonical tree builder. Heap order includes subtree depth so
// equal-frequency choices remain stable across platforms and compiler flags.
Huffman make_tree(std::span<const unsigned> frequencies, unsigned max_bits = 15) {
    struct Node { unsigned frequency = 0, depth = 0, parent = 0, length = 0; };
    std::array<Node, 576> nodes{};
    std::array<unsigned, 576> heap{}, order{};
    unsigned size = 0, used = 0;
    int maximum = -1;
    for (unsigned s = 0; s < frequencies.size(); ++s) {
        nodes[s].frequency = frequencies[s];
        if (frequencies[s]) { heap[++size] = s; maximum = static_cast<int>(s); }
    }
    while (size < 2) {
        const auto s = maximum < 2 ? static_cast<unsigned>(++maximum) : 0u;
        nodes[s].frequency = 1;
        heap[++size] = s;
    }
    const auto less = [&](unsigned a, unsigned b) {
        return nodes[a].frequency < nodes[b].frequency ||
               (nodes[a].frequency == nodes[b].frequency && nodes[a].depth <= nodes[b].depth);
    };
    const auto down = [&](unsigned at) {
        const auto value = heap[at];
        for (unsigned child = at * 2; child <= size; child = at * 2) {
            if (child < size && less(heap[child + 1], heap[child])) ++child;
            if (less(value, heap[child])) break;
            heap[at] = heap[child];
            at = child;
        }
        heap[at] = value;
    };
    for (unsigned i = size / 2; i; --i) down(i);
    unsigned next = static_cast<unsigned>(frequencies.size());
    while (size > 1) {
        const auto a = heap[1];
        heap[1] = heap[size--];
        down(1);
        const auto b = heap[1];
        order[used++] = a;
        order[used++] = b;
        nodes[next].frequency = nodes[a].frequency + nodes[b].frequency;
        nodes[next].depth = std::max(nodes[a].depth, nodes[b].depth) + 1;
        nodes[a].parent = nodes[b].parent = next;
        heap[1] = next++;
        down(1);
    }
    std::array<unsigned, 16> counts{};
    int overflow = 0;
    for (unsigned i = used; i; --i) {
        const auto s = order[i - 1];
        auto length = nodes[nodes[s].parent].length + 1;
        if (length > max_bits) { length = max_bits; ++overflow; }
        nodes[s].length = length;
        if (s <= static_cast<unsigned>(maximum)) ++counts[length];
    }
    if (overflow) {
        do {
            auto bits = max_bits - 1;
            while (!counts[bits]) { need(bits > 1); --bits; }
            --counts[bits];
            counts[bits + 1] += 2;
            --counts[max_bits];
            overflow -= 2;
        } while (overflow > 0);
        unsigned at = 0;
        for (unsigned bits = max_bits; bits; --bits)
            for (unsigned n = 0; n < counts[bits]; ++n) {
                while (at < used && order[at] > static_cast<unsigned>(maximum)) ++at;
                need(at < used);
                nodes[order[at++]].length = bits;
            }
    }
    std::array<std::uint8_t, 288> lens{};
    for (unsigned s = 0; s < frequencies.size(); ++s) lens[s] = static_cast<std::uint8_t>(nodes[s].length);
    Huffman result;
    result.build(std::span(lens).first(frequencies.size()));
    return result;
}
struct CodeRun { unsigned symbol, value, bits; };
std::vector<CodeRun> tree_runs(const Huffman& tree, unsigned count) {
    std::vector<CodeRun> result;
    unsigned previous = 16, run = 0, maximum = tree.lengths[0] ? 7 : 138;
    unsigned minimum = tree.lengths[0] ? 4 : 3;
    for (unsigned i = 0; i < count; ++i) {
        const auto current = unsigned(tree.lengths[i]);
        const auto next = i + 1 < count ? unsigned(tree.lengths[i + 1]) : 16;
        if (++run < maximum && current == next) continue;
        if (run < minimum) {
            for (unsigned n = 0; n < run; ++n) result.push_back({current, 0, 0});
        } else if (current) {
            if (current != previous) { result.push_back({current, 0, 0}); --run; }
            result.push_back({16, run - 3, 2});
        } else if (run <= 10) result.push_back({17, run - 3, 3});
        else result.push_back({18, run - 11, 7});
        run = 0;
        previous = current;
        maximum = !next ? 138 : current == next ? 6 : 7;
        minimum = !next || current == next ? 3 : 4;
    }
    return result;
}
std::size_t token_bits(const std::vector<Token>& tokens, const Huffman& lit, const Huffman& dist) {
    std::size_t size = lit.lengths[256];
    for (const auto& t : tokens) {
        if (!t.length) size += lit.lengths[t.literal];
        else {
            const auto li = length_index(t.length), di = distance_index(t.distance);
            size += lit.lengths[li + 257] + kLengthExtra[li] + dist.lengths[di] + kDistanceExtra[di];
        }
    }
    return size;
}
void stored_block(BitWriter& out, View raw, bool final) {
    need(raw.size() <= 65535);
    out.put(final ? 1 : 0, 3);
    out.put(0, static_cast<unsigned>((8 - out.pos % 8) % 8));
    out.put(static_cast<unsigned>(raw.size()), 16);
    out.put(static_cast<unsigned>(raw.size()) ^ 65535, 16);
    for (auto value : raw) out.put(value, 8);
}
void write_block(BitWriter& out, View raw, const std::vector<Token>& tokens, bool final,
                 unsigned strategy, bool can_store = true) {
    std::array<unsigned, 286> lf{};
    std::array<unsigned, 30> df{};
    lf[256] = 1;
    for (const auto& t : tokens) {
        if (!t.length) ++lf[t.literal];
        else { ++lf[length_index(t.length) + 257]; ++df[distance_index(t.distance)]; }
    }
    const auto lit = make_tree(lf), dist = make_tree(df);
    unsigned nl = 286, nd = 30;
    while (nl > 257 && !lit.lengths[nl - 1]) --nl;
    while (nd > 1 && !dist.lengths[nd - 1]) --nd;
    auto runs = tree_runs(lit, nl);
    const auto distances = tree_runs(dist, nd);
    runs.insert(runs.end(), distances.begin(), distances.end());
    std::array<unsigned, 19> cf{};
    for (const auto& run : runs) ++cf[run.symbol];
    const auto code = make_tree(cf, 7);
    constexpr std::array<unsigned, 19> order{16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
    unsigned nc = 19;
    while (nc > 4 && !code.lengths[order[nc - 1]]) --nc;
    auto dynamic_bits = token_bits(tokens, lit, dist) + 14 + 3 * nc;
    for (const auto& run : runs) dynamic_bits += code.lengths[run.symbol] + run.bits;
    const auto fixed_bits = token_bits(tokens, fixed().first, fixed().second);
    const auto dynamic_bytes = (dynamic_bits + 10) / 8;
    const auto fixed_bytes = (fixed_bits + 10) / 8;
    if (can_store && raw.size() <= 65535 && raw.size() + 4 <= std::min(dynamic_bytes, fixed_bytes))
        stored_block(out, raw, final);
    else if (strategy == 4 || fixed_bytes <= dynamic_bytes) {
        out.put((final ? 1 : 0) | 2, 3);
        emit_tokens(out, tokens, fixed().first, fixed().second);
    } else {
        out.put((final ? 1 : 0) | 4, 3);
        out.put(nl - 257, 5);
        out.put(nd - 1, 5);
        out.put(nc - 4, 4);
        for (unsigned i = 0; i < nc; ++i) out.put(code.lengths[order[i]], 3);
        for (const auto& run : runs) {
            code.emit(out, run.symbol);
            out.put(run.value, run.bits);
        }
        emit_tokens(out, tokens, lit, dist);
    }
}

struct EncodeScratch {
    std::vector<std::size_t> heads;
    std::vector<std::size_t> links;
    std::vector<Token> tokens;
};

// Original native implementation of the published LZ77 lazy-match algorithm.
// No platform library or encoder version participates in recipe reconstruction.
Bytes encode(View input, Params params, View target = {}, std::size_t* search_work = nullptr,
             std::size_t output_limit = std::numeric_limits<std::size_t>::max(),
             View dictionary = {}, std::size_t* input_budget = nullptr,
             EncodeScratch* scratch = nullptr) {
    // A split view avoids copying the payload merely to prefix preset history.
    struct Source {
        View input, dictionary;
        std::size_t size() const { return dictionary.size() + input.size(); }
        std::uint8_t operator[](std::size_t pos) const {
            return pos < dictionary.size() ? dictionary[pos] : input[pos - dictionary.size()];
        }
        std::uint8_t back() const { return (*this)[size() - 1]; }
        View subspan(std::size_t pos, std::size_t count) const {
            need(pos >= dictionary.size());
            return input.subspan(pos - dictionary.size(), count);
        }
    };
    need(input.size() <= std::numeric_limits<std::size_t>::max() / 512 &&
         params.window >= 9 && params.window <= 15);
    dictionary = dictionary.last(std::min<std::size_t>(dictionary.size(), 1u << params.window));
    const Source raw{input, dictionary};
    need(raw.size() <= std::numeric_limits<std::size_t>::max() / 16 && params.level <= 9 &&
         params.window >= 9 && params.window <= 15 && params.memory >= 1 &&
         params.memory <= 9 && params.strategy <= 4 && params.framing <= 1 && params.flavor <= 1);
    if (params.flavor) need(params.level && params.window == 15 && params.memory == 8 &&
                            !params.strategy && !params.framing && dictionary.empty());
    BitWriter out(std::min(output_limit, target.empty() ? input.size() * 2 + 65536 : target.size()), target);
    if (!params.level) {
        std::size_t pos = 0;
        do {
            const auto n = std::min<std::size_t>(65535, input.size() - pos);
            stored_block(out, input.subspan(pos, n), !params.framing && pos + n == input.size());
            pos += n;
        } while (pos < input.size());
        if (params.framing) stored_block(out, {}, true);
        return std::move(out.data);
    }
    const auto window = 1u << params.window, hash_bits = params.memory + 7;
    const auto hash_size = 1u << hash_bits, hash_shift = (hash_bits + 2) / 3;
    EncodeScratch local_scratch;
    EncodeScratch& ws = scratch ? *scratch : local_scratch;
    ws.heads.assign(hash_size, 0);
    ws.links.assign(window, 0);
    auto& heads = ws.heads;
    auto& links = ws.links;
    std::size_t window_base = 0, input_loaded = std::min<std::size_t>(raw.size(), 2 * window);
    bool end_seen = raw.size() < 262;
    const auto fill = [&](std::size_t pos) {
        if (input_loaded - pos >= 262 || (params.flavor && end_seen)) return;
        if (pos - window_base >= 2 * window - 262) window_base += window;
        input_loaded = std::min<std::size_t>(raw.size(), window_base + 2 * window);
        if (params.flavor && input_loaded == raw.size() && input_loaded - pos < 262) end_seen = true;
    };
    const auto insert = [&](std::size_t pos) {
        if (raw.size() - pos < 3) return std::size_t(0);
        const auto hash = (((unsigned(raw[pos]) << hash_shift) ^ raw[pos + 1]) << hash_shift ^ raw[pos + 2]) & (hash_size - 1);
        const auto previous = heads[hash];
        links[pos & (window - 1)] = previous;
        heads[hash] = pos;
        return previous;
    };
    for (std::size_t pos = 0; pos < dictionary.size(); ++pos) insert(pos);
    const auto config = kConfig[params.level];
    // A fixed per-call work budget covers adversarial same-hash inputs while
    // allowing legitimate repetitive zlib -9 streams (>10 MiB PDB/CIF ensembles)
    // to both verify (encode) and reconstruct (decode) symmetrically.
    std::size_t work = 0;
    const std::size_t work_limit = std::min<std::size_t>(
        4096ULL * 1024u * 1024u, raw.size() * 1024u + 1048576u);
    const auto charge = [&] {
        need(++work <= work_limit);
        if (search_work) { need(*search_work); --*search_work; }
    };
    const auto find = [&](std::size_t pos, std::size_t head, unsigned previous,
                          std::size_t& location) {
        if (params.flavor && pos - window_base > 2 * window - 262) return 2u;
        const auto maximum = static_cast<unsigned>(std::min<std::size_t>(258, raw.size() - pos));
        unsigned best = std::min(previous, maximum);
        auto chain = config.chain >> (previous >= config.good ? 2 : 0);
        const auto lower = pos > window - 262 ? pos - (window - 262) : 0;
        if (head < lower || head <= window_base || head >= pos || maximum < 3) return best;
        do {
            charge();
            if (best < maximum && raw[head] == raw[pos] && raw[head + best - 1] == raw[pos + best - 1] &&
                raw[head + best] == raw[pos + best]) {
                unsigned length = 1;
                while (length < maximum && raw[head + length] == raw[pos + length]) {
                    ++length;
                }
                if (length > best) {
                    best = length;
                    location = head;
                    if (length >= std::min(config.nice, maximum)) break;
                }
            }
            const auto next = links[head & (window - 1)];
            if (next >= head) break;
            head = next;
        } while (head > lower && --chain);
        return best;
    };
    auto& tokens = ws.tokens;
    tokens.clear();
    const auto capacity = params.flavor ? 32767u : (1u << (params.memory + 6)) - 1;
    if (tokens.capacity() < capacity) tokens.reserve(capacity);
    std::size_t block_start = dictionary.size();
    std::size_t match_count = 0, distance_bits = 0;
    // GNU-style block predictor, implemented independently in HALO. A 32K
    // token buffer and a periodic distance-bit estimate distinguish this
    // flavor from the normal native (zlib-compatible) block policy.
    const auto tally = [&](Token token, std::size_t at) {
        tokens.push_back(token);
        if (params.flavor && token.length) {
            ++match_count;
            distance_bits += 5 + kDistanceExtra[distance_index(token.distance)];
        }
        if (tokens.size() == capacity) return true;
        return params.flavor && params.level > 2 && !(tokens.size() % 4096) &&
               match_count < tokens.size() / 2 &&
               (tokens.size() * 8 + distance_bits) / 8 < (at - block_start) / 2;
    };
    const auto flush = [&](std::size_t end, bool final) {
        need(end >= block_start && end <= raw.size());
        if (input_budget) {
            const std::size_t step = end - block_start;
            need(step <= *input_budget);
            *input_budget -= step;
        }
        write_block(out, raw.subspan(block_start, end - block_start), tokens, final,
                    params.strategy, block_start >= window_base);
        tokens.clear();
        block_start = end;
        match_count = distance_bits = 0;
    };
    std::size_t pos = dictionary.size();
    unsigned current_length = 2;
    std::size_t current_location = 0;
    bool pending = false;
    while (pos < raw.size()) {
        fill(pos);
        bool flush_now = false;
        if (params.strategy == 2 || params.strategy == 3) {
            unsigned length = 0;
            if (params.strategy == 3 && pos) {
                const auto maximum = std::min<std::size_t>(258, raw.size() - pos);
                while (length < maximum && raw[pos + length] == raw[pos - 1]) ++length;
            }
            if (length >= 3) { flush_now = tally({0, length, 1}, pos); pos += length; }
            else { flush_now = tally({raw[pos], 0, 0}, pos); ++pos; }
            if (flush_now) flush(pos, false);
            continue;
        }
        const auto head = insert(pos);
        if (params.level <= 3) {
            std::size_t location = 0;
            const auto length = find(pos, head, 2, location);
            if (length >= 3) {
                flush_now = tally({0, length, static_cast<unsigned>(pos - location)}, pos);
                if (length <= config.lazy) for (unsigned i = 1; i < length; ++i) insert(pos + i);
                pos += length;
            } else { flush_now = tally({raw[pos], 0, 0}, pos); ++pos; }
            if (flush_now) flush(pos, false);
            continue;
        }
        const auto previous_length = current_length;
        const auto previous_location = current_location;
        current_length = 2;
        if (head && previous_length < config.lazy) {
            current_length = find(pos, head, previous_length, current_location);
            if (current_length <= 5 && (params.strategy == 1 ||
                (current_length == 3 && pos - current_location > 4096))) current_length = 2;
        }
        if (previous_length >= 3 && current_length <= previous_length) {
            flush_now = tally({0, previous_length, static_cast<unsigned>(pos - 1 - previous_location)}, pos);
            for (unsigned i = 1; i < previous_length - 1; ++i) insert(pos + i);
            pos += previous_length - 1;
            pending = false;
            current_length = 2;
            if (flush_now) flush(pos, false);
        } else if (pending) {
            flush_now = tally({raw[pos - 1], 0, 0}, pos);
            // The pending byte at pos is intentionally in the next block.
            if (flush_now) flush(pos, false);
            ++pos;
        } else { pending = true; ++pos; }
    }
    fill(pos);
    if (pending) tokens.push_back({raw.back(), 0, 0});
    flush(raw.size(), true);
    if (!target.empty())
        need(out.data.size() == target.size() && (!(out.pos % 8) || out.data.back() == target.back()));
    return std::move(out.data);
}
// Position-aligned predictions deliberately ignore the predictor's block cuts:
// a foreign encoder can split the same LZ77 decisions into very different trees.
// Length tags are retained separately so code 284's alternate 258 survives.
struct ReplayMatch {
    std::uint32_t pos;
    std::uint16_t length, distance;
    std::uint8_t tag, extra;
};
struct ReplayBlock {
    View packed;
    std::size_t bits, begin, end;
    unsigned stored;
};
struct ReplayIndex {
    std::vector<ReplayMatch> matches;
    std::vector<ReplayBlock> blocks;
    unsigned padding = 0;
};
ReplayIndex index_program(View program, std::size_t raw_size) {
    ReplayIndex index;
    Reader p{program};
    std::size_t pos = 0;
    bool final;
    do {
        need(index.blocks.size() < std::min(kBlocks, kBudget / sizeof(ReplayBlock)));
        const auto n = p.number();
        need(n >= 3 && n <= 8192);
        const auto packed = p.take((n + 7) / 8);
        Bits hb{packed, 0, (8 - n % 8) % 8};
        const auto h = header(hb);
        need(hb.pos == n);
        final = h.final;
        const auto begin = pos;
        if (!h.kind) {
            need(h.stored <= raw_size - pos);
            pos += h.stored;
        } else {
            for (;;) {
                const auto run = p.number();
                need(run <= raw_size - pos);
                pos += run;
                const auto tag = p.u8();
                need(tag <= 29);
                if (!tag) break;
                const auto extra = kLengthExtra[tag - 1] ? p.u8() : 0;
                need(extra < (1u << kLengthExtra[tag - 1]));
                const auto length = kLengthBase[tag - 1] + extra;
                const auto distance = p.number();
                need(distance && distance <= 32768 && distance <= pos && length <= raw_size - pos);
                need(index.matches.size() < kBudget / sizeof(ReplayMatch));
                index.matches.push_back({static_cast<std::uint32_t>(pos),
                    static_cast<std::uint16_t>(length), static_cast<std::uint16_t>(distance),
                    static_cast<std::uint8_t>(tag), static_cast<std::uint8_t>(extra)});
                pos += length;
            }
        }
        index.blocks.push_back({packed, n, begin, pos, h.kind ? 0u : h.stored + 1});
    } while (!final);
    need(pos == raw_size);
    index.padding = p.u8();
    p.end();
    return index;
}
std::size_t next_match(const ReplayIndex& prediction, std::size_t& at, std::size_t pos) {
    while (at < prediction.matches.size() && prediction.matches[at].pos < pos) ++at;
    return at < prediction.matches.size() ? prediction.matches[at].pos : kBudget + 1;
}
unsigned predicted_distance(const ReplayIndex& prediction, std::size_t at) {
    if (at < prediction.matches.size()) return prediction.matches[at].distance;
    return at ? prediction.matches[at - 1].distance : 1;
}
std::size_t signed_number(int n) {
    return n < 0 ? std::size_t(-n) * 2 - 1 : std::size_t(n) * 2;
}
Bytes corrections(const ReplayIndex& actual, const ReplayIndex& prediction) {
    Bytes delta;
    std::size_t ai = 0, pi = 0, bi = 0;
    for (const auto& block : actual.blocks) {
        const ReplayBlock* pb = bi < prediction.blocks.size() ? &prediction.blocks[bi] : nullptr;
        ++bi;
        const bool same = pb && block.bits == pb->bits &&
            std::equal(block.packed.begin(), block.packed.end(), pb->packed.begin());
        var(delta, same ? 0 : block.bits);
        if (!same) for (std::size_t i = 0; i < block.packed.size(); ++i)
            byte(delta, block.packed[i] ^ (pb && i < pb->packed.size() ? pb->packed[i] : 0));
        if (block.stored) continue;
        var(delta, block.end - block.begin);
        auto pos = block.begin, equal = std::size_t(0);
        while (pos < block.end) {
            const auto pp = next_match(prediction, pi, pos);
            const auto ap = ai < actual.matches.size() ? actual.matches[ai].pos : kBudget + 1;
            if (ap != pos && pp != pos) {
                const auto end = std::min({ap, pp, block.end});
                equal += end - pos;
                pos = end;
                continue;
            }
            if (ap == pos && pp == pos) {
                const auto& a = actual.matches[ai];
                const auto& b = prediction.matches[pi];
                if (a.tag == b.tag && a.extra == b.extra && a.distance == b.distance) {
                    pos += a.length;
                    equal += a.length;
                    ++ai;
                    continue;
                }
            }
            var(delta, equal);
            equal = 0;
            if (ap != pos) {
                byte(delta, 0);
                const auto end = std::min(ap, block.end);
                var(delta, end - pos);
                pos = end;
            } else {
                const auto& a = actual.matches[ai++];
                byte(delta, a.tag);
                if (kLengthExtra[a.tag - 1]) byte(delta, a.extra);
                var(delta, signed_number(int(a.distance) - int(predicted_distance(prediction, pi))));
                pos += a.length;
            }
        }
        var(delta, equal);
    }
    byte(delta, actual.padding);
    return delta;
}
Bytes corrected_program(View delta, const ReplayIndex& prediction,
                        std::size_t raw_size, std::size_t program_size) {
    Reader p{delta};
    Bytes program;
    std::size_t pos = 0, pi = 0, bi = 0, tokens = 0;
    bool final;
    do {
        need(bi < kBlocks);
        const ReplayBlock* pb = bi < prediction.blocks.size() ? &prediction.blocks[bi] : nullptr;
        ++bi;
        auto n = p.number();
        Bytes packed;
        if (!n) {
            need(pb);
            n = pb->bits;
            append(packed, pb->packed);
        } else {
            need(n >= 3 && n <= 8192);
            const auto diff = p.take((n + 7) / 8);
            for (std::size_t i = 0; i < diff.size(); ++i)
                byte(packed, diff[i] ^ (pb && i < pb->packed.size() ? pb->packed[i] : 0));
        }
        need(n >= 3 && n <= 8192);
        if (n % 8) need(!(packed.back() >> (n % 8)));
        Bits hb{packed, 0, (8 - n % 8) % 8};
        const auto h = header(hb);
        need(hb.pos == n);
        final = h.final;
        var(program, n, program_size);
        append(program, packed, program_size);
        if (!h.kind) {
            need(h.stored <= raw_size - pos);
            pos += h.stored;
            continue;
        }
        const auto count = p.number();
        need(count <= raw_size - pos);
        const auto end = pos + count;
        std::size_t literals = 0;
        const auto match = [&](unsigned tag, unsigned extra, unsigned distance) {
            need(++tokens <= kTokens && tag && tag <= 29);
            const auto length = kLengthBase[tag - 1] + extra;
            need(distance && distance <= 32768 && distance <= pos && length <= end - pos);
            var(program, literals, program_size);
            byte(program, tag, program_size);
            if (kLengthExtra[tag - 1]) byte(program, extra, program_size);
            var(program, distance, program_size);
            literals = 0;
            pos += length;
        };
        for (;;) {
            const auto run = p.number();
            need(run <= end - pos);
            const auto until = pos + run;
            while (pos < until) {
                const auto pp = next_match(prediction, pi, pos);
                if (pp == pos) {
                    const auto& m = prediction.matches[pi];
                    need(m.length <= until - pos);
                    match(m.tag, m.extra, m.distance);
                } else {
                    const auto length = std::min(pp, until) - pos;
                    literals += length;
                    pos += length;
                }
            }
            if (pos == end) break;
            next_match(prediction, pi, pos);
            const auto tag = p.u8();
            need(tag <= 29);
            if (!tag) {
                const auto length = p.number();
                need(length && length <= end - pos);
                literals += length;
                pos += length;
            } else {
                const auto extra = kLengthExtra[tag - 1] ? p.u8() : 0;
                need(extra < (1u << kLengthExtra[tag - 1]));
                const auto change = p.number();
                need(change <= 65534);
                const auto distance = int(predicted_distance(prediction, pi)) +
                    (change & 1 ? -int(change / 2) - 1 : int(change / 2));
                need(distance > 0 && distance <= 32768);
                match(tag, extra, static_cast<unsigned>(distance));
            }
        }
        var(program, literals, program_size);
        byte(program, 0, program_size);
    } while (!final);
    need(pos == raw_size);
    byte(program, p.u8(), program_size);
    p.end();
    need(program.size() == program_size);
    return program;
}
} // namespace

std::optional<Inflated> inflate(View data, std::size_t max_inflated, View dictionary) {
    try { return parse(data, max_inflated, nullptr, kBudget, dictionary, false); }
    catch (const std::runtime_error&) { return std::nullopt; }
}

std::optional<Inflated> inflate_prefix(View data, std::size_t max_bytes) {
    try { return parse(data, max_bytes, nullptr, kBudget, {}, true); }
    catch (const std::runtime_error&) { return std::nullopt; }
}

Bytes compress(View data, unsigned level, unsigned window_bits, unsigned mem_level,
               unsigned strategy, View dictionary) {
    return encode(data, Params{level, window_bits, mem_level, strategy}, {}, nullptr,
                  std::numeric_limits<std::size_t>::max(), dictionary);
}

std::optional<Analysis> analyze(View data, std::size_t max_inflated, std::size_t max_recipe,
                                const AnalyzeHint* hint) {
    try {
        need(data.size() <= kBudget && max_recipe >= 3);
        max_recipe = std::min(max_recipe, kBudget);
        Bytes program;
        auto decoded = parse(data, std::min(max_inflated, kBudget), &program);
        const auto original = data.first(decoded.consumed);
        EncodeScratch scratch;
        auto try_mode1 = [&](Params prm, std::size_t* mw, std::size_t* iw) -> std::optional<Bytes> {
            try {
                const auto matched = encode(decoded.bytes, prm, original, mw,
                                            std::numeric_limits<std::size_t>::max(), {}, iw, &scratch);
                if (matched.size() != original.size() || !std::equal(matched.begin(), matched.end(), original.begin()))
                    return std::nullopt;
                Bytes recipe{1, static_cast<std::uint8_t>(prm.level | (prm.strategy << 4) | (prm.flavor << 7)),
                             static_cast<std::uint8_t>((prm.window - 9) | ((prm.memory - 1) << 3) | (prm.framing << 7))};
                if (recipe.size() <= max_recipe) return recipe;
            } catch (const std::runtime_error&) {}
            return std::nullopt;
        };
        // Search misses are not decode failures: structural replay follows.
        // Charge actual processed bytes inside encode() so early block-0 mismatches
        // on large (>128 MiB) single-member .gz files cost ~64 KiB instead of the whole file.
        std::size_t input_work = std::max<std::size_t>(512u * 1024u * 1024u, decoded.bytes.size() * 2u + 16u * 1024u * 1024u);
        std::size_t match_work = std::max<std::size_t>(2048ULL * 1024u * 1024u, decoded.bytes.size() * 256u);
        if (hint && hint->has_mode1) {
            const Params hp{
                static_cast<unsigned>(hint->mode1_a & 15u),
                static_cast<unsigned>((hint->mode1_b & 7u) + 9u),
                static_cast<unsigned>(((hint->mode1_b >> 3u) & 15u) + 1u),
                static_cast<unsigned>((hint->mode1_a >> 4u) & 7u),
                static_cast<unsigned>(hint->mode1_b >> 7u),
                static_cast<unsigned>(hint->mode1_a >> 7u)
            };
            if (auto r = try_mode1(hp, &match_work, &input_work))
                return Analysis{std::move(decoded.bytes), std::move(*r), decoded.consumed};
        }
        const bool skip_grid = hint && hint->skip_mode1_grid && !decoded.bytes.empty();
        if (!skip_grid) {
            constexpr std::array<unsigned, 10> levels{6,9,1,0,5,4,7,8,2,3};
            constexpr std::array<unsigned, 7> windows{15,9,12,14,13,11,10};
            constexpr std::array<unsigned, 9> memories{8,9,1,7,6,5,4,3,2};
            for (auto memory : memories) for (auto window : windows)
                for (auto strategy : {0u,1u,2u,3u,4u}) for (auto level : levels)
                  for (unsigned flavor = 0; flavor <= (memory == 8 && window == 15 && strategy == 0 && level ? 1u : 0u); ++flavor)
                  for (unsigned framing = 0; framing <= (level == 0 ? 1u : 0u); ++framing) {
                    if (!input_work || !match_work) continue;
                    if (auto r = try_mode1(Params{level,window,memory,strategy,framing,flavor}, &match_work, &input_work))
                        return Analysis{std::move(decoded.bytes), std::move(*r), decoded.consumed};
                  }
        }
        // Literal bytes come exclusively from the inflated payload. Verify the
        // encoder-independent description before returning any recipe.
        const auto rebuilt = replay(decoded.bytes, program, original.size());
        need(rebuilt.size() == original.size() && std::equal(rebuilt.begin(), rebuilt.end(), original.begin()));
        Bytes recipe{2, 0};
        var(recipe, original.size());
        var(recipe, program.size());
        append(recipe, program);
        try {
            auto packed = encode(program, Params{1,15,8,0}, {}, nullptr, std::numeric_limits<std::size_t>::max(), {}, nullptr, &scratch);
            if (packed.size() < program.size()) {
                recipe.resize(2);
                recipe[1] = 1;
                var(recipe, original.size());
                var(recipe, program.size());
                append(recipe, packed);
            }
        } catch (const std::runtime_error&) {}
        // Only a complete, byte-verified correction program can supersede mode
        // 2. Both predictor trials share finite input and match-search budgets.
        const auto actual = index_program(program, decoded.bytes.size());
        std::size_t prediction_work = std::max<std::size_t>(256u * 1024u * 1024u, decoded.bytes.size() * 8u);
        std::size_t prediction_input = std::max<std::size_t>(64u * 1024u * 1024u, decoded.bytes.size() * 2u);
        constexpr std::array<unsigned, 2> pred_levels{6u, 9u};
        const std::size_t n_pred = (hint && hint->fast_predictive) ? 1u : 2u;
        for (std::size_t pi = 0; pi < n_pred; ++pi) {
            const auto level = pred_levels[pi];
            if (decoded.bytes.size() > prediction_input || !prediction_work) continue;
            prediction_input -= decoded.bytes.size();
            try {
                const auto predicted = encode(decoded.bytes, Params{level,15,8,0},
                                              {}, &prediction_work, kBudget, {}, nullptr, &scratch);
                Bytes predicted_program;
                const auto checked = parse(predicted, decoded.bytes.size(), &predicted_program);
                need(checked.bytes == decoded.bytes && checked.consumed == predicted.size());
                const auto prediction = index_program(predicted_program, decoded.bytes.size());
                const auto delta = corrections(actual, prediction);
                need(delta.size() <= std::min(kBudget, program.size() * 4 + 1024));
                need(corrected_program(delta, prediction, decoded.bytes.size(), program.size()) == program);
                const auto packed = encode(delta, Params{6,15,8,0}, {}, nullptr, std::numeric_limits<std::size_t>::max(), {}, nullptr, &scratch);
                Bytes candidate{3, static_cast<std::uint8_t>(level)};
                var(candidate, original.size());
                var(candidate, program.size());
                var(candidate, delta.size());
                append(candidate, packed);
                if (candidate.size() < recipe.size()) recipe = std::move(candidate);
            } catch (const std::runtime_error&) {}
        }
        if (recipe.size() > max_recipe) return std::nullopt;
        return Analysis{std::move(decoded.bytes), std::move(recipe), decoded.consumed};
    } catch (const std::runtime_error&) { return std::nullopt; }
}

Bytes reconstruct(View raw, View recipe, std::size_t max_compressed) {
    need(raw.size() <= kBudget && recipe.size() <= kBudget);
    max_compressed = std::min(max_compressed, kBudget);
    Reader p{recipe};
    const auto mode = p.u8();
    if (mode == 1) {
        const auto a = p.u8(), b = p.u8();
        p.end();
        return encode(raw, Params{a & 15, (b & 7) + 9, ((b >> 3) & 15) + 1, (a >> 4) & 7, b >> 7, a >> 7}, {}, nullptr, max_compressed);
    }
    need(mode == 2 || mode == 3);
    const auto packed = p.u8();
    need(mode == 3 ? packed == 6 || packed == 9 : packed <= 1);
    const auto compressed_size = p.number(), program_size = p.number();
    need(compressed_size <= max_compressed &&
         program_size <= std::min(kBudget, compressed_size * 32 + 1024));
    // A forged size cannot authorize output unrelated to payload and recipe.
    need(compressed_size <= std::min(kBudget, raw.size() * 2 + program_size * 16 + 1024));
    if (mode == 3) {
        const auto delta_size = p.number();
        const auto payload = p.take(recipe.size() - p.pos);
        need(delta_size <= std::min(kBudget, program_size * 4 + 1024) &&
             delta_size <= std::min(kBudget, raw.size() * 8 + payload.size() * 1032 + 1024));
        const auto delta = parse(payload, delta_size);
        need(delta.bytes.size() == delta_size && delta.consumed == payload.size());
        const auto predicted = encode(raw, Params{packed,15,8,0}, {}, nullptr, kBudget);
        Bytes predicted_program;
        const auto checked = parse(predicted, raw.size(), &predicted_program);
        need(checked.bytes.size() == raw.size() && checked.consumed == predicted.size());
        const auto prediction = index_program(predicted_program, raw.size());
        const auto program = corrected_program(delta.bytes, prediction, raw.size(), program_size);
        return replay(raw, program, compressed_size);
    }
    const auto payload = p.take(recipe.size() - p.pos);
    if (!packed) {
        need(payload.size() == program_size);
        return replay(raw, payload, compressed_size);
    }
    need(program_size <= std::min(kBudget, raw.size() * 8 + payload.size() * 1032 + 1024));
    auto program = parse(payload, program_size);
    need(program.bytes.size() == program_size && program.consumed == payload.size());
    return replay(raw, program.bytes, compressed_size);
}

} // namespace halo::deflate_replay
