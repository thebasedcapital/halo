#include "halo_zstd.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace halo::zstd {
namespace {
using Byte = std::uint8_t;
using Bytes = std::span<const Byte>;
[[noreturn]] void fail(const char* message) { throw std::runtime_error(std::string("Zstandard: ") + message); }
unsigned high(std::uint64_t n) { if (!n) fail("zero bit width"); return 63 - std::countl_zero(n); }
std::uint64_t load(Bytes s, std::size_t p, unsigned n) {
    if (p > s.size() || n > s.size() - p) fail("truncated input");
    std::uint64_t v = 0;
    for (unsigned i = 0; i < n; ++i) v |= std::uint64_t(s[p + i]) << (8 * i);
    return v;
}
struct Input {
    Bytes bytes;
    std::size_t pos = 0;
    std::uint64_t take(unsigned n) { auto v = load(bytes, pos, n); pos += n; return v; }
    Bytes slice(std::size_t n) {
        if (pos > bytes.size() || n > bytes.size() - pos) fail("truncated input");
        auto s = bytes.subspan(pos, n); pos += n; return s;
    }
    Bytes rest() const { return bytes.subspan(pos); }
};
struct ForwardBits {
    Bytes bytes;
    std::size_t pos = 0;
    unsigned peek(unsigned n) const {
        if (n > 24 || pos + n > bytes.size() * 8) fail("truncated FSE distribution");
        unsigned v = 0;
        for (unsigned i = 0; i < n; ++i) v |= unsigned((bytes[(pos + i) / 8] >> ((pos + i) % 8)) & 1) << i;
        return v;
    }
    unsigned get(unsigned n) { auto v = peek(n); pos += n; return v; }
};
// Bits are consumed from the end, but each little-endian field retains its
// numeric order. A padded peek is used only for the last Huffman symbol.
struct ReverseBits {
    Bytes bytes;
    std::size_t remaining;
    explicit ReverseBits(Bytes b) : bytes(b), remaining(0) {
        if (b.empty() || !b.back()) fail("missing bitstream end marker");
        remaining = (b.size() - 1) * 8 + high(b.back());
    }
    std::uint32_t peek(unsigned n) const {
        if (n > 31) fail("bit field too wide");
        const unsigned have = static_cast<unsigned>(std::min<std::size_t>(n, remaining));
        const std::size_t start = remaining - have;
        const unsigned shift = start & 7;
        std::uint64_t v = 0;
        const std::size_t p = start / 8;
        const unsigned count = (shift + have + 7) / 8;
        for (unsigned i = 0; i < count; ++i) v |= std::uint64_t(bytes[p + i]) << (8 * i);
        v = (v >> shift) & ((std::uint64_t{1} << have) - 1);
        return static_cast<std::uint32_t>(v << (n - have));
    }
    std::uint32_t get(unsigned n) {
        if (n > remaining) fail("truncated reverse bitstream");
        auto v = peek(n); remaining -= n; return v;
    }
};
// Reverse bit reader over a 64-bit little-endian window consumed from the top.
// Callers reload before reading at most 57 bits; reading past the start of the
// stream yields zero bits and is detected by remaining() or the next reload().
struct BackBits {
    const Byte* start = nullptr;
    const Byte* ptr = nullptr;
    std::uint64_t container = 0;
    unsigned consumed = 0;
    static std::uint64_t word(const Byte* p) {
        std::uint64_t v; std::memcpy(&v, p, 8);
        if constexpr (std::endian::native != std::endian::little) {
            v = ((v & 0x00ff00ff00ff00ffULL) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffULL);
            v = ((v & 0x0000ffff0000ffffULL) << 16) | ((v >> 16) & 0x0000ffff0000ffffULL);
            v = (v << 32) | (v >> 32);
        }
        return v;
    }
    explicit BackBits(Bytes b) {
        if (b.empty() || !b.back()) fail("missing bitstream end marker");
        start = b.data();
        consumed = 8 - high(b.back());
        if (b.size() >= 8) { ptr = start + b.size() - 8; container = word(ptr); }
        else {
            ptr = start;
            for (std::size_t i = 0; i < b.size(); ++i) container |= std::uint64_t(b[i]) << (8 * i);
            consumed += static_cast<unsigned>(8 - b.size()) * 8;
        }
    }
    // Bits not yet consumed; negative once the reader has run past the start.
    std::int64_t remaining() const { return std::int64_t(ptr - start) * 8 + 64 - std::int64_t(consumed); }
    // Once consumed passes 64 the shift wraps and yields junk; that state is always
    // rejected (reload() or the final remaining() check) before any output is trusted.
    std::uint64_t look(unsigned n) const {
        return ((container << (consumed & 63)) >> 1) >> (63 - n);
    }
    std::uint64_t read(unsigned n) { const auto v = look(n); consumed += n; return v; }
    bool can_reload() const { return ptr >= start + 8; }
    void reload_fast() { ptr -= consumed >> 3; consumed &= 7; container = word(ptr); }
    void reload() {
        if (consumed > 64) fail("truncated reverse bitstream");
        if (can_reload()) { reload_fast(); return; }
        if (ptr == start) return;
        const auto bytes = static_cast<unsigned>(std::min<std::size_t>(consumed >> 3, static_cast<std::size_t>(ptr - start)));
        ptr -= bytes; consumed -= bytes * 8; container = word(ptr);
    }
};
struct Entry { std::uint16_t base = 0; Byte bits = 0, symbol = 0; };
struct Fse {
    std::array<Entry, 512> entries{};
    unsigned log = 0;
    bool valid = false;
    void build(std::span<const int> norm, unsigned accuracy) {
        if (accuracy < 5 || accuracy > 9 || norm.size() > 256) fail("invalid FSE accuracy");
        log = accuracy;
        const unsigned size = 1u << log;
        int tail = static_cast<int>(size) - 1;
        std::array<unsigned, 256> next{};
        unsigned total = 0, present = 0;
        for (unsigned s = 0; s < norm.size(); ++s) {
            if (norm[s] < -1) fail("invalid FSE probability");
            total += norm[s] < 0 ? 1 : norm[s];
            present += norm[s] != 0;
            next[s] = norm[s] < 0 ? 1 : norm[s];
            if (norm[s] == -1) {
                if (tail < 0) fail("FSE probability overflow");
                entries[tail--].symbol = static_cast<Byte>(s);
            }
        }
        if (total != size || present < 2) fail("invalid FSE probability sum");
        unsigned p = 0;
        const unsigned step = (size >> 1) + (size >> 3) + 3;
        for (unsigned s = 0; s < norm.size(); ++s) {
            for (int k = 0; k < norm[s]; ++k) {
                entries[p].symbol = static_cast<Byte>(s);
                do { p = (p + step) & (size - 1); } while (p > static_cast<unsigned>(tail));
            }
        }
        if (p) fail("invalid FSE spread");
        for (unsigned i = 0; i < size; ++i) {
            auto& e = entries[i];
            const unsigned n = next[e.symbol]++;
            e.bits = static_cast<Byte>(log - high(n));
            e.base = static_cast<std::uint16_t>((n << e.bits) - size);
        }
        valid = true;
    }
    void rle(unsigned symbol) {
        log = 0; entries[0] = {0, 0, static_cast<Byte>(symbol)}; valid = true;
    }
    void read(Input& in, unsigned max_symbol, unsigned max_log) {
        ForwardBits bits{in.rest()};
        unsigned accuracy = bits.get(4) + 5;
        if (accuracy > max_log) fail("FSE accuracy limit");
        int remaining = 1 << accuracy;
        std::array<int, 256> norm{};
        unsigned s = 0;
        while (remaining) {
            if (s > max_symbol) fail("too many FSE symbols");
            const unsigned n = high(static_cast<unsigned>(remaining + 1)) + 1;
            const unsigned cutoff = (1u << n) - 1 - static_cast<unsigned>(remaining + 1);
            unsigned v = bits.peek(n - 1);
            if (v < cutoff) bits.get(n - 1);
            else {
                v = bits.get(n);
                if (v >= (1u << (n - 1))) v -= cutoff;
            }
            const int probability = static_cast<int>(v) - 1;
            if (probability > remaining) fail("FSE probability overflow");
            norm[s++] = probability;
            remaining -= probability < 0 ? 1 : probability;
            if (!probability) {
                unsigned run;
                do {
                    run = bits.get(2);
                    if (s + run > max_symbol + 1) fail("FSE zero run overflow");
                    s += run;
                } while (run == 3);
            }
        }
        in.slice((bits.pos + 7) / 8);
        build(std::span(norm).first(s), accuracy);
    }
};
constexpr std::array<int, 36> default_ll{4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,2,2,2,2,2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1};
constexpr std::array<int, 53> default_ml{1,4,3,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1};
constexpr std::array<int, 29> default_of{1,1,1,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1};
constexpr std::array<unsigned, 36> ll_base{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,28,32,40,48,64,128,256,512,1024,2048,4096,8192,16384,32768,65536};
constexpr std::array<unsigned, 36> ll_bits{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,6,7,8,9,10,11,12,13,14,15,16};
constexpr std::array<unsigned, 53> ml_base{3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,37,39,41,43,47,51,59,67,83,99,131,259,515,1027,2051,4099,8195,16387,32771,65539};
constexpr std::array<unsigned, 53> ml_bits{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,4,4,5,7,8,9,10,11,12,13,14,15,16};
struct Huffman {
    std::array<std::uint16_t, 2048> table{};
    std::array<unsigned, 256> code{}, code_bits{};
    unsigned log = 0;
    void build(std::span<const Byte> weights) {
        unsigned sum = 0;
        for (auto w : weights) { if (w > 11) fail("invalid Huffman weight"); if (w) sum += 1u << (w - 1); }
        if (sum < 2 || !std::has_single_bit(sum)) fail("incomplete Huffman tree");
        log = high(sum);
        if (log > 11) fail("Huffman depth limit");
        unsigned cursor = 0;
        code_bits.fill(0);
        for (unsigned w = 1; w <= log; ++w) {
            for (unsigned s = 0; s < weights.size(); ++s) if (weights[s] == w) {
                unsigned width = 1u << (w - 1);
                if (cursor + width > (1u << log)) fail("Huffman table overflow");
                code[s] = cursor >> (w - 1);
                code_bits[s] = log + 1 - w;
                for (unsigned j = 0; j < width; ++j) table[cursor + j] = static_cast<std::uint16_t>(s | ((log + 1 - w) << 8));
                cursor += width;
            }
        }
        if (cursor != (1u << log)) fail("invalid Huffman table");
    }
    void read(Input& in) {
        const auto h = in.take(1);
        std::array<Byte, 256> weights{};
        unsigned count = 0;
        if (h >= 128) {
            count = static_cast<unsigned>(h - 127);
            auto s = in.slice((count + 1) / 2);
            for (unsigned i = 0; i < count; ++i) weights[i] = (s[i / 2] >> (i % 2 ? 0 : 4)) & 15;
        } else {
            Input src{in.slice(h)};
            Fse table; table.read(src, 12, 6);
            ReverseBits bits(src.rest());
            unsigned a = bits.get(table.log), b = bits.get(table.log);
            for (;;) {
                auto e = table.entries[a];
                if (count >= 254) fail("too many Huffman weights");
                weights[count++] = e.symbol;
                if (e.bits > bits.remaining) {
                    weights[count++] = table.entries[b].symbol;
                    break;
                }
                a = e.base + bits.get(e.bits);
                std::swap(a, b);
            }
        }
        unsigned sum = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (weights[i] > 11) fail("invalid Huffman weight");
            if (weights[i]) sum += 1u << (weights[i] - 1);
        }
        if (!sum || count >= 256) fail("empty Huffman tree");
        const unsigned depth = high(sum) + 1;
        const unsigned rest = (1u << depth) - sum;
        if (depth > 11 || !std::has_single_bit(rest)) fail("invalid final Huffman weight");
        weights[count++] = static_cast<Byte>(high(rest) + 1);
        build(std::span(weights).first(count));
    }
    // Decodes n symbols with a reload before each one; used for stream tails and short streams.
    void decode_tail(BackBits& bits, Byte* dst, std::size_t n) const {
        for (std::size_t i = 0; i < n; ++i) {
            bits.reload();
            const unsigned entry = table[bits.look(log)];
            bits.consumed += entry >> 8;
            dst[i] = static_cast<Byte>(entry);
        }
    }
    void decode(Bytes src, std::span<Byte> dst) const {
        if (!log) fail("missing Huffman tree");
        BackBits bits(src);
        decode_tail(bits, dst.data(), dst.size());
        if (bits.remaining() != 0) fail("unused Huffman bits");
    }
    // Four independent streams decoded in lock step; the last holds the remainder.
    void decode4(const std::array<Bytes, 4>& src, std::span<Byte> dst, std::size_t segment) const {
        if (!log) fail("missing Huffman tree");
        std::array<BackBits, 4> bits{BackBits(src[0]), BackBits(src[1]), BackBits(src[2]), BackBits(src[3])};
        const std::array<std::size_t, 4> n{segment, segment, segment, dst.size() - 3 * segment};
        Byte* const out[4]{dst.data(), dst.data() + segment, dst.data() + 2 * segment, dst.data() + 3 * segment};
        std::size_t i = 0;
        // After a reload at most 7 bits are consumed, so four symbols of at most 11
        // bits per stream need no further reloads.
        while (i + 4 <= n[3] && bits[0].can_reload() && bits[1].can_reload() && bits[2].can_reload() && bits[3].can_reload()) {
            for (auto& stream : bits) stream.reload_fast();
            for (unsigned k = 0; k < 4; ++k) for (unsigned s = 0; s < 4; ++s) {
                const unsigned entry = table[bits[s].look(log)];
                bits[s].consumed += entry >> 8;
                out[s][i + k] = static_cast<Byte>(entry);
            }
            i += 4;
        }
        for (unsigned s = 0; s < 4; ++s) {
            decode_tail(bits[s], out[s] + i, n[s] - i);
            if (bits[s].remaining() != 0) fail("unused Huffman bits");
        }
    }
};
struct Header {
    std::uint64_t size = unknown_size, window = 0;
    std::uint32_t dictionary = 0;
    bool checksum = false, skip = false;
};
Header header(Input& in) {
    const auto magic = in.take(4);
    Header h;
    if ((magic & 0xfffffff0) == 0x184d2a50) { h.skip = true; h.size = in.take(4); return h; }
    if (magic != 0xfd2fb528) fail("invalid frame magic");
    const unsigned d = in.take(1);
    if (d & 8) fail("reserved frame descriptor bit");
    const bool single = d & 32;
    h.checksum = d & 4;
    if (!single) {
        const unsigned w = in.take(1);
        const auto base = std::uint64_t{1} << (10 + (w >> 3));
        h.window = base + (base / 8) * (w & 7);
    }
    constexpr unsigned dict_sizes[]{0,1,2,4};
    h.dictionary = static_cast<std::uint32_t>(in.take(dict_sizes[d & 3]));
    unsigned f = d >> 6;
    const unsigned n = f ? 1u << f : (single ? 1 : 0);
    if (n) { h.size = in.take(n); if (n == 2) h.size += 256; }
    if (single) h.window = h.size;
    return h;
}
struct Tables {
    Fse ll, of, ml;
    Huffman huff;
    std::vector<Byte> scratch;
    std::array<std::size_t, 3> repeats{1,4,8};
    Bytes dictionary;
    std::uint32_t dictionary_id = 0;
    void init(Bytes dict, bool raw) {
        dictionary = dict;
        if (!raw && dict.size() < 8) { dictionary = {}; return; }
        if (raw || dict.size() < 4 || load(dict, 0, 4) != 0xec30a437) return;
        Input in{dict}; in.take(4);
        dictionary_id = static_cast<std::uint32_t>(in.take(4));
        huff.read(in); of.read(in, 31, 8); ml.read(in, 52, 9); ll.read(in, 35, 9);
        for (auto& offset : repeats) offset = in.take(4);
        dictionary = in.rest();
        for (auto offset : repeats) if (!offset || offset > dictionary.size()) fail("invalid dictionary repeat offset");
    }
};
void read_mode(Fse& t, Input& in, unsigned mode, unsigned alphabet, unsigned max_log, std::span<const int> predefined, unsigned log) {
    switch (mode) {
    case 0: t.build(predefined, log); break;
    case 1: { auto s = in.take(1); if (s > alphabet) fail("invalid RLE symbol"); t.rle(s); break; }
    case 2: t.read(in, alphabet, max_log); break;
    case 3: if (!t.valid) fail("missing repeat FSE table"); break;
    }
}
Bytes literals(Input& in, Huffman& huff, std::size_t limit, std::vector<Byte>& scratch) {
    const unsigned first = in.take(1), type = first & 3, format = (first >> 2) & 3;
    std::size_t size, compressed = 0;
    bool four = false;
    if (type < 2) {
        if (!(format & 1)) size = first >> 3;
        else { auto rest = in.take(format == 1 ? 1 : 2); size = (first >> 4) | (rest << 4); }
    } else {
        const unsigned n = format < 2 ? 10 : (format == 2 ? 14 : 18);
        auto field = std::uint64_t(first) | (in.take(format < 2 ? 2 : (format == 2 ? 3 : 4)) << 8);
        size = (field >> 4) & ((1u << n) - 1);
        compressed = (field >> (4 + n)) & ((1u << n) - 1);
        four = format != 0;
    }
    if (size > limit) fail("literal size exceeds block limit");
    // Sequence copies read literals in 16-byte words, so the scratch keeps slack.
    if (scratch.size() < size + 32) scratch.resize(size + 32);
    const std::span<Byte> out(scratch.data(), size);
    if (type == 0) { auto raw = in.slice(size); std::copy(raw.begin(), raw.end(), out.begin()); }
    else if (type == 1) std::fill(out.begin(), out.end(), static_cast<Byte>(in.take(1)));
    else {
        Input data{in.slice(compressed)};
        if (type == 2) huff.read(data);
        if (!four) huff.decode(data.rest(), out);
        else {
            if (size < 6) fail("invalid four-stream literal size");
            const unsigned a = data.take(2), b = data.take(2), c = data.take(2);
            const std::size_t segment = (size + 3) / 4;
            const auto first_stream = data.slice(a), second_stream = data.slice(b), third_stream = data.slice(c);
            huff.decode4({first_stream, second_stream, third_stream, data.rest()}, out, segment);
        }
    }
    return Bytes(out.data(), size);
}
void compressed_block(Bytes block, Tables& tables, std::vector<Byte>& out, std::size_t frame_start, std::size_t window, std::size_t limit) {
    Input in{block};
    const std::size_t block_start = out.size();
    const std::size_t room = limit - block_start;
    const Bytes lit = literals(in, tables.huff, room, tables.scratch);
    unsigned count = in.take(1);
    if (!count) {
        if (!in.rest().empty()) fail("trailing empty sequence data");
        out.insert(out.end(), lit.begin(), lit.end()); return;
    }
    if (count == 255) count = static_cast<unsigned>(in.take(2)) + 0x7f00;
    else if (count >= 128) count = ((count - 128) << 8) + in.take(1);
    if (count > room / 3) fail("sequence count exceeds block limit");
    const unsigned modes = in.take(1);
    if (modes & 3) fail("reserved sequence mode bits");
    read_mode(tables.ll, in, modes >> 6, 35, 9, default_ll, 6);
    read_mode(tables.of, in, (modes >> 4) & 3, 31, 8, default_of, 5);
    read_mode(tables.ml, in, (modes >> 2) & 3, 52, 9, default_ml, 6);
    BackBits bits(in.rest());
    bits.reload();
    unsigned ll = static_cast<unsigned>(bits.read(tables.ll.log)), of = static_cast<unsigned>(bits.read(tables.of.log)), ml = static_cast<unsigned>(bits.read(tables.ml.log));
    // Output is written through a raw pointer with 32 bytes of slack for whole-word
    // copies; the slack is trimmed before returning.
    out.resize(block_start + room + 32);
    Byte* const dst = out.data();
    std::size_t at = block_start, literal_pos = 0;
    const Byte* const lit_data = lit.data();
    const std::size_t lit_size = lit.size();
    for (unsigned i = 0; i < count; ++i) {
        const auto a = tables.ll.entries[ll], b = tables.of.entries[of], c = tables.ml.entries[ml];
        // The offset and match extra bits (at most 47) share one reload; the literal
        // extra bits and the three state updates (at most 43) share the next.
        bits.reload();
        std::size_t offset = (std::uint64_t{1} << b.symbol) + bits.read(b.symbol);
        const std::size_t match = ml_base[c.symbol] + bits.read(ml_bits[c.symbol]);
        bits.reload();
        const std::size_t length = ll_base[a.symbol] + bits.read(ll_bits[a.symbol]);
        if (length > lit_size - literal_pos || length > limit - at) fail("invalid literal run");
        {
            const Byte* source = lit_data + literal_pos;
            Byte* target = dst + at;
            if (length <= 256) for (std::size_t k = 0; k < length; k += 16) std::memcpy(target + k, source + k, 16);
            else std::memcpy(target, source, length);
        }
        at += length;
        literal_pos += length;
        auto& r = tables.repeats;
        if (offset > 3) { offset -= 3; r = {offset, r[0], r[1]}; }
        else {
            unsigned code = static_cast<unsigned>(offset - 1 + (length == 0));
            offset = code == 3 ? r[0] - 1 : r[code];
            if (code == 1) r = {offset, r[0], r[2]};
            else if (code >= 2) r = {offset, r[0], r[1]};
        }
        const std::size_t produced = at - frame_start;
        if (!offset || match > limit - at) fail("invalid match length or offset");
        if (offset > produced) {
            if (produced > window || offset - produced > tables.dictionary.size()) fail("match exceeds dictionary");
        } else if (offset > window) fail("match exceeds window");
        std::size_t remaining = match;
        if (offset > produced) {
            const auto start = tables.dictionary.size() - (offset - produced);
            const auto n = std::min(remaining, tables.dictionary.size() - start);
            std::memcpy(dst + at, tables.dictionary.data() + start, n);
            at += n; remaining -= n;
        }
        if (remaining) {
            Byte* target = dst + at;
            const Byte* source = target - offset;
            if (offset >= 16) for (std::size_t k = 0; k < remaining; k += 16) std::memcpy(target + k, source + k, 16);
            else if (offset >= 8) for (std::size_t k = 0; k < remaining; k += 8) std::memcpy(target + k, source + k, 8);
            else {
                // The span being replicated doubles after every copy, so offset=1 runs in log steps.
                std::size_t done = 0;
                while (done < remaining) {
                    const auto n = std::min(remaining - done, offset + done);
                    std::memcpy(target + done, source, n);
                    done += n;
                }
            }
            at += remaining;
        }
        if (i + 1 != count) {
            ll = a.base + static_cast<unsigned>(bits.read(a.bits));
            ml = c.base + static_cast<unsigned>(bits.read(c.bits));
            of = b.base + static_cast<unsigned>(bits.read(b.bits));
        }
    }
    if (bits.remaining() != 0) fail("unused sequence bits");
    if (lit_size - literal_pos > limit - at) fail("trailing literals exceed block limit");
    std::memcpy(dst + at, lit_data + literal_pos, lit_size - literal_pos);
    out.resize(at + (lit_size - literal_pos));
}
void append(std::vector<Byte>& out, std::uint64_t v, unsigned n) {
    for (unsigned i = 0; i < n; ++i) out.push_back(static_cast<Byte>(v >> (i * 8)));
}
} // namespace

std::uint64_t frame_content_size(Bytes bytes) noexcept {
    try { Input in{bytes}; auto h = header(in); return h.skip ? 0 : h.size; }
    catch (...) { return invalid_size; }
}
std::uint64_t frame_compressed_size(Bytes bytes) noexcept {
    try {
        Input in{bytes}; auto h = header(in);
        if (h.skip) { in.slice(h.size); return in.pos; }
        bool last;
        do {
            auto v = in.take(3); last = v & 1;
            const auto type = (v >> 1) & 3, n = v >> 3;
            if (type == 3 || n > std::min<std::uint64_t>(h.window, 131072)) return invalid_size;
            in.slice(type == 1 ? 1 : n);
        } while (!last);
        if (h.checksum) in.take(4);
        return in.pos;
    } catch (...) { return invalid_size; }
}
std::size_t compress_bound(std::size_t n) {
    const std::size_t overhead = 18 + (n / 131072 + 1) * 3;
    if (n > std::numeric_limits<std::size_t>::max() - overhead) fail("compression size overflow");
    return n + overhead;
}
std::uint64_t xxh64(Bytes s, std::uint64_t seed) noexcept {
    constexpr std::uint64_t p1=11400714785074694791ull, p2=14029467366897019727ull,
        p3=1609587929392839161ull, p4=9650029242287828579ull, p5=2870177450012600261ull;
    auto word = [&](std::size_t at, unsigned n) { std::uint64_t v=0; for (unsigned i=0;i<n;++i) v |= std::uint64_t(s[at+i]) << (8*i); return v; };
    auto round = [&](std::uint64_t a, std::uint64_t v) { return std::rotl(a + v*p2,31)*p1; };
    std::size_t i=0; std::uint64_t h;
    if (s.size() >= 32) {
        std::uint64_t a=seed+p1+p2,b=seed+p2,c=seed,d=seed-p1;
        do { a=round(a,word(i,8)); b=round(b,word(i+8,8)); c=round(c,word(i+16,8)); d=round(d,word(i+24,8)); i+=32; } while (s.size()-i>=32);
        h=std::rotl(a,1)+std::rotl(b,7)+std::rotl(c,12)+std::rotl(d,18);
        for (auto v : {a,b,c,d}) { h ^= round(0,v); h=h*p1+p4; }
    } else h=seed+p5;
    h+=s.size();
    while (s.size()-i>=8) { h^=round(0,word(i,8)); h=std::rotl(h,27)*p1+p4; i+=8; }
    if (s.size()-i>=4) { h^=word(i,4)*p1; h=std::rotl(h,23)*p2+p3; i+=4; }
    while (i<s.size()) { h^=s[i++]*p5; h=std::rotl(h,11)*p1; }
    h^=h>>33; h*=p2; h^=h>>29; h*=p3; return h^(h>>32);
}
std::vector<Byte> decompress(Bytes bytes, DecodeOptions options) {
    Input in{bytes}; std::vector<Byte> out;
    if (bytes.empty()) fail("empty input");
    while (!in.rest().empty()) {
        auto h = header(in);
        if (h.skip) { in.slice(h.size); continue; }
        if (h.window > options.max_window) fail("window exceeds configured limit");
        if (h.size != unknown_size && h.size > options.max_output - out.size()) fail("content size exceeds configured limit");
        Tables tables; tables.init(options.dictionary, options.raw_prefix);
        if (h.dictionary && h.dictionary != tables.dictionary_id) fail("dictionary ID mismatch");
        const auto start = out.size();
        bool last;
        do {
            const auto v = in.take(3); last = v & 1;
            const unsigned type = (v >> 1) & 3;
            const std::size_t n = v >> 3;
            const auto block_max = std::min<std::uint64_t>(131072, h.window);
            if (n > block_max || type == 3) fail("invalid block header");
            const auto allowance = std::min<std::size_t>(block_max, options.max_output - out.size());
            const auto limit = out.size() + allowance;
            if (type == 0) {
                if (n > allowance) fail("raw block exceeds output limit");
                auto raw = in.slice(n); out.insert(out.end(), raw.begin(), raw.end());
            } else if (type == 1) {
                if (n > allowance) fail("RLE block exceeds output limit");
                out.insert(out.end(), n, static_cast<Byte>(in.take(1)));
            } else compressed_block(in.slice(n), tables, out, start, h.window, limit);
        } while (!last);
        if (h.size != unknown_size && out.size() - start != h.size) fail("frame content size mismatch");
        if (h.checksum && in.take(4) != static_cast<std::uint32_t>(xxh64(std::span(out).subspan(start)))) fail("content checksum mismatch");
    }
    return out;
}
namespace {
bool all_equal(Bytes s) {
    if (s.empty()) return true;
    const std::uint64_t pattern = 0x0101010101010101ULL * s[0];
    std::size_t i = 0;
    for (; i + 8 <= s.size(); i += 8) {
        std::uint64_t w; std::memcpy(&w, s.data() + i, 8);
        if (w != pattern) return false;
    }
    for (; i < s.size(); ++i) if (s[i] != s[0]) return false;
    return true;
}
struct BitWriter {
    std::vector<Byte> bytes;
    std::uint64_t buffer = 0;
    std::size_t used = 0;
    unsigned filled = 0;
    void reserve_bytes(std::size_t n) { if (bytes.size() < used + n) bytes.resize(used + n); }
    // Queue up to 56 bits; the caller must flush before 64 bits accumulate.
    void add(std::uint64_t v, unsigned n) {
        buffer |= std::uint64_t(v) << filled;
        filled += n;
    }
    // Writes every complete byte. The unconditional 8-byte store is overwritten by
    // the next flush, and finish() trims the slack.
    void flush() {
        if (bytes.size() < used + 8) bytes.resize(std::max<std::size_t>(used + 8, bytes.size() * 2));
        if constexpr (std::endian::native == std::endian::little) std::memcpy(bytes.data() + used, &buffer, 8);
        else for (unsigned j = 0; j < 8; ++j) bytes[used + j] = static_cast<Byte>(buffer >> (8 * j));
        const unsigned count = filled / 8;
        used += count; buffer >>= count * 8; filled &= 7;
    }
    void put(std::uint64_t v, unsigned n) { add(v, n); flush(); }
    void finish(bool marker) {
        if (marker) put(1, 1);
        if (filled) { reserve_bytes(1); bytes[used++] = static_cast<Byte>(buffer); }
        bytes.resize(used);
        buffer = 0; filled = 0;
    }
};
struct CodeTables {
    std::array<Byte,64> ll{};
    std::array<Byte,128> ml{};
    constexpr CodeTables() {
        for (unsigned n=0;n<ll.size();++n) { unsigned c=0; while (c+1<ll_base.size() && ll_base[c+1]<=n) ++c; ll[n]=static_cast<Byte>(c); }
        for (unsigned n=0;n<ml.size();++n) { unsigned c=0; while (c+1<ml_base.size() && ml_base[c+1]<=n+3) ++c; ml[n]=static_cast<Byte>(c); }
    }
};
inline constexpr CodeTables code_tables;
// Same results as length_code over ll_base/ml_base (lengths >= 64 and >= 131 are
// power-of-two spaced), without a binary search per sequence.
unsigned ll_code(unsigned n) { return n<64 ? code_tables.ll[n] : static_cast<unsigned>(std::bit_width(n))+18; }
unsigned ml_code(unsigned n) { const unsigned m=n-3; return m<128 ? code_tables.ml[m] : static_cast<unsigned>(std::bit_width(m))+35; }
struct FseEncoder {
    unsigned log = 0;
    // Compact FSE state transforms replace an alphabet-by-state inverse table.
    // bits_delta turns "bits - (value < threshold)" into one add and shift.
    struct Symbol { std::int16_t delta=0; std::int32_t bits_delta=0; };
    std::array<Symbol,256> symbols{};
    std::array<std::uint16_t,512> states{};
    std::array<unsigned, 256> initial{};
    unsigned size = 0;
    void init(const Fse& t, unsigned alphabet) {
        log = t.log; size = 1u << log;
        std::array<unsigned,256> frequency{}, cursor{};
        for (unsigned i=0;i<size;++i) ++frequency[t.entries[i].symbol];
        unsigned base=0;
        for (unsigned s=0;s<alphabet;++s) if (frequency[s]) {
            const auto bits=log-high(frequency[s]);
            symbols[s]={static_cast<std::int16_t>(static_cast<int>(base)-static_cast<int>(frequency[s])),
                        static_cast<std::int32_t>((bits<<16)-(frequency[s]<<bits))};
            cursor[s]=base; base+=frequency[s];
        }
        initial.fill(UINT32_MAX);
        for (unsigned i = 0; i < size; ++i) {
            auto e = t.entries[i];
            if (initial[e.symbol] == UINT32_MAX || e.bits) initial[e.symbol] = i;
            states[cursor[e.symbol]++]=static_cast<std::uint16_t>(i);
        }
    }
    void put(BitWriter& out, unsigned symbol, unsigned& state) const {
        add(out,symbol,state); out.flush();
    }
    // Queues the state transition bits; the caller flushes before 64 bits accumulate.
    void add(BitWriter& out, unsigned symbol, unsigned& state) const {
        unsigned count;
        const auto v=step(symbol,state,count);
        out.add(v,count);
    }
    // Advances the state and returns the bits to emit; count receives their number.
    std::uint64_t step(unsigned symbol, unsigned& state, unsigned& count) const {
        const auto& s=symbols[symbol];
        const unsigned value=state+size;
        const unsigned bits=(value+static_cast<unsigned>(s.bits_delta))>>16;
        count=bits;
        state=states[static_cast<int>(value>>bits)+s.delta];
        return value&((1u<<bits)-1);
    }
};
std::array<int, 256> normalize(std::span<const unsigned> counts, unsigned log) {
    std::array<int, 256> norm{};
    const unsigned total = std::accumulate(counts.begin(), counts.end(), 0u), size = 1u << log;
    if (!total) fail("empty encoder distribution");
    unsigned used = 0;
    for (unsigned i = 0; i < counts.size(); ++i) if (counts[i]) {
        norm[i] = std::max(1u, static_cast<unsigned>((std::uint64_t(counts[i]) * size) / total)); used += norm[i];
    }
    while (used != size) {
        unsigned best = 0; std::int64_t score = INT64_MIN;
        for (unsigned i = 0; i < counts.size(); ++i) {
            if (!counts[i] || (used > size && norm[i] <= 1)) continue;
            const auto residual = std::int64_t(counts[i]) * size - std::int64_t(norm[i]) * total;
            const auto value = used < size ? residual : -residual;
            if (value > score) { score = value; best = i; }
        }
        if (score == INT64_MIN) fail("encoder normalization failure");
        if (used < size) { ++norm[best]; ++used; } else { --norm[best]; --used; }
    }
    return norm;
}
void distribution(std::vector<Byte>& out, std::span<const int> norm, unsigned log) {
    BitWriter bits; bits.put(log - 5, 4);
    int remaining = 1 << log;
    for (unsigned s = 0; remaining; ++s) {
        const unsigned n = high(static_cast<unsigned>(remaining + 1)) + 1;
        const unsigned cutoff = (1u << n) - 1 - static_cast<unsigned>(remaining + 1);
        unsigned v = norm[s] + 1;
        if (v < cutoff) bits.put(v, n - 1);
        else { if (v >= (1u << (n - 1))) v += cutoff; bits.put(v, n); }
        remaining -= norm[s] < 0 ? 1 : norm[s];
        if (!norm[s]) {
            unsigned run = 0;
            while (s + 1 < norm.size() && !norm[s + 1]) { ++s; ++run; }
            while (run >= 3) { bits.put(3, 2); run -= 3; }
            bits.put(run, 2);
        }
    }
    bits.finish(false); out.insert(out.end(), bits.bytes.begin(), bits.bytes.end());
}
std::vector<Byte> encode_weights(Bytes weights) {
    std::array<unsigned, 13> counts{};
    for (auto w : weights) ++counts[w];
    // FSE descriptions require two symbols even when all actual weights agree.
    // Give an unused symbol one probability point; it is never emitted.
    if (std::count_if(counts.begin(), counts.end(), [](unsigned n){ return n != 0; }) == 1)
        counts[counts[0] ? 1 : 0] = 1;
    auto norm = normalize(counts, 6);
    Fse t; t.build(std::span(norm).first(13), 6);
    FseEncoder enc; enc.init(t, 13);
    const auto n = weights.size();
    if (n < 2) fail("short Huffman weight stream");
    unsigned states[2]{};
    states[(n - 1) & 1] = enc.initial[weights[n - 1]];
    states[(n - 2) & 1] = enc.initial[weights[n - 2]];
    BitWriter bits;
    for (std::size_t i = n - 2; i-- > 0;) enc.put(bits, weights[i], states[i & 1]);
    bits.put(states[1], t.log); bits.put(states[0], t.log); bits.finish(true);
    std::vector<Byte> out; distribution(out, std::span(norm).first(13), 6);
    out.insert(out.end(), bits.bytes.begin(), bits.bytes.end());
    return out;
}
std::vector<Byte> huffman_literals(Bytes lit, bool halve) {
    std::array<unsigned, 256> counts{};
    {
        // Four interleaved histograms avoid store-to-load stalls on repeated bytes.
        std::array<std::array<unsigned, 256>, 3> more{};
        std::size_t i = 0;
        for (; i + 4 <= lit.size(); i += 4) { ++counts[lit[i]]; ++more[0][lit[i + 1]]; ++more[1][lit[i + 2]]; ++more[2][lit[i + 3]]; }
        for (; i < lit.size(); ++i) ++counts[lit[i]];
        for (unsigned s = 0; s < 256; ++s) counts[s] += more[0][s] + more[1][s] + more[2][s];
    }
    unsigned last = 0, used = 0;
    for (unsigned i = 0; i < 256; ++i) if (counts[i]) { last = i; ++used; }
    if (used < 2) return {};
    // Code lengths of a complete Huffman tree for the given frequencies. Leaves are
    // sorted by (count, symbol) and merged with a FIFO of internal nodes; ties prefer
    // the leaf, which reproduces the node order of a (count, creation index) heap.
    auto code_lengths = [](const std::array<std::uint64_t, 256>& freq) {
        std::array<std::pair<std::uint64_t, unsigned>, 256> leaves;
        unsigned n = 0;
        for (unsigned i = 0; i < 256; ++i) if (freq[i]) leaves[n++] = {freq[i], i};
        std::sort(leaves.begin(), leaves.begin() + n);
        std::array<std::uint64_t, 255> merged;
        std::array<unsigned, 511> parent, depth;
        unsigned leaf = 0, internal = 0, created = 0;
        auto take = [&]() {
            using Taken = std::pair<std::uint64_t, unsigned>;
            if (leaf < n && (internal == created || leaves[leaf].first <= merged[internal])) { const unsigned i = leaf++; return Taken{leaves[i].first, i}; }
            const unsigned i = internal++;
            return Taken{merged[i], n + i};
        };
        while (created + 1 < n) {
            const auto [ca, a] = take();
            const auto [cb, b] = take();
            merged[created] = ca + cb;
            parent[a] = parent[b] = n + created++;
        }
        depth[2 * n - 2] = 0;
        for (unsigned i = 2 * n - 2; i-- > 0;) depth[i] = depth[parent[i]] + 1;
        std::array<unsigned, 256> lengths{};
        for (unsigned i = 0; i < n; ++i) lengths[leaves[i].second] = depth[i];
        return lengths;
    };
    std::array<std::uint64_t, 256> freq{};
    for (unsigned i = 0; i < 256; ++i) freq[i] = counts[i];
    auto lengths = code_lengths(freq);
    // Fast levels cap codes at 11 bits by halving the frequencies until the
    // tree fits; a rebuilt tree of flat frequencies always fits, so literals
    // stay Huffman-coded instead of falling back to raw.
    if (halve) {
        while (*std::max_element(lengths.begin(), lengths.end()) > 11) {
            for (auto& f : freq) if (f) f = std::max<std::uint64_t>(f >> 1, 1);
            lengths = code_lengths(freq);
        }
    }
    // Repair overlong trees by moving leaves between adjacent levels. Assign
    // longest codes to the least frequent symbols after balancing Kraft's sum.
    std::array<unsigned, 12> rank{}; int overflow = 0;
    for (auto n : lengths) if (n) { ++rank[std::min(n,11u)]; if (n > 11) ++overflow; }
    while (overflow > 0) {
        unsigned n = 10; while (n && !rank[n]) --n;
        if (!n || !rank[11]) return {};
        --rank[n]; rank[n + 1] += 2; --rank[11]; overflow -= 2;
    }
    std::vector<unsigned> order;
    for (unsigned i = 0; i < 256; ++i) if (counts[i]) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return counts[a] != counts[b] ? counts[a] < counts[b] : a < b; });
    unsigned at = 0, depth = 11;
    while (depth && !rank[depth]) --depth;
    std::array<Byte, 256> weights{};
    for (unsigned n = depth; n; --n) for (unsigned j = 0; j < rank[n]; ++j) weights[order[at++]] = static_cast<Byte>(depth + 1 - n);
    Huffman h;
    try { h.build(std::span(weights).first(last + 1)); } catch (const std::runtime_error&) { return {}; }
    // Even the cheapest legal stream cannot beat raw storage: skip the encoding work.
    std::uint64_t estimated_bits = 0;
    for (unsigned i = 0; i <= last; ++i) estimated_bits += std::uint64_t(counts[i]) * h.code_bits[i];
    std::vector<Byte> tree;
    if (last <= 128) {
        tree.push_back(static_cast<Byte>(127 + last));
        for (unsigned i = 0; i < last; i += 2) tree.push_back((weights[i] << 4) | (i + 1 < last ? weights[i + 1] : 0));
    } else {
        auto encoded = encode_weights(std::span(weights).first(last));
        if (encoded.size() >= 128) return {};
        tree.push_back(static_cast<Byte>(encoded.size())); tree.insert(tree.end(), encoded.begin(), encoded.end());
    }
    if ((estimated_bits + 7) / 8 + tree.size() >= lit.size() + 1) return {};
    std::array<std::uint32_t,256> packed_codes{};
    for (unsigned i=0;i<256;++i) packed_codes[i]=h.code[i] | (h.code_bits[i]<<16);
    auto stream = [&](Bytes src) {
        // Four symbols fit in 51 bits. The extra tail bytes permit one
        // unaligned 64-bit store without a branch for each emitted byte.
        std::vector<Byte> bytes((src.size()*h.log+7)/8+9);
        std::uint64_t buffer=0;
        unsigned filled=0;
        std::size_t pos=0, i=src.size();
        auto symbol=[&](Byte b) {
            const auto value=packed_codes[b];
            buffer|=std::uint64_t(value&0xffffu)<<filled;
            filled+=value>>16;
        };
        auto flush=[&]() {
            if constexpr (std::endian::native==std::endian::little) std::memcpy(bytes.data()+pos,&buffer,8);
            else for (unsigned j=0;j<8;++j) bytes[pos+j]=static_cast<Byte>(buffer>>(j*8));
            const auto count=filled/8;
            pos+=count; buffer>>=count*8; filled&=7;
        };
        while (i>=4) {
            symbol(src[--i]); symbol(src[--i]); symbol(src[--i]); symbol(src[--i]);
            flush();
        }
        while (i) { symbol(src[--i]); flush(); }
        buffer|=std::uint64_t{1}<<filled;
        bytes[pos++]=static_cast<Byte>(buffer);
        bytes.resize(pos);
        return bytes;
    };
    std::vector<Byte> data;
    data.reserve(tree.size()+16+(lit.size()*h.log+7)/8);
    data.insert(data.end(),tree.begin(),tree.end());
    const bool four = lit.size() >= 256;
    if (four) {
        const auto segment = (lit.size() + 3) / 4;
        std::array<std::vector<Byte>,4> streams;
        for (unsigned i = 0; i < 4; ++i) streams[i] = stream(lit.subspan(i * segment, i == 3 ? lit.size() - 3 * segment : segment));
        for (unsigned i = 0; i < 3; ++i) append(data, streams[i].size(), 2);
        for (auto& s : streams) data.insert(data.end(), s.begin(), s.end());
    } else { auto s = stream(lit); data.insert(data.end(), s.begin(), s.end()); }
    unsigned format, width, header_size;
    if (lit.size() < 1024 && data.size() < 1024) { format = four ? 1 : 0; width = 10; header_size = 3; }
    else if (lit.size() < 16384 && data.size() < 16384) { format = 2; width = 14; header_size = 4; }
    else { format = 3; width = 18; header_size = 5; }
    if (!four && format >= 2) return {};
    std::vector<Byte> out;
    out.reserve(header_size+data.size());
    append(out, 2 | (format << 2) | (std::uint64_t(lit.size()) << 4) | (std::uint64_t(data.size()) << (4 + width)), header_size);
    out.insert(out.end(), data.begin(), data.end()); return out;
}
std::vector<Byte> encode_literals(Bytes lit, bool halve) {
    bool rle = !lit.empty() && all_equal(lit);
    if (!rle && lit.size() >= 64) {
        auto coded = huffman_literals(lit, halve);
        if (!coded.empty() && coded.size() < lit.size() + 1) return coded;
    }
    std::vector<Byte> out;
    out.reserve(rle ? 4 : lit.size()+3);
    const unsigned type = rle ? 1 : 0;
    if (lit.size() < 32) append(out, type | (lit.size() << 3), 1);
    else if (lit.size() < 4096) append(out, type | 4 | (lit.size() << 4), 2);
    else append(out, type | 12 | (lit.size() << 4), 3);
    if (rle) out.push_back(lit.front()); else out.insert(out.end(), lit.begin(), lit.end());
    return out;
}
struct Sequence { unsigned literal, match, offset, lc = 0, mc = 0, oc = 0; };
unsigned length_code(unsigned n, std::span<const unsigned> bases) {
    return static_cast<unsigned>(std::upper_bound(bases.begin(), bases.end(), n) - bases.begin() - 1);
}
struct Match { unsigned length = 0, offset = 0; };
struct MatchSet {
    std::array<Match,8> values{};
    unsigned count=0;
    void add(Match m) {
        if (m.length<3) return;
        for (unsigned i=0;i<count;++i) if (values[i].offset==m.offset) {
            values[i].length=std::max(values[i].length,m.length); return;
        }
        if (count<values.size()) values[count++]=m;
        else {
            unsigned worst=1;
            for (unsigned i=2;i<count;++i) if (values[i].length<values[worst].length) worst=i;
            if (m.length>values[worst].length) values[worst]=m;
        }
    }
    Match longest() const {
        Match m{};
        for (unsigned i=0;i<count;++i) if (values[i].length>m.length) m=values[i];
        return m;
    }
};
class MatchFinder {
    Bytes raw, dict;
    std::vector<std::uint32_t> heads, tree, heads3;
    std::size_t window;
    unsigned hash_bits;
    static constexpr std::uint32_t absent = UINT32_MAX;
    Byte byte(std::size_t i) const { return i < dict.size() ? dict[i] : raw[i - dict.size()]; }
    unsigned hash(std::size_t p) const {
        std::uint32_t v = unsigned(byte(p)) | (unsigned(byte(p+1)) << 8) | (unsigned(byte(p+2)) << 16) | (unsigned(byte(p+3)) << 24);
        return (v * 2654435761u) >> (32 - hash_bits);
    }
public:
    const Byte* pointer(std::size_t p) const {
        return p < dict.size() ? dict.data() + p : raw.data() + p - dict.size();
    }
    unsigned extend(std::size_t p, std::size_t c, std::size_t stop, unsigned n) const {
        while (p+n+8 <= stop && (c+n >= dict.size() || c+n+8 <= dict.size()) &&
               (p+n >= dict.size() || p+n+8 <= dict.size())) {
            std::uint64_t a,b;
            std::memcpy(&a,pointer(c+n),8); std::memcpy(&b,pointer(p+n),8);
            if (a != b) {
                n += (std::endian::native == std::endian::little ? std::countr_zero(a^b) : std::countl_zero(a^b))/8;
                return n;
            }
            n += 8;
        }
        while (p+n < stop && byte(c+n) == byte(p+n)) ++n;
        return n;
    }
    MatchFinder(Bytes r, Bytes d) : raw(r), dict(d), window(8*1024*1024), hash_bits(19) {
        const auto total = raw.size()+dict.size();
        window = std::bit_ceil(std::max<std::size_t>(8,std::min(window,total)));
        heads.assign(1u<<hash_bits,absent); tree.assign(2*window,absent); heads3.assign(1u<<17,absent);
        for (std::size_t p=0;p+4<=dict.size();++p) insert(p);
    }
    void insert(std::size_t p) {
        (void)tree_matches(p,std::min(raw.size()+dict.size(),p+256),{});
    }
    MatchSet tree_matches(std::size_t p, std::size_t stop, Match inherited) {
        MatchSet result;
        if (inherited.length>=3) result.add({static_cast<unsigned>(std::min<std::size_t>(inherited.length,stop-p)),inherited.offset});
        const auto total=raw.size()+dict.size();
        if (p+4>total) return result;
        const auto h=hash(p);
        auto c=heads[h]; heads[h]=static_cast<std::uint32_t>(p);
        const unsigned k3=unsigned(byte(p))|(unsigned(byte(p+1))<<8)|(unsigned(byte(p+2))<<16);
        const unsigned h3=(k3*2654435761u)>>(32-17);
        const auto c3=heads3[h3]; heads3[h3]=static_cast<std::uint32_t>(p);
        if (c3!=absent && c3<p && p-c3<window &&
            byte(c3)==byte(p) && byte(c3+1)==byte(p+1) && byte(c3+2)==byte(p+2) && stop-p>=3) {
            unsigned n=extend(p,c3,std::min(stop,p+256),3);
            if (n==256 && inherited.length<256) n=extend(p,c3,stop,n);
            result.add({n,static_cast<unsigned>(p-c3)});
        }
        auto* smaller=&tree[2*(p&(window-1))];
        auto* larger=smaller+1;
        unsigned small_prefix=0, large_prefix=0, tries=256;
        const auto compare_stop=std::min(total,p+256);
        while (c!=absent && c<p && p-c<window && tries--) {
            const auto index=2*(c&(window-1));
            const auto n=extend(p,c,compare_stop,std::min(small_prefix,large_prefix));
            unsigned length=static_cast<unsigned>(std::min<std::size_t>(n,stop-p));
            if (n==256 && stop-p>n && (inherited.length<256 || inherited.offset==p-c))
                length=extend(p,c,stop,inherited.offset==p-c ? std::max(n,inherited.length) : n);
            result.add({length,static_cast<unsigned>(p-c)});
            if (p+n==compare_stop) {
                *smaller=tree[index]; *larger=tree[index+1];
                return result;
            }
            if (byte(c+n)<byte(p+n)) {
                *smaller=c; smaller=&tree[index+1]; c=*smaller; small_prefix=n;
            } else {
                *larger=c; larger=&tree[index]; c=*larger; large_prefix=n;
            }
        }
        *smaller=absent; *larger=absent;
        return result;
    }
    MatchSet strong_matches(std::size_t position, std::size_t end, Match inherited) {
        return tree_matches(position+dict.size(),end+dict.size(),inherited);
    }
    struct RepeatCache { std::size_t position=0; unsigned offset=0,length=0; };
    std::array<RepeatCache,64> repeat_cache{};
    Match repeat_match(std::size_t position, unsigned offset, std::size_t end) {
        const auto p=position+dict.size();
        if (!offset || offset>p || end-position<3 ||
            (offset>window && (offset<=position || position>window))) return {};
        auto& cached=repeat_cache[(offset*2654435761u)>>(32-6)];
        if (cached.offset==offset && cached.position<=position && position-cached.position<cached.length) {
            return {static_cast<unsigned>(std::min<std::size_t>(cached.length-(position-cached.position),end-position)),offset};
        }
        const auto c=p-offset;
        if (byte(c)!=byte(p) || byte(c+1)!=byte(p+1) || byte(c+2)!=byte(p+2)) return {};
        const auto length=extend(p,c,end+dict.size(),3);
        cached={position,offset,length};
        return {length,offset};
    }
};
template<typename T>
unsigned encode_offset(unsigned offset, unsigned literal, std::array<T,3>& r) {
    unsigned value=offset+3;
    if (literal) {
        for (unsigned i=0;i<3;++i) if (offset==r[i]) { value=i+1; break; }
    } else {
        if (offset==r[1]) value=1;
        else if (offset==r[2]) value=2;
        else if (offset+1==r[0]) value=3;
    }
    if (value>3) r={offset,r[0],r[1]};
    else {
        const auto code=value-1+(literal==0);
        if (code==1) r={offset,r[0],r[2]};
        else if (code>=2) r={offset,r[0],r[1]};
    }
    return value;
}
// fast: sequences already carry final offset codes (the caller tracks the repeat
// state) and literal trees are length-limited by frequency halving.
std::vector<Byte> encode_tokens(Bytes lit,std::span<Sequence> seq,std::array<std::size_t,3>& repeats,bool fast=false);
#if defined(__GNUC__) || defined(__clang__)
#define HALO_LAMBDA_INLINE __attribute__((always_inline))
#define HALO_PREFETCH(address) __builtin_prefetch(address)
#else
#define HALO_LAMBDA_INLINE
#define HALO_PREFETCH(address) ((void)(address))
#endif
// Single-pass matcher for levels 1-3 in the style of Zstandard's fast and
// double-fast strategies. Positions index one contiguous buffer holding the
// optional dictionary followed by the input, so dictionary references need no
// special cases. Tables hold 32-bit positions; stale or zero entries are
// harmless because every candidate is verified against the bytes.
class FastParser {
    std::vector<Byte> joined;
    const Byte* base;
    std::size_t total, dict_size, window;
    std::vector<std::uint32_t> long_table, short_table;
    unsigned long_bits, short_bits, level, short_pre=24;
    std::vector<Sequence> sequences;
    std::vector<Byte> literals;
    std::size_t literal_total=0,sequence_total=0;
    static std::uint64_t load64(const Byte* p) {
        std::uint64_t v; std::memcpy(&v,p,8);
        if constexpr (std::endian::native != std::endian::little) {
            v=((v&0x00ff00ff00ff00ffULL)<<8)|((v>>8)&0x00ff00ff00ff00ffULL);
            v=((v&0x0000ffff0000ffffULL)<<16)|((v>>16)&0x0000ffff0000ffffULL);
            v=(v<<32)|(v>>32);
        }
        return v;
    }
    static std::uint32_t load32(const Byte* p) {
        std::uint32_t v; std::memcpy(&v,p,4);
        if constexpr (std::endian::native != std::endian::little)
            v=((v&0x00ff00ffu)<<8)|((v>>8)&0x00ff00ffu), v=(v<<16)|(v>>16);
        return v;
    }
    static unsigned hash_long(std::uint64_t v,unsigned shift) { return static_cast<unsigned>((v*0xcf1bbcdcb7a56463ULL)>>shift); }
    static unsigned hash_short(std::uint64_t v,unsigned pre,unsigned shift) { return static_cast<unsigned>(((v<<pre)*889523592379ULL)>>shift); }
    // Number of equal bytes of a and b, comparing at most up to limit on b's side.
    static unsigned count(const Byte* a,const Byte* b,const Byte* limit) {
        const Byte* const start=b;
        while (b+8<=limit) {
            const auto x=load64(a)^load64(b);
            if (x) return static_cast<unsigned>(b-start)+std::countr_zero(x)/8;
            a+=8; b+=8;
        }
        while (b<limit && *a==*b) { ++a; ++b; }
        return static_cast<unsigned>(b-start);
    }
    template<bool Dual>
    void insert(std::size_t position) {
        const auto v=load64(base+position);
        if constexpr (Dual) long_table[hash_long(v,64-long_bits)]=static_cast<std::uint32_t>(position);
        short_table[hash_short(v,short_pre,64-short_bits)]=static_cast<std::uint32_t>(position);
    }
    template<bool Dual,bool Lazy>
    std::array<std::size_t,3> parse(std::size_t start,std::size_t end,std::array<std::size_t,3> reps) {
        // Everything the probe loop touches is hoisted into locals: stores to the
        // 32-bit tables could otherwise alias members and force reloads.
        const Byte* const ibase=base;
        std::uint32_t* const short_slots=short_table.data();
        std::uint32_t* const long_slots=Dual ? long_table.data() : nullptr;
        const unsigned short_shift=64-short_bits, long_shift=64-long_bits, short_pre=this->short_pre;
        const bool large_tables=long_bits>=17;
        const std::size_t distance_limit=window-1;  // usable offsets are below the window
        Sequence* const sequence_out=sequences.data();
        Byte* const literal_out=literals.data();
        const Byte* ip=ibase+start;
        const Byte* anchor=ip;
        const Byte* const iend=ibase+end;
        const Byte* const ilimit=end-start>=16 ? iend-8 : ip;
        std::size_t literal_count=0;
        std::size_t sequence_count=0;
        // rep1 when a probe may use it, otherwise SIZE_MAX so the position test fails.
        std::size_t rep1=SIZE_MAX;
        auto emit=[&](const Byte* at,unsigned length,std::size_t offset) HALO_LAMBDA_INLINE {
            const auto run=static_cast<unsigned>(at-anchor);
            Byte* destination=literal_out+literal_count;
            // Runs of up to 64 bytes use whole-word stores that may write up to 7 bytes past the run.
            if (run<=64) for (unsigned i=0;i<run;i+=8) std::memcpy(destination+i,anchor+i,8);
            else std::memcpy(destination,anchor,run);
            literal_count+=run;
            sequence_out[sequence_count++]={run,length,encode_offset(static_cast<unsigned>(offset),run,reps)};
            rep1=reps[0] && reps[0]<window ? reps[0] : SIZE_MAX;
        };
        auto put=[&](std::size_t position) HALO_LAMBDA_INLINE {
            const auto value=load64(ibase+position);
            if constexpr (Dual) long_slots[hash_long(value,long_shift)]=static_cast<std::uint32_t>(position);
            short_slots[hash_short(value,short_pre,short_shift)]=static_cast<std::uint32_t>(position);
        };
        rep1=reps[0] && reps[0]<window ? reps[0] : SIZE_MAX;
        std::uint64_t v=0;
        unsigned hs=0,hl=0;
        bool fresh=true;
        while (ip<ilimit) {
            const std::size_t current=ip-ibase;
            if (fresh) { v=load64(ip); hs=hash_short(v,short_pre,short_shift); if constexpr (Dual) hl=hash_long(v,long_shift); }
            const auto v1=load64(ip+1);
            const auto hs1=hash_short(v1,short_pre,short_shift);
            unsigned hl1=0;
            if constexpr (Dual) hl1=hash_long(v1,long_shift);
            if (large_tables) {
                // Large tables miss the cache; request the slots a few probes ahead.
                const Byte* const ahead=ip+4<ilimit ? ip+4 : ilimit;
                const auto va=load64(ahead);
                HALO_PREFETCH(&short_slots[hash_short(va,short_pre,short_shift)]);
                if constexpr (Dual) HALO_PREFETCH(&long_slots[hash_long(va,long_shift)]);
            }
            const std::uint32_t short_candidate=short_slots[hs];
            short_slots[hs]=static_cast<std::uint32_t>(current);
            std::uint32_t long_candidate=0;
            if constexpr (Dual) {
                long_candidate=long_slots[hl];
                long_slots[hl]=static_cast<std::uint32_t>(current);
            }
            const Byte* match=nullptr;
            unsigned length=0;
            // Candidate tests use unsigned wrap: a candidate at or after the current
            // position (an empty table slot at position zero) yields a huge distance.
            if (rep1<=current+1 && load32(ip+1)==load32(ip+1-rep1)) {
                ++ip;
                length=4+count(ip+4-rep1,ip+4,iend);
                emit(ip,length,rep1);
                goto matched;
            }
            if constexpr (Dual) {
                if (current-long_candidate-1<distance_limit && load64(ibase+long_candidate)==v) {
                    match=ibase+long_candidate;
                    length=8+count(match+8,ip+8,iend);
                    goto found;
                }
            }
            if (current-short_candidate-1<distance_limit && load32(ibase+short_candidate)==static_cast<std::uint32_t>(v)) {
                match=ibase+short_candidate;
                if constexpr (Dual) {
                    const auto long_next=long_slots[hl1];
                    long_slots[hl1]=static_cast<std::uint32_t>(current+1);
                    if (current-long_next<distance_limit && load64(ibase+long_next)==v1) {
                        ++ip;
                        match=ibase+long_next;
                        length=8+count(match+8,ip+8,iend);
                        goto found;
                    }
                }
                length=4+count(match+4,ip+4,iend);
                goto found;
            }
            if (ip-anchor<256) { ++ip; v=v1; hs=hs1; hl=hl1; fresh=false; }
            else { ip+=((ip-anchor)>>8)+1; fresh=true; }
            continue;
        found:
            if constexpr (Lazy) {
                // Text compresses better when a slightly later, clearly longer match replaces the first one found.
                for (unsigned ahead=0;ahead<2 && length<64 && ip+1<=ilimit;++ahead) {
                    const Byte* const q=ip+1;
                    const auto vq=load64(q);
                    const auto position=static_cast<std::size_t>(q-ibase);
                    const auto hlq=hash_long(vq,long_shift), hsq=hash_short(vq,short_pre,short_shift);
                    const std::uint32_t cl=long_slots[hlq], cs=short_slots[hsq];
                    long_slots[hlq]=static_cast<std::uint32_t>(position);
                    short_slots[hsq]=static_cast<std::uint32_t>(position);
                    const Byte* better=nullptr;
                    unsigned better_length=0;
                    if (position-cl-1<distance_limit && load64(ibase+cl)==vq) { better=ibase+cl; better_length=8+count(better+8,q+8,iend); }
                    else if (position-cs-1<distance_limit && load32(ibase+cs)==static_cast<std::uint32_t>(vq)) { better=ibase+cs; better_length=4+count(better+4,q+4,iend); }
                    if (better_length<length+2) break;
                    ip=q; match=better; length=better_length;
                }
            }
            while (ip>anchor && match>ibase && ip[-1]==match[-1]) { --ip; --match; ++length; }
            emit(ip,length,static_cast<std::size_t>(ip-match));
        matched:
            ip+=length;
            anchor=ip;
            if (ip<=ilimit) {
                put(current+2);
                put(static_cast<std::size_t>(ip-ibase)-2);
                // A repeat of the previous offset directly after a match costs almost nothing.
                while (ip<=ilimit) {
                    const std::size_t rep2=reps[1];
                    if (!rep2 || rep2>static_cast<std::size_t>(ip-ibase) || rep2>=window || load32(ip)!=load32(ip-rep2)) break;
                    const auto run=4+count(ip+4-rep2,ip+4,iend);
                    emit(ip,run,rep2);
                    put(static_cast<std::size_t>(ip-ibase));
                    ip+=run;
                    anchor=ip;
                }
            }
            fresh=true;
        }
        const auto tail=static_cast<std::size_t>(iend-anchor);
        if (tail) std::memcpy(literal_out+literal_count,anchor,tail);
        literal_total=literal_count+tail;
        sequence_total=sequence_count;
        return reps;
    }
public:
    FastParser(Bytes raw,Bytes dict,unsigned fast_level) : dict_size(dict.size()), level(fast_level) {
        total=raw.size()+dict.size();
        if (dict.empty()) base=raw.data();
        else { joined.reserve(total); joined.insert(joined.end(),dict.begin(),dict.end()); joined.insert(joined.end(),raw.begin(),raw.end()); base=joined.data(); }
        window=std::bit_ceil(std::max<std::size_t>(8,std::min<std::size_t>(std::size_t{1}<<23,total)));
        const unsigned size_bits=std::bit_width(std::max<std::size_t>(total,2)-1);
        long_bits=static_cast<unsigned>(std::clamp<int>(static_cast<int>(size_bits)-2,8,18));
        short_bits=long_bits;
        short_table.assign(std::size_t{1}<<short_bits,0);
        if (level>=2) long_table.assign(std::size_t{1}<<long_bits,0);
        for (std::size_t p=0;p+8<=dict.size();++p) { if (level>=2) insert<true>(p); else insert<false>(p); }
    }
    // Note position of an all-equal block without parsing it.
    void skip(std::size_t start,std::size_t end) {
        for (auto p=end>=start+24 ? end-24 : start;p+8<=end && p+8<=total;p+=1) { if (level>=2) insert<true>(p); else insert<false>(p); }
    }
    std::vector<Byte> encode(std::size_t start,std::size_t end,std::array<std::size_t,3>& repeats) {
        start+=dict_size; end+=dict_size;
        // A sequence needs at least four matched bytes; literal copies may overshoot by 8.
        if (sequences.size()<(end-start)/4+8) sequences.resize((end-start)/4+8);
        if (literals.size()<end-start+16) literals.resize(end-start+16);
        // Level 3 adapts to the block: text keeps five-byte hashing and lazy matching, while
        // binary data gains from four-byte hashing. Lower levels stay on one cheap strategy.
        unsigned ascii=0,samples=0;
        for (auto i=start;i<end;i+=64) { ascii+=base[i]>=9 && base[i]<127; ++samples; }
        const bool text=ascii*10>=samples*9;
        short_pre=level>=3 && !text ? 32 : 24;
        if (level<2) repeats=parse<false,false>(start,end,repeats);
        else if (level>=3 && text) repeats=parse<true,true>(start,end,repeats);
        else repeats=parse<true,false>(start,end,repeats);
        return encode_tokens(Bytes(literals.data(),literal_total),std::span(sequences.data(),sequence_total),repeats,true);
    }
};
struct PriceModel {
    std::array<unsigned,256> literals{};
    std::array<unsigned,36> ll{};
    std::array<unsigned,53> ml{};
    std::array<unsigned,32> of{};
    // Integer Q8 log costs keep canonical frames independent of libm
    // rounding and floating-point compiler flags.
    static constexpr unsigned log_price(unsigned n) {
        if (!n) return 0;
        const unsigned exponent=31-std::countl_zero(n);
        std::uint64_t value=std::uint64_t(n)<<(31-exponent);
        unsigned result=exponent<<8;
        for (unsigned bit=8;bit--;) {
            value=(value*value)>>31;
            if (value>=(std::uint64_t{1}<<32)) { value>>=1; result|=1u<<bit; }
        }
        return result;
    }
    static unsigned price(unsigned count,unsigned total_log,unsigned cap) {
        return static_cast<unsigned>(std::clamp(int(total_log)-int(log_price(count)),1,int(cap*256)));
    }
    PriceModel() {
        for (unsigned i=0;i<ll.size();++i) ll[i]=price(std::abs(default_ll[i]),6*256,8);
        for (unsigned i=0;i<ml.size();++i) ml[i]=price(std::abs(default_ml[i]),6*256,8);
        for (unsigned i=0;i<of.size();++i) of[i]=i<default_of.size() ? price(std::abs(default_of[i]),5*256,8) : 8*256;
    }
    void fit_literals(Bytes bytes) {
        std::array<unsigned,256> counts{};
        for (auto b:bytes) ++counts[b];
        const auto total_log=log_price(static_cast<unsigned>(bytes.size()+256));
        for (unsigned i=0;i<256;++i) literals[i]=price(counts[i]+1,total_log,11);
    }
    void fit(Bytes lit,const std::vector<Sequence>& seq,std::array<std::size_t,3> repeats) {
        fit_literals(lit);
        std::array<unsigned,36> lc{}; std::array<unsigned,53> mc{}; std::array<unsigned,32> oc{};
        for (const auto& s:seq) {
            ++lc[length_code(s.literal,ll_base)]; ++mc[length_code(s.match,ml_base)];
            ++oc[high(encode_offset(s.offset,s.literal,repeats))];
        }
        const auto ll_log=log_price(static_cast<unsigned>(seq.size()+ll.size()));
        const auto ml_log=log_price(static_cast<unsigned>(seq.size()+ml.size()));
        const auto of_log=log_price(static_cast<unsigned>(seq.size()+of.size()));
        for (unsigned i=0;i<ll.size();++i) ll[i]=price(lc[i]+1,ll_log,8);
        for (unsigned i=0;i<ml.size();++i) ml[i]=price(mc[i]+1,ml_log,8);
        for (unsigned i=0;i<of.size();++i) of[i]=price(oc[i]+1,of_log,8);
    }
};
std::vector<Sequence> optimal_parse(Bytes raw,std::size_t start,std::size_t end,
    const std::vector<MatchSet>& matches,MatchFinder& finder,const PriceModel& model,
    const std::array<std::size_t,3>& repeats,std::vector<Byte>& lit) {
    const unsigned n=end-start;
    struct Path {
        unsigned cost=UINT32_MAX,from=0,offset=0,run=0;
        std::array<unsigned,3> repeats{};
    };
    std::vector<Path> paths(n+1);
    std::vector<unsigned> ll_prices(n+1),ml_prices(n+1),literal_prefix(n+1);
    unsigned lc=0,mc=0;
    for (unsigned i=0;i<=n;++i) {
        if (lc+1<ll_base.size() && i>=ll_base[lc+1]) ++lc;
        if (mc+1<ml_base.size() && i>=ml_base[mc+1]) ++mc;
        ll_prices[i]=model.ll[lc]+256*ll_bits[lc];
        ml_prices[i]=model.ml[mc]+256*ml_bits[mc];
        if (i<n) literal_prefix[i+1]=literal_prefix[i]+model.literals[raw[start+i]];
    }
    paths[0].cost=ll_prices[0];
    for (unsigned i=0;i<3;++i) paths[0].repeats[i]=static_cast<unsigned>(repeats[i]);
    for (unsigned i=0;i<n;++i) {
        const auto current=paths[i];
        const auto next_literal=current.cost-ll_prices[current.run]+ll_prices[current.run+1]+model.literals[raw[start+i]];
        unsigned long_jump=0;
        if (next_literal<paths[i+1].cost) {
            paths[i+1]=current; paths[i+1].cost=next_literal; paths[i+1].from=i; paths[i+1].offset=0; ++paths[i+1].run;
        }
        auto relax_match=[&](Match m) {
            if (m.length<3) return;
            if (m.length>=1024) long_jump=std::max(long_jump,m.length);
            auto next=current;
            const auto offset_value=encode_offset(m.offset,current.run,next.repeats);
            const auto oc=high(offset_value);
            const auto cost=current.cost+model.of[oc]+oc*256+ll_prices[0];
            next.from=i; next.offset=m.offset; next.run=0;
            auto relax=[&](unsigned length) {
                if (cost+ml_prices[length]<paths[i+length].cost) {
                    next.cost=cost+ml_prices[length]; paths[i+length]=next;
                }
            };
            relax(m.length);
            for (unsigned length=3;length<std::min(m.length,64u);++length) relax(length);
            for (auto length:ml_base) if (length>=64 && length<m.length) relax(length);
            if (m.length>3) relax(m.length-1);
        };
        for (unsigned j=0;j<matches[i].count;++j) relax_match(matches[i].values[j]);
        for (auto offset:current.repeats) relax_match(finder.repeat_match(start+i,offset,end));
        if (current.repeats[0]>1 && !current.run) relax_match(finder.repeat_match(start+i,current.repeats[0]-1,end));
        if (long_jump) i+=long_jump-1;
    }
    unsigned tail=n,best=UINT32_MAX;
    for (unsigned i=0;i<=n;++i) {
        if (paths[i].cost==UINT32_MAX) continue;
        const auto cost=paths[i].cost-ll_prices[paths[i].run]+literal_prefix[n]-literal_prefix[i];
        if (cost<best) { best=cost; tail=i; }
    }
    std::vector<std::pair<unsigned,Match>> chosen;
    for (unsigned p=tail;p;) {
        const auto& path=paths[p];
        if (path.offset) chosen.emplace_back(path.from,Match{p-path.from,path.offset});
        p=path.from;
    }
    std::vector<Sequence> seq;
    std::size_t anchor=start;
    for (auto it=chosen.rbegin();it!=chosen.rend();++it) {
        const auto p=start+it->first;
        seq.push_back({static_cast<unsigned>(p-anchor),it->second.length,it->second.offset});
        lit.insert(lit.end(),raw.begin()+anchor,raw.begin()+p);
        anchor=p+it->second.length;
    }
    lit.insert(lit.end(),raw.begin()+anchor,raw.begin()+end);
    return seq;
}
std::vector<Byte> encode_tokens(Bytes lit,std::span<Sequence> seq,std::array<std::size_t,3>& repeats,bool fast) {
    auto out=encode_literals(lit,fast);
    const auto count = seq.size();
    if (!count) { out.push_back(0); return out; }
    if (count < 128) append(out,count,1);
    else if (count < 0x7f00) { append(out,128 + (count >> 8),1); append(out,count & 255,1); }
    else { append(out,255,1); append(out,count - 0x7f00,2); }
    std::array<std::array<unsigned,53>,3> counts{};
    for (auto& s : seq) {
        const auto offset_value=fast ? s.offset : encode_offset(s.offset,s.literal,repeats);
        s.lc = ll_code(s.literal); s.mc = ml_code(s.match); s.oc = static_cast<unsigned>(std::bit_width(offset_value))-1; s.offset = offset_value;
        ++counts[0][s.lc]; ++counts[1][s.oc]; ++counts[2][s.mc];
    }
    std::array<FseEncoder,3> enc;
    std::array<std::vector<Byte>,3> descriptions;
    const unsigned alphabet[]{36,32,53}, logs[]{8,8,8};
    unsigned modes = 0;
    for (unsigned i = 0; i < 3; ++i) {
        Fse t;
        const auto present = std::count_if(counts[i].begin(), counts[i].end(), [](unsigned n){ return n != 0; });
        unsigned mode;
        if (present == 1) {
            mode = 1;
            auto symbol = std::find_if(counts[i].begin(),counts[i].end(),[](unsigned n){return n != 0;}) - counts[i].begin();
            descriptions[i].push_back(static_cast<Byte>(symbol)); t.rle(symbol);
        } else if (count >= 64) {
            mode = 2;
            auto norm = normalize(std::span(counts[i]).first(alphabet[i]),logs[i]);
            distribution(descriptions[i],std::span(norm).first(alphabet[i]),logs[i]); t.build(std::span(norm).first(alphabet[i]),logs[i]);
        } else {
            mode = 0;
            if (i == 0) t.build(default_ll,6); else if (i == 1) t.build(default_of,5); else t.build(default_ml,6);
        }
        modes |= mode << (6 - i * 2); enc[i].init(t,alphabet[i]);
    }
    out.push_back(static_cast<Byte>(modes));
    for (auto& d : descriptions) out.insert(out.end(), d.begin(), d.end());
    auto symbol = [&](const Sequence& s, unsigned i){return i == 0 ? s.lc : i == 1 ? s.oc : s.mc;};
    unsigned state[3];
    for (unsigned i = 0; i < 3; ++i) state[i] = enc[i].initial[symbol(seq.back(),i)];
    BitWriter bits;
    bits.reserve_bytes(count*5+64);
    for (std::size_t j = count; j-- > 0;) {
        const auto& s = seq[j];
        // Each sequence emits two groups (state bits plus literal extra bits, then match and
        // offset extra bits); packing a group before it meets the writer keeps the
        // dependent shift chain short. The bit order is the same as emitting field by field.
        std::uint64_t group = s.literal - ll_base[s.lc];
        unsigned width = ll_bits[s.lc];
        if (j + 1 != count) {
            unsigned n0, n1, n2;
            const std::uint64_t v1 = enc[1].step(s.oc,state[1],n1), v2 = enc[2].step(s.mc,state[2],n2), v0 = enc[0].step(s.lc,state[0],n0);
            group = v1 | (v2 << n1) | (v0 << (n1 + n2)) | (group << (n1 + n2 + n0));
            width += n0 + n1 + n2;
        }
        bits.add(group,width);
        bits.flush();
        bits.add(static_cast<std::uint64_t>(s.match - ml_base[s.mc]) | (std::uint64_t(s.offset - (1u << s.oc)) << ml_bits[s.mc]),ml_bits[s.mc] + s.oc);
        bits.flush();
    }
    bits.put(state[2],enc[2].log); bits.put(state[1],enc[1].log); bits.put(state[0],enc[0].log); bits.finish(true);
    out.insert(out.end(),bits.bytes.begin(),bits.bytes.end()); return out;
}
std::vector<Byte> encode_block(Bytes raw,std::size_t start,std::size_t end,MatchFinder& finder,std::array<std::size_t,3>& repeats) {
    std::vector<MatchSet> matches(end-start);
    Match previous{};
    for (std::size_t i=start;i<end;++i) {
        if (previous.length) --previous.length;
        matches[i-start]=finder.strong_matches(i,end,previous);
        previous=matches[i-start].longest();
    }
    PriceModel model;
    model.fit_literals(raw.subspan(start,end-start));
    const auto initial=repeats;
    auto best_repeats=repeats;
    std::vector<Byte> best;
    for (unsigned pass=0;pass<4;++pass) {
        std::vector<Byte> lit; lit.reserve(end-start);
        auto seq=optimal_parse(raw,start,end,matches,finder,model,initial,lit);
        model.fit(lit,seq,initial);
        auto current_repeats=initial;
        auto coded=encode_tokens(lit,seq,current_repeats);
        if (pass && coded==best) break;
        if (best.empty() || coded.size()<best.size()) {
            best=std::move(coded); best_repeats=current_repeats;
        }
    }
    repeats=best_repeats;
    return best;
}
} // namespace
std::vector<Byte> compress(Bytes raw, EncodeOptions options) {
    const bool strong = options.level > 3;
    Tables tables; tables.init(options.dictionary, options.raw_prefix);
    // Match positions use compact 32-bit indexes. The encoder is one-shot;
    // archive callers already split large inputs into bounded chunks.
    if (raw.size() > UINT32_MAX - tables.dictionary.size() || tables.dictionary.size() > UINT32_MAX / 2) fail("input exceeds encoder position limit");
    std::optional<MatchFinder> finder;
    std::optional<FastParser> fast;
    if (strong) finder.emplace(raw,tables.dictionary);
    else fast.emplace(raw,tables.dictionary,static_cast<unsigned>(std::max(options.level,1)));
    std::vector<Byte> out; out.reserve(std::min<std::size_t>(compress_bound(raw.size()), 1024 * 1024));
    append(out,0xfd2fb528,4);
    const unsigned flag = raw.size() < 256 ? 0 : raw.size() < 65792 ? 1 : raw.size() <= UINT32_MAX ? 2 : 3;
    const unsigned dictionary_flag = tables.dictionary_id ? 3 : 0;
    const unsigned window_log = 23;
    const bool single = raw.size() <= (std::size_t{1} << window_log);
    append(out,(flag << 6) | (single ? 32 : 0) | (options.checksum ? 4 : 0) | dictionary_flag,1);
    if (!single) append(out,(window_log - 10) << 3,1);
    if (dictionary_flag) append(out,tables.dictionary_id,4);
    append(out,raw.size() - (flag == 1 ? 256 : 0),flag ? 1u << flag : 1);
    // Single-segment window equals content size. Dictionary references remain
    // legal before that window is exhausted, even for tiny delta frames.
    std::size_t p = 0;
    do {
        const auto end = std::min(raw.size(),p + 131072);
        const auto saved_repeats = tables.repeats;
        const auto n = end - p;
        const bool rle = n && all_equal(raw.subspan(p,n));
        std::vector<Byte> coded;
        if (rle) {
            if (strong) for (auto i = p; i < end; ++i) finder->insert(i + tables.dictionary.size());
            else fast->skip(p + tables.dictionary.size(),end + tables.dictionary.size());
        } else coded = strong ? encode_block(raw,p,end,*finder,tables.repeats) : fast->encode(p,end,tables.repeats);
        unsigned type = rle ? 1 : coded.size() < n ? 2 : 0;
        if (type != 2) tables.repeats = saved_repeats;
        append(out,((type == 2 ? coded.size() : n) << 3) | (type << 1) | (end == raw.size()),3);
        if (type == 1) out.push_back(raw[p]);
        else if (type == 2) out.insert(out.end(),coded.begin(),coded.end());
        else out.insert(out.end(),raw.begin() + p,raw.begin() + end);
        p = end;
    } while (p < raw.size());
    if (options.checksum) append(out,xxh64(raw),4);
    return out;
}
} // namespace halo::zstd
