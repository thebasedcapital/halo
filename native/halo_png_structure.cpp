#include "halo_png_structure.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "halo_checksum.hpp"
#include "halo_zlib.hpp"
#include "halo_lzma.hpp"

namespace halo::png_structure {
namespace {
using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;
constexpr std::size_t kBudget = 256u * 1024u * 1024u;
constexpr std::size_t kSegments = 65536;
constexpr std::size_t kBlocks = 1048576;
constexpr std::array<std::uint8_t, 8> kSignature{137,80,78,71,13,10,26,10};

[[noreturn]] void fail() { throw std::runtime_error("invalid HPS1 PNG structure"); }
void need(bool condition) { if (!condition) fail(); }
std::size_t add(std::size_t a, std::size_t b) {
    need(a <= kBudget && b <= kBudget - a);
    return a + b;
}
void append(Bytes& out, View bytes) {
    add(out.size(), bytes.size());
    out.insert(out.end(), bytes.begin(), bytes.end());
}
void byte(Bytes& out, std::uint8_t value) {
    need(out.size() < kBudget);
    out.push_back(value);
}
void var(Bytes& out, std::size_t value) {
    do {
        const auto low = static_cast<std::uint8_t>(value & 127);
        value >>= 7;
        byte(out, static_cast<std::uint8_t>(low | (value ? 128 : 0)));
    } while (value);
}
struct Reader {
    View data;
    std::size_t pos = 0;
    std::uint8_t u8() { need(pos < data.size()); return data[pos++]; }
    std::size_t number() {
        std::size_t value = 0;
        // Every wire integer is bounded by the same 256 MiB budget.
        for (unsigned shift = 0; shift <= 28; shift += 7) {
            const auto b = u8();
            const auto low = static_cast<std::size_t>(b & 127);
            need(low <= (kBudget >> shift));
            value |= low << shift;
            need(value <= kBudget);
            if (!(b & 128)) { need(shift == 0 || low != 0); return value; }
        }
        fail();
    }
    View take(std::size_t size) {
        need(size <= data.size() - pos);
        const auto result = data.subspan(pos, size);
        pos += size;
        return result;
    }
    View blob() { return take(number()); }
    void end() const { need(pos == data.size()); }
};
std::uint32_t be32(View s) {
    need(s.size() >= 4);
    return (std::uint32_t(s[0]) << 24) | (std::uint32_t(s[1]) << 16) |
           (std::uint32_t(s[2]) << 8) | s[3];
}
bool type(View s, const char* text) {
    return s.size() == 4 && std::equal(s.begin(), s.end(), text);
}
std::uint32_t checksum(View data) {
    return halo::crc32(data.data(), data.size());
}
void blob(Bytes& frame, View bytes) { var(frame, bytes.size()); append(frame, bytes); }

struct Bits {
    View data;
    std::size_t pos = 0;
    std::size_t base = 0;
    unsigned get(unsigned n) {
        need(n <= 16 && n <= data.size() * 8 - pos);
        unsigned value = 0;
        for (unsigned i = 0; i < n; ++i, ++pos)
            value |= unsigned((data[pos / 8] >> (pos % 8)) & 1) << i;
        return value;
    }
    unsigned padding() { return static_cast<unsigned>((8 - ((base + pos) % 8)) % 8); }
};
struct BitWriter {
    Bytes data;
    std::size_t pos = 0;
    std::size_t limit;
    explicit BitWriter(std::size_t max_bytes) : limit(max_bytes) { need(limit <= kBudget); }
    void put(unsigned value, unsigned n) {
        need(n <= 16 && (n == 16 || (value >> n) == 0));
        need(n <= limit * 8 - pos);
        for (unsigned i = 0; i < n; ++i, ++pos) {
            if (pos % 8 == 0) byte(data, 0);
            data.back() |= static_cast<std::uint8_t>(((value >> i) & 1) << (pos % 8));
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
    unsigned symbols = 0;
    void build(std::span<const std::uint8_t> lens, bool empty = false, bool single = true) {
        need(lens.size() <= lengths.size());
        symbols = static_cast<unsigned>(lens.size());
        std::copy(lens.begin(), lens.end(), lengths.begin());
        unsigned maximum = 0;
        for (auto n : lens) { need(n <= 15); if (n) { ++count[n]; maximum = std::max(maximum, unsigned(n)); } }
        if (!maximum) { need(empty); return; }
        int remaining = 1;
        for (unsigned n = 1; n <= 15; ++n) {
            remaining = remaining * 2 - static_cast<int>(count[n]);
            need(remaining >= 0);
        }
        need(remaining == 0 || (single && maximum == 1 && count[1] == 1));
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
            auto value = next[lens[s]]++;
            unsigned reversed = 0;
            for (unsigned n = 0; n < lens[s]; ++n) { reversed = (reversed << 1) | (value & 1); value >>= 1; }
            codes[s] = reversed;
            sorted[slot[lens[s]]++] = s;
        }
    }
    unsigned read(Bits& bits) const {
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
struct Header {
    bool final = false;
    unsigned kind = 0;
    unsigned stored = 0;
    Huffman lit, dist;
};
Header header(Bits& bits) {
    Header h;
    h.final = bits.get(1) != 0;
    h.kind = bits.get(2);
    need(h.kind != 3);
    if (h.kind == 0) {
        bits.get(bits.padding());
        h.stored = bits.get(16);
        need((h.stored ^ bits.get(16)) == 65535);
    } else if (h.kind == 1) {
        static const auto fixed = [] {
            std::pair<Huffman, Huffman> tables;
            std::array<std::uint8_t, 288> lit{};
            for (unsigned i = 0; i < 288; ++i) lit[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            std::array<std::uint8_t, 32> dist{};
            dist.fill(5);
            tables.first.build(lit);
            tables.second.build(dist);
            return tables;
        }();
        h.lit = fixed.first;
        h.dist = fixed.second;
    } else {
        const auto nl = bits.get(5) + 257, nd = bits.get(5) + 1, nc = bits.get(4) + 4;
        need(nl <= 286);
        constexpr std::array<unsigned,19> cl_order{16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
        std::array<std::uint8_t, 19> cl{};
        for (unsigned i = 0; i < nc; ++i) cl[cl_order[i]] = static_cast<std::uint8_t>(bits.get(3));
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
        need(lens[256] != 0);
        h.lit.build(std::span(lens).first(nl));
        h.dist.build(std::span(lens).subspan(nl, nd), true);
    }
    return h;
}
constexpr std::array<unsigned,29> kLengthBase{3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
constexpr std::array<unsigned,29> kLengthExtra{0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
constexpr std::array<unsigned,30> kDistanceBase{1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577};
constexpr std::array<unsigned,30> kDistanceExtra{0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};
unsigned window(View z) {
    need(z.size() >= 6 && (z[0] & 15) == 8 && (z[0] >> 4) <= 7);
    need(((unsigned(z[0]) << 8) | z[1]) % 31 == 0 && !(z[1] & 32));
    return 1u << ((z[0] >> 4) + 8);
}
void match(View raw, std::size_t& pos, unsigned length, unsigned distance, unsigned max_distance) {
    need(distance != 0 && distance <= pos && distance <= max_distance && length <= raw.size() - pos);
    for (unsigned i = 0; i < length; ++i) need(raw[pos + i] == raw[pos + i - distance]);
    pos += length;
}
void adler(View raw, View trailer) {
    need(trailer.size() == 4);
    need(be32(trailer) == halo::adler32(raw.data(), raw.size()));
}

struct Factored { Bytes literals, program; };
Factored factor(View z, View raw, std::size_t& blocks) {
    const auto max_distance = window(z);
    adler(raw, z.last(4));
    Factored result;
    auto& program = result.program;
    append(program, z.first(2));
    Bits bits{z.subspan(2, z.size() - 6)};
    std::size_t pos = 0;
    bool final = false;
    do {
        need(++blocks <= kBlocks);
        const auto start = bits.pos;
        auto h = header(bits);
        final = h.final;
        const auto n = bits.pos - start;
        need(n <= 8192);
        var(program, n);
        BitWriter packed((n + 7) / 8);
        packed.raw(bits.data, start, n);
        append(program, packed.data);
        if (h.kind == 0) {
            need(h.stored <= raw.size() - pos);
            append(result.literals, raw.subspan(pos, h.stored));
            for (unsigned i = 0; i < h.stored; ++i) need(bits.get(8) == raw[pos++]);
        } else {
            std::size_t run = 0;
            Bytes heads, extras, distances;
            for (;;) {
                const auto symbol = h.lit.read(bits);
                if (symbol < 256) {
                    need(pos < raw.size() && raw[pos++] == symbol);
                    byte(result.literals, static_cast<std::uint8_t>(symbol));
                    ++run;
                    continue;
                }
                need(symbol <= 285);
                const auto tag = symbol == 256 ? 0 : symbol - 256;
                byte(heads, static_cast<std::uint8_t>((std::min<std::size_t>(run, 7) << 5) | tag));
                if (run >= 7) var(heads, run - 7);
                run = 0;
                if (symbol == 256) break;
                const auto index = symbol - 257;
                const auto le = bits.get(kLengthExtra[index]);
                const auto ds = h.dist.read(bits);
                need(ds < 30);
                const auto de = bits.get(kDistanceExtra[ds]);
                if (kLengthExtra[index]) byte(extras, static_cast<std::uint8_t>(le));
                var(distances, kDistanceBase[ds] + de);
                match(raw, pos, kLengthBase[index] + le, kDistanceBase[ds] + de, max_distance);
            }
            blob(program, heads);
            blob(program, extras);
            blob(program, distances);
        }
    } while (!final);
    need(pos == raw.size());
    byte(program, static_cast<std::uint8_t>(bits.get(bits.padding())));
    need(bits.pos == bits.data.size() * 8);
    append(program, z.last(4));
    return result;
}

struct Replayed { Bytes idat, raw; };
Replayed replay(View program, View literals, std::size_t inflated_size,
                std::size_t zsize, std::size_t& blocks) {
    need(zsize >= 6 && zsize <= kBudget);
    Reader p{program};
    const auto zh = p.take(2);
    // window() also checks minimum zlib extent; the temporary contains no data.
    std::array<std::uint8_t, 6> check{zh[0], zh[1], 0, 0, 0, 0};
    const auto max_distance = window(check);
    need(inflated_size <= kBudget);
    Bytes raw;
    raw.reserve(inflated_size);
    Reader source{literals};
    BitWriter bits(zsize - 6);
    bool final = false;
    do {
        need(++blocks <= kBlocks);
        const auto n = p.number();
        need(n >= 3 && n <= 8192);
        const auto packed = p.take((n + 7) / 8);
        if (n % 8) need((packed.back() >> (n % 8)) == 0);
        Bits hb{packed, 0, bits.pos};
        auto h = header(hb);
        need(hb.pos == n);
        final = h.final;
        bits.raw(packed, 0, n);
        if (h.kind == 0) {
            need(h.stored <= inflated_size - raw.size());
            const auto bytes = source.take(h.stored);
            for (auto value : bytes) bits.put(value, 8);
            append(raw, bytes);
        } else {
            Reader heads{p.blob()}, extras{p.blob()}, distances{p.blob()};
            for (;;) {
                const auto head = heads.u8();
                std::size_t run = head >> 5;
                if (run == 7) run = add(run, heads.number());
                const auto tag = head & 31;
                need(run <= inflated_size - raw.size());
                const auto bytes = source.take(run);
                for (auto value : bytes) h.lit.emit(bits, value);
                append(raw, bytes);
                // The three columns must terminate at this block's EOB.
                need(tag <= 29);
                if (!tag) { h.lit.emit(bits, 256); break; }
                const auto index = tag - 1;
                const auto le = kLengthExtra[index] ? extras.u8() : 0u;
                need(le < (1u << kLengthExtra[index]));
                const auto distance = distances.number();
                need(distance >= 1 && distance <= 32768);
                const auto upper = std::upper_bound(kDistanceBase.begin(), kDistanceBase.end(), distance);
                const auto ds = static_cast<unsigned>(upper - kDistanceBase.begin() - 1);
                const auto de = static_cast<unsigned>(distance - kDistanceBase[ds]);
                need(de < (1u << kDistanceExtra[ds]));
                h.lit.emit(bits, index + 257);
                bits.put(static_cast<unsigned>(le), kLengthExtra[index]);
                h.dist.emit(bits, ds);
                bits.put(static_cast<unsigned>(de), kDistanceExtra[ds]);
                const auto length = kLengthBase[index] + static_cast<unsigned>(le);
                // RFC distance ranges are disjoint, so symbol and extra bits are exact.
                need(distance <= raw.size() && distance <= max_distance && length <= inflated_size - raw.size());
                for (unsigned i = 0; i < length; ++i) byte(raw, raw[raw.size() - distance]);
            }
            heads.end();
            extras.end();
            distances.end();
        }
    } while (!final);
    need(raw.size() == inflated_size);
    source.end();
    bits.put(p.u8(), static_cast<unsigned>((8 - bits.pos % 8) % 8));
    need(bits.data.size() == zsize - 6);
    const auto trailer = p.take(4);
    adler(raw, trailer);
    p.end();
    Bytes result;
    result.reserve(zsize);
    append(result, zh);
    append(result, bits.data);
    append(result, trailer);
    return {std::move(result), std::move(raw)};
}

std::size_t filter_size(View ihdr, View raw = {}) {
    need(ihdr.size() == 13);
    const auto w = be32(ihdr), h = be32(ihdr.subspan(4));
    const unsigned depth = ihdr[8], color = ihdr[9];
    need(w && h && w <= 0x7fffffff && h <= 0x7fffffff);
    unsigned channels = 0;
    if (color == 0) { channels = 1; need(depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16); }
    else if (color == 2) { channels = 3; need(depth == 8 || depth == 16); }
    else if (color == 3) { channels = 1; need(depth == 1 || depth == 2 || depth == 4 || depth == 8); }
    else if (color == 4) { channels = 2; need(depth == 8 || depth == 16); }
    else { need(color == 6); channels = 4; need(depth == 8 || depth == 16); }
    need(ihdr[10] == 0 && ihdr[11] == 0 && ihdr[12] <= 1);
    std::size_t filter_offset = 0;
    const auto pass = [&](std::uint64_t width, std::uint64_t height) -> std::uint64_t {
        if (!width || !height) return 0;
        const auto row = ((width * channels * depth + 7) / 8) + 1;
        need(row <= kBudget && height <= kBudget / row);
        if (!raw.empty()) {
            need(filter_offset <= raw.size() && row * height <= raw.size() - filter_offset);
            for (std::uint64_t y = 0; y < height; ++y)
                need(raw[filter_offset + static_cast<std::size_t>(y * row)] <= 4);
            filter_offset += static_cast<std::size_t>(row * height);
        }
        return row * height;
    };
    std::uint64_t size = 0;
    if (!ihdr[12]) size = pass(w, h);
    else {
        constexpr unsigned xs[7]{0,4,0,2,0,1,0}, ys[7]{0,0,4,0,2,0,1};
        constexpr unsigned dx[7]{8,8,4,4,2,2,1}, dy[7]{8,8,8,4,4,2,2};
        for (unsigned i = 0; i < 7; ++i) {
            const std::uint64_t pw = w <= xs[i] ? 0 : (std::uint64_t(w) - xs[i] + dx[i] - 1) / dx[i];
            const std::uint64_t ph = h <= ys[i] ? 0 : (std::uint64_t(h) - ys[i] + dy[i] - 1) / dy[i];
            const auto part = pass(pw, ph);
            need(part <= kBudget && size <= kBudget - part);
            size += part;
        }
    }
    need(size != 0 && size <= kBudget);
    need(raw.empty() || raw.size() == size);
    return static_cast<std::size_t>(size);
}
struct PaletteRules {
    unsigned depth = 0, color = 0;
    bool palette = false, idat = false;
    void chunk(View name, std::size_t length, View payload) {
        for (auto c : name) need((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'));
        need((name[2] & 32) == 0);
        if (type(name, "IHDR")) {
            need(payload.size() == 13);
            depth = payload[8];
            color = payload[9];
        } else if (type(name, "PLTE")) {
            need(!palette && !idat && color != 0 && color != 4);
            need(length != 0 && length % 3 == 0 && length / 3 <= 256);
            if (color == 3) need(length / 3 <= (1u << depth));
            palette = true;
        } else if (type(name, "IDAT")) {
            need(color != 3 || palette);
            idat = true;
        } else if (!type(name, "IEND")) {
            need((name[0] & 32) != 0); // Unknown critical chunks are unsupported.
        }
    }
};
struct Png {
    Bytes shell, idat;
    std::size_t inflated = 0;
};
Png split_png(View original) {
    need(original.size() >= 8 && std::equal(kSignature.begin(), kSignature.end(), original.begin()));
    Png png;
    append(png.shell, original.first(8));
    std::size_t pos = 8, chunks = 0;
    bool seen_idat = false, ended_idat = false, ended = false;
    PaletteRules palette;
    while (pos < original.size()) {
        need(++chunks <= kSegments && original.size() - pos >= 12);
        const auto n = be32(original.subspan(pos));
        need(n <= original.size() - pos - 12);
        const auto chunk = original.subspan(pos, std::size_t(n) + 12);
        const auto name = chunk.subspan(4, 4);
        need(checksum(chunk.subspan(4, std::size_t(n) + 4)) == be32(chunk.last(4)));
        if (chunks == 1) { need(type(name, "IHDR")); png.inflated = filter_size(chunk.subspan(8, n)); }
        else need(!type(name, "IHDR"));
        palette.chunk(name, n, chunk.subspan(8, n));
        if (type(name, "IDAT")) {
            need(!ended_idat);
            seen_idat = true;
            append(png.shell, chunk.first(8));
            append(png.shell, chunk.last(4));
            append(png.idat, chunk.subspan(8, n));
        } else {
            if (seen_idat) ended_idat = true;
            append(png.shell, chunk);
        }
        pos += chunk.size();
        if (type(name, "IEND")) { need(n == 0 && pos == original.size()); ended = true; break; }
    }
    need(ended && seen_idat && png.idat.size() >= 6);
    return png;
}
Bytes inflate_png(View idat, std::size_t size) {
    need(size <= kBudget && idat.size() <= kBudget);
    auto out = halo::zlib_decode(idat, size);
    need(out.size() == size);
    return out;
}
struct ShellInfo { std::size_t idat = 0, inflated = 0; };
ShellInfo inspect_shell(View shell, std::size_t png_size) {
    need(shell.size() >= 8 && std::equal(kSignature.begin(), kSignature.end(), shell.begin()));
    std::size_t pos = 8, chunks = 0;
    bool seen = false, ended_idat = false, ended = false;
    ShellInfo info;
    PaletteRules palette;
    while (pos < shell.size()) {
        need(++chunks <= kSegments && shell.size() - pos >= 12);
        const auto n = be32(shell.subspan(pos));
        const auto name = shell.subspan(pos + 4, 4);
        const bool idat = type(name, "IDAT");
        const auto extent = idat ? 12 : add(n, 12);
        need(extent <= shell.size() - pos);
        if (chunks == 1) { need(type(name, "IHDR") && n == 13); info.inflated = filter_size(shell.subspan(pos + 8, n)); }
        else need(!type(name, "IHDR"));
        palette.chunk(name, n, idat ? View{} : shell.subspan(pos + 8, n));
        if (idat) { need(!ended_idat); seen = true; info.idat = add(info.idat, n); }
        else {
            if (seen) ended_idat = true;
            need(checksum(shell.subspan(pos + 4, std::size_t(n) + 4)) == be32(shell.subspan(pos + 8 + n, 4)));
        }
        pos += extent;
        if (type(name, "IEND")) { need(n == 0 && pos == shell.size()); ended = true; break; }
    }
    need(seen && ended && info.idat >= 6 && add(shell.size(), info.idat) == png_size);
    return info;
}
void join_png(Bytes& out, View shell, View idat) {
    append(out, shell.first(8));
    std::size_t pos = 8, ip = 0;
    while (pos < shell.size()) {
        const auto n = be32(shell.subspan(pos));
        const auto name = shell.subspan(pos + 4, 4);
        if (type(name, "IDAT")) {
            need(n <= idat.size() - ip);
            append(out, shell.subspan(pos, 8));
            append(out, idat.subspan(ip, n));
            append(out, shell.subspan(pos + 8, 4));
            auto crc = halo::crc32(name.data(), 4);
            crc = halo::crc32(idat.data() + ip, n, crc);
            need(static_cast<std::uint32_t>(crc) == be32(shell.subspan(pos + 8, 4)));
            ip += n;
            pos += 12;
        } else {
            append(out, shell.subspan(pos, std::size_t(n) + 12));
            pos += std::size_t(n) + 12;
        }
    }
    need(ip == idat.size());
}
void literal(Bytes& frame, View bytes) {
    byte(frame, 0);
    var(frame, bytes.size());
    append(frame, bytes);
}
} // namespace

std::optional<Bytes> encode(View original, std::span<const Range> png_ranges) {
    if (original.empty() || original.size() > kBudget || png_ranges.empty() || png_ranges.size() > kSegments) return std::nullopt;
    std::vector<Range> ranges(png_ranges.begin(), png_ranges.end());
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.offset < b.offset; });
    std::size_t previous = 0;
    for (const auto& r : ranges) {
        if (!r.size || r.offset < previous || r.offset > original.size() || r.size > original.size() - r.offset) return std::nullopt;
        previous = r.offset + r.size;
    }
    try {
        Bytes frame;
        var(frame, original.size());
        const auto count_offset = frame.size();
        frame.resize(frame.size() + 3); // At most three bytes for 65,536 segments.
        std::size_t literal_start = 0, count = 0, transformed = 0;
        std::size_t inflation = 0, blocks = 0;
        for (const auto& r : ranges) {
            std::optional<Png> png;
            Factored coded;
            try {
                png = split_png(original.subspan(r.offset, r.size));
                inflation = add(inflation, png->inflated); // Charge even failed inflate attempts.
                const auto raw = inflate_png(png->idat, png->inflated);
                filter_size(original.subspan(r.offset + 16, 13), raw);
                coded = factor(png->idat, raw, blocks);
            } catch (const std::runtime_error&) { png.reset(); }
            if (!png) continue;
            if (r.offset > literal_start) { literal(frame, original.subspan(literal_start, r.offset - literal_start)); ++count; }
            byte(frame, 1);
            var(frame, r.size);
            blob(frame, png->shell);
            var(frame, png->inflated);
            blob(frame, coded.literals);
            blob(frame, coded.program);
            ++count;
            ++transformed;
            literal_start = r.offset + r.size;
        }
        if (!transformed) return std::nullopt;
        if (literal_start < original.size()) { literal(frame, original.subspan(literal_start)); ++count; }
        need(count <= kSegments);
        std::array<std::uint8_t, 3> count_bytes{};
        std::size_t count_size = 0, value = count;
        do {
            const auto low = static_cast<std::uint8_t>(value & 127);
            value >>= 7;
            count_bytes[count_size++] = static_cast<std::uint8_t>(low | (value ? 128 : 0));
        } while (value);
        std::move(frame.begin() + count_offset + 3, frame.end(), frame.begin() + count_offset + count_size);
        frame.resize(frame.size() - (3 - count_size));
        std::copy_n(count_bytes.begin(), count_size, frame.begin() + count_offset);
        lzma::Options options;
        options.lc = 0;
        std::size_t prefix = 5;
        for (auto value = frame.size() >> 7; value; value >>= 7) ++prefix;
        const auto compressed = lzma::encode(frame, options);
        need(original.size() > prefix && compressed.size() < original.size() - prefix);
        Bytes result(prefix);
        result[0] = 'H'; result[1] = 'P'; result[2] = 'S'; result[3] = '1';
        std::size_t out_pos = 4, frame_remaining = frame.size();
        do {
            const auto low = static_cast<std::uint8_t>(frame_remaining & 127);
            frame_remaining >>= 7;
            result[out_pos++] = static_cast<std::uint8_t>(low | (frame_remaining ? 128 : 0));
        } while (frame_remaining);
        need(out_pos == prefix);
        append(result, compressed);
        return result;
    } catch (const std::runtime_error&) { return std::nullopt; }
}

Bytes decode(View stored) {
    need(stored.size() >= 4 && stored.size() <= kBudget && stored[0] == 'H' && stored[1] == 'P' && stored[2] == 'S' && stored[3] == '1');
    Reader envelope{stored.subspan(4)};
    const auto size = envelope.number();
    need(size != 0);
    const auto compressed = envelope.take(envelope.data.size() - envelope.pos);
    need(compressed.size() >= 12 && compressed[6] == 0 && compressed[7] == 4);
    lzma::Limits limits;
    limits.output_bytes = size;
    limits.dictionary_bytes = kBudget;
    const auto frame = lzma::decode(compressed, limits);
    need(frame.size() == size);
    Reader input{frame};
    const auto original_size = input.number(), count = input.number();
    need(original_size != 0 && count != 0 && count <= kSegments && count <= (frame.size() - input.pos) / 2);
    Bytes result;
    result.reserve(original_size);
    bool transformed = false;
    std::size_t inflation = 0, blocks = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto tag = input.u8();
        if (tag == 0) {
            const auto bytes = input.blob();
            need(!bytes.empty() && bytes.size() <= original_size - result.size());
            append(result, bytes);
        } else {
            need(tag == 1);
            const auto png_size = input.number();
            need(png_size != 0 && png_size <= original_size - result.size());
            const auto shell = input.blob();
            const auto inflated_size = input.number();
            inflation = add(inflation, inflated_size); // Charge before expanded storage allocation.
            const auto literals = input.blob(), program = input.blob();
            const auto info = inspect_shell(shell, png_size);
            need(info.inflated == inflated_size && literals.size() <= inflated_size);
            const auto replayed = replay(program, literals, inflated_size, info.idat, blocks);
            filter_size(shell.subspan(16, 13), replayed.raw);
            const auto start = result.size();
            join_png(result, shell, replayed.idat);
            need(result.size() - start == png_size);
            transformed = true;
        }
    }
    input.end();
    need(transformed && result.size() == original_size);
    return result;
}
} // namespace halo::png_structure
