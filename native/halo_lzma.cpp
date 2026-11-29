#include "halo_lzma.hpp"
#include "halo_crypto.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace halo::lzma {
namespace {
using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;
using Prob = std::uint16_t;
[[noreturn]] void fail() { throw std::runtime_error("invalid or unsupported XZ/LZMA2 stream"); }
void need(bool ok) { if (!ok) fail(); }
struct Reader {
    View data;
    std::size_t pos = 0;
    std::uint8_t byte() { need(pos < data.size()); return data[pos++]; }
    View take(std::size_t n) { need(n <= data.size() - pos); auto r = data.subspan(pos, n); pos += n; return r; }
    std::uint64_t vli() {
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 9; ++i) {
            const auto b = byte();
            v |= std::uint64_t(b & 127) << (7 * i);
            if (!(b & 128)) { need(i == 0 || b != 0); return v; }
        }
        fail();
    }
};
void vli(Bytes& out, std::uint64_t n) {
    do { auto b = static_cast<std::uint8_t>(n & 127); n >>= 7; out.push_back(b | (n ? 128 : 0)); } while (n);
}
std::uint32_t le32(View s) {
    need(s.size() >= 4);
    return std::uint32_t(s[0]) | (std::uint32_t(s[1]) << 8) | (std::uint32_t(s[2]) << 16) | (std::uint32_t(s[3]) << 24);
}
void little(Bytes& out, std::uint64_t n, unsigned size) { for (unsigned i = 0; i < size; ++i) out.push_back(static_cast<std::uint8_t>(n >> (i * 8))); }
template<class T, T Polynomial> T crc(View in) {
    static constexpr auto table = [] {
        std::array<T, 256> t{};
        for (unsigned i = 0; i < 256; ++i) { T v = i; for (unsigned j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1) ? Polynomial : 0); t[i] = v; }
        return t;
    }();
    T v = ~T(0);
    for (auto b : in) v = table[(v ^ b) & 255] ^ (v >> 8);
    return ~v;
}
std::uint32_t crc32(View in) { return crc<std::uint32_t, 0xedb88320u>(in); }
std::uint64_t crc64(View in) { return crc<std::uint64_t, 0xc96c5795d7870f42ull>(in); }
void append_crc32(Bytes& out, std::size_t start) { little(out, crc32(View(out).subspan(start)), 4); }
unsigned check_size(unsigned id) {
    switch (id) { case 0: return 0; case 1: return 4; case 4: return 8; case 10: return 32; default: fail(); }
}
void check(View raw, View expected, unsigned id) {
    Bytes value;
    if (id == 1) little(value, crc32(raw), 4);
    else if (id == 4) little(value, crc64(raw), 8);
    else if (id == 10) { const auto h = crypto::sha256(raw); value.assign(h.begin(), h.end()); }
    need(std::equal(value.begin(), value.end(), expected.begin(), expected.end()));
}
void init_probs(Prob& p) { p = 1024; }
template<class T, std::size_t N> void init_probs(T (&p)[N]) { for (auto& value : p) init_probs(value); }
struct Length {
    Prob choice[2];
    Prob low[16][8], mid[16][8], high[256];
};
void init_probs(Length& p) { init_probs(p.choice); init_probs(p.low); init_probs(p.mid); init_probs(p.high); }
struct Model {
    Prob is_match[12][16], is_rep[12], rep_g0[12], rep_g1[12], rep_g2[12], rep_short[12][16];
    Prob slot[4][64], special[114], align[16];
    Length length, rep_length;
    std::vector<Prob> literal;
    unsigned lc = 3, lp = 0, pb = 0, state = 0;
    std::array<std::uint32_t, 4> reps{};
    void properties(unsigned prop) {
        need(prop < 225);
        lc = prop % 9; prop /= 9; lp = prop % 5; pb = prop / 5;
        need(lc + lp <= 4);
        literal.resize(std::size_t(768) << (lc + lp));
    }
    void reset() {
        init_probs(is_match); init_probs(is_rep); init_probs(rep_g0); init_probs(rep_g1); init_probs(rep_g2); init_probs(rep_short);
        init_probs(slot); init_probs(special); init_probs(align); init_probs(length); init_probs(rep_length);
        std::fill(literal.begin(), literal.end(), Prob(1024));
        state = 0; reps.fill(0);
    }
    unsigned pos_state(std::size_t pos) const { return unsigned(pos) & ((1u << pb) - 1); }
    Prob* literals(std::size_t pos, unsigned prev) {
        return literal.data() + 768 * (((pos & ((1u << lp) - 1)) << lc) + (prev >> (8 - lc)));
    }
};
unsigned literal_state(unsigned s) { return s < 4 ? 0 : (s < 10 ? s - 3 : s - 6); }
struct RangeDecoder {
    Reader in;
    std::uint32_t range = 0xffffffffu, code = 0;
    explicit RangeDecoder(View s) : in{s} { need(in.byte() == 0); for (unsigned i = 0; i < 4; ++i) code = (code << 8) | in.byte(); need(code != 0xffffffffu); }
    void normalize() { if (range < (1u << 24)) { range <<= 8; code = (code << 8) | in.byte(); } }
    unsigned bit(Prob& p) {
        const auto bound = (range >> 11) * p;
        unsigned b;
        if (code < bound) { range = bound; p += (2048 - p) >> 5; b = 0; }
        else { range -= bound; code -= bound; p -= p >> 5; b = 1; }
        normalize(); return b;
    }
    unsigned tree(Prob* p, unsigned bits) { unsigned s = 1; for (unsigned i = 0; i < bits; ++i) s = (s << 1) | bit(p[s]); return s - (1u << bits); }
    unsigned reverse(Prob* p, unsigned bits, int offset = 0) {
        unsigned s = 1, value = 0;
        for (unsigned i = 0; i < bits; ++i) { const auto b = bit(p[int(s) + offset]); s = (s << 1) | b; value |= b << i; }
        return value;
    }
    unsigned direct(unsigned bits) {
        unsigned n = 0;
        for (unsigned i = 0; i < bits; ++i) { range >>= 1; const unsigned b = code >= range; if (b) code -= range; n = (n << 1) | b; normalize(); }
        return n;
    }
    unsigned length(Length& p, unsigned ps) {
        if (!bit(p.choice[0])) return tree(p.low[ps], 3) + 2;
        if (!bit(p.choice[1])) return tree(p.mid[ps], 3) + 10;
        return tree(p.high, 8) + 18;
    }
};
void lzma_chunk(View packed, Bytes& out, std::size_t size, std::size_t dictionary_start,
                std::size_t dictionary_size, Model& m) {
    RangeDecoder r(packed);
    const auto end = out.size() + size;
    auto match_byte = [&](std::uint32_t d) {
        need(std::uint64_t(d) + 1 <= out.size() - dictionary_start && std::uint64_t(d) + 1 <= dictionary_size);
        return out[out.size() - std::size_t(d) - 1];
    };
    while (out.size() < end) {
        const auto pos = out.size() - dictionary_start;
        const auto ps = m.pos_state(pos);
        auto& s = m.state;
        if (!r.bit(m.is_match[s][ps])) {
            auto* probs = m.literals(pos, pos ? out.back() : 0);
            unsigned symbol = 1;
            if (s >= 7) {
                auto mb = unsigned(match_byte(m.reps[0]));
                do {
                    const auto b = (mb >> 7) & 1; mb <<= 1;
                    const auto actual = r.bit(probs[0x100 + (b << 8) + symbol]);
                    symbol = (symbol << 1) | actual;
                    if (b != actual) break;
                } while (symbol < 256);
            }
            while (symbol < 256) symbol = (symbol << 1) | r.bit(probs[symbol]);
            out.push_back(static_cast<std::uint8_t>(symbol)); s = literal_state(s);
        } else {
            unsigned length;
            if (r.bit(m.is_rep[s])) {
                if (!r.bit(m.rep_g0[s])) {
                    if (!r.bit(m.rep_short[s][ps])) {
                        s = s < 7 ? 9 : 11;
                        out.push_back(match_byte(m.reps[0])); continue;
                    }
                } else {
                    std::uint32_t d;
                    if (!r.bit(m.rep_g1[s])) d = m.reps[1];
                    else { if (!r.bit(m.rep_g2[s])) d = m.reps[2]; else { d = m.reps[3]; m.reps[3] = m.reps[2]; } m.reps[2] = m.reps[1]; }
                    m.reps[1] = m.reps[0]; m.reps[0] = d;
                }
                length = r.length(m.rep_length, ps); s = s < 7 ? 8 : 11;
            } else {
                length = r.length(m.length, ps); s = s < 7 ? 7 : 10;
                const auto slot = r.tree(m.slot[std::min(length - 2, 3u)], 6);
                std::uint32_t distance = slot;
                if (slot >= 4) {
                    const auto bits = (slot >> 1) - 1;
                    distance = (2u | (slot & 1)) << bits;
                    if (slot < 14) distance += r.reverse(m.special, bits, int(distance - slot) - 1);
                    else { distance += r.direct(bits - 4) << 4; distance += r.reverse(m.align, 4); }
                }
                m.reps[3] = m.reps[2]; m.reps[2] = m.reps[1]; m.reps[1] = m.reps[0]; m.reps[0] = distance;
            }
            need(length <= end - out.size());
            const auto b = match_byte(m.reps[0]); (void)b;
            for (unsigned i = 0; i < length; ++i) out.push_back(out[out.size() - std::size_t(m.reps[0]) - 1]);
        }
    }
    need(r.code == 0 && r.in.pos == packed.size());
}
void lzma2(Reader& in, Bytes& out, std::size_t dictionary_size, const Limits& limit) {
    Model model;
    bool dictionary_needed = true, props_needed = true, state_needed = true;
    std::size_t dictionary_start = out.size();
    for (;;) {
        const auto ctrl = in.byte();
        if (ctrl == 0) return;
        need(ctrl == 1 || ctrl == 2 || ctrl >= 0x80);
        if (ctrl == 1 || ctrl >= 0xe0) { dictionary_start = out.size(); dictionary_needed = false; }
        need(!dictionary_needed);
        std::size_t size = (std::size_t(in.byte()) << 8); size += in.byte(); ++size;
        if (ctrl <= 2) {
            need(size <= limit.output_bytes - out.size());
            const auto raw = in.take(size); out.insert(out.end(), raw.begin(), raw.end()); state_needed = true;
        } else {
            size += std::size_t(ctrl & 31) << 16;
            std::size_t packed = std::size_t(in.byte()) << 8; packed += in.byte(); ++packed;
            if (ctrl >= 0xc0) { model.properties(in.byte()); props_needed = false; }
            need(!props_needed);
            if (ctrl >= 0xa0) { model.reset(); state_needed = false; }
            need(!state_needed && size <= limit.output_bytes - out.size());
            lzma_chunk(in.take(packed), out, size, dictionary_start, dictionary_size, model);
        }
    }
}
std::size_t dictionary(unsigned prop) {
    need(prop <= 40);
    return prop == 40 ? 0xffffffffull : std::size_t(2u | (prop & 1)) << (prop / 2 + 11);
}
struct RangeEncoder {
    Bytes out;
    std::uint64_t low = 0;
    std::uint32_t range = 0xffffffffu;
    std::uint8_t cache = 0;
    std::size_t pending = 1;
    void shift() {
        if (std::uint32_t(low) < 0xff000000u || (low >> 32) != 0) {
            auto b = cache;
            do { out.push_back(static_cast<std::uint8_t>(b + (low >> 32))); b = 255; } while (--pending);
            cache = static_cast<std::uint8_t>(std::uint32_t(low) >> 24);
        }
        ++pending; low = std::uint32_t(low) << 8;
    }
    void bit(Prob& p, unsigned b) {
        const auto bound = (range >> 11) * p;
        if (!b) { range = bound; p += (2048 - p) >> 5; }
        else { low += bound; range -= bound; p -= p >> 5; }
        if (range < (1u << 24)) { range <<= 8; shift(); }
    }
    void tree(Prob* p, unsigned bits, unsigned value) {
        unsigned s = 1;
        for (unsigned i = bits; i--;) { const unsigned b = (value >> i) & 1; bit(p[s], b); s = (s << 1) | b; }
    }
    void reverse(Prob* p, unsigned bits, unsigned value, int offset = 0) {
        unsigned s = 1;
        for (unsigned i = 0; i < bits; ++i) { const auto b = (value >> i) & 1; bit(p[int(s) + offset], b); s = (s << 1) | b; }
    }
    void direct(unsigned bits, unsigned value) {
        for (unsigned i = bits; i--;) { range >>= 1; if ((value >> i) & 1) low += range; if (range < (1u << 24)) { range <<= 8; shift(); } }
    }
    void length(Length& p, unsigned ps, unsigned n) {
        n -= 2;
        if (n < 8) { bit(p.choice[0], 0); tree(p.low[ps], 3, n); }
        else { bit(p.choice[0], 1); n -= 8;
            if (n < 8) { bit(p.choice[1], 0); tree(p.mid[ps], 3, n); }
            else { bit(p.choice[1], 1); tree(p.high, 8, n - 8); }
        }
    }
    Bytes finish() { for (unsigned i = 0; i < 5; ++i) shift(); return std::move(out); }
};
unsigned distance_slot(std::uint32_t d) {
    if (d < 4) return d;
    const auto high = std::bit_width(d) - 1;
    return high * 2 + ((d >> (high - 1)) & 1);
}
unsigned price(Prob p, unsigned b) {
    static const auto table = [] {
        std::array<unsigned, 2049> values{};
        values[0] = 8192;
        for (unsigned i = 1; i <= 2048; ++i) values[i] = static_cast<unsigned>(-std::log2(double(i) / 2048) * 256 + 0.5);
        return values;
    }();
    return table[b ? 2048 - p : p];
}
unsigned tree_price(const Prob* p, unsigned bits, unsigned value, bool reverse = false, int offset = 0) {
    unsigned result = 0, s = 1;
    for (unsigned i = 0; i < bits; ++i) { const auto b = (value >> (reverse ? i : bits - i - 1)) & 1; result += price(p[int(s) + offset], b); s = (s << 1) | b; }
    return result;
}
unsigned length_price(const Length& p, unsigned ps, unsigned n) {
    n -= 2;
    if (n < 8) return price(p.choice[0], 0) + tree_price(p.low[ps], 3, n);
    if (n < 16) return price(p.choice[0], 1) + price(p.choice[1], 0) + tree_price(p.mid[ps], 3, n - 8);
    return price(p.choice[0], 1) + price(p.choice[1], 1) + tree_price(p.high, 8, n - 16);
}
unsigned distance_price(const Model& m, unsigned len, std::uint32_t d) {
    const auto slot = distance_slot(d);
    unsigned result = tree_price(m.slot[std::min(len - 2, 3u)], 6, slot);
    if (slot >= 4) {
        const auto bits = (slot >> 1) - 1;
        const auto base = (2u | (slot & 1)) << bits, extra = d - base;
        if (slot < 14) result += tree_price(m.special, bits, extra, true, int(base - slot) - 1);
        else result += (bits - 4) * 256 + tree_price(m.align, 4, extra & 15, true);
    }
    return result;
}
struct Token {
    unsigned length = 1;
    // -1: literal; 0..3: repeat distance; 4: new distance.
    int kind = -1;
    std::uint32_t distance = 0;
};
void encode_token(RangeEncoder& r, Model& m, View raw, std::size_t pos, const Token& t) {
    auto& s = m.state; const auto ps = m.pos_state(pos);
    r.bit(m.is_match[s][ps], t.kind != -1);
    if (t.kind == -1) {
        auto* p = m.literals(pos, pos ? raw[pos - 1] : 0);
        unsigned symbol = 1, mb = s >= 7 ? raw[pos - std::size_t(m.reps[0]) - 1] : 0;
        bool matched = s >= 7;
        for (unsigned i = 8; i--;) {
            const unsigned b = (raw[pos] >> i) & 1;
            unsigned index = symbol;
            if (matched) { const auto expected = (mb >> 7) & 1; mb <<= 1; index += 0x100 + (expected << 8); matched = b == expected; }
            r.bit(p[index], b); symbol = (symbol << 1) | b;
        }
        s = literal_state(s);
    } else if (t.kind < 4) {
        r.bit(m.is_rep[s], 1); r.bit(m.rep_g0[s], t.kind != 0);
        if (t.kind == 0) {
            r.bit(m.rep_short[s][ps], t.length != 1);
            if (t.length == 1) { s = s < 7 ? 9 : 11; return; }
        } else {
            r.bit(m.rep_g1[s], t.kind != 1);
            if (t.kind > 1) r.bit(m.rep_g2[s], t.kind != 2);
            const auto d = m.reps[t.kind];
            for (int i = t.kind; i > 0; --i) m.reps[i] = m.reps[i - 1];
            m.reps[0] = d;
        }
        r.length(m.rep_length, ps, t.length); s = s < 7 ? 8 : 11;
    } else {
        r.bit(m.is_rep[s], 0); r.length(m.length, ps, t.length);
        const auto slot = distance_slot(t.distance); r.tree(m.slot[std::min(t.length - 2, 3u)], 6, slot);
        if (slot >= 4) {
            const auto bits = (slot >> 1) - 1, base = (2u | (slot & 1)) << bits, extra = t.distance - base;
            if (slot < 14) r.reverse(m.special, bits, extra, int(base - slot) - 1);
            else { r.direct(bits - 4, extra >> 4); r.reverse(m.align, 4, extra & 15); }
        }
        m.reps[3] = m.reps[2]; m.reps[2] = m.reps[1]; m.reps[1] = m.reps[0]; m.reps[0] = t.distance;
        s = s < 7 ? 7 : 10;
    }
}
struct Match { unsigned length; std::uint32_t distance; };
struct MatchFinder {
    View raw;
    std::vector<std::uint32_t> head, chain;
    std::array<std::uint32_t, 65536> pairs;
    std::size_t window;
    unsigned depth;
    static constexpr auto none = std::numeric_limits<std::uint32_t>::max();
    MatchFinder(View input, std::size_t dict, unsigned search) : raw(input),
        head(std::bit_ceil(std::clamp<std::size_t>(input.size(), 1024, 1u << 20)), none),
        chain(std::max<std::size_t>(1, std::min(dict, input.size())), none),
        window(dict), depth(search) { pairs.fill(none); }
    unsigned length(std::size_t p, std::size_t q, unsigned maximum) const {
        unsigned n = 0;
        while (maximum - n >= 8) {
            std::uint64_t a, b;
            std::memcpy(&a, raw.data() + p + n, 8);
            std::memcpy(&b, raw.data() + q + n, 8);
            const auto different = a ^ b;
            if (different) {
                if constexpr (std::endian::native == std::endian::little)
                    return n + std::countr_zero(different) / 8;
                else if constexpr (std::endian::native == std::endian::big)
                    return n + std::countl_zero(different) / 8;
                else break;
            }
            n += 8;
        }
        while (n < maximum && raw[p + n] == raw[q + n]) ++n;
        return n;
    }
    // A chain candidate is retained only when it improves the available length;
    // the first (closest) distance remains best for shorter lengths.
    unsigned matches(std::size_t pos, unsigned max, std::array<Match, 273>& result) {
        if (raw.size() - pos < 2) return 0;
        const unsigned pair = unsigned(raw[pos]) | (unsigned(raw[pos + 1]) << 8);
        const auto pair_prev = pairs[pair]; pairs[pair] = static_cast<std::uint32_t>(pos);
        unsigned count = 0, best = 1;
        if (pair_prev != none && pos - pair_prev <= window && max >= 2) { result[count++] = {2, static_cast<std::uint32_t>(pos - pair_prev - 1)}; best = 2; }
        if (raw.size() - pos < 3) return count;
        const auto hash = (((pair * 0x1e35a7bdu) ^ (std::uint32_t(raw[pos + 2]) * 0x9e3779b9u)) >> 12) & (head.size() - 1);
        auto candidate = head[hash]; head[hash] = static_cast<std::uint32_t>(pos);
        chain[pos % chain.size()] = candidate;
        for (unsigned searched = 0; candidate != none && searched < depth; ++searched) {
            const auto distance = pos - candidate;
            if (distance == 0 || distance > window) break;
            if (max > best && raw[candidate + best] == raw[pos + best]) {
                const auto n = length(pos, candidate, max);
                if (n > best) { result[count++] = {n, static_cast<std::uint32_t>(distance - 1)}; best = n; if (n == max) break; }
            }
            const auto next = chain[candidate % chain.size()];
            if (next >= candidate) break;
            candidate = next;
        }
        return count;
    }
};
struct Node {
    std::uint64_t cost = std::numeric_limits<std::uint64_t>::max();
    std::size_t previous = 0;
    unsigned state = 0;
    std::array<std::uint32_t, 4> reps{};
    Token token;
};
// Bounded dynamic-programming parsing. Each endpoint retains its best LZMA
// state/repeat history. A maximal (273-byte) match terminates the current
// optimum path without an artificial lookahead-boundary split, as in a
// nice-length match finder; other paths use a 1024-byte probability snapshot.
Bytes compress_chunk(View raw, std::size_t start, std::size_t size, Model& m, MatchFinder& finder) {
    RangeEncoder r;
    std::array<Node, 1297> nodes;
    std::array<Match, 273> matches;
    unsigned lengths[2][16][274];
    std::vector<Token> path; path.reserve(1024);
    for (std::size_t base = start; base < start + size;) {
        const auto horizon = std::min<std::size_t>(1024, start + size - base);
        const auto lookahead = std::min<std::size_t>(1296, start + size - base);
        std::size_t endpoint = horizon, inserted = 0;
        std::fill(nodes.begin(), nodes.begin() + lookahead + 1, Node{});
        nodes[0].cost = 0; nodes[0].state = m.state; nodes[0].reps = m.reps;
        for (unsigned ps = 0; ps < (1u << m.pb); ++ps)
            for (unsigned n = 2; n <= 273; ++n) {
                lengths[0][ps][n] = length_price(m.length, ps, n);
                lengths[1][ps][n] = length_price(m.rep_length, ps, n);
            }
        for (std::size_t i = 0; i < horizon; ++i) {
            const auto pos = base + i;
            const auto maximum = static_cast<unsigned>(std::min<std::size_t>(273, start + size - pos));
            const auto count = finder.matches(pos, maximum, matches);
            inserted = i + 1;
            unsigned longest = count ? matches[count - 1].length : 0;
            const auto& from = nodes[i]; const auto s = from.state, ps = m.pos_state(pos);
            auto relax = [&](Token token, unsigned cost) {
                auto& to = nodes[i + token.length];
                const auto total = from.cost + cost;
                if (total >= to.cost) return;
                to.cost = total; to.previous = i; to.token = token; to.reps = from.reps;
                if (token.kind == -1) to.state = literal_state(s);
                else if (token.kind < 4) {
                    to.state = token.length == 1 ? (s < 7 ? 9 : 11) : (s < 7 ? 8 : 11);
                    const auto d = to.reps[token.kind];
                    for (int j = token.kind; j > 0; --j) to.reps[j] = to.reps[j - 1];
                    to.reps[0] = d;
                } else { to.state = s < 7 ? 7 : 10; to.reps[3] = to.reps[2]; to.reps[2] = to.reps[1]; to.reps[1] = to.reps[0]; to.reps[0] = token.distance; }
            };
            auto* literal = m.literals(pos, pos ? raw[pos - 1] : 0);
            unsigned symbol = 1, literal_cost = price(m.is_match[s][ps], 0);
            unsigned mb = s >= 7 ? raw[pos - std::size_t(from.reps[0]) - 1] : 0;
            bool matched = s >= 7;
            for (unsigned bit = 8; bit--;) {
                const unsigned b = (raw[pos] >> bit) & 1;
                unsigned index = symbol;
                if (matched) { const auto expected = (mb >> 7) & 1; mb <<= 1; index += 0x100 + (expected << 8); matched = b == expected; }
                literal_cost += price(literal[index], b); symbol = (symbol << 1) | b;
            }
            relax({1, -1, 0}, literal_cost);
            const auto match_cost = price(m.is_match[s][ps], 1);
            const auto rep_cost = match_cost + price(m.is_rep[s], 1);
            for (int rep = 0; rep < 4; ++rep) {
                const auto distance = std::size_t(from.reps[rep]) + 1;
                if (distance > pos || distance > finder.window) continue;
                const auto len = finder.length(pos, pos - distance, maximum);
                longest = std::max(longest, len);
                unsigned cost = rep_cost + price(m.rep_g0[s], rep != 0);
                if (rep == 0) {
                    if (len) relax({1, 0, 0}, cost + price(m.rep_short[s][ps], 0));
                    cost += price(m.rep_short[s][ps], 1);
                } else { cost += price(m.rep_g1[s], rep != 1); if (rep > 1) cost += price(m.rep_g2[s], rep != 2); }
                for (unsigned n = 2; n <= len; ++n) relax({n, rep, 0}, cost + lengths[1][ps][n]);
            }
            unsigned last_length = 1;
            for (unsigned j = 0; j < count; ++j) {
                const auto [len, distance] = matches[j];
                const auto common = match_cost + price(m.is_rep[s], 0);
                std::array<unsigned, 4> distance_prices;
                for (unsigned category = 0; category < 4; ++category)
                    distance_prices[category] = distance_price(m, category + 2, distance);
                for (unsigned n = last_length + 1; n <= len; ++n)
                    relax({n, 4, distance}, common + lengths[0][ps][n] + distance_prices[std::min(n - 2, 3u)]);
                last_length = len;
            }
            if (longest == 273) { endpoint = i + 273; break; }
        }
        path.clear();
        for (auto i = endpoint; i != 0; i = nodes[i].previous) path.push_back(nodes[i].token);
        auto pos = base;
        for (auto i = path.rbegin(); i != path.rend(); ++i) { encode_token(r, m, raw, pos, *i); pos += i->length; }
        for (auto p = inserted; p < endpoint; ++p) finder.matches(base + p, 0, matches);
        base += endpoint;
    }
    return r.finish();
}
struct Record { std::uint64_t unpadded, raw; };
constexpr std::array<std::uint8_t, 6> magic{0xfd, '7', 'z', 'X', 'Z', 0};
} // namespace

Bytes decode(View input, const Limits& limits) {
    Reader in{input}; Bytes out; std::size_t block_count = 0;
    need(!input.empty());
    do {
        need(std::ranges::equal(in.take(6), magic));
        const auto flags = in.take(2);
        need(flags[0] == 0 && (flags[1] & 0xf0) == 0);
        const auto check_id = flags[1]; const auto check_bytes = check_size(check_id);
        need(le32(in.take(4)) == crc32(flags));
        std::vector<Record> records;
        while (in.pos < input.size() && input[in.pos] != 0) {
            need(block_count++ < limits.blocks);
            const auto start = in.pos;
            const auto header_size = (std::size_t(in.byte()) + 1) * 4;
            need(header_size >= 8);
            const auto header = input.subspan(start, std::min(header_size, input.size() - start));
            need(header.size() == header_size && le32(header.last(4)) == crc32(header.first(header_size - 4)));
            Reader h{header.subspan(1, header_size - 5)};
            const auto block_flags = h.byte();
            need((block_flags & 0x3c) == 0);
            std::uint64_t compressed = 0, raw_size = 0;
            if (block_flags & 0x40) compressed = h.vli();
            if (block_flags & 0x80) raw_size = h.vli();
            const unsigned filters = (block_flags & 3) + 1;
            unsigned delta_distance = 0;
            std::size_t dict = 0;
            for (unsigned f = 0; f < filters; ++f) {
                const auto id = h.vli(), size = h.vli();
                const auto props = h.take(size);
                if (f + 1 == filters) { need(id == 0x21 && size == 1); dict = dictionary(props[0]); }
                else { need(id == 3 && size == 1 && delta_distance == 0); delta_distance = unsigned(props[0]) + 1; }
            }
            while (h.pos < h.data.size()) need(h.byte() == 0);
            need(dict <= limits.dictionary_bytes);
            in.take(header_size - 1);
            const auto packed_start = in.pos, output_start = out.size();
            lzma2(in, out, dict, limits);
            const auto packed_size = in.pos - packed_start;
            need(!(block_flags & 0x40) || compressed == packed_size);
            need(!(block_flags & 0x80) || raw_size == out.size() - output_start);
            while ((in.pos - start) % 4) need(in.byte() == 0);
            if (delta_distance) for (std::size_t i = output_start + delta_distance; i < out.size(); ++i) out[i] = static_cast<std::uint8_t>(out[i] + out[i - delta_distance]);
            check(View(out).subspan(output_start), in.take(check_bytes), check_id);
            records.push_back({header_size + packed_size + check_bytes, out.size() - output_start});
        }
        const auto index_start = in.pos;
        need(in.byte() == 0 && in.vli() == records.size());
        for (const auto& rec : records) need(in.vli() == rec.unpadded && in.vli() == rec.raw);
        while ((in.pos - index_start) % 4) need(in.byte() == 0);
        const auto index_crc = crc32(input.subspan(index_start, in.pos - index_start));
        need(le32(in.take(4)) == index_crc);
        const auto index_size = in.pos - index_start;
        const auto footer = in.take(12);
        need(le32(footer) == crc32(footer.subspan(4, 6)) && std::uint64_t(le32(footer.subspan(4))) + 1 == index_size / 4);
        need(footer[8] == flags[0] && footer[9] == flags[1] && footer[10] == 'Y' && footer[11] == 'Z');
        std::size_t padding = 0;
        while (in.pos < input.size() && input[in.pos] == 0) { ++in.pos; ++padding; }
        need(padding % 4 == 0);
    } while (in.pos < input.size());
    return out;
}

Bytes encode(View input, const Options& options) {
    if (options.lc > 4 || options.lp > 4 || options.lc + options.lp > 4 || options.pb > 4 ||
        options.dictionary_bytes < 4096 || options.dictionary_bytes > 256u * 1024u * 1024u ||
        options.search_depth == 0 || input.size() >= std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("invalid native LZMA2 encoder options or input size");
    unsigned dict_prop = 0;
    const auto wanted = std::max<std::size_t>(4096, std::min(options.dictionary_bytes, input.size()));
    while (dictionary(dict_prop) < wanted) ++dict_prop;
    Model m;
    const auto property = (options.pb * 5 + options.lp) * 9 + options.lc;
    m.properties(property); m.reset();
    MatchFinder finder(input, dictionary(dict_prop), options.search_depth);
    Bytes out(magic.begin(), magic.end());
    out.push_back(0); out.push_back(4); append_crc32(out, 6);
    const auto block_start = out.size();
    out.insert(out.end(), {2, 0, 0x21, 1, static_cast<std::uint8_t>(dict_prop), 0, 0, 0});
    append_crc32(out, block_start);
    bool first = true, props_needed = true, state_needed = true;
    for (std::size_t pos = 0; pos < input.size();) {
        // Even all-literal range coding fits a 64 KiB packed chunk. Incompressible
        // input is stored using the standard LZMA2 uncompressed-chunk form.
        const auto size = std::min<std::size_t>(57344, input.size() - pos);
        if (state_needed) m.reset();
        auto packed = compress_chunk(input, pos, size, m, finder);
        if (packed.size() < size && packed.size() <= 65536) {
            unsigned control = first ? 0xe0 : (props_needed ? 0xc0 : (state_needed ? 0xa0 : 0x80));
            control |= static_cast<unsigned>((size - 1) >> 16);
            out.push_back(static_cast<std::uint8_t>(control));
            out.push_back(static_cast<std::uint8_t>((size - 1) >> 8)); out.push_back(static_cast<std::uint8_t>(size - 1));
            out.push_back(static_cast<std::uint8_t>((packed.size() - 1) >> 8)); out.push_back(static_cast<std::uint8_t>(packed.size() - 1));
            if (control >= 0xc0) out.push_back(static_cast<std::uint8_t>(property));
            out.insert(out.end(), packed.begin(), packed.end());
            props_needed = false; state_needed = false;
        } else {
            out.push_back(first ? 1 : 2);
            out.push_back(static_cast<std::uint8_t>((size - 1) >> 8)); out.push_back(static_cast<std::uint8_t>(size - 1));
            out.insert(out.end(), input.begin() + pos, input.begin() + pos + size);
            state_needed = true;
        }
        first = false; pos += size;
    }
    out.push_back(0);
    const auto unpadded = out.size() - block_start + 8;
    while ((out.size() - block_start) % 4) out.push_back(0);
    little(out, crc64(input), 8);
    const auto index_start = out.size();
    out.push_back(0); vli(out, 1); vli(out, unpadded); vli(out, input.size());
    while ((out.size() - index_start) % 4) out.push_back(0);
    append_crc32(out, index_start);
    const auto backward = (out.size() - index_start) / 4 - 1;
    Bytes footer; little(footer, backward, 4); footer.push_back(0); footer.push_back(4);
    little(out, crc32(footer), 4); out.insert(out.end(), footer.begin(), footer.end());
    out.push_back('Y'); out.push_back('Z');
    return out;
}

} // namespace halo::lzma
