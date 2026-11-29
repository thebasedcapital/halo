#include "halo_container_lane.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_cm2.hpp"
#include "halo_cm3.hpp"
#include "halo_checksum.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace halo::container_lane {
namespace {
using Bytes = std::vector<std::uint8_t>;
constexpr std::size_t kMaxOriginal = 256U * 1024U * 1024U;
constexpr std::size_t kMaxExpanded = 2 * kMaxOriginal;
constexpr std::size_t kBlock = 8U * 1024U * 1024U;
constexpr std::size_t kMaxStreams = 4096;
constexpr std::size_t kMaxRecipes = 16U * 1024U * 1024U;

[[noreturn]] void invalid() { throw std::runtime_error("invalid container replay payload"); }
std::uint32_t le(std::span<const std::uint8_t> s, std::size_t p, unsigned n) {
    if (p > s.size() || n > s.size() - p) invalid();
    std::uint32_t v = 0;
    for (unsigned i = 0; i < n; ++i) v |= std::uint32_t(s[p + i]) << (8 * i);
    return v;
}
bool magic(std::span<const std::uint8_t> s, std::size_t p, const char* m, std::size_t n) {
    return p <= s.size() && n <= s.size() - p && std::memcmp(s.data() + p, m, n) == 0;
}
void put(Bytes& b, std::size_t n) {
    do { b.push_back(static_cast<std::uint8_t>((n & 127) | (n >= 128 ? 128 : 0))); n >>= 7; } while (n);
}
std::size_t get(std::span<const std::uint8_t> b, std::size_t& p, std::size_t limit) {
    std::uint64_t n = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        if (p >= b.size()) invalid();
        const auto c = b[p++];
        if (shift == 63 && (c & 254)) invalid();
        n |= std::uint64_t(c & 127) << shift;
        if (!(c & 128)) { if (n > limit) invalid(); return static_cast<std::size_t>(n); }
    }
    invalid();
}
std::span<const std::uint8_t> take(std::span<const std::uint8_t> b, std::size_t& p, std::size_t n) {
    if (p > b.size() || n > b.size() - p) invalid();
    const auto s = b.subspan(p, n); p += n; return s;
}
std::uint32_t crc(std::span<const std::uint8_t> s) {
    return halo::crc32(s.data(), s.size());
}
std::uint32_t adler(std::span<const std::uint8_t> s) {
    return halo::adler32(s.data(), s.size());
}
bool zlib_header(std::span<const std::uint8_t> s) {
    return s.size() >= 2 && (s[0] & 15) == 8 && (s[0] >> 4) <= 7 &&
        ((unsigned(s[0]) * 256 + s[1]) % 31 == 0) && !(s[1] & 32);
}
std::optional<std::size_t> gzip_header(std::span<const std::uint8_t> s, std::size_t p) {
    const auto start = p;
    if (!magic(s, p, "\x1f\x8b\x08", 3) || s.size() - p < 10 || (s[p + 3] & 224)) return std::nullopt;
    const auto flags = s[p + 3]; p += 10;
    if (flags & 4) {
        if (s.size() - p < 2) return std::nullopt;
        const auto n = le(s, p, 2); p += 2;
        if (n > s.size() - p) return std::nullopt;
        p += n;
    }
    for (auto bit : {8, 16}) if (flags & bit) {
        while (p < s.size() && s[p]) ++p;
        if (p == s.size()) return std::nullopt;
        ++p;
    }
    if (flags & 2) {
        if (s.size() - p < 2 || (crc(s.subspan(start, p - start)) & 65535) != le(s, p, 2)) return std::nullopt;
        p += 2;
    }
    return p;
}
struct Stream {
    std::size_t offset = 0, compressed = 0;
    Bytes inflated, recipe;
};
} // namespace

bool candidate(std::span<const std::uint8_t> raw) {
    if (raw.size() > kMaxOriginal) return false;
    if (magic(raw, 0, "\x1f\x8b\x08", 3) || zlib_header(raw)) return true;
    for (std::size_t p = 0; p + 30 <= raw.size(); ++p)
        if (magic(raw, p, "PK\x03\x04", 4)) return true;
    return false;
}

std::optional<Bytes> factor(std::span<const std::uint8_t> raw, std::size_t max_inflated, Stats* stats) {
    if (stats) *stats = {};
    if (!candidate(raw)) return std::nullopt;
    max_inflated = std::min(max_inflated, kMaxOriginal);
    std::vector<Stream> streams;
    Stats counts;
    std::size_t work = 0, recipe_bytes = 0, attempts = 0;
    // A failed recipe remains literal. Native inflate still locates its endpoint,
    // so a later gzip member or descriptor-terminated ZIP stream can be selected.
    auto analyze = [&](std::size_t offset, std::size_t room) -> std::optional<Stream> {
        if (++attempts > kMaxStreams || work >= max_inflated) return std::nullopt;
        const auto budget = max_inflated - work;
        const auto recipe_budget = std::min<std::size_t>(4U * 1024U * 1024U, kMaxRecipes - recipe_bytes);
        auto a = deflate_replay::analyze(raw.subspan(offset, room), budget, recipe_budget);
        Stream s; s.offset = offset;
        if (a) {
            s.compressed = a->consumed; s.inflated = std::move(a->inflated); s.recipe = std::move(a->recipe);
        } else {
            auto i = deflate_replay::inflate(raw.subspan(offset, room), budget);
            if (!i) return std::nullopt;
            s.compressed = i->consumed; s.inflated = std::move(i->bytes);
        }
        work += s.inflated.size();
        if (!s.compressed || s.compressed > room) return std::nullopt;
        return s;
    };
    auto keep = [&](Stream&& s, bool valid) {
        if (!valid || s.recipe.empty()) { ++counts.opaque; return; }
        if (s.recipe.front() == 1) ++counts.parameter; else ++counts.structural;
        recipe_bytes += s.recipe.size(); streams.push_back(std::move(s));
    };
    try {
        if (magic(raw, 0, "\x1f\x8b\x08", 3)) {
            std::size_t p = 0;
            while (attempts < kMaxStreams && p < raw.size()) {
                const auto h = gzip_header(raw, p);
                if (!h) break;
                auto s = analyze(*h, raw.size() - *h);
                if (!s) { ++counts.opaque; break; }
                p = s->offset + s->compressed;
                if (raw.size() - p < 8) { ++counts.opaque; break; }
                const bool valid = le(raw, p, 4) == crc(s->inflated) && le(raw, p + 4, 4) == s->inflated.size();
                keep(std::move(*s), valid); p += 8;
            }
        } else if (zlib_header(raw)) {
            auto s = analyze(2, raw.size() - 2);
            if (s) {
                const auto p = s->offset + s->compressed;
                const bool valid = raw.size() - p >= 4 &&
                    ((std::uint32_t(raw[p]) << 24) | (std::uint32_t(raw[p + 1]) << 16) |
                     (std::uint32_t(raw[p + 2]) << 8) | raw[p + 3]) == adler(s->inflated);
                keep(std::move(*s), valid);
            } else ++counts.opaque;
        } else {
            // RFC1951 is self-terminating. Local-header discovery therefore also
            // handles bit-3 descriptors and ZIP64 without rewriting any central
            // directory, offsets, comments, extra fields, signatures or SFX stub.
            for (std::size_t p = 0; p + 30 <= raw.size() && attempts < kMaxStreams; ++p) {
                if (!magic(raw, p, "PK\x03\x04", 4)) continue;
                const auto flags = le(raw, p + 6, 2), method = le(raw, p + 8, 2);
                const auto n = le(raw, p + 26, 2) + le(raw, p + 28, 2);
                if (n > raw.size() - p - 30) continue;
                const auto start = p + 30 + n;
                const auto stored = le(raw, p + 18, 4);
                if (method != 8 || (flags & (1 | 64))) {
                    if (method == 8) ++counts.opaque;
                    if (!(flags & 8) && stored <= raw.size() - start) p = start + stored - 1;
                    continue;
                }
                const auto room = !(flags & 8) && stored != 0xffffffffU ?
                    std::min<std::size_t>(stored, raw.size() - start) : raw.size() - start;
                auto s = analyze(start, room);
                if (!s) { ++counts.opaque; if (room != raw.size() - start) p = start + room - 1; continue; }
                const bool valid = (flags & 8) || (le(raw, p + 14, 4) == crc(s->inflated) &&
                    (le(raw, p + 22, 4) == 0xffffffffU || le(raw, p + 22, 4) == s->inflated.size()) &&
                    (stored == 0xffffffffU || stored == s->compressed));
                p = start + s->compressed - 1;
                keep(std::move(*s), valid);
            }
        }
    } catch (const std::runtime_error&) { return std::nullopt; }
    if (stats) *stats = counts;
    if (streams.empty()) return std::nullopt;
    const auto varint_size = [](std::size_t n) {
        std::size_t size = 1;
        while (n >= 128) { n >>= 7; ++size; }
        return size;
    };
    std::size_t removed = 0, expanded_size = 4 + varint_size(raw.size()) + varint_size(streams.size());
    for (const auto& s : streams) {
        removed += s.compressed;
        expanded_size += varint_size(s.offset) + varint_size(s.compressed) +
            varint_size(s.inflated.size()) + varint_size(s.recipe.size()) + s.recipe.size() + s.inflated.size();
    }
    expanded_size += varint_size(raw.size() - removed) + raw.size() - removed;
    if (expanded_size > kMaxExpanded) return std::nullopt;
    Bytes out; out.reserve(expanded_size);
    out.insert(out.end(), {'H','C','T','1'});
    put(out, raw.size()); put(out, streams.size());
    for (const auto& s : streams) {
        put(out, s.offset); put(out, s.compressed); put(out, s.inflated.size()); put(out, s.recipe.size());
        out.insert(out.end(), s.recipe.begin(), s.recipe.end());
    }
    put(out, raw.size() - removed);
    std::size_t cursor = 0;
    for (const auto& s : streams) {
        out.insert(out.end(), raw.begin() + cursor, raw.begin() + s.offset); cursor = s.offset + s.compressed;
    }
    out.insert(out.end(), raw.begin() + cursor, raw.end());
    for (const auto& s : streams) out.insert(out.end(), s.inflated.begin(), s.inflated.end());
    return out;
}

Bytes replay(std::span<const std::uint8_t> transformed) {
    if (!magic(transformed, 0, "HCT1", 4) || transformed.size() > kMaxExpanded) invalid();
    std::size_t p = 4;
    const auto original = get(transformed, p, kMaxOriginal), count = get(transformed, p, kMaxStreams);
    if (!count) invalid();
    struct Record { std::size_t offset, compressed, inflated; std::span<const std::uint8_t> recipe; };
    std::vector<Record> records;
    records.reserve(count);
    std::size_t previous = 0, removed = 0, inflated_total = 0, recipes = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto offset = get(transformed, p, original), compressed = get(transformed, p, original);
        const auto inflated = get(transformed, p, kMaxOriginal - inflated_total);
        const auto n = get(transformed, p, kMaxRecipes - recipes);
        if (offset < previous || compressed == 0 || compressed > original - offset || n == 0) invalid();
        records.push_back({offset, compressed, inflated, take(transformed, p, n)});
        previous = offset + compressed; removed += compressed; inflated_total += inflated; recipes += n;
    }
    const auto skeleton_size = get(transformed, p, original);
    if (skeleton_size != original - removed) invalid();
    const auto skeleton = take(transformed, p, skeleton_size);
    if (transformed.size() - p != inflated_total) invalid();
    Bytes out; out.reserve(original);
    std::size_t sp = 0;
    for (const auto& r : records) {
        const auto n = r.offset - out.size();
        const auto literal = take(skeleton, sp, n);
        out.insert(out.end(), literal.begin(), literal.end());
        const auto rebuilt = deflate_replay::reconstruct(take(transformed, p, r.inflated), r.recipe, r.compressed);
        if (rebuilt.size() != r.compressed) invalid();
        out.insert(out.end(), rebuilt.begin(), rebuilt.end());
    }
    const auto last = take(skeleton, sp, skeleton.size() - sp);
    out.insert(out.end(), last.begin(), last.end());
    if (out.size() != original) invalid();
    return out;
}

std::optional<Bytes> encode(std::span<const std::uint8_t> raw, std::size_t max_inflated, Stats* stats, bool try_prior) {
    auto expanded = factor(raw, max_inflated, stats);
    if (!expanded) return std::nullopt;
    Bytes out{'H','C','L','1'};
    put(out, expanded->size()); put(out, (expanded->size() + kBlock - 1) / kBlock);
    for (std::size_t p = 0; p < expanded->size(); p += kBlock) {
        const auto bytes = std::span(*expanded).subspan(p, std::min(kBlock, expanded->size() - p));
        auto coded = cm3::encode(bytes);
        std::uint8_t tag = 2;
        if (try_prior) {
            auto prior = cm3::encode_prior(bytes);
            if (prior.size() < coded.size()) { coded = std::move(prior); tag = 3; }
        }
        const bool compressed = coded.size() < bytes.size();
        out.push_back(compressed ? tag : 0); put(out, bytes.size()); put(out, compressed ? coded.size() : bytes.size());
        if (compressed) out.insert(out.end(), coded.begin(), coded.end()); else out.insert(out.end(), bytes.begin(), bytes.end());
    }
    return out;
}

Bytes decode(std::span<const std::uint8_t> payload) {
    if (!magic(payload, 0, "HCL1", 4)) invalid();
    std::size_t p = 4;
    const auto total = get(payload, p, kMaxExpanded), count = get(payload, p, kMaxExpanded / kBlock);
    if (!total || count != (total + kBlock - 1) / kBlock) invalid();
    Bytes expanded; expanded.reserve(total);
    for (std::size_t i = 0; i < count; ++i) {
        const auto tag = take(payload, p, 1).front();
        const auto raw_size = get(payload, p, kBlock), coded_size = get(payload, p, kBlock);
        if (raw_size != std::min(kBlock, total - expanded.size())) invalid();
        const auto coded = take(payload, p, coded_size);
        if (tag == 0) {
            if (coded.size() != raw_size) invalid();
            expanded.insert(expanded.end(), coded.begin(), coded.end());
        } else if (tag >= 1 && tag <= 3) {
            // Validate embedded size before allocating or running any predictor.
            if (!magic(coded, 0, tag == 1 ? "HCM2" : tag == 2 ? "HCM3" : "HBP3", 4)) invalid();
            std::size_t hp = 4;
            if (get(coded, hp, kBlock) != raw_size) invalid();
            const auto decoded = tag == 1 ? cm2::decode(coded) : tag == 2 ? cm3::decode(coded) : cm3::decode_prior(coded);
            if (decoded.size() != raw_size) invalid();
            expanded.insert(expanded.end(), decoded.begin(), decoded.end());
        } else invalid();
    }
    if (p != payload.size() || expanded.size() != total) invalid();
    return replay(expanded);
}
} // namespace halo::container_lane
