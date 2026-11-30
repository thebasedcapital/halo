#include "halo_bio_common.hpp"

#include "halo_checksum.hpp"
#include "halo_deflate_replay.hpp"
#include "halo_lzma.hpp"
#include "halo_zstd.hpp"

#include <array>
#include <charconv>
#include <cstring>
#include <stdexcept>

namespace halo::bio_common {

[[noreturn]] void fail(const char* codec_tag, const char* msg) {
    throw std::runtime_error(std::string(codec_tag ? codec_tag : "BIO") + ": " + msg);
}

std::uint16_t rd_u16le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8U);
}

std::uint32_t rd_u32le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}

std::int32_t rd_i32le(const std::uint8_t* p) noexcept {
    return static_cast<std::int32_t>(rd_u32le(p));
}

std::uint64_t rd_u64le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint64_t>(rd_u32le(p)) | (static_cast<std::uint64_t>(rd_u32le(p + 4)) << 32U);
}

void put_u8(Bytes& out, std::uint8_t v) { out.push_back(v); }

void put_u16le(Bytes& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

void put_u32le(Bytes& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

void put_u64le(Bytes& out, std::uint64_t v) {
    put_u32le(out, static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
    put_u32le(out, static_cast<std::uint32_t>(v >> 32U));
}

void put_varint(Bytes& out, std::uint64_t v) {
    do {
        const std::uint8_t low = static_cast<std::uint8_t>(v & 0x7FU);
        v >>= 7U;
        out.push_back(static_cast<std::uint8_t>(low | (v ? 0x80U : 0U)));
    } while (v != 0U);
}

void BioWriter::magic4(std::string_view m) {
    need(m.size() == 4U, "BIO", "magic must be 4 bytes");
    buf.insert(buf.end(), m.begin(), m.end());
}

void BioWriter::bytes(View v) { buf.insert(buf.end(), v.begin(), v.end()); }
void BioWriter::str(std::string_view s) { buf.insert(buf.end(), s.begin(), s.end()); }

void BioWriter::span_prefixed(View v) {
    varint(v.size());
    bytes(v);
}

void BioWriter::str_prefixed(std::string_view s) {
    varint(s.size());
    str(s);
}

std::uint8_t BioReader::u8() {
    need(pos < data.size(), tag, "truncated u8");
    return data[pos++];
}

std::uint16_t BioReader::u16le() {
    const View s = take(2U);
    return rd_u16le(s.data());
}

std::uint32_t BioReader::u32le() {
    const View s = take(4U);
    return rd_u32le(s.data());
}

std::int32_t BioReader::i32le() {
    return static_cast<std::int32_t>(u32le());
}

std::uint64_t BioReader::u64le() {
    const View s = take(8U);
    return rd_u64le(s.data());
}

std::uint64_t BioReader::varint(std::uint64_t limit) {
    std::uint64_t v = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        const std::uint8_t b = u8();
        if (shift == 63 && (b & 0xFEU)) fail(tag, "varint overflow");
        v |= static_cast<std::uint64_t>(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            need(v <= limit, tag, "varint exceeds bound");
            return v;
        }
    }
    fail(tag, "unterminated varint");
}

std::int64_t BioReader::svarint() { return zigzag_dec(varint()); }

View BioReader::take(std::size_t n) {
    need(n <= data.size() - pos, tag, "truncated span");
    const View s = data.subspan(pos, n);
    pos += n;
    return s;
}

View BioReader::take_prefixed(std::size_t max_len) {
    const std::size_t n = static_cast<std::size_t>(varint(max_len));
    return take(n);
}

std::string BioReader::take_str(std::size_t max_len) {
    const View v = take_prefixed(max_len);
    return std::string(reinterpret_cast<const char*>(v.data()), v.size());
}

void BioReader::skip(std::size_t n) { (void)take(n); }

void BioReader::finish(const char* msg) const { need(pos == data.size(), tag, msg); }

void BitPacker::push(bool b) {
    if (b) cur |= static_cast<std::uint8_t>(1U << bit);
    if (++bit == 8U) {
        bytes.push_back(cur);
        cur = 0;
        bit = 0;
    }
}

void BitPacker::flush() {
    if (bit > 0U) {
        bytes.push_back(cur);
        cur = 0;
        bit = 0;
    }
}

bool BitUnpacker::next() {
    need(idx < bytes.size(), tag, "truncated bitset");
    const bool v = ((bytes[idx] >> bit) & 1U) != 0U;
    if (++bit == 8U) {
        bit = 0;
        ++idx;
    }
    return v;
}

std::uint32_t StringDict::intern(std::string_view sv) {
    std::string key(sv);
    const auto it = map.find(key);
    if (it != map.end()) return it->second;
    const std::uint32_t id = static_cast<std::uint32_t>(items.size());
    map.emplace(key, id);
    items.push_back(std::move(key));
    return id;
}

Bytes StringDict::serialize() const {
    Bytes out;
    put_varint(out, items.size());
    for (const auto& s : items) {
        put_varint(out, s.size());
        out.insert(out.end(), s.begin(), s.end());
    }
    return out;
}

std::vector<std::string> deserialize_dict(View blob, std::size_t max_entries, const char* tag) {
    BioReader r(blob, 0, tag);
    const std::size_t n = static_cast<std::size_t>(r.varint(max_entries));
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back(r.take_str(16U * 1024U * 1024U));
    }
    r.finish("trailing bytes in dict");
    return out;
}

bool next_line(View data, std::size_t& pos, LineSpan& out) noexcept {
    if (pos >= data.size()) return false;
    const std::size_t start = pos;
    const void* nl = std::memchr(data.data() + pos, '\n', data.size() - pos);
    if (!nl) {
        out = {start, data.size() - start, 2U};
        pos = data.size();
        return true;
    }
    const std::size_t nl_pos = static_cast<std::size_t>(static_cast<const std::uint8_t*>(nl) - data.data());
    if (nl_pos > start && data[nl_pos - 1U] == '\r') {
        out = {start, nl_pos - 1U - start, 1U};
    } else {
        out = {start, nl_pos - start, 0U};
    }
    pos = nl_pos + 1U;
    return true;
}

void append_eol(Bytes& out, std::uint8_t eol) {
    if (eol == 0U) {
        out.push_back('\n');
    } else if (eol == 1U) {
        out.push_back('\r');
        out.push_back('\n');
    }
}

std::string_view sv_of(View data, std::size_t off, std::size_t len) noexcept {
    return std::string_view(reinterpret_cast<const char*>(data.data() + off), len);
}

std::vector<std::string_view> split_tabs(std::string_view line) {
    std::vector<std::string_view> out;
    out.reserve(16U);
    std::size_t pos = 0;
    while (true) {
        const std::size_t tab = line.find('\t', pos);
        if (tab == std::string_view::npos) {
            out.push_back(line.substr(pos));
            break;
        }
        out.push_back(line.substr(pos, tab - pos));
        pos = tab + 1U;
    }
    return out;
}

bool parse_u64_strict(std::string_view s, std::uint64_t& out, std::size_t max_digits) noexcept {
    if (s.empty() || s.size() > max_digits) return false;
    if (s.size() > 1U && s[0] == '0') return false;
    std::uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

bool parse_i64_strict(std::string_view s, std::int64_t& out) noexcept {
    if (s.empty() || s.size() > 20U) return false;
    std::size_t start = 0;
    if (s[0] == '-') {
        if (s.size() == 1U) return false;
        if (s[1] == '0') return false;  // reject "-0" or "-01"
        start = 1U;
    } else if (s.size() > 1U && s[0] == '0') {
        return false;
    }
    for (std::size_t i = start; i < s.size(); ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
    }
    std::int64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = v;
    return true;
}

void append_u64_ascii(Bytes& out, std::uint64_t v) {
    char buf[32];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.insert(out.end(), buf, ptr);
}

void append_i64_ascii(Bytes& out, std::int64_t v) {
    char buf[32];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec == std::errc{}) out.insert(out.end(), buf, ptr);
}

bool parse_fixed_decimal_strict(std::string_view s, unsigned scale_digits, std::int64_t& out) noexcept {
    if (s.empty() || scale_digits == 0U || scale_digits > 6U) return false;
    bool neg = false;
    std::size_t pos = 0;
    if (s[0] == '-') {
        neg = true;
        pos = 1U;
        if (pos >= s.size()) return false;
    }
    const std::size_t dot = s.find('.', pos);
    if (dot == std::string_view::npos || dot == pos) return false;
    const std::size_t frac_len = s.size() - (dot + 1U);
    if (frac_len != scale_digits) return false;
    const std::string_view int_part = s.substr(pos, dot - pos);
    if (int_part.size() > 1U && int_part[0] == '0') return false;
    if (int_part.size() > 11U) return false;
    std::int64_t ip = 0;
    for (char c : int_part) {
        if (c < '0' || c > '9') return false;
        ip = ip * 10 + (c - '0');
    }
    std::int64_t fp = 0;
    std::int64_t mult = 1;
    for (std::size_t i = dot + 1U; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        fp = fp * 10 + (c - '0');
        mult *= 10;
    }
    const std::int64_t mag = ip * mult + fp;
    if (neg && mag == 0) return false;  // reject "-0.000" so formatting stays strictly bijective
    out = neg ? -mag : mag;
    return true;
}

void append_fixed_decimal(Bytes& out, std::int64_t val, unsigned scale_digits) {
    static constexpr std::array<std::int64_t, 7> kPow10 = {1, 10, 100, 1000, 10000, 100000, 1000000};
    const std::int64_t mult = kPow10[std::min<unsigned>(scale_digits, 6U)];
    std::uint64_t mag = 0;
    if (val < 0) {
        out.push_back('-');
        mag = static_cast<std::uint64_t>(-val);
    } else {
        mag = static_cast<std::uint64_t>(val);
    }
    const std::uint64_t ip = mag / static_cast<std::uint64_t>(mult);
    std::uint64_t fp = mag % static_cast<std::uint64_t>(mult);
    append_u64_ascii(out, ip);
    out.push_back('.');
    char fbuf[8];
    for (unsigned d = scale_digits; d-- > 0;) {
        fbuf[d] = static_cast<char>('0' + (fp % 10U));
        fp /= 10U;
    }
    out.insert(out.end(), fbuf, fbuf + scale_digits);
}

bool chrom_matches(std::string_view a, std::string_view b) noexcept {
    if (a == b) return true;
    if (a.size() > 3U && a.substr(0, 3) == "chr" && a.substr(3) == b) return true;
    if (b.size() > 3U && b.substr(0, 3) == "chr" && b.substr(3) == a) return true;
    return false;
}

bool parse_region(std::string_view spec, std::string& key, std::uint64_t& start, std::uint64_t& end) {
    key.clear();
    start = 0;
    end = 0;
    if (spec.empty()) return false;
    const std::size_t colon = spec.find(':');
    if (colon == std::string_view::npos) {
        key = std::string(spec);
        return !key.empty();
    }
    key = std::string(spec.substr(0, colon));
    if (key.empty()) return false;
    const std::string_view rest = spec.substr(colon + 1U);
    if (rest.empty()) return false;
    const std::size_t dash = rest.find('-');
    auto parse_pos = [](std::string_view sv, std::uint64_t& out) -> bool {
        if (sv.empty() || sv.size() > 20U) return false;
        std::uint64_t v = 0;
        for (char c : sv) {
            if (c == ',') continue;
            if (c < '0' || c > '9') return false;
            if (v > (std::numeric_limits<std::uint64_t>::max() - 9U) / 10U) return false;
            v = v * 10U + static_cast<std::uint64_t>(c - '0');
        }
        out = v;
        return v > 0U;
    };
    if (dash == std::string_view::npos) {
        if (!parse_pos(rest, start)) return false;
        end = start;
        return true;
    }
    const std::string_view left = rest.substr(0, dash);
    const std::string_view right = rest.substr(dash + 1U);
    if (!left.empty() && !parse_pos(left, start)) return false;
    if (!right.empty() && !parse_pos(right, end)) return false;
    if (start > 0U && end > 0U && start > end) return false;
    return start > 0U || end > 0U;
}

// 4-way interleaved 12-bit order-0 static byte rANS (integer-only)
namespace {

constexpr std::uint32_t kRansScaleBits = 12U;
constexpr std::uint32_t kRansScale = 1U << kRansScaleBits;  // 4096
constexpr std::uint32_t kRansL = 1U << 16U;

void normalize_freq_12bit(const std::array<std::uint64_t, 256>& counts, std::uint64_t total,
                          std::array<std::uint16_t, 256>& freqs) noexcept {
    freqs.fill(0U);
    if (total == 0U) return;
    std::uint32_t sum = 0;
    std::uint32_t max_sym = 0;
    std::uint64_t max_cnt = 0;
    for (std::uint32_t s = 0; s < 256U; ++s) {
        if (counts[s] == 0U) continue;
        if (counts[s] > max_cnt) {
            max_cnt = counts[s];
            max_sym = s;
        }
        std::uint32_t f = static_cast<std::uint32_t>((counts[s] * kRansScale) / total);
        if (f == 0U) f = 1U;
        freqs[s] = static_cast<std::uint16_t>(f);
        sum += f;
    }
    while (sum < kRansScale) {
        ++freqs[max_sym];
        ++sum;
    }
    while (sum > kRansScale) {
        std::uint32_t pick = max_sym;
        std::uint16_t best = 0;
        for (std::uint32_t s = 0; s < 256U; ++s) {
            if (freqs[s] > 1U && freqs[s] > best) {
                best = freqs[s];
                pick = s;
            }
        }
        if (freqs[pick] <= 1U) break;
        --freqs[pick];
        --sum;
    }
}

}  // namespace

Bytes rans4_encode_bytes(View raw) {
    Bytes out;
    if (raw.empty()) return out;
    std::array<std::uint64_t, 256> counts{};
    for (std::uint8_t b : raw) ++counts[b];
    std::array<std::uint16_t, 256> freqs{};
    normalize_freq_12bit(counts, raw.size(), freqs);

    std::array<std::uint16_t, 257> cdf{};
    for (std::uint32_t s = 0; s < 256U; ++s) cdf[s + 1U] = static_cast<std::uint16_t>(cdf[s] + freqs[s]);

    // Header: active_count (varint), pairs (sym u8, freq varint)
    std::uint32_t active = 0;
    for (std::uint32_t s = 0; s < 256U; ++s) {
        if (freqs[s] != 0U) ++active;
    }
    if (active <= 1U) return {};  // constant lane: zstd/RLE handles trivially; avoids f==4096 degenerate case
    put_varint(out, active);
    for (std::uint32_t s = 0; s < 256U; ++s) {
        if (freqs[s] != 0U) {
            out.push_back(static_cast<std::uint8_t>(s));
            put_varint(out, freqs[s]);
        }
    }

    // 4-way interleaved rANS backward pass (use uint64_t x_max to prevent 2^20 * 2^12 u32 wrap!)
    std::array<std::uint32_t, 4> st = {kRansL, kRansL, kRansL, kRansL};
    std::vector<std::uint16_t> words;
    words.reserve(raw.size() / 2U + 16U);
    for (std::size_t i = raw.size(); i-- > 0;) {
        const std::size_t lane = i & 3U;
        const std::uint8_t sym = raw[i];
        const std::uint32_t f = freqs[sym];
        const std::uint32_t lo = cdf[sym];
        const std::uint64_t x_max = (static_cast<std::uint64_t>(kRansL >> kRansScaleBits) << 16U) * f;
        while (static_cast<std::uint64_t>(st[lane]) >= x_max) {
            words.push_back(static_cast<std::uint16_t>(st[lane] & 0xFFFFU));
            st[lane] >>= 16U;
        }
        st[lane] = ((st[lane] / f) << kRansScaleBits) + (st[lane] % f) + lo;
    }
    for (std::size_t lane = 0; lane < 4U; ++lane) put_u32le(out, st[lane]);
    put_varint(out, words.size());
    for (std::size_t i = words.size(); i-- > 0;) put_u16le(out, words[i]);
    return out;
}

Bytes rans4_decode_bytes(View payload, std::size_t raw_len, const char* tag) {
    Bytes out(raw_len);
    if (raw_len == 0U) return out;
    BioReader r(payload, 0, tag);
    const std::size_t active = static_cast<std::size_t>(r.varint(256U));
    std::array<std::uint16_t, 256> freqs{};
    std::uint32_t sum = 0;
    for (std::size_t i = 0; i < active; ++i) {
        const std::uint8_t s = r.u8();
        const std::uint16_t f = static_cast<std::uint16_t>(r.varint(kRansScale));
        need(f > 0U && freqs[s] == 0U, tag, "invalid rANS frequency table");
        freqs[s] = f;
        sum += f;
    }
    need(sum == kRansScale, tag, "rANS frequency sum != 4096");

    std::array<std::uint16_t, 257> cdf{};
    std::array<std::uint8_t, kRansScale> slot_to_sym{};
    for (std::uint32_t s = 0; s < 256U; ++s) {
        cdf[s + 1U] = static_cast<std::uint16_t>(cdf[s] + freqs[s]);
        for (std::uint32_t k = cdf[s]; k < cdf[s + 1U]; ++k) {
            slot_to_sym[k] = static_cast<std::uint8_t>(s);
        }
    }

    std::array<std::uint32_t, 4> st{};
    for (std::size_t lane = 0; lane < 4U; ++lane) st[lane] = r.u32le();
    const std::size_t nwords = static_cast<std::size_t>(r.varint(raw_len + 65536U));
    const View wbytes = r.take(nwords * 2U);
    r.finish("trailing bytes in rANS4 stream");

    std::size_t wpos = 0;
    for (std::size_t i = 0; i < raw_len; ++i) {
        const std::size_t lane = i & 3U;
        const std::uint32_t slot = st[lane] & (kRansScale - 1U);
        const std::uint8_t sym = slot_to_sym[slot];
        out[i] = sym;
        st[lane] = freqs[sym] * (st[lane] >> kRansScaleBits) + (slot - cdf[sym]);
        while (st[lane] < kRansL && wpos < nwords) {
            const std::uint16_t w = rd_u16le(wbytes.data() + wpos * 2U);
            ++wpos;
            st[lane] = (st[lane] << 16U) | w;
        }
    }
    return out;
}

LaneCompressOptions vcf_lane_opts(bool try_lzma) noexcept {
    LaneCompressOptions o{};
    o.header_style = BlobHeaderStyle::OmitCompLenWhenRaw;
    o.zstd_fast_threshold = 16U * 1024U;
    o.zstd_med_threshold = 2U * 1024U * 1024U;
    o.try_lzma = try_lzma;
    o.lzma_min_bytes = 4096U;
    o.lzma_max_bytes = 16ULL * 1024ULL * 1024ULL;
    o.lzma_max_dict = 8U * 1024U * 1024U;
    o.lzma_search_depth = 32U;
    o.lzma_min_gain = 0U;
    o.try_rans4 = false;
    o.catch_exceptions = false;
    return o;
}

LaneCompressOptions bed_lane_opts(bool try_lzma) noexcept {
    LaneCompressOptions o{};
    o.header_style = BlobHeaderStyle::AlwaysWriteCompLen;
    o.zstd_fast_threshold = 16U * 1024U;
    o.zstd_med_threshold = 2U * 1024U * 1024U;
    o.try_lzma = try_lzma;
    o.lzma_min_bytes = 1024U;
    o.lzma_max_bytes = 16ULL * 1024ULL * 1024ULL;
    o.lzma_max_dict = 8U * 1024U * 1024U;
    o.lzma_search_depth = 32U;
    o.lzma_min_gain = 16U;
    o.try_rans4 = false;
    o.catch_exceptions = true;
    return o;
}

LaneCompressOptions bam_lane_opts(bool try_lzma) noexcept {
    LaneCompressOptions o{};
    o.header_style = BlobHeaderStyle::AlwaysWriteCompLen;
    o.zstd_fast_threshold = 16U * 1024U;
    o.zstd_med_threshold = 64U * 1024U;
    o.try_lzma = try_lzma;
    o.lzma_min_bytes = 1024U;
    o.lzma_max_bytes = 4ULL * 1024ULL * 1024ULL;
    o.lzma_max_dict = 4U * 1024U * 1024U;
    o.lzma_search_depth = 16U;
    o.lzma_min_gain = 16U;
    o.try_rans4 = false;
    o.catch_exceptions = true;
    return o;
}

LaneCompressOptions modern_lane_opts(bool try_lzma, bool try_rans4) noexcept {
    LaneCompressOptions o{};
    o.header_style = BlobHeaderStyle::AlwaysWriteCompLen;
    o.zstd_fast_threshold = 16U * 1024U;
    o.zstd_med_threshold = 512U * 1024U;
    o.try_lzma = try_lzma;
    o.lzma_min_bytes = 1024U;
    o.lzma_max_bytes = 8ULL * 1024ULL * 1024ULL;
    o.lzma_max_dict = 4U * 1024U * 1024U;
    o.lzma_search_depth = 24U;
    o.lzma_min_gain = 16U;
    o.try_rans4 = try_rans4;
    o.catch_exceptions = true;
    return o;
}

void compress_lane(Bytes& out, View raw, const LaneCompressOptions& opts) {
    if (raw.empty()) {
        put_u8(out, 0U);
        put_varint(out, 0U);
        if (opts.header_style == BlobHeaderStyle::AlwaysWriteCompLen) put_varint(out, 0U);
        return;
    }

    halo::zstd::EncodeOptions zopts{};
    if (raw.size() <= opts.zstd_fast_threshold) zopts.level = 19;
    else if (raw.size() <= opts.zstd_med_threshold) zopts.level = 9;
    else zopts.level = 3;

    Bytes best;
    std::uint8_t best_tag = 0U;
    std::size_t best_size = raw.size();

    auto try_zstd = [&]() {
        Bytes z = halo::zstd::compress(raw, zopts);
        if (!z.empty() && z.size() < best_size) {
            best = std::move(z);
            best_tag = 1U;
            best_size = best.size();
        }
    };
    if (opts.catch_exceptions) {
        try { try_zstd(); } catch (...) {}
    } else {
        try_zstd();
    }

    if (opts.try_lzma && raw.size() >= opts.lzma_min_bytes && raw.size() <= opts.lzma_max_bytes) {
        auto try_l = [&]() {
            halo::lzma::Options lopts{};
            lopts.dictionary_bytes = std::min<std::size_t>(
                opts.lzma_max_dict, std::max<std::size_t>(65536U, raw.size()));
            lopts.search_depth = opts.lzma_search_depth;
            Bytes l = halo::lzma::encode(raw, lopts);
            if (!l.empty() && l.size() + opts.lzma_min_gain < best_size) {
                best = std::move(l);
                best_tag = 2U;
                best_size = best.size();
            }
        };
        if (opts.catch_exceptions) {
            try { try_l(); } catch (...) {}
        } else {
            try_l();
        }
    }

    if (opts.try_rans4 && raw.size() >= 128U) {
        auto try_r = [&]() {
            Bytes r = rans4_encode_bytes(raw);
            if (!r.empty() && r.size() + 8U < best_size) {
                best = std::move(r);
                best_tag = 3U;
                best_size = best.size();
            }
        };
        if (opts.catch_exceptions) {
            try { try_r(); } catch (...) {}
        } else {
            try_r();
        }
    }

    if (best_tag != 0U) {
        put_u8(out, best_tag);
        put_varint(out, raw.size());
        put_varint(out, best.size());
        out.insert(out.end(), best.begin(), best.end());
    } else {
        put_u8(out, 0U);
        put_varint(out, raw.size());
        if (opts.header_style == BlobHeaderStyle::AlwaysWriteCompLen) put_varint(out, raw.size());
        out.insert(out.end(), raw.begin(), raw.end());
    }
}

Bytes decompress_lane(BioReader& r, std::size_t max_raw, BlobHeaderStyle style) {
    const std::uint8_t tag = r.u8();
    const std::size_t raw_len = static_cast<std::size_t>(r.varint(max_raw));
    if (style == BlobHeaderStyle::OmitCompLenWhenRaw) {
        if (raw_len == 0U) return {};
        if (tag == 0U) {
            const View raw = r.take(raw_len);
            return Bytes(raw.begin(), raw.end());
        }
    }
    const std::size_t comp_len = static_cast<std::size_t>(r.varint(max_raw + 65536U));
    const View comp = r.take(comp_len);
    if (tag == 0U) {
        need(comp_len == raw_len, r.tag, "raw blob length mismatch");
        return Bytes(comp.begin(), comp.end());
    }
    if (tag == 1U) {
        Bytes dec = halo::zstd::decompress(comp);
        need(dec.size() == raw_len, r.tag, "zstd blob length mismatch");
        return dec;
    }
    if (tag == 2U) {
        halo::lzma::Limits lim{};
        lim.output_bytes = raw_len;
        lim.dictionary_bytes = 64U * 1024U * 1024U;
        Bytes dec = halo::lzma::decode(comp, lim);
        need(dec.size() == raw_len, r.tag, "lzma blob length mismatch");
        return dec;
    }
    if (tag == 3U) {
        return rans4_decode_bytes(comp, raw_len, r.tag);
    }
    fail(r.tag, "unknown blob compression tag");
}

std::optional<std::size_t> parse_gzip_header(View data, std::size_t off, bool verify_hcrc) noexcept {
    if (data.size() < off + 18U) return std::nullopt;
    if (data[off] != 0x1FU || data[off + 1U] != 0x8BU || data[off + 2U] != 0x08U) return std::nullopt;
    const std::uint8_t flg = data[off + 3U];
    if ((flg & 0xE0U) != 0U) return std::nullopt;
    std::size_t p = off + 10U;
    if (flg & 0x04U) {
        if (data.size() < p + 2U) return std::nullopt;
        const std::uint16_t xlen = rd_u16le(data.data() + p);
        p += 2U;
        if (data.size() < p + xlen) return std::nullopt;
        p += xlen;
    }
    if (flg & 0x08U) {
        while (p < data.size() && data[p] != 0U) ++p;
        if (p >= data.size()) return std::nullopt;
        ++p;
    }
    if (flg & 0x10U) {
        while (p < data.size() && data[p] != 0U) ++p;
        if (p >= data.size()) return std::nullopt;
        ++p;
    }
    if (flg & 0x02U) {
        if (data.size() < p + 2U) return std::nullopt;
        if (verify_hcrc) {
            const std::uint16_t expect = static_cast<std::uint16_t>(
                halo::crc32(data.data() + off, p - off) & 0xFFFFU);
            if (rd_u16le(data.data() + p) != expect) return std::nullopt;
        }
        p += 2U;
    }
    if (data.size() < p + 8U) return std::nullopt;
    return p;
}

Bytes peek_gzip_prefix(View raw, std::size_t max_bytes, std::size_t max_members,
                       bool stop_on_empty_after_first) noexcept {
    Bytes out;
    if (raw.size() < 18U || raw[0] != 0x1FU || raw[1] != 0x8BU || raw[2] != 0x08U) return out;
    std::size_t off = 0;
    std::size_t members = 0;
    while (off < raw.size() && out.size() < max_bytes && members < max_members) {
        const auto h = parse_gzip_header(raw, off, false);
        if (!h || *h + 8U > raw.size()) break;
        const std::size_t need_bytes = max_bytes - out.size();
        const auto inf = halo::deflate_replay::inflate_prefix(
            raw.subspan(*h, raw.size() - *h - 8U), need_bytes);
        if (!inf) break;
        if (inf->bytes.empty()) {
            if (stop_on_empty_after_first && members > 0U) break;
            if (members == 0U) return {};
            break;
        }
        const std::size_t take = std::min<std::size_t>(inf->bytes.size(), need_bytes);
        out.insert(out.end(), inf->bytes.begin(), inf->bytes.begin() + static_cast<std::ptrdiff_t>(take));
        if (out.size() >= max_bytes) break;
        const std::size_t tr = *h + inf->consumed;
        if (tr + 8U > raw.size()) break;
        off = tr + 8U;
        ++members;
    }
    return out;
}

std::vector<BgzfMemberSpan> scan_bgzf_members(View raw, std::size_t max_members) noexcept {
    std::vector<BgzfMemberSpan> out;
    std::size_t off = 0;
    while (off < raw.size()) {
        if (off + 18U > raw.size()) return {};
        if (raw[off] != 0x1FU || raw[off + 1U] != 0x8BU || raw[off + 2U] != 0x08U) return {};
        const std::uint8_t flg = raw[off + 3U];
        if ((flg & 0x04U) == 0U || (flg & 0xFAU) != 0U) return {};
        const std::uint16_t xlen = rd_u16le(raw.data() + off + 10U);
        if (off + 12U + xlen + 8U > raw.size()) return {};
        std::size_t p = off + 12U;
        const std::size_t xend = p + xlen;
        bool found_bc = false;
        std::uint16_t bsize = 0;
        while (p + 4U <= xend) {
            const std::uint8_t si1 = raw[p];
            const std::uint8_t si2 = raw[p + 1U];
            const std::uint16_t slen = rd_u16le(raw.data() + p + 2U);
            p += 4U;
            if (p + slen > xend) return {};
            if (si1 == 'B' && si2 == 'C' && slen == 2U) {
                bsize = rd_u16le(raw.data() + p);
                found_bc = true;
            }
            p += slen;
        }
        if (!found_bc) return {};
        const std::size_t total_len = static_cast<std::size_t>(bsize) + 1U;
        const std::size_t hdr_len = 12U + xlen;
        if (total_len < hdr_len + 8U || off + total_len > raw.size()) return {};
        const std::size_t tr = off + total_len - 8U;
        out.push_back({off + hdr_len, tr - (off + hdr_len), tr});
        off += total_len;
        if (out.size() > max_members) return {};
    }
    return out;
}

Bytes GzipAnalyzedStream::serialize_meta(View orig_gz) const {
    Bytes meta;
    for (const auto& m : members) {
        put_varint(meta, m.offset);
        put_varint(meta, m.compressed);
        put_varint(meta, m.inflated_len);
        put_varint(meta, m.recipe.size());
        meta.insert(meta.end(), m.recipe.begin(), m.recipe.end());
    }
    // Store exact per-member gzip header bytes (offset .. deflate_start is encoded via member offsets:
    // caller reconstructs headers directly from orig_gz segments stored right after member table)
    std::size_t cur = 0;
    for (const auto& m : members) {
        const std::size_t hlen = m.offset - cur;
        put_varint(meta, hlen);
        meta.insert(meta.end(), orig_gz.data() + cur, orig_gz.data() + m.offset);
        cur = m.offset + m.compressed + 8U;
    }
    return meta;
}

GzipAnalyzedStream GzipReplayEnvelope::analyze_all(View raw_gz, const GzipLimits& lim) {
    GzipAnalyzedStream res{};
    res.orig_gz_size = raw_gz.size();
    const auto bgzf = lim.use_bgzf_parallel ? scan_bgzf_members(raw_gz, lim.max_members)
                                            : std::vector<BgzfMemberSpan>{};
    if (bgzf.size() >= 2U) {
        const std::size_t nm = bgzf.size();
        std::vector<Bytes> inf_chunks(nm);
        res.members.resize(nm);

        halo::deflate_replay::AnalyzeHint shared_hint{};
        shared_hint.fast_predictive = true;
        const std::size_t probe_cnt = std::min<std::size_t>(2U, nm);
        std::size_t non_mode1 = 0;
        for (std::size_t i = 0; i < probe_cnt; ++i) {
            const auto& sp = bgzf[i];
            const auto a = halo::deflate_replay::analyze(
                raw_gz.subspan(sp.deflate_off, sp.deflate_len),
                static_cast<std::size_t>(std::min<std::uint64_t>(lim.max_stream_raw_bytes, 256ULL * 1024ULL * 1024ULL)),
                lim.max_recipes_bytes,
                i > 0U && shared_hint.has_mode1 ? &shared_hint : nullptr);
            need(a.has_value() && a->consumed == sp.deflate_len, lim.tag, "BGZF deflate_replay failed");
            need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd_u32le(raw_gz.data() + sp.trailer_off), lim.tag, "BGZF CRC32 mismatch");
            need((a->inflated.size() & 0xFFFFFFFFULL) == rd_u32le(raw_gz.data() + sp.trailer_off + 4U),
                 lim.tag, "BGZF ISIZE mismatch");
            if (!shared_hint.has_mode1 && a->recipe.size() >= 3U && a->recipe[0] == 1U) {
                shared_hint.has_mode1 = true;
                shared_hint.mode1_a = a->recipe[1];
                shared_hint.mode1_b = a->recipe[2];
            } else if (!a->recipe.empty() && a->recipe[0] != 1U) {
                ++non_mode1;
            }
            res.members[i] = {sp.deflate_off, sp.deflate_len, a->inflated.size(), std::move(a->recipe)};
            inf_chunks[i] = std::move(a->inflated);
        }
        if (!shared_hint.has_mode1 && non_mode1 == probe_cnt) {
            shared_hint.skip_mode1_grid = true;
        }
        const halo::deflate_replay::AnalyzeHint* hint_ptr =
            (shared_hint.has_mode1 || shared_hint.skip_mode1_grid) ? &shared_hint : nullptr;
        if (nm > probe_cnt) {
            parallel_for(nm - probe_cnt, [&](std::size_t k) {
                const std::size_t i = probe_cnt + k;
                const auto& sp = bgzf[i];
                const auto a = halo::deflate_replay::analyze(
                    raw_gz.subspan(sp.deflate_off, sp.deflate_len),
                    static_cast<std::size_t>(std::min<std::uint64_t>(lim.max_stream_raw_bytes, 256ULL * 1024ULL * 1024ULL)),
                    lim.max_recipes_bytes, hint_ptr);
                need(a.has_value() && a->consumed == sp.deflate_len, lim.tag, "BGZF deflate_replay failed");
                need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd_u32le(raw_gz.data() + sp.trailer_off), lim.tag, "BGZF CRC32 mismatch");
                need((a->inflated.size() & 0xFFFFFFFFULL) == rd_u32le(raw_gz.data() + sp.trailer_off + 4U),
                     lim.tag, "BGZF ISIZE mismatch");
                res.members[i] = {sp.deflate_off, sp.deflate_len, a->inflated.size(), std::move(a->recipe)};
                inf_chunks[i] = std::move(a->inflated);
            });
        }
        std::uint64_t total_inf = 0;
        for (const auto& c : inf_chunks) {
            total_inf += c.size();
            need(total_inf <= lim.max_stream_raw_bytes, lim.tag, "BGZF inflated stream exceeds cap");
        }
        res.inflated.reserve(static_cast<std::size_t>(total_inf));
        for (const auto& c : inf_chunks) {
            res.inflated.insert(res.inflated.end(), c.begin(), c.end());
        }
        return res;
    }

    // Sequential multi-member or single-member gzip path
    std::size_t off = 0;
    std::uint64_t total_inf = 0;
    while (off < raw_gz.size()) {
        const auto h = parse_gzip_header(raw_gz, off, lim.verify_hcrc);
        need(h.has_value(), lim.tag, "invalid gzip header");
        const std::size_t remain_raw = static_cast<std::size_t>(
            std::min<std::uint64_t>(lim.max_stream_raw_bytes - total_inf, 256ULL * 1024ULL * 1024ULL));
        const auto a = halo::deflate_replay::analyze(
            raw_gz.subspan(*h, raw_gz.size() - *h - 8U), remain_raw, lim.max_recipes_bytes, nullptr);
        need(a.has_value(), lim.tag, "gzip deflate_replay failed");
        const std::size_t tr = *h + a->consumed;
        need(tr + 8U <= raw_gz.size(), lim.tag, "truncated gzip trailer");
        need(halo::crc32(a->inflated.data(), a->inflated.size()) == rd_u32le(raw_gz.data() + tr), lim.tag, "gzip CRC32 mismatch");
        need((a->inflated.size() & 0xFFFFFFFFULL) == rd_u32le(raw_gz.data() + tr + 4U), lim.tag, "gzip ISIZE mismatch");
        total_inf += a->inflated.size();
        need(total_inf <= lim.max_stream_raw_bytes, lim.tag, "gzip inflated stream exceeds cap");
        res.members.push_back({*h, a->consumed, a->inflated.size(), std::move(a->recipe)});
        res.inflated.insert(res.inflated.end(), a->inflated.begin(), a->inflated.end());
        off = tr + 8U;
        need(res.members.size() <= lim.max_members, lim.tag, "too many gzip members");
    }
    need(!res.members.empty(), lim.tag, "empty gzip stream");
    return res;
}

void GzipReplayEnvelope::write_envelope(Bytes& out, std::string_view magic4, std::uint8_t mode,
                                        const GzipAnalyzedStream& analyzed, View raw_gz, View inner_payload,
                                        const GzipLimits& lim, std::size_t* meta_comp_bytes_out) {
    need(magic4.size() == 4U, lim.tag, "magic must be 4 bytes");
    out.insert(out.end(), magic4.begin(), magic4.end());
    put_u8(out, mode);
    put_varint(out, analyzed.orig_gz_size);
    put_varint(out, analyzed.inflated.size());
    put_varint(out, analyzed.members.size());
    const Bytes meta = analyzed.serialize_meta(raw_gz);
    const std::size_t before = out.size();
    LaneCompressOptions mopts = modern_lane_opts(true, false);
    mopts.header_style = lim.meta_blob_style;
    compress_lane(out, meta, mopts);
    if (meta_comp_bytes_out) *meta_comp_bytes_out = out.size() - before;
    put_varint(out, inner_payload.size());
    out.insert(out.end(), inner_payload.begin(), inner_payload.end());
}

View GzipReplayEnvelope::unwrap_inner(View outer_payload, std::string_view magic4, std::uint8_t expected_mode,
                                      const GzipLimits& lim) {
    need(outer_payload.size() >= 5U && std::memcmp(outer_payload.data(), magic4.data(), 4U) == 0,
         lim.tag, "bad envelope magic");
    BioReader r(outer_payload, 4U, lim.tag);
    need(r.u8() == expected_mode, lim.tag, "unexpected envelope mode");
    (void)r.varint(lim.max_stream_raw_bytes);  // orig_gz_size
    (void)r.varint(lim.max_stream_raw_bytes);  // inflated_total
    (void)r.varint(lim.max_members);           // num_members
    // Skip compressed meta blob without decompressing it!
    const std::uint8_t blob_tag = r.u8();
    const std::size_t meta_raw_len = static_cast<std::size_t>(r.varint(lim.max_recipes_bytes));
    if (lim.meta_blob_style == BlobHeaderStyle::OmitCompLenWhenRaw) {
        if (meta_raw_len > 0U) {
            const std::size_t skip_len = (blob_tag == 0U)
                ? meta_raw_len
                : static_cast<std::size_t>(r.varint(lim.max_recipes_bytes + 65536U));
            r.skip(skip_len);
        }
    } else {
        const std::size_t comp_len = static_cast<std::size_t>(r.varint(lim.max_recipes_bytes + 65536U));
        r.skip(comp_len);
    }
    const std::size_t inner_len = static_cast<std::size_t>(r.varint(lim.max_stream_raw_bytes));
    const View inner = r.take(inner_len);
    r.finish("trailing bytes after gzip envelope");
    return inner;
}

Bytes GzipReplayEnvelope::reconstruct_from_meta(View meta, View inflated, std::size_t orig_gz_size,
                                                std::size_t inflated_total, std::size_t num_members,
                                                const GzipLimits& lim) {
    need(inflated.size() == inflated_total, lim.tag, "inflated length mismatch");
    BioReader mr(meta, 0, lim.tag);
    struct Rec {
        std::size_t offset = 0;
        std::size_t compressed = 0;
        std::size_t inf_off = 0;
        std::size_t inf_len = 0;
        View recipe;
        View header;
    };
    std::vector<Rec> recs(num_members);
    std::size_t inf_pos = 0;
    for (std::size_t i = 0; i < num_members; ++i) {
        recs[i].offset = static_cast<std::size_t>(mr.varint(orig_gz_size));
        recs[i].compressed = static_cast<std::size_t>(mr.varint(orig_gz_size));
        recs[i].inf_len = static_cast<std::size_t>(mr.varint(inflated_total));
        recs[i].inf_off = inf_pos;
        need(recs[i].inf_len <= inflated_total - inf_pos, lim.tag, "member inflated sum overflow");
        inf_pos += recs[i].inf_len;
        const std::size_t rlen = static_cast<std::size_t>(mr.varint(lim.max_recipes_bytes));
        recs[i].recipe = mr.take(rlen);
    }
    need(inf_pos == inflated_total, lim.tag, "member inflated total mismatch");
    for (std::size_t i = 0; i < num_members; ++i) {
        const std::size_t hlen = static_cast<std::size_t>(mr.varint(orig_gz_size));
        recs[i].header = mr.take(hlen);
    }
    mr.finish("trailing bytes in gzip replay meta");

    std::vector<Bytes> comp_chunks(num_members);
    std::vector<std::uint32_t> crcs(num_members);
    auto do_member = [&](std::size_t i) {
        const View slice = inflated.subspan(recs[i].inf_off, recs[i].inf_len);
        comp_chunks[i] = halo::deflate_replay::reconstruct(slice, recs[i].recipe, recs[i].compressed + 64U);
        need(comp_chunks[i].size() == recs[i].compressed, lim.tag, "reconstructed deflate size mismatch");
        crcs[i] = halo::crc32(slice.data(), slice.size());
    };
    if (num_members >= 4U) {
        parallel_for(num_members, do_member);
    } else {
        for (std::size_t i = 0; i < num_members; ++i) do_member(i);
    }

    Bytes out;
    out.reserve(orig_gz_size);
    for (std::size_t i = 0; i < num_members; ++i) {
        out.insert(out.end(), recs[i].header.begin(), recs[i].header.end());
        out.insert(out.end(), comp_chunks[i].begin(), comp_chunks[i].end());
        put_u32le(out, crcs[i]);
        put_u32le(out, static_cast<std::uint32_t>(recs[i].inf_len & 0xFFFFFFFFULL));
    }
    need(out.size() == orig_gz_size, lim.tag, "reconstructed gzip total size mismatch");
    return out;
}

Bytes GzipReplayEnvelope::decode_envelope(BioReader& r_after_mode,
                                          const std::function<Bytes(View)>& decode_inner,
                                          const GzipLimits& lim) {
    const std::size_t orig_gz_size = static_cast<std::size_t>(r_after_mode.varint(lim.max_stream_raw_bytes));
    const std::size_t inflated_total = static_cast<std::size_t>(r_after_mode.varint(lim.max_stream_raw_bytes));
    const std::size_t num_members = static_cast<std::size_t>(r_after_mode.varint(lim.max_members));
    const Bytes meta = decompress_lane(r_after_mode, lim.max_recipes_bytes, lim.meta_blob_style);
    const std::size_t inner_len = static_cast<std::size_t>(r_after_mode.varint(lim.max_stream_raw_bytes));
    const View inner = r_after_mode.take(inner_len);
    r_after_mode.finish("trailing bytes after gzip envelope");
    const Bytes inflated = decode_inner(inner);
    return reconstruct_from_meta(meta, inflated, orig_gz_size, inflated_total, num_members, lim);
}

std::vector<std::pair<std::size_t, std::size_t>> plan_line_chunks(
    View data, std::size_t target_chunk_bytes, std::size_t max_block_bytes,
    bool keep_leading_prefix, char prefix_char) {
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    if (data.empty()) return spans;
    const std::size_t target = std::max<std::size_t>(4096U, std::min<std::size_t>(target_chunk_bytes, max_block_bytes));
    std::size_t chunk_start = 0;
    std::size_t pos = 0;
    bool in_prefix = keep_leading_prefix;
    LineSpan ls{};
    while (next_line(data, pos, ls)) {
        if (in_prefix) {
            if (ls.len == 0U || data[ls.off] != static_cast<std::uint8_t>(prefix_char)) {
                in_prefix = false;
            }
        }
        const std::size_t cur_len = pos - chunk_start;
        if (!in_prefix && cur_len >= target && pos < data.size()) {
            spans.emplace_back(chunk_start, cur_len);
            chunk_start = pos;
        }
    }
    if (chunk_start < data.size()) {
        spans.emplace_back(chunk_start, data.size() - chunk_start);
    }
    return spans;
}

bool block_overlaps_query(const BioBlockMeta& bm, const BioQuerySpec& q,
                          bool normalize_chr_prefix) noexcept {
    if (q.key.empty() && q.pos_start == 0U && q.pos_end == 0U) return true;
    for (const auto& rg : bm.ranges) {
        const bool key_ok = q.key.empty() ||
            (normalize_chr_prefix ? chrom_matches(rg.key, q.key) : (rg.key == q.key));
        if (!key_ok) continue;
        if (q.pos_start > 0U && rg.pos_max > 0U && rg.pos_max < q.pos_start) continue;
        if (q.pos_end > 0U && rg.pos_min > 0U && rg.pos_min > q.pos_end) continue;
        return true;
    }
    return bm.ranges.empty();
}

}  // namespace halo::bio_common
