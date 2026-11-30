#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include "halo_json.hpp"
#include "halo_zstd.hpp"

#include "halo_weight_codecs.hpp"

namespace fs = std::filesystem;
using json = halo::json;

namespace {

constexpr std::uint8_t kCodecRaw = 0;
constexpr std::uint8_t kCodecRansO0 = 1;
constexpr std::uint8_t kCodecZstd19 = 2;

constexpr std::uint32_t kRansScaleBits = 12;
constexpr std::uint32_t kRansScale = 1u << kRansScaleBits;        // 4096
constexpr std::uint32_t kRansLowerBound = 1u << 23;               // 2^23
constexpr std::uint32_t kRansUpperBound = kRansLowerBound << 8;   // 2^31

constexpr std::uint64_t kMaxMetaBytes = 256ull * 1024ull * 1024ull;
constexpr std::uint32_t kMaxStreams = 262144u;
constexpr std::uint32_t kMaxTensors = 1u << 20;

constexpr std::uint8_t kDeltaStandalone = 0;
constexpr std::uint8_t kDeltaIdentical = 1;
constexpr std::uint8_t kDeltaOrdered16Exp8 = 2;
constexpr std::uint8_t kDeltaOrdered32 = 3;
constexpr std::uint8_t kDeltaOrdered32FromBf16 = 4;

struct Tensor {
    std::string name;
    std::string dtype;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::uint64_t width = 1;
};

struct ComponentRef {
    std::string name;
    std::string stream;
    std::uint64_t size = 0;
};

struct TensorRef {
    std::string name;
    std::string dtype;
    std::uint64_t width = 1;
    std::uint64_t nbytes = 0;
    std::uint64_t gap_before = 0;
    std::vector<ComponentRef> components;
};

struct StreamRef {
    std::string name;
    std::uint64_t size = 0;
    std::uint64_t offset = 0;
};

struct Hsn2StreamMeta {
    std::string name;
    std::uint64_t raw_size = 0;
    std::uint8_t codec = kCodecRaw;
    std::uint64_t coded_size = 0;
};

struct EncodedStream {
    std::uint8_t codec = kCodecRaw;
    std::vector<std::uint8_t> data;
};

const std::map<std::string, std::uint64_t> kDtypeWidths = {
    {"BOOL", 1},       {"U8", 1},         {"I8", 1},        {"F8_E5M2", 1},
    {"F8_E4M3", 1},    {"F8_E5M2FNUZ", 1}, {"F8_E4M3FNUZ", 1},
    {"U16", 2},        {"I16", 2},        {"F16", 2},       {"BF16", 2},
    {"U32", 4},        {"I32", 4},        {"F32", 4},
    {"U64", 8},        {"I64", 8},        {"F64", 8},
};

#ifndef HALO_WEIGHT_CODEC_LIBRARY
std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    if (size < 0) throw std::runtime_error("cannot determine input size: " + path.string());
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(size));
    if (!data.empty()) in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return data;
}

void write_file(const fs::path& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + path.string());
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}
#endif

std::uint8_t read_u8(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos >= data.size()) throw std::runtime_error("truncated u8");
    return data[pos++];
}

std::uint64_t read_u64(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 8u) throw std::runtime_error("truncated u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[pos + static_cast<std::uint64_t>(i)]) << (8 * i);
    pos += 8;
    return value;
}

std::uint32_t read_u32(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 4u) throw std::runtime_error("truncated u32");
    std::uint32_t value = 0;
    for (int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(data[pos + static_cast<std::uint64_t>(i)]) << (8 * i);
    pos += 4;
    return value;
}

std::string read_string16(std::span<const std::uint8_t> data, std::uint64_t& pos) {
    if (pos > data.size() || data.size() - pos < 2u) throw std::runtime_error("truncated string length");
    const std::uint16_t size = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(data[pos]) | static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[pos + 1]) << 8)
    );
    pos += 2;
    if (data.size() - pos < size) throw std::runtime_error("truncated string");
    std::string out(reinterpret_cast<const char*>(data.data() + pos), size);
    pos += size;
    return out;
}

void append_u8(std::vector<std::uint8_t>& out, std::uint8_t value) {
    out.push_back(value);
}

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xffu));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xffu));
}

void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffu));
}

void append_string16(std::vector<std::uint8_t>& out, const std::string& value) {
    if (value.size() > 65535u) throw std::runtime_error("string too long for safetensors frame");
    append_u16(out, static_cast<std::uint16_t>(value.size()));
    out.insert(out.end(), value.begin(), value.end());
}

void append_bytes(std::vector<std::uint8_t>& out, const std::vector<std::uint8_t>& payload) {
    out.insert(out.end(), payload.begin(), payload.end());
}

void append_stream(std::map<std::string, std::vector<std::uint8_t>>& streams, const std::string& name, const std::vector<std::uint8_t>& payload) {
    auto& stream = streams[name];
    stream.insert(stream.end(), payload.begin(), payload.end());
}

void append_stream_span(std::map<std::string, std::vector<std::uint8_t>>& streams, const std::string& name, std::span<const std::uint8_t> payload) {
    auto& stream = streams[name];
    stream.insert(stream.end(), payload.begin(), payload.end());
}

std::uint64_t dtype_width(const std::string& dtype) {
    const auto it = kDtypeWidths.find(dtype);
    if (it == kDtypeWidths.end()) throw std::runtime_error("unsupported safetensors dtype: " + dtype);
    return it->second;
}

std::uint64_t shape_elements(const json& shape) {
    if (!shape.is_array()) throw std::runtime_error("safetensors shape must be an array");
    std::uint64_t total = 1;
    for (const auto& dim : shape) {
        if (!dim.is_number_unsigned() && !dim.is_number_integer()) throw std::runtime_error("safetensors shape dimension must be integer");
        const auto value = dim.get<std::int64_t>();
        if (value < 0) throw std::runtime_error("safetensors shape dimension is negative");
        const auto uval = static_cast<std::uint64_t>(value);
        if (uval != 0 && total > std::numeric_limits<std::uint64_t>::max() / uval) {
            throw std::runtime_error("safetensors shape element count overflow");
        }
        total *= uval;
    }
    return total;
}

std::vector<Tensor> parse_tensors(std::span<const std::uint8_t> data, std::uint64_t& data_base) {
    std::uint64_t pos = 0;
    const std::uint64_t header_len = read_u64(data, pos);
    if (header_len > data.size() - 8u) throw std::runtime_error("safetensors header extends past EOF");
    data_base = 8u + header_len;
    const std::string header_text(reinterpret_cast<const char*>(data.data() + 8), static_cast<std::size_t>(header_len));
    const auto header = json::parse(header_text);
    if (!header.is_object()) throw std::runtime_error("safetensors header must be an object");

    std::vector<Tensor> tensors;
    const std::uint64_t data_region_len = data.size() - data_base;
    for (const auto& item : header.items()) {
        if (item.key() == "__metadata__") continue;
        const auto& entry = item.value();
        if (!entry.is_object()) throw std::runtime_error("tensor entry must be an object");
        const std::string dtype = entry.at("dtype").get<std::string>();
        const auto width = dtype_width(dtype);
        const auto offsets = entry.at("data_offsets");
        if (!offsets.is_array() || offsets.size() != 2) throw std::runtime_error("tensor data_offsets must have two entries");
        Tensor tensor;
        tensor.name = item.key();
        tensor.dtype = dtype;
        tensor.width = width;
        tensor.begin = offsets.at(0).get<std::uint64_t>();
        tensor.end = offsets.at(1).get<std::uint64_t>();
        if (tensor.end < tensor.begin || tensor.end > data_region_len) throw std::runtime_error("tensor offsets extend outside payload");
        const auto elems = shape_elements(entry.at("shape"));
        if (elems > std::numeric_limits<std::uint64_t>::max() / width) {
            throw std::runtime_error("tensor byte count overflow");
        }
        const auto expected = elems * width;
        if (expected != tensor.end - tensor.begin) throw std::runtime_error("tensor shape/dtype byte count mismatch");
        tensors.push_back(std::move(tensor));
    }
    std::sort(tensors.begin(), tensors.end(), [](const Tensor& left, const Tensor& right) {
        if (left.begin != right.begin) return left.begin < right.begin;
        return left.name < right.name;
    });
    std::uint64_t previous_end = 0;
    for (const auto& tensor : tensors) {
        if (tensor.begin < previous_end) throw std::runtime_error("safetensors tensors overlap");
        previous_end = tensor.end;
    }
    return tensors;
}

// ---------------------------------------------------------------------------
// Compact, pure-integer Order-0 Static 12-bit rANS (32-bit byte-renorm state)
// ---------------------------------------------------------------------------

std::uint32_t build_rans_histogram(
    std::span<const std::uint8_t> data,
    std::array<std::uint64_t, 256>& counts,
    std::uint8_t& only_sym
) {
    counts.fill(0);
    std::array<std::uint64_t, 256> c1{}, c2{}, c3{};
    const std::uint8_t* p = data.data();
    std::size_t i = 0;
    const std::size_t n = data.size();
    for (; i + 4 <= n; i += 4) {
        ++counts[p[i]];
        ++c1[p[i + 1]];
        ++c2[p[i + 2]];
        ++c3[p[i + 3]];
    }
    for (; i < n; ++i) ++counts[p[i]];
    std::uint32_t num_nonzero = 0;
    only_sym = 0;
    for (std::size_t s = 0; s < 256; ++s) {
        counts[s] += c1[s] + c2[s] + c3[s];
        if (counts[s] != 0) {
            ++num_nonzero;
            only_sym = static_cast<std::uint8_t>(s);
        }
    }
    return num_nonzero;
}

void normalize_rans_freqs(
    const std::array<std::uint64_t, 256>& counts,
    std::uint32_t num_nonzero,
    std::array<std::uint16_t, 256>& freqs
) {
    // Keep adjusted counts < 2^48 so count * (2 * freq + 1) < 2^62 (zero u64 overflow, zero floats).
    std::array<std::uint64_t, 256> adj = counts;
    std::uint64_t max_count = 0;
    for (const std::uint64_t c : adj) {
        if (c > max_count) max_count = c;
    }
    unsigned shift = 0;
    while ((max_count >> shift) >= (1ull << 48)) ++shift;
    std::uint64_t adj_total = 0;
    for (std::size_t s = 0; s < 256; ++s) {
        if (adj[s] != 0) {
            adj[s] >>= shift;
            if (adj[s] == 0) adj[s] = 1;
            adj_total += adj[s];
        }
    }

    const std::uint32_t max_single = kRansScale - (num_nonzero - 1u);
    std::uint32_t sum = 0;
    for (std::size_t s = 0; s < 256; ++s) {
        if (adj[s] == 0) {
            freqs[s] = 0;
            continue;
        }
        std::uint64_t scaled = (adj[s] * static_cast<std::uint64_t>(kRansScale) + (adj_total / 2u)) / adj_total;
        if (scaled == 0) scaled = 1;
        if (scaled > max_single) scaled = max_single;
        freqs[s] = static_cast<std::uint16_t>(scaled);
        sum += freqs[s];
    }

    while (sum < kRansScale) {
        std::size_t best = 256;
        for (std::size_t s = 0; s < 256; ++s) {
            if (adj[s] == 0) continue;
            if (best == 256) {
                best = s;
                continue;
            }
            const std::uint64_t lhs = adj[s] * static_cast<std::uint64_t>(2u * freqs[best] + 1u);
            const std::uint64_t rhs = adj[best] * static_cast<std::uint64_t>(2u * freqs[s] + 1u);
            if (lhs > rhs) best = s;
        }
        ++freqs[best];
        ++sum;
    }

    while (sum > kRansScale) {
        std::size_t best = 256;
        for (std::size_t s = 0; s < 256; ++s) {
            if (freqs[s] <= 1u) continue;
            if (best == 256) {
                best = s;
                continue;
            }
            const std::uint64_t lhs = adj[s] * static_cast<std::uint64_t>(2u * freqs[best] - 1u);
            const std::uint64_t rhs = adj[best] * static_cast<std::uint64_t>(2u * freqs[s] - 1u);
            if (lhs < rhs) best = s;
        }
        --freqs[best];
        --sum;
    }
}

std::vector<std::uint8_t> rans_o0_encode_with_freqs(
    std::span<const std::uint8_t> data,
    const std::array<std::uint16_t, 256>& freqs,
    std::uint32_t num_nonzero,
    std::uint8_t only_sym
) {
    if (data.empty()) return {};
    if (num_nonzero == 1u) return {0x00u, only_sym};

    std::array<std::uint16_t, 256> cum{};
    std::array<std::uint64_t, 256> rcp_freq{};
    std::array<std::uint8_t, 256> rcp_shift{};
    std::uint32_t running = 0;
    for (std::size_t s = 0; s < 256; ++s) {
        cum[s] = static_cast<std::uint16_t>(running);
        const std::uint32_t f = freqs[s];
        running += f;
        if (f > 0u) {
            const unsigned sw = (f <= 1u) ? 0u : static_cast<unsigned>(std::bit_width(f - 1u));
            const unsigned sh = 32u + sw;
            rcp_freq[s] = ((1ull << sh) + static_cast<std::uint64_t>(f) - 1ull) / static_cast<std::uint64_t>(f);
            rcp_shift[s] = static_cast<std::uint8_t>(sh);
        }
    }

    constexpr std::uint32_t kXMaxScale = (kRansLowerBound >> kRansScaleBits) << 8;  // 1u << 19
    const bool use_4way = data.size() >= 1024u;
    std::vector<std::uint8_t> renorm;
    renorm.reserve(data.size() / 2u + 32u);

    std::array<std::uint32_t, 4> states{kRansLowerBound, kRansLowerBound, kRansLowerBound, kRansLowerBound};
    if (use_4way) {
        auto enc_lane = [&](std::uint32_t& st, std::uint8_t sym) {
            const std::uint32_t f = freqs[sym];
            const std::uint32_t x_max = kXMaxScale * f;
            while (st >= x_max) {
                renorm.push_back(static_cast<std::uint8_t>(st & 0xffu));
                st >>= 8;
            }
            const std::uint32_t q = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(st) * rcp_freq[sym]) >> rcp_shift[sym]
            );
            st = (q << kRansScaleBits) + (st - q * f) + cum[sym];
        };
        std::size_t i = data.size();
        while (i > 0 && (i & 3u) != 0u) {
            --i;
            enc_lane(states[i & 3u], data[i]);
        }
        while (i >= 4u) {
            i -= 4u;
            enc_lane(states[3], data[i + 3u]);
            enc_lane(states[2], data[i + 2u]);
            enc_lane(states[1], data[i + 1u]);
            enc_lane(states[0], data[i]);
        }
    } else {
        std::uint32_t state = kRansLowerBound;
        for (std::size_t i = data.size(); i-- > 0;) {
            const std::uint8_t sym = data[i];
            const std::uint32_t f = freqs[sym];
            const std::uint32_t x_max = kXMaxScale * f;
            while (state >= x_max) {
                renorm.push_back(static_cast<std::uint8_t>(state & 0xffu));
                state >>= 8;
            }
            const std::uint32_t q = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(state) * rcp_freq[sym]) >> rcp_shift[sym]
            );
            state = (q << kRansScaleBits) + (state - q * f) + cum[sym];
        }
        states[0] = state;
    }

    std::vector<std::uint8_t> out;
    out.reserve(2u + static_cast<std::size_t>(num_nonzero) * 3u + (use_4way ? 16u : 4u) + renorm.size());
    out.push_back(use_4way ? 0x02u : 0x01u);
    out.push_back(static_cast<std::uint8_t>(num_nonzero - 1u));
    for (std::size_t s = 0; s < 256; ++s) {
        const std::uint16_t f = freqs[s];
        if (f == 0) continue;
        out.push_back(static_cast<std::uint8_t>(s));
        if (f < 128u) {
            out.push_back(static_cast<std::uint8_t>(f));
        } else {
            out.push_back(static_cast<std::uint8_t>((f & 0x7fu) | 0x80u));
            out.push_back(static_cast<std::uint8_t>(f >> 7));
        }
    }
    if (use_4way) {
        for (std::size_t lane = 0; lane < 4u; ++lane) append_u32(out, states[lane]);
    } else {
        append_u32(out, states[0]);
    }
    const std::size_t rev_off = out.size();
    out.resize(rev_off + renorm.size());
    const std::uint8_t* src_r = renorm.data();
    std::uint8_t* dst_r = out.data() + rev_off;
    for (std::size_t k = 0; k < renorm.size(); ++k) dst_r[k] = src_r[renorm.size() - 1u - k];
    return out;
}

std::vector<std::uint8_t> rans_o0_encode(std::span<const std::uint8_t> data) {
    if (data.empty()) return {};
    std::array<std::uint64_t, 256> counts{};
    std::uint8_t only_sym = 0;
    const std::uint32_t num_nonzero = build_rans_histogram(data, counts, only_sym);
    if (num_nonzero == 1u) return {0x00u, only_sym};
    std::array<std::uint16_t, 256> freqs{};
    normalize_rans_freqs(counts, num_nonzero, freqs);
    return rans_o0_encode_with_freqs(data, freqs, num_nonzero, only_sym);
}

std::vector<std::uint8_t> rans_o0_decode(std::span<const std::uint8_t> coded, std::size_t raw_size) {
    if (raw_size == 0) {
        if (!coded.empty()) throw std::runtime_error("unexpected trailing bytes in empty rANS-o0 stream");
        return {};
    }
    if (coded.size() < 2u) throw std::runtime_error("truncated rANS-o0 stream header");
    const std::uint8_t tag = coded[0];
    if (tag == 0x00u) {
        if (coded.size() != 2u) throw std::runtime_error("invalid constant rANS-o0 stream length");
        return std::vector<std::uint8_t>(raw_size, coded[1]);
    }
    if (tag != 0x01u && tag != 0x02u) throw std::runtime_error("unknown rANS-o0 stream tag");

    const std::uint32_t num_syms = static_cast<std::uint32_t>(coded[1]) + 1u;
    if (num_syms < 2u) throw std::runtime_error("invalid rANS-o0 symbol count");

    std::size_t pos = 2u;
    struct RansSlot {
        std::uint16_t freq;
        std::uint16_t offset;
        std::uint8_t sym;
    };
    std::array<RansSlot, kRansScale> slot_table{};

    std::uint32_t sum = 0;
    int prev_sym = -1;
    for (std::uint32_t i = 0; i < num_syms; ++i) {
        if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 frequency table");
        const std::uint8_t sym = coded[pos++];
        if (static_cast<int>(sym) <= prev_sym) throw std::runtime_error("non-monotonic rANS-o0 symbol table");
        prev_sym = static_cast<int>(sym);

        if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 frequency entry");
        const std::uint8_t b0 = coded[pos++];
        std::uint32_t f = 0;
        if ((b0 & 0x80u) == 0u) {
            f = b0;
        } else {
            if (pos >= coded.size()) throw std::runtime_error("truncated rANS-o0 varint frequency");
            const std::uint8_t b1 = coded[pos++];
            f = static_cast<std::uint32_t>(b0 & 0x7fu) | (static_cast<std::uint32_t>(b1) << 7);
        }
        if (f == 0u || f >= kRansScale || sum + f > kRansScale) {
            throw std::runtime_error("invalid rANS-o0 frequency sum");
        }
        for (std::uint32_t k = 0; k < f; ++k) {
            slot_table[sum + k] = {static_cast<std::uint16_t>(f), static_cast<std::uint16_t>(k), sym};
        }
        sum += f;
    }
    if (sum != kRansScale) throw std::runtime_error("rANS-o0 frequency table does not sum to scale");

    std::vector<std::uint8_t> out(raw_size);
    const std::size_t coded_end = coded.size();
    const std::uint8_t* cptr = coded.data();
    std::uint8_t* optr = out.data();

    if (tag == 0x02u) {
        if (coded_end - pos < 16u) throw std::runtime_error("truncated rANS-o0 4-way initial states");
        std::array<std::uint32_t, 4> st{};
        for (std::size_t lane = 0; lane < 4u; ++lane) {
            st[lane] = static_cast<std::uint32_t>(cptr[pos]) |
                       (static_cast<std::uint32_t>(cptr[pos + 1u]) << 8u) |
                       (static_cast<std::uint32_t>(cptr[pos + 2u]) << 16u) |
                       (static_cast<std::uint32_t>(cptr[pos + 3u]) << 24u);
            pos += 4u;
            if (st[lane] < kRansLowerBound || st[lane] >= kRansUpperBound) {
                throw std::runtime_error("invalid rANS-o0 4-way initial state");
            }
        }
        std::uint32_t s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
        std::size_t i = 0;
        for (; i + 4u <= raw_size; i += 4u) {
            const auto& sl0 = slot_table[s0 & (kRansScale - 1u)];
            const auto& sl1 = slot_table[s1 & (kRansScale - 1u)];
            const auto& sl2 = slot_table[s2 & (kRansScale - 1u)];
            const auto& sl3 = slot_table[s3 & (kRansScale - 1u)];
            optr[i]      = sl0.sym;
            optr[i + 1u] = sl1.sym;
            optr[i + 2u] = sl2.sym;
            optr[i + 3u] = sl3.sym;
            s0 = static_cast<std::uint32_t>(sl0.freq) * (s0 >> kRansScaleBits) + static_cast<std::uint32_t>(sl0.offset);
            s1 = static_cast<std::uint32_t>(sl1.freq) * (s1 >> kRansScaleBits) + static_cast<std::uint32_t>(sl1.offset);
            s2 = static_cast<std::uint32_t>(sl2.freq) * (s2 >> kRansScaleBits) + static_cast<std::uint32_t>(sl2.offset);
            s3 = static_cast<std::uint32_t>(sl3.freq) * (s3 >> kRansScaleBits) + static_cast<std::uint32_t>(sl3.offset);
            while (s0 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s0 = (s0 << 8u) | cptr[pos++]; }
            while (s1 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s1 = (s1 << 8u) | cptr[pos++]; }
            while (s2 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s2 = (s2 << 8u) | cptr[pos++]; }
            while (s3 < kRansLowerBound) { if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream"); s3 = (s3 << 8u) | cptr[pos++]; }
        }
        st = {s0, s1, s2, s3};
        for (; i < raw_size; ++i) {
            std::uint32_t& s = st[i & 3u];
            const auto& sl = slot_table[s & (kRansScale - 1u)];
            optr[i] = sl.sym;
            s = static_cast<std::uint32_t>(sl.freq) * (s >> kRansScaleBits) + static_cast<std::uint32_t>(sl.offset);
            while (s < kRansLowerBound) {
                if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream");
                s = (s << 8u) | cptr[pos++];
            }
        }
        if (pos != coded_end || st[0] != kRansLowerBound || st[1] != kRansLowerBound ||
            st[2] != kRansLowerBound || st[3] != kRansLowerBound) {
            throw std::runtime_error("corrupt rANS-o0 4-way stream termination");
        }
        return out;
    }

    if (coded_end - pos < 4u) throw std::runtime_error("truncated rANS-o0 initial state");
    std::uint32_t state = 0;
    for (int i = 0; i < 4; ++i) {
        state |= static_cast<std::uint32_t>(cptr[pos + static_cast<std::size_t>(i)]) << (8 * i);
    }
    pos += 4u;
    if (state < kRansLowerBound || state >= kRansUpperBound) {
        throw std::runtime_error("invalid rANS-o0 initial state");
    }

    for (std::size_t i = 0; i < raw_size; ++i) {
        const auto& sl = slot_table[state & (kRansScale - 1u)];
        optr[i] = sl.sym;
        state = static_cast<std::uint32_t>(sl.freq) * (state >> kRansScaleBits)
                + static_cast<std::uint32_t>(sl.offset);
        while (state < kRansLowerBound) {
            if (pos >= coded_end) throw std::runtime_error("truncated rANS-o0 bitstream");
            state = (state << 8) | cptr[pos++];
        }
    }
    if (pos != coded_end || state != kRansLowerBound) {
        throw std::runtime_error("corrupt rANS-o0 terminal state or trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Exact Bijective Bit-Plane Splits (DFloat11 BF16/F16/F32 + generic byteplanes)
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_byteplanes(
    std::span<const std::uint8_t> payload,
    std::uint64_t width
) {
    if (width == 0 || payload.size() % width != 0) throw std::runtime_error("payload size not aligned to dtype width");
    const std::size_t count = payload.size() / static_cast<std::size_t>(width);
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
    out.reserve(static_cast<std::size_t>(width));
    for (std::uint64_t lane_id = 0; lane_id < width; ++lane_id) {
        std::vector<std::uint8_t> lane(count);
        for (std::size_t index = 0; index < count; ++index) {
            lane[index] = payload[static_cast<std::size_t>(lane_id) + index * static_cast<std::size_t>(width)];
        }
        out.push_back({"byte" + std::to_string(lane_id), std::move(lane)});
    }
    return out;
}

std::vector<std::uint8_t> merge_byteplanes(
    const std::map<std::string, std::vector<std::uint8_t>>& components,
    std::uint64_t size,
    std::uint64_t width
) {
    if (width == 0 || size % width != 0) throw std::runtime_error("invalid tensor size/width for byteplane merge");
    const std::uint64_t expected_lane = size / width;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    for (std::uint64_t lane_id = 0; lane_id < width; ++lane_id) {
        const auto& lane = components.at("byte" + std::to_string(lane_id));
        if (lane.size() != expected_lane) throw std::runtime_error("byteplane component size mismatch");
        for (std::uint64_t index = 0; index < expected_lane; ++index) {
            out[static_cast<std::size_t>(lane_id + index * width)] = lane[static_cast<std::size_t>(index)];
        }
    }
    return out;
}

// BF16 (LE [lo, hi]): lo = e0|m[6:0], hi = s|e[7:1]
//   df11_exp = (hi << 1) | (lo >> 7)
//   df11_sm  = (hi & 0x80) | (lo & 0x7f)
std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_bf16_df11(std::span<const std::uint8_t> payload) {
    if ((payload.size() & 1u) != 0u) throw std::runtime_error("BF16 payload length must be even");
    const std::size_t n = payload.size() / 2u;
    std::vector<std::uint8_t> exp(n);
    std::vector<std::uint8_t> sm(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t lo = payload[2u * i];
        const std::uint8_t hi = payload[2u * i + 1u];
        exp[i] = static_cast<std::uint8_t>(((hi & 0x7fu) << 1) | (lo >> 7));
        sm[i] = static_cast<std::uint8_t>((hi & 0x80u) | (lo & 0x7fu));
    }
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
    out.reserve(2);
    out.push_back({"df11_exp", std::move(exp)});
    out.push_back({"df11_sm", std::move(sm)});
    return out;
}

std::vector<std::uint8_t> merge_bf16_df11(
    const std::map<std::string, std::vector<std::uint8_t>>& components,
    std::uint64_t nbytes
) {
    if ((nbytes & 1u) != 0u) throw std::runtime_error("BF16 nbytes must be even");
    const std::size_t n = static_cast<std::size_t>(nbytes / 2u);
    const auto& exp = components.at("df11_exp");
    const auto& sm = components.at("df11_sm");
    if (exp.size() != n || sm.size() != n) throw std::runtime_error("BF16 df11 component size mismatch");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(nbytes));
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t e = exp[i];
        const std::uint8_t s = sm[i];
        out[2u * i] = static_cast<std::uint8_t>((s & 0x7fu) | ((e & 0x01u) << 7));
        out[2u * i + 1u] = static_cast<std::uint8_t>((s & 0x80u) | (e >> 1));
    }
    return out;
}

// F16 (LE [lo, hi]): lo = m[7:0], hi = s|e[4:0]|m[9:8]
//   df11_exp  = (hi >> 2) & 0x1f                       (1 byte/elem, values 0..31)
//   df11_sm3  = 3-bit LSB-first packed (s << 2) | (hi & 3)  ((3*N + 7)/8 bytes)
//   df11_m_lo = lo                                     (1 byte/elem)
std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_f16_df11(std::span<const std::uint8_t> payload) {
    if ((payload.size() & 1u) != 0u) throw std::runtime_error("F16 payload length must be even");
    const std::size_t n = payload.size() / 2u;
    const std::size_t sm3_bytes = (3u * n + 7u) / 8u;
    std::vector<std::uint8_t> exp(n);
    std::vector<std::uint8_t> sm3_packed(sm3_bytes, 0u);
    std::vector<std::uint8_t> m_lo(n);

    std::uint32_t bitbuf = 0;
    unsigned bitcount = 0;
    std::size_t out_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t lo = payload[2u * i];
        const std::uint8_t hi = payload[2u * i + 1u];
        exp[i] = static_cast<std::uint8_t>((hi >> 2) & 0x1fu);
        m_lo[i] = lo;
        const std::uint32_t sm3 = static_cast<std::uint32_t>(((hi >> 5) & 0x04u) | (hi & 0x03u));
        bitbuf |= (sm3 << bitcount);
        bitcount += 3u;
        if (bitcount >= 8u) {
            sm3_packed[out_pos++] = static_cast<std::uint8_t>(bitbuf & 0xffu);
            bitbuf >>= 8u;
            bitcount -= 8u;
        }
    }
    if (bitcount > 0u) {
        sm3_packed[out_pos++] = static_cast<std::uint8_t>(bitbuf & 0xffu);
    }

    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
    out.reserve(3);
    out.push_back({"df11_exp", std::move(exp)});
    out.push_back({"df11_sm3", std::move(sm3_packed)});
    out.push_back({"df11_m_lo", std::move(m_lo)});
    return out;
}

std::vector<std::uint8_t> merge_f16_df11(
    const std::map<std::string, std::vector<std::uint8_t>>& components,
    std::uint64_t nbytes
) {
    if ((nbytes & 1u) != 0u) throw std::runtime_error("F16 nbytes must be even");
    const std::size_t n = static_cast<std::size_t>(nbytes / 2u);
    const std::size_t expected_sm3_bytes = (3u * n + 7u) / 8u;
    const auto& exp = components.at("df11_exp");
    const auto& sm3_packed = components.at("df11_sm3");
    const auto& m_lo = components.at("df11_m_lo");
    if (exp.size() != n || m_lo.size() != n || sm3_packed.size() != expected_sm3_bytes) {
        throw std::runtime_error("F16 df11 component size mismatch");
    }

    std::vector<std::uint8_t> out(static_cast<std::size_t>(nbytes));
    std::uint32_t bitbuf = 0;
    unsigned bitcount = 0;
    std::size_t in_pos = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (bitcount < 3u) {
            if (in_pos >= sm3_packed.size()) throw std::runtime_error("truncated F16 df11_sm3 stream");
            bitbuf |= static_cast<std::uint32_t>(sm3_packed[in_pos++]) << bitcount;
            bitcount += 8u;
        }
        const std::uint8_t sm3 = static_cast<std::uint8_t>(bitbuf & 0x07u);
        bitbuf >>= 3u;
        bitcount -= 3u;
        const std::uint8_t e = exp[i];
        if (e > 31u) throw std::runtime_error("invalid F16 exponent value in df11_exp");
        const std::uint8_t sign = static_cast<std::uint8_t>((sm3 >> 2) & 0x01u);
        const std::uint8_t mhi = static_cast<std::uint8_t>(sm3 & 0x03u);
        out[2u * i] = m_lo[i];
        out[2u * i + 1u] = static_cast<std::uint8_t>((sign << 7) | (e << 2) | mhi);
    }
    if (in_pos != sm3_packed.size() || (bitcount > 0u && bitbuf != 0u)) {
        throw std::runtime_error("non-canonical trailing bits in F16 df11_sm3 stream");
    }
    return out;
}

// F32 (LE [b0, b1, b2, b3]): b3 = s|e[7:1], b2 = e0|m[22:16]
//   df11_exp = (b3 << 1) | (b2 >> 7)
//   df11_sm2 = (b3 & 0x80) | (b2 & 0x7f)
//   byte1 = b1, byte0 = b0
std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_f32_df11(std::span<const std::uint8_t> payload) {
    if ((payload.size() & 3u) != 0u) throw std::runtime_error("F32 payload length must be multiple of 4");
    const std::size_t n = payload.size() / 4u;
    std::vector<std::uint8_t> exp(n);
    std::vector<std::uint8_t> sm2(n);
    std::vector<std::uint8_t> byte1(n);
    std::vector<std::uint8_t> byte0(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t b0 = payload[4u * i];
        const std::uint8_t b1 = payload[4u * i + 1u];
        const std::uint8_t b2 = payload[4u * i + 2u];
        const std::uint8_t b3 = payload[4u * i + 3u];
        exp[i] = static_cast<std::uint8_t>(((b3 & 0x7fu) << 1) | (b2 >> 7));
        sm2[i] = static_cast<std::uint8_t>((b3 & 0x80u) | (b2 & 0x7fu));
        byte1[i] = b1;
        byte0[i] = b0;
    }
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> out;
    out.reserve(4);
    out.push_back({"df11_exp", std::move(exp)});
    out.push_back({"df11_sm2", std::move(sm2)});
    out.push_back({"byte1", std::move(byte1)});
    out.push_back({"byte0", std::move(byte0)});
    return out;
}

std::vector<std::uint8_t> merge_f32_df11(
    const std::map<std::string, std::vector<std::uint8_t>>& components,
    std::uint64_t nbytes
) {
    if ((nbytes & 3u) != 0u) throw std::runtime_error("F32 nbytes must be multiple of 4");
    const std::size_t n = static_cast<std::size_t>(nbytes / 4u);
    const auto& exp = components.at("df11_exp");
    const auto& sm2 = components.at("df11_sm2");
    const auto& byte1 = components.at("byte1");
    const auto& byte0 = components.at("byte0");
    if (exp.size() != n || sm2.size() != n || byte1.size() != n || byte0.size() != n) {
        throw std::runtime_error("F32 df11 component size mismatch");
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(nbytes));
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t e = exp[i];
        const std::uint8_t s = sm2[i];
        out[4u * i] = byte0[i];
        out[4u * i + 1u] = byte1[i];
        out[4u * i + 2u] = static_cast<std::uint8_t>((s & 0x7fu) | ((e & 0x01u) << 7));
        out[4u * i + 3u] = static_cast<std::uint8_t>((s & 0x80u) | (e >> 1));
    }
    return out;
}

std::vector<std::pair<std::string, std::vector<std::uint8_t>>> split_tensor_payload(
    std::span<const std::uint8_t> payload,
    const std::string& dtype,
    std::uint64_t width
) {
    if (dtype == "BF16") return split_bf16_df11(payload);
    if (dtype == "F16") return split_f16_df11(payload);
    if (dtype == "F32") return split_f32_df11(payload);
    return split_byteplanes(payload, width);
}

std::vector<std::uint8_t> merge_tensor_payload(
    const std::map<std::string, std::vector<std::uint8_t>>& components,
    const std::string& dtype,
    std::uint64_t nbytes,
    std::uint64_t width
) {
    if (components.find("df11_exp") != components.end()) {
        if (dtype == "BF16") return merge_bf16_df11(components, nbytes);
        if (dtype == "F16") return merge_f16_df11(components, nbytes);
        if (dtype == "F32") return merge_f32_df11(components, nbytes);
        throw std::runtime_error("unsupported df11 tensor dtype: " + dtype);
    }
    return merge_byteplanes(components, nbytes, width);
}

// ---------------------------------------------------------------------------
// Per-Stream Adaptive Compression & Decompression (raw / rans-o0 / zstd-19)
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> build_probe_sample(std::span<const std::uint8_t> raw) {
    constexpr std::size_t kWin = 4096u;
    const std::size_t n = raw.size();
    std::vector<std::uint8_t> sample;
    sample.reserve(4u * kWin);
    const std::array<std::size_t, 4> offsets = {
        0u,
        (n - kWin) / 3u,
        ((n - kWin) * 2u) / 3u,
        n - kWin,
    };
    for (const std::size_t off : offsets) {
        sample.insert(sample.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                      raw.begin() + static_cast<std::ptrdiff_t>(off + kWin));
    }
    return sample;
}

// Pure-integer strict lower bound on rANS-o0 coded size (bytes) from normalized 12-bit freqs.
// Skips full-stream rANS encoding on incompressible mantissa/quant planes with zero ratio loss.
bool rans_o0_worth_trying(
    const std::array<std::uint64_t, 256>& counts,
    const std::array<std::uint16_t, 256>& freqs,
    std::uint32_t num_nonzero,
    std::size_t raw_size
) {
    if (raw_size <= 512u) return true;
    static constexpr std::array<std::uint16_t, 17> kLog2UpperQ8 = {
        0u, 23u, 44u, 64u, 83u, 101u, 118u, 135u, 150u, 165u, 180u, 194u, 207u, 220u, 233u, 245u, 256u
    };
    std::uint64_t min_bits_q8 = 0;
    std::uint64_t header_bytes = 6u;
    for (std::size_t s = 0; s < 256u; ++s) {
        const std::uint64_t c = counts[s];
        const std::uint16_t f = freqs[s];
        if (c == 0u || f == 0u) continue;
        header_bytes += (f < 128u) ? 2u : 3u;
        const unsigned k = static_cast<unsigned>(std::bit_width(f)) - 1u;
        const std::uint32_t frac = (static_cast<std::uint32_t>(f - (1u << k)) << 8) >> k;
        const std::uint32_t bin = (frac + 15u) >> 4;
        const std::uint32_t log2_hi = (k << 8) + kLog2UpperQ8[bin];
        const std::uint32_t bits_lo = (log2_hi < (kRansScaleBits << 8)) ? ((kRansScaleBits << 8) - log2_hi) : 0u;
        min_bits_q8 += c * static_cast<std::uint64_t>(bits_lo);
    }
    (void)num_nonzero;
    const std::uint64_t min_coded_bytes = (min_bits_q8 >> 11) + header_bytes;
    return min_coded_bytes < raw_size;
}

EncodedStream compress_stream_adaptive(std::vector<std::uint8_t>&& raw) {
    if (raw.empty()) return {kCodecRaw, {}};

    std::array<std::uint64_t, 256> counts{};
    std::uint8_t only_sym = 0;
    const std::uint32_t num_nonzero = build_rans_histogram(raw, counts, only_sym);
    if (num_nonzero == 1u && raw.size() > 2u) {
        return {kCodecRansO0, {0x00u, only_sym}};
    }

    std::uint8_t best_codec = kCodecRaw;
    std::size_t best_size = raw.size();
    std::vector<std::uint8_t> best_data;

    // Candidate 1: Order-0 static 12-bit rANS (only if integer entropy bound can beat raw).
    if (num_nonzero >= 2u) {
        std::array<std::uint16_t, 256> freqs{};
        normalize_rans_freqs(counts, num_nonzero, freqs);
        if (rans_o0_worth_trying(counts, freqs, num_nonzero, raw.size())) {
            auto rans_coded = rans_o0_encode_with_freqs(raw, freqs, num_nonzero, only_sym);
            if (rans_coded.size() < best_size) {
                best_codec = kCodecRansO0;
                best_size = rans_coded.size();
                best_data = std::move(rans_coded);
            }
        }
    }

    // Candidate 2: zstd (only try zstd when fast zstd-1 probe shows real LZ77/RLE structure
    // that beats or matches static order-0 rANS, avoiding wasted work on i.i.d. weight planes).
    // Uses level 3 (FastParser) on streams > 16 KiB so multi-model vaults pack 5x-10x faster.
    bool try_zstd = false;
    if (raw.size() >= (1ull << 31)) {
        try_zstd = false;  // native zstd encoder uses 32-bit positions; rANS-O0/raw handles >=2 GiB streams cleanly
    } else if (raw.size() <= 4096u) {
        try_zstd = true;
    } else {
        const auto sample = build_probe_sample(raw);
        const auto probe = halo::zstd::compress(sample, {.level = 1});
        const bool probe_compressible = (probe.size() * 100u <= sample.size() * 98u);
        if (probe_compressible) {
            if (best_codec != kCodecRansO0) {
                try_zstd = true;
            } else {
                const auto rans_sample = rans_o0_encode(sample);
                if (probe.size() * 100u <= rans_sample.size() * 101u) {
                    try_zstd = true;
                }
            }
        }
    }

    if (try_zstd) {
        const int zlvl = (raw.size() <= 16384u) ? 19 : 3;
        auto zstd_coded = halo::zstd::compress(raw, {.level = zlvl});
        if (zstd_coded.size() < best_size) {
            best_codec = kCodecZstd19;
            best_size = zstd_coded.size();
            best_data = std::move(zstd_coded);
        }
    }

    if (best_codec == kCodecRaw) return {kCodecRaw, std::move(raw)};
    return {best_codec, std::move(best_data)};
}

std::size_t weight_worker_count(std::size_t jobs) {
    if (jobs <= 1u) return 1u;
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t cap = std::min<std::size_t>(hw == 0u ? 1u : static_cast<std::size_t>(hw), 64u);
    return std::min(jobs, cap);
}

void encode_streams_parallel(
    std::map<std::string, std::vector<std::uint8_t>>& streams,
    std::vector<Hsn2StreamMeta>& stream_metas,
    std::vector<std::vector<std::uint8_t>>& coded_streams,
    std::size_t& total_coded_bytes
) {
    const std::size_t n = streams.size();
    std::vector<std::pair<std::string, std::vector<std::uint8_t>*>> items;
    items.reserve(n);
    std::uint64_t total_raw = 0;
    for (auto& kv : streams) {
        items.push_back({kv.first, &kv.second});
        total_raw += kv.second.size();
    }
    stream_metas.resize(n);
    coded_streams.resize(n);

    // Schedule largest streams first to eliminate multi-core tail stragglers while keeping
    // deterministic alphabetical stream_metas/coded_streams output order.
    std::vector<std::size_t> work_order(n);
    for (std::size_t i = 0; i < n; ++i) work_order[i] = i;
    std::stable_sort(work_order.begin(), work_order.end(), [&](std::size_t a, std::size_t b) {
        return items[a].second->size() > items[b].second->size();
    });

    const std::size_t workers = (total_raw >= 262144u) ? weight_worker_count(n) : 1u;
    if (workers <= 1u) {
        for (const std::size_t i : work_order) {
            const std::size_t raw_sz = items[i].second->size();
            auto enc = compress_stream_adaptive(std::move(*items[i].second));
            items[i].second->clear();
            items[i].second->shrink_to_fit();
            stream_metas[i] = {items[i].first, raw_sz, enc.codec, enc.data.size()};
            coded_streams[i] = std::move(enc.data);
        }
    } else {
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    const std::size_t k = next.fetch_add(1u, std::memory_order_relaxed);
                    if (k >= n) break;
                    const std::size_t i = work_order[k];
                    const std::size_t raw_sz = items[i].second->size();
                    auto enc = compress_stream_adaptive(std::move(*items[i].second));
                    items[i].second->clear();
                    items[i].second->shrink_to_fit();
                    stream_metas[i] = {items[i].first, raw_sz, enc.codec, enc.data.size()};
                    coded_streams[i] = std::move(enc.data);
                }
            });
        }
        for (auto& th : threads) th.join();
    }
    streams.clear();
    total_coded_bytes = 0;
    for (const auto& cs : coded_streams) total_coded_bytes += cs.size();
}

std::vector<std::uint8_t> decompress_stream(
    std::uint8_t codec,
    std::span<const std::uint8_t> coded,
    std::uint64_t raw_size
);

std::map<std::string, std::vector<std::uint8_t>> decode_streams_parallel(
    const std::vector<Hsn2StreamMeta>& stream_metas,
    const std::vector<std::uint8_t>& payload,
    std::uint64_t& pos
) {
    const std::size_t n = stream_metas.size();
    std::vector<std::span<const std::uint8_t>> slices(n);
    std::uint64_t total_raw = 0;
    for (std::size_t i = 0; i < n; ++i) {
        slices[i] = std::span<const std::uint8_t>(payload.data() + pos, static_cast<std::size_t>(stream_metas[i].coded_size));
        pos += stream_metas[i].coded_size;
        total_raw += stream_metas[i].raw_size;
    }
    std::vector<std::vector<std::uint8_t>> results(n);
    std::vector<std::size_t> work_order(n);
    for (std::size_t i = 0; i < n; ++i) work_order[i] = i;
    std::stable_sort(work_order.begin(), work_order.end(), [&](std::size_t a, std::size_t b) {
        return stream_metas[a].raw_size > stream_metas[b].raw_size;
    });
    const std::size_t workers = (total_raw >= 262144u) ? weight_worker_count(n) : 1u;
    if (workers <= 1u) {
        for (const std::size_t i : work_order) {
            results[i] = decompress_stream(stream_metas[i].codec, slices[i], stream_metas[i].raw_size);
        }
    } else {
        std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false};
        std::string err_msg;
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (std::size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&]() {
                for (;;) {
                    const std::size_t k = next.fetch_add(1u, std::memory_order_relaxed);
                    if (k >= n || failed.load(std::memory_order_relaxed)) break;
                    const std::size_t i = work_order[k];
                    try {
                        results[i] = decompress_stream(stream_metas[i].codec, slices[i], stream_metas[i].raw_size);
                    } catch (const std::exception& exc) {
                        if (!failed.exchange(true)) err_msg = exc.what();
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        if (failed.load()) throw std::runtime_error(err_msg.empty() ? "parallel stream decode failed" : err_msg);
    }
    std::map<std::string, std::vector<std::uint8_t>> out;
    for (std::size_t i = 0; i < n; ++i) out.emplace(stream_metas[i].name, std::move(results[i]));
    return out;
}

std::vector<std::uint8_t> decompress_zstd_exact(std::span<const std::uint8_t> coded, std::uint64_t expected_size) {
    const auto content_size = halo::zstd::frame_content_size(coded);
    if (content_size >= halo::zstd::invalid_size) {
        throw std::runtime_error("safetensors stream requires a sized zstd frame");
    }
    if (content_size != expected_size) {
        throw std::runtime_error("safetensors zstd stream size header mismatch");
    }
    auto decoded = halo::zstd::decompress(coded, {.max_output = static_cast<std::size_t>(expected_size)});
    if (decoded.size() != expected_size) {
        throw std::runtime_error("safetensors zstd decompressed size mismatch");
    }
    return decoded;
}

std::vector<std::uint8_t> decompress_stream(
    std::uint8_t codec,
    std::span<const std::uint8_t> coded,
    std::uint64_t raw_size
) {
    if (codec == kCodecRaw) {
        if (coded.size() != raw_size) throw std::runtime_error("raw stream size mismatch");
        return std::vector<std::uint8_t>(coded.begin(), coded.end());
    }
    if (codec == kCodecRansO0) {
        return rans_o0_decode(coded, static_cast<std::size_t>(raw_size));
    }
    if (codec == kCodecZstd19) {
        return decompress_zstd_exact(coded, raw_size);
    }
    throw std::runtime_error("unknown HSN2 stream codec");
}

// ---------------------------------------------------------------------------
// Legacy HSN1 / HST2 Decoder (preserved for 100% backward compatibility)
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> decode_frame_hst2(const std::vector<std::uint8_t>& frame) {
    if (frame.size() < 36u || std::string_view(reinterpret_cast<const char*>(frame.data()), 4) != "HST2") {
        throw std::runtime_error("not a HALO native safetensors frame");
    }
    std::uint64_t pos = 4;
    const auto raw_size = read_u64(frame, pos);
    const auto data_base = read_u64(frame, pos);
    const auto tail_gap = read_u64(frame, pos);
    const auto tensor_count = read_u32(frame, pos);
    const auto stream_count = read_u32(frame, pos);
    if (tensor_count > kMaxTensors || stream_count > kMaxStreams) {
        throw std::runtime_error("HST2 table count exceeds bounds");
    }
    std::vector<StreamRef> stream_refs;
    stream_refs.reserve(stream_count);
    for (std::uint32_t i = 0; i < stream_count; ++i) {
        StreamRef ref;
        ref.name = read_string16(frame, pos);
        ref.size = read_u64(frame, pos);
        stream_refs.push_back(std::move(ref));
    }
    std::vector<TensorRef> tensors;
    tensors.reserve(tensor_count);
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        TensorRef tensor;
        tensor.name = read_string16(frame, pos);
        tensor.dtype = read_string16(frame, pos);
        tensor.width = read_u64(frame, pos);
        tensor.nbytes = read_u64(frame, pos);
        tensor.gap_before = read_u64(frame, pos);
        const auto component_count = read_u32(frame, pos);
        if (component_count > 64u) throw std::runtime_error("HST2 component count exceeds bounds");
        tensor.components.reserve(component_count);
        for (std::uint32_t j = 0; j < component_count; ++j) {
            ComponentRef component;
            component.name = read_string16(frame, pos);
            component.stream = read_string16(frame, pos);
            component.size = read_u64(frame, pos);
            tensor.components.push_back(std::move(component));
        }
        tensors.push_back(std::move(tensor));
    }

    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>> streams;
    for (auto& ref : stream_refs) {
        if (ref.size > frame.size() - pos) throw std::runtime_error("safetensors frame stream extends past EOF");
        ref.offset = pos;
        streams[ref.name] = {ref.offset, ref.size};
        pos += ref.size;
    }

    // Verify reconstructed size before reserving memory.
    if (data_base > raw_size || tail_gap > raw_size) {
        throw std::runtime_error("HST2 header offsets exceed raw_size");
    }
    std::uint64_t expected_total = data_base;
    for (const auto& tensor : tensors) {
        if (tensor.gap_before > raw_size - expected_total) throw std::runtime_error("HST2 gap size overflow");
        expected_total += tensor.gap_before;
        if (tensor.nbytes > raw_size - expected_total) throw std::runtime_error("HST2 tensor size overflow");
        expected_total += tensor.nbytes;
    }
    if (tail_gap > raw_size - expected_total || expected_total + tail_gap != raw_size) {
        throw std::runtime_error("HST2 rebuilt size mismatch");
    }

    std::map<std::string, std::uint64_t> cursors;
    auto take = [&](const std::string& name, std::uint64_t size) {
        const auto source = streams.at(name);
        auto& cursor = cursors[name];
        if (size > source.second - cursor) throw std::runtime_error("safetensors frame stream overread");
        std::vector<std::uint8_t> out(
            frame.begin() + static_cast<std::ptrdiff_t>(source.first + cursor),
            frame.begin() + static_cast<std::ptrdiff_t>(source.first + cursor + size)
        );
        cursor += size;
        return out;
    };

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(raw_size));
    append_bytes(out, take("meta/prefix", data_base));
    for (const auto& tensor : tensors) {
        append_bytes(out, take("payload/gaps", tensor.gap_before));
        std::map<std::string, std::vector<std::uint8_t>> components;
        for (const auto& component : tensor.components) components[component.name] = take(component.stream, component.size);
        append_bytes(out, merge_tensor_payload(components, tensor.dtype, tensor.nbytes, tensor.width));
    }
    append_bytes(out, take("payload/gaps", tail_gap));
    if (out.size() != raw_size) throw std::runtime_error("safetensors frame rebuilt size mismatch");
    return out;
}

std::vector<std::uint8_t> decompress_frame_hsn1(const std::string& compressor, const std::vector<std::uint8_t>& payload) {
    if (compressor != "zstd-19") throw std::runtime_error("unknown safetensors compressor");
    const auto content_size = halo::zstd::frame_content_size(payload);
    if (content_size >= halo::zstd::invalid_size) throw std::runtime_error("safetensors payload requires a sized zstd frame");
    auto frame = halo::zstd::decompress(payload, {.max_output = static_cast<std::size_t>(content_size)});
    if (frame.size() != content_size) throw std::runtime_error("zstd decompressed size mismatch");
    return frame;
}

std::vector<std::uint8_t> decode_payload_hsn1(const std::vector<std::uint8_t>& payload) {
    std::uint64_t pos = 4;
    const auto compressor = read_string16(payload, pos);
    std::vector<std::uint8_t> compressed(payload.begin() + static_cast<std::ptrdiff_t>(pos), payload.end());
    return decode_frame_hst2(decompress_frame_hsn1(compressor, compressed));
}

// ---------------------------------------------------------------------------
// HSN2 Encoder & Decoder (DFloat11 Exact Bit-Plane + Per-Stream Adaptive)
// ---------------------------------------------------------------------------

std::vector<std::uint8_t> encode_payload_hsn2(std::span<const std::uint8_t> data) {
    std::uint64_t data_base = 0;
    const auto tensors = parse_tensors(data, data_base);
    std::map<std::string, std::vector<std::uint8_t>> streams;
    std::vector<TensorRef> tensor_refs;
    tensor_refs.reserve(tensors.size());

    append_stream_span(streams, "meta/prefix", std::span<const std::uint8_t>(data.data(), static_cast<std::size_t>(data_base)));

    std::uint64_t previous_end = 0;
    for (const auto& tensor : tensors) {
        const auto gap_before = tensor.begin - previous_end;
        append_stream_span(
            streams,
            "payload/gaps",
            std::span<const std::uint8_t>(data.data() + data_base + previous_end, static_cast<std::size_t>(gap_before))
        );
        const std::uint64_t tensor_nbytes = tensor.end - tensor.begin;
        const std::span<const std::uint8_t> tensor_span(
            data.data() + data_base + tensor.begin,
            static_cast<std::size_t>(tensor_nbytes)
        );

        TensorRef ref;
        ref.name = tensor.name;
        ref.dtype = tensor.dtype;
        ref.width = tensor.width;
        ref.nbytes = tensor_nbytes;
        ref.gap_before = gap_before;

        for (auto& component : split_tensor_payload(tensor_span, tensor.dtype, tensor.width)) {
            const std::string stream_name = "tensor/" + tensor.dtype + "/" + component.first;
            append_stream(streams, stream_name, component.second);
            ref.components.push_back({component.first, stream_name, static_cast<std::uint64_t>(component.second.size())});
        }
        tensor_refs.push_back(std::move(ref));
        previous_end = tensor.end;
    }

    const std::uint64_t tail_gap = data.size() - data_base - previous_end;
    append_stream_span(
        streams,
        "payload/gaps",
        std::span<const std::uint8_t>(data.data() + data_base + previous_end, static_cast<std::size_t>(tail_gap))
    );

    // Independently code each stream in parallel with the smallest of {raw, rans-o0, zstd}.
    std::vector<Hsn2StreamMeta> stream_metas;
    std::vector<std::vector<std::uint8_t>> coded_streams;
    std::size_t total_coded_bytes = 0;
    encode_streams_parallel(streams, stream_metas, coded_streams, total_coded_bytes);

    // Serialize header + stream table + tensor table.
    std::vector<std::uint8_t> meta_raw;
    append_u64(meta_raw, data.size());
    append_u64(meta_raw, data_base);
    append_u64(meta_raw, tail_gap);
    append_u32(meta_raw, static_cast<std::uint32_t>(tensor_refs.size()));
    append_u32(meta_raw, static_cast<std::uint32_t>(stream_metas.size()));
    for (const auto& s : stream_metas) {
        append_string16(meta_raw, s.name);
        append_u64(meta_raw, s.raw_size);
        append_u8(meta_raw, s.codec);
        append_u64(meta_raw, s.coded_size);
    }
    for (const auto& tensor : tensor_refs) {
        append_string16(meta_raw, tensor.name);
        append_string16(meta_raw, tensor.dtype);
        append_u64(meta_raw, tensor.width);
        append_u64(meta_raw, tensor.nbytes);
        append_u64(meta_raw, tensor.gap_before);
        append_u32(meta_raw, static_cast<std::uint32_t>(tensor.components.size()));
        for (const auto& component : tensor.components) {
            append_string16(meta_raw, component.name);
            append_string16(meta_raw, component.stream);
            append_u64(meta_raw, component.size);
        }
    }

    std::uint8_t meta_codec = kCodecRaw;
    std::vector<std::uint8_t> meta_coded = halo::zstd::compress(meta_raw, {.level = (meta_raw.size() <= 16384u ? 19 : 3)});
    if (meta_coded.size() < meta_raw.size()) {
        meta_codec = kCodecZstd19;
    } else {
        meta_codec = kCodecRaw;
        meta_coded = meta_raw;
    }

    std::vector<std::uint8_t> payload;
    payload.reserve(21u + meta_coded.size() + total_coded_bytes);
    payload.insert(payload.end(), {'H', 'S', 'N', '2'});
    append_u8(payload, meta_codec);
    append_u64(payload, meta_raw.size());
    append_u64(payload, meta_coded.size());
    append_bytes(payload, meta_coded);
    for (auto& coded : coded_streams) {
        append_bytes(payload, coded);
        coded.clear();
        coded.shrink_to_fit();
    }
    return payload;
}

std::vector<std::uint8_t> decode_payload_hsn2(const std::vector<std::uint8_t>& payload) {
    if (payload.size() < 21u || std::string_view(reinterpret_cast<const char*>(payload.data()), 4) != "HSN2") {
        throw std::runtime_error("not a HALO HSN2 safetensors payload");
    }
    std::uint64_t pos = 4;
    const std::uint8_t meta_codec = read_u8(payload, pos);
    const std::uint64_t meta_raw_size = read_u64(payload, pos);
    const std::uint64_t meta_coded_size = read_u64(payload, pos);
    if (meta_raw_size > kMaxMetaBytes) throw std::runtime_error("HSN2 metadata size exceeds limit");
    if (meta_coded_size > payload.size() - pos) throw std::runtime_error("HSN2 metadata extends past EOF");

    const std::span<const std::uint8_t> meta_span(payload.data() + pos, static_cast<std::size_t>(meta_coded_size));
    pos += meta_coded_size;

    std::vector<std::uint8_t> meta;
    if (meta_codec == kCodecRaw) {
        if (meta_coded_size != meta_raw_size) throw std::runtime_error("HSN2 raw metadata size mismatch");
        meta.assign(meta_span.begin(), meta_span.end());
    } else if (meta_codec == kCodecZstd19) {
        meta = decompress_zstd_exact(meta_span, meta_raw_size);
    } else {
        throw std::runtime_error("unknown HSN2 metadata codec");
    }

    std::uint64_t mpos = 0;
    const std::uint64_t raw_size = read_u64(meta, mpos);
    const std::uint64_t data_base = read_u64(meta, mpos);
    const std::uint64_t tail_gap = read_u64(meta, mpos);
    const std::uint32_t tensor_count = read_u32(meta, mpos);
    const std::uint32_t stream_count = read_u32(meta, mpos);
    if (tensor_count > kMaxTensors || stream_count > kMaxStreams) {
        throw std::runtime_error("HSN2 table count exceeds bounds");
    }
    if (data_base > raw_size || tail_gap > raw_size) {
        throw std::runtime_error("HSN2 header offsets exceed raw_size");
    }

    std::vector<Hsn2StreamMeta> stream_metas;
    stream_metas.reserve(stream_count);
    std::map<std::string, std::uint64_t> stream_expected_size;
    std::uint64_t total_stream_raw = 0;
    for (std::uint32_t i = 0; i < stream_count; ++i) {
        Hsn2StreamMeta s;
        s.name = read_string16(meta, mpos);
        s.raw_size = read_u64(meta, mpos);
        s.codec = read_u8(meta, mpos);
        s.coded_size = read_u64(meta, mpos);
        if (s.codec != kCodecRaw && s.codec != kCodecRansO0 && s.codec != kCodecZstd19) {
            throw std::runtime_error("invalid HSN2 stream codec id");
        }
        if (s.codec == kCodecRaw && s.coded_size != s.raw_size) {
            throw std::runtime_error("HSN2 raw stream coded/raw size mismatch");
        }
        if (!stream_expected_size.emplace(s.name, s.raw_size).second) {
            throw std::runtime_error("duplicate HSN2 stream name: " + s.name);
        }
        if (s.raw_size > std::numeric_limits<std::uint64_t>::max() - total_stream_raw) {
            throw std::runtime_error("HSN2 total stream size overflow");
        }
        total_stream_raw += s.raw_size;
        stream_metas.push_back(std::move(s));
    }

    // Even with F16 df11_exp expansion (1 byte for 5 bits -> 2.375x/2x = 1.1875x raw),
    // total stream raw bytes cannot exceed 2 * raw_size + stream_count.
    constexpr std::uint64_t kMaxRawSize = std::numeric_limits<std::uint64_t>::max() / 4u;
    if (raw_size > kMaxRawSize || total_stream_raw > raw_size * 2u + static_cast<std::uint64_t>(stream_count)) {
        throw std::runtime_error("HSN2 expanded stream size exceeds plausible bound");
    }

    std::vector<TensorRef> tensors;
    tensors.reserve(tensor_count);
    std::uint64_t expected_rebuilt = data_base;
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        TensorRef tensor;
        tensor.name = read_string16(meta, mpos);
        tensor.dtype = read_string16(meta, mpos);
        tensor.width = read_u64(meta, mpos);
        tensor.nbytes = read_u64(meta, mpos);
        tensor.gap_before = read_u64(meta, mpos);
        const std::uint32_t component_count = read_u32(meta, mpos);
        if (component_count > 64u) throw std::runtime_error("HSN2 component count exceeds bounds");
        if (tensor.width == 0 || tensor.nbytes % tensor.width != 0) {
            throw std::runtime_error("HSN2 invalid tensor width/nbytes");
        }
        if (tensor.gap_before > raw_size - expected_rebuilt) throw std::runtime_error("HSN2 gap exceeds raw_size");
        expected_rebuilt += tensor.gap_before;
        if (tensor.nbytes > raw_size - expected_rebuilt) throw std::runtime_error("HSN2 tensor exceeds raw_size");
        expected_rebuilt += tensor.nbytes;

        tensor.components.reserve(component_count);
        for (std::uint32_t j = 0; j < component_count; ++j) {
            ComponentRef component;
            component.name = read_string16(meta, mpos);
            component.stream = read_string16(meta, mpos);
            component.size = read_u64(meta, mpos);
            tensor.components.push_back(std::move(component));
        }
        tensors.push_back(std::move(tensor));
    }
    if (mpos != meta.size()) throw std::runtime_error("trailing garbage in HSN2 metadata");
    if (tail_gap > raw_size - expected_rebuilt || expected_rebuilt + tail_gap != raw_size) {
        throw std::runtime_error("HSN2 rebuilt size does not match raw_size");
    }

    // Validate stream byte extents before decompressing.
    std::uint64_t check_pos = pos;
    for (const auto& s : stream_metas) {
        if (s.coded_size > payload.size() - check_pos) {
            throw std::runtime_error("HSN2 coded stream extends past EOF");
        }
        check_pos += s.coded_size;
    }
    if (check_pos != payload.size()) {
        throw std::runtime_error("trailing bytes after HSN2 streams");
    }

    auto decoded_streams = decode_streams_parallel(stream_metas, payload, pos);

    std::map<std::string, std::uint64_t> cursors;
    auto take = [&](const std::string& name, std::uint64_t size) {
        const auto it = decoded_streams.find(name);
        if (it == decoded_streams.end()) throw std::runtime_error("missing HSN2 stream: " + name);
        const auto& src = it->second;
        auto& cursor = cursors[name];
        if (size > src.size() - cursor) throw std::runtime_error("HSN2 stream overread: " + name);
        std::vector<std::uint8_t> slice(
            src.begin() + static_cast<std::ptrdiff_t>(cursor),
            src.begin() + static_cast<std::ptrdiff_t>(cursor + size)
        );
        cursor += size;
        return slice;
    };

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(raw_size));
    append_bytes(out, take("meta/prefix", data_base));
    for (const auto& tensor : tensors) {
        append_bytes(out, take("payload/gaps", tensor.gap_before));
        std::map<std::string, std::vector<std::uint8_t>> components;
        for (const auto& component : tensor.components) {
            if (!components.emplace(component.name, take(component.stream, component.size)).second) {
                throw std::runtime_error("duplicate tensor component name: " + component.name);
            }
        }
        append_bytes(out, merge_tensor_payload(components, tensor.dtype, tensor.nbytes, tensor.width));
    }
    append_bytes(out, take("payload/gaps", tail_gap));

    for (const auto& item : decoded_streams) {
        const auto cur_it = cursors.find(item.first);
        const std::uint64_t consumed = (cur_it == cursors.end()) ? 0u : cur_it->second;
        if (consumed != item.second.size()) {
            throw std::runtime_error("unconsumed bytes in HSN2 stream: " + item.first);
        }
    }
    if (out.size() != raw_size) throw std::runtime_error("HSN2 rebuilt size mismatch");
    return out;
}

// ---------------------------------------------------------------------------
// HSN3 Encoder & Decoder (Zero-Float Tensor-Aware Lossless Model Delta)
// ---------------------------------------------------------------------------

inline std::uint16_t read_le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8u);
}

inline void write_le16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8u) & 0xffu);
}

inline std::uint32_t read_le32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8u) |
           (static_cast<std::uint32_t>(p[2]) << 16u) |
           (static_cast<std::uint32_t>(p[3]) << 24u);
}

inline void write_le32(std::uint8_t* p, std::uint32_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xffu);
    p[1] = static_cast<std::uint8_t>((v >> 8u) & 0xffu);
    p[2] = static_cast<std::uint8_t>((v >> 16u) & 0xffu);
    p[3] = static_cast<std::uint8_t>((v >> 24u) & 0xffu);
}

inline std::uint16_t fp16_to_ordered(std::uint16_t u) {
    return (u & 0x8000u) ? static_cast<std::uint16_t>(~u) : static_cast<std::uint16_t>(u ^ 0x8000u);
}

inline std::uint16_t ordered_to_fp16(std::uint16_t o) {
    return (o & 0x8000u) ? static_cast<std::uint16_t>(o ^ 0x8000u) : static_cast<std::uint16_t>(~o);
}

inline std::uint16_t zigzag16_encode(std::uint16_t diff) {
    const std::uint16_t mask = (diff & 0x8000u) ? 0xffffu : 0x0000u;
    return static_cast<std::uint16_t>((diff << 1u) ^ mask);
}

inline std::uint16_t zigzag16_decode(std::uint16_t zz) {
    const std::uint16_t mask = (zz & 1u) ? 0xffffu : 0x0000u;
    return static_cast<std::uint16_t>((zz >> 1u) ^ mask);
}

inline std::uint32_t fp32_to_ordered(std::uint32_t u) {
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

inline std::uint32_t ordered_to_fp32(std::uint32_t o) {
    return (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
}

inline std::uint32_t zigzag32_encode(std::uint32_t diff) {
    const std::uint32_t mask = (diff & 0x80000000u) ? 0xffffffffu : 0x00000000u;
    return (diff << 1u) ^ mask;
}

inline std::uint32_t zigzag32_decode(std::uint32_t zz) {
    const std::uint32_t mask = (zz & 1u) ? 0xffffffffu : 0x00000000u;
    return (zz >> 1u) ^ mask;
}

inline std::uint8_t extract_exp16(std::uint16_t u, bool is_bf16) {
    return is_bf16 ? static_cast<std::uint8_t>((u >> 7u) & 0xffu)
                   : static_cast<std::uint8_t>((u >> 10u) & 0x1fu);
}

inline std::uint32_t bitlen_u32(std::uint32_t v) {
    std::uint32_t b = 0;
    while (v != 0u) {
        ++b;
        v >>= 1u;
    }
    return b;
}

std::uint8_t compute_median_exp16(const std::uint8_t* donor_ptr, std::size_t elems, bool is_bf16) {
    if (elems == 0) return 0;
    std::array<std::uint64_t, 256> hist{};
    for (std::size_t i = 0; i < elems; ++i) {
        ++hist[extract_exp16(read_le16(donor_ptr + i * 2u), is_bf16)];
    }
    const std::uint64_t half = (static_cast<std::uint64_t>(elems) + 1u) / 2u;
    std::uint64_t acc = 0;
    for (std::size_t e = 0; e < 256u; ++e) {
        acc += hist[e];
        if (acc >= half) return static_cast<std::uint8_t>(e);
    }
    return 0;
}

struct DeltaTensorRef {
    std::string name;
    std::string dtype;
    std::uint64_t width = 1;
    std::uint64_t nbytes = 0;
    std::uint64_t gap_before = 0;
    std::uint8_t delta_mode = kDeltaStandalone;
    std::uint8_t param = 0;
    std::vector<ComponentRef> components;
};

struct DonorTensorView {
    std::string dtype;
    const std::uint8_t* ptr = nullptr;
    std::uint64_t nbytes = 0;
};

std::string_view canonical_tensor_name(std::string_view name) {
    if (name.starts_with("model.language_model.")) return name.substr(21u);
    if (name.starts_with("language_model.model.")) return name.substr(21u);
    if (name.starts_with("language_model.")) return name.substr(15u);
    if (name.starts_with("model.")) return name.substr(6u);
    return name;
}

const DonorTensorView* find_donor_view(
    const std::map<std::string, DonorTensorView>& exact_map,
    const std::map<std::string, DonorTensorView>& canon_map,
    const std::string& name
) {
    if (const auto it = exact_map.find(name); it != exact_map.end()) return &it->second;
    const std::string canon(canonical_tensor_name(name));
    if (const auto it = canon_map.find(canon); it != canon_map.end()) return &it->second;
    return nullptr;
}

bool should_use_delta16(const std::uint8_t* target_ptr, const std::uint8_t* donor_ptr, std::size_t elems) {
    if (elems == 0) return false;
    const std::size_t sample_n = std::min<std::size_t>(elems, 4096u);
    const std::size_t step = std::max<std::size_t>(1u, elems / sample_n);
    std::uint64_t bitlen_sum = 0;
    std::uint64_t count = 0;
    for (std::size_t i = 0; i < elems && count < sample_n; i += step) {
        const std::uint16_t t = read_le16(target_ptr + i * 2u);
        const std::uint16_t b = read_le16(donor_ptr + i * 2u);
        const std::uint16_t diff = static_cast<std::uint16_t>(fp16_to_ordered(t) - fp16_to_ordered(b));
        const std::uint16_t zz = zigzag16_encode(diff);
        bitlen_sum += bitlen_u32(zz);
        ++count;
    }
    // Standalone BF16 HSN2 averages ~10.6 bits/elem; delta wins comfortably when avg bitlen <= 9.4.
    return (bitlen_sum * 10u) <= (count * 94u);
}

bool should_use_delta32(
    const std::uint8_t* target_ptr,
    const std::uint8_t* donor_ptr,
    std::size_t elems,
    bool donor_is_bf16
) {
    if (elems == 0) return false;
    const std::size_t sample_n = std::min<std::size_t>(elems, 4096u);
    const std::size_t step = std::max<std::size_t>(1u, elems / sample_n);
    std::uint64_t bitlen_sum = 0;
    std::uint64_t count = 0;
    for (std::size_t i = 0; i < elems && count < sample_n; i += step) {
        const std::uint32_t t = read_le32(target_ptr + i * 4u);
        const std::uint32_t b = donor_is_bf16
                                    ? (static_cast<std::uint32_t>(read_le16(donor_ptr + i * 2u)) << 16u)
                                    : read_le32(donor_ptr + i * 4u);
        const std::uint32_t diff = fp32_to_ordered(t) - fp32_to_ordered(b);
        const std::uint32_t zz = zigzag32_encode(diff);
        bitlen_sum += bitlen_u32(zz);
        ++count;
    }
    // Standalone F32 HSN2 averages ~26.6 bits/elem; delta wins comfortably when avg bitlen <= 24.5.
    return (bitlen_sum * 10u) <= (count * 245u);
}

std::vector<std::uint8_t> encode_payload_hsn3(
    std::span<const std::uint8_t> target_data,
    std::span<const std::span<const std::uint8_t>> donor_shards
) {
    std::uint64_t target_base = 0;
    const auto target_tensors = parse_tensors(target_data, target_base);

    std::map<std::string, DonorTensorView> donor_map;
    std::map<std::string, DonorTensorView> canon_donor_map;
    for (const auto donor_data : donor_shards) {
        std::uint64_t donor_base = 0;
        const auto donor_tensors = parse_tensors(donor_data, donor_base);
        for (const auto& dt : donor_tensors) {
            const DonorTensorView view{dt.dtype, donor_data.data() + donor_base + dt.begin, dt.end - dt.begin};
            donor_map.emplace(dt.name, view);
            canon_donor_map.emplace(std::string(canonical_tensor_name(dt.name)), view);
        }
    }

    std::map<std::string, std::vector<std::uint8_t>> streams;
    std::vector<DeltaTensorRef> tensor_refs;
    tensor_refs.reserve(target_tensors.size());

    append_stream_span(
        streams,
        "meta/prefix",
        std::span<const std::uint8_t>(target_data.data(), static_cast<std::size_t>(target_base))
    );

    std::uint64_t previous_end = 0;
    for (std::size_t t_idx = 0; t_idx < target_tensors.size(); ++t_idx) {
        const auto& tensor = target_tensors[t_idx];
        const auto gap_before = tensor.begin - previous_end;
        append_stream_span(
            streams,
            "payload/gaps",
            std::span<const std::uint8_t>(target_data.data() + target_base + previous_end, static_cast<std::size_t>(gap_before))
        );

        const std::uint64_t tensor_nbytes = tensor.end - tensor.begin;
        const std::uint8_t* t_ptr = target_data.data() + target_base + tensor.begin;
        const std::span<const std::uint8_t> tensor_span(t_ptr, static_cast<std::size_t>(tensor_nbytes));

        DeltaTensorRef ref;
        ref.name = tensor.name;
        ref.dtype = tensor.dtype;
        ref.width = tensor.width;
        ref.nbytes = tensor_nbytes;
        ref.gap_before = gap_before;

        const DonorTensorView* dv_ptr = find_donor_view(donor_map, canon_donor_map, tensor.name);
        bool handled = false;

        if (dv_ptr != nullptr) {
            const DonorTensorView& dv = *dv_ptr;
            // Mode 1: Exact byte-identical tensor (0 bytes stored!).
            if (dv.dtype == tensor.dtype && dv.nbytes == tensor_nbytes &&
                (tensor_nbytes == 0 || std::equal(t_ptr, t_ptr + tensor_nbytes, dv.ptr))) {
                ref.delta_mode = kDeltaIdentical;
                handled = true;
            }
            // Mode 2: BF16<-BF16 or F16<-F16 donor-exponent-conditioned Ordered-Sub + ZigZag.
            else if ((tensor.dtype == "BF16" || tensor.dtype == "F16") &&
                     dv.dtype == tensor.dtype && dv.nbytes == tensor_nbytes &&
                     (tensor_nbytes % 2u) == 0u) {
                const std::size_t elems = static_cast<std::size_t>(tensor_nbytes / 2u);
                if (should_use_delta16(t_ptr, dv.ptr, elems)) {
                    const bool is_bf16 = (tensor.dtype == "BF16");
                    const std::uint8_t med_e = compute_median_exp16(dv.ptr, elems, is_bf16);
                    ref.delta_mode = kDeltaOrdered16Exp8;
                    ref.param = med_e;

                    std::array<std::vector<std::uint8_t>, 8> hi_b;
                    std::array<std::vector<std::uint8_t>, 8> lo0_b;
                    std::vector<std::uint8_t> lo1;
                    for (std::size_t i = 0; i < elems; ++i) {
                        const std::uint16_t b = read_le16(dv.ptr + i * 2u);
                        const std::uint16_t t = read_le16(t_ptr + i * 2u);
                        const std::uint8_t exp = extract_exp16(b, is_bf16);
                        const int rel = static_cast<int>(exp) - (static_cast<int>(med_e) - 5);
                        const std::size_t k = static_cast<std::size_t>(rel < 0 ? 0 : (rel > 7 ? 7 : rel));
                        const std::uint16_t diff = static_cast<std::uint16_t>(fp16_to_ordered(t) - fp16_to_ordered(b));
                        const std::uint16_t zz = zigzag16_encode(diff);
                        const std::uint8_t hi = static_cast<std::uint8_t>(zz >> 8u);
                        const std::uint8_t lo = static_cast<std::uint8_t>(zz & 0xffu);
                        hi_b[k].push_back(hi);
                        if (hi == 0u) lo0_b[k].push_back(lo);
                        else lo1.push_back(lo);
                    }

                    const std::string pfx = (tensor_nbytes >= 32768u)
                                                ? ("d16/" + std::to_string(t_idx) + "/")
                                                : ("d16/small/" + tensor.dtype + "/");
                    for (std::size_t k = 0; k < 8u; ++k) {
                        if (!hi_b[k].empty()) {
                            const std::string cname = "hi" + std::to_string(k);
                            const std::string sname = pfx + cname;
                            append_stream(streams, sname, hi_b[k]);
                            ref.components.push_back({cname, sname, static_cast<std::uint64_t>(hi_b[k].size())});
                        }
                        if (!lo0_b[k].empty()) {
                            const std::string cname = "lo0_" + std::to_string(k);
                            const std::string sname = pfx + cname;
                            append_stream(streams, sname, lo0_b[k]);
                            ref.components.push_back({cname, sname, static_cast<std::uint64_t>(lo0_b[k].size())});
                        }
                    }
                    if (!lo1.empty()) {
                        const std::string sname = pfx + "lo1";
                        append_stream(streams, sname, lo1);
                        ref.components.push_back({"lo1", sname, static_cast<std::uint64_t>(lo1.size())});
                    }
                    handled = true;
                }
            }
            // Mode 3/4: F32<-F32 or cross-dtype F32<-BF16 Ordered-Sub + ZigZag conditioned planes.
            else if (tensor.dtype == "F32" && (tensor_nbytes % 4u) == 0u &&
                     ((dv.dtype == "F32" && dv.nbytes == tensor_nbytes) ||
                      (dv.dtype == "BF16" && dv.nbytes * 2u == tensor_nbytes))) {
                const bool donor_is_bf16 = (dv.dtype == "BF16");
                const std::size_t elems = static_cast<std::size_t>(tensor_nbytes / 4u);
                if (should_use_delta32(t_ptr, dv.ptr, elems, donor_is_bf16)) {
                    ref.delta_mode = donor_is_bf16 ? kDeltaOrdered32FromBf16 : kDeltaOrdered32;
                    std::vector<std::uint8_t> b3, b2_z, b2_nz, b1_z, b1_nz, b0_z, b0_nz;
                    b3.reserve(elems);
                    for (std::size_t i = 0; i < elems; ++i) {
                        const std::uint32_t t = read_le32(t_ptr + i * 4u);
                        const std::uint32_t b = donor_is_bf16
                                                    ? (static_cast<std::uint32_t>(read_le16(dv.ptr + i * 2u)) << 16u)
                                                    : read_le32(dv.ptr + i * 4u);
                        const std::uint32_t diff = fp32_to_ordered(t) - fp32_to_ordered(b);
                        const std::uint32_t zz = zigzag32_encode(diff);
                        const std::uint8_t x3 = static_cast<std::uint8_t>((zz >> 24u) & 0xffu);
                        const std::uint8_t x2 = static_cast<std::uint8_t>((zz >> 16u) & 0xffu);
                        const std::uint8_t x1 = static_cast<std::uint8_t>((zz >> 8u) & 0xffu);
                        const std::uint8_t x0 = static_cast<std::uint8_t>(zz & 0xffu);
                        b3.push_back(x3);
                        if (x3 == 0u) {
                            b2_z.push_back(x2);
                            if (x2 == 0u) {
                                b1_z.push_back(x1);
                                if (x1 == 0u) b0_z.push_back(x0);
                                else b0_nz.push_back(x0);
                            } else {
                                b1_nz.push_back(x1);
                                b0_nz.push_back(x0);
                            }
                        } else {
                            b2_nz.push_back(x2);
                            b1_nz.push_back(x1);
                            b0_nz.push_back(x0);
                        }
                    }

                    const std::string pfx = (tensor_nbytes >= 65536u)
                                                ? ("d32/" + std::to_string(t_idx) + "/")
                                                : "d32/small/";
                    auto emit = [&](const char* cname, const std::vector<std::uint8_t>& vec) {
                        if (vec.empty()) return;
                        const std::string sname = pfx + cname;
                        append_stream(streams, sname, vec);
                        ref.components.push_back({cname, sname, static_cast<std::uint64_t>(vec.size())});
                    };
                    emit("b3", b3);
                    emit("b2_z", b2_z);
                    emit("b2_nz", b2_nz);
                    emit("b1_z", b1_z);
                    emit("b1_nz", b1_nz);
                    emit("b0_z", b0_z);
                    emit("b0_nz", b0_nz);
                    handled = true;
                }
            }
        }

        if (!handled) {
            ref.delta_mode = kDeltaStandalone;
            for (auto& component : split_tensor_payload(tensor_span, tensor.dtype, tensor.width)) {
                const std::string stream_name = "tensor/" + tensor.dtype + "/" + component.first;
                append_stream(streams, stream_name, component.second);
                ref.components.push_back({component.first, stream_name, static_cast<std::uint64_t>(component.second.size())});
            }
        }

        tensor_refs.push_back(std::move(ref));
        previous_end = tensor.end;
    }

    const std::uint64_t tail_gap = target_data.size() - target_base - previous_end;
    append_stream_span(
        streams,
        "payload/gaps",
        std::span<const std::uint8_t>(target_data.data() + target_base + previous_end, static_cast<std::size_t>(tail_gap))
    );

    std::vector<Hsn2StreamMeta> stream_metas;
    std::vector<std::vector<std::uint8_t>> coded_streams;
    std::size_t total_coded_bytes = 0;
    encode_streams_parallel(streams, stream_metas, coded_streams, total_coded_bytes);

    std::vector<std::uint8_t> meta_raw;
    append_u64(meta_raw, target_data.size());
    append_u64(meta_raw, target_base);
    append_u64(meta_raw, tail_gap);
    append_u32(meta_raw, static_cast<std::uint32_t>(tensor_refs.size()));
    append_u32(meta_raw, static_cast<std::uint32_t>(stream_metas.size()));
    for (const auto& s : stream_metas) {
        append_string16(meta_raw, s.name);
        append_u64(meta_raw, s.raw_size);
        append_u8(meta_raw, s.codec);
        append_u64(meta_raw, s.coded_size);
    }
    for (const auto& tensor : tensor_refs) {
        append_string16(meta_raw, tensor.name);
        append_string16(meta_raw, tensor.dtype);
        append_u64(meta_raw, tensor.width);
        append_u64(meta_raw, tensor.nbytes);
        append_u64(meta_raw, tensor.gap_before);
        append_u8(meta_raw, tensor.delta_mode);
        append_u8(meta_raw, tensor.param);
        append_u32(meta_raw, static_cast<std::uint32_t>(tensor.components.size()));
        for (const auto& component : tensor.components) {
            append_string16(meta_raw, component.name);
            append_string16(meta_raw, component.stream);
            append_u64(meta_raw, component.size);
        }
    }

    std::uint8_t meta_codec = kCodecRaw;
    std::vector<std::uint8_t> meta_coded = halo::zstd::compress(meta_raw, {.level = (meta_raw.size() <= 16384u ? 19 : 3)});
    if (meta_coded.size() < meta_raw.size()) {
        meta_codec = kCodecZstd19;
    } else {
        meta_codec = kCodecRaw;
        meta_coded = meta_raw;
    }

    std::vector<std::uint8_t> payload;
    payload.reserve(21u + meta_coded.size() + total_coded_bytes);
    payload.insert(payload.end(), {'H', 'S', 'N', '3'});
    append_u8(payload, meta_codec);
    append_u64(payload, meta_raw.size());
    append_u64(payload, meta_coded.size());
    append_bytes(payload, meta_coded);
    for (auto& coded : coded_streams) {
        append_bytes(payload, coded);
        coded.clear();
        coded.shrink_to_fit();
    }
    return payload;
}

std::vector<std::uint8_t> decode_payload_hsn3(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::span<const std::uint8_t>> donor_shards
) {
    if (payload.size() < 21u || std::string_view(reinterpret_cast<const char*>(payload.data()), 4) != "HSN3") {
        throw std::runtime_error("not a HALO HSN3 safetensors delta payload");
    }
    std::uint64_t pos = 4;
    const std::uint8_t meta_codec = read_u8(payload, pos);
    const std::uint64_t meta_raw_size = read_u64(payload, pos);
    const std::uint64_t meta_coded_size = read_u64(payload, pos);
    if (meta_raw_size > kMaxMetaBytes) throw std::runtime_error("HSN3 metadata size exceeds limit");
    if (meta_coded_size > payload.size() - pos) throw std::runtime_error("HSN3 metadata extends past EOF");

    const std::span<const std::uint8_t> meta_span(payload.data() + pos, static_cast<std::size_t>(meta_coded_size));
    pos += meta_coded_size;

    std::vector<std::uint8_t> meta;
    if (meta_codec == kCodecRaw) {
        if (meta_coded_size != meta_raw_size) throw std::runtime_error("HSN3 raw metadata size mismatch");
        meta.assign(meta_span.begin(), meta_span.end());
    } else if (meta_codec == kCodecZstd19) {
        meta = decompress_zstd_exact(meta_span, meta_raw_size);
    } else {
        throw std::runtime_error("unknown HSN3 metadata codec");
    }

    std::uint64_t mpos = 0;
    const std::uint64_t raw_size = read_u64(meta, mpos);
    const std::uint64_t data_base = read_u64(meta, mpos);
    const std::uint64_t tail_gap = read_u64(meta, mpos);
    const std::uint32_t tensor_count = read_u32(meta, mpos);
    const std::uint32_t stream_count = read_u32(meta, mpos);
    if (tensor_count > kMaxTensors || stream_count > kMaxStreams) {
        throw std::runtime_error("HSN3 table count exceeds bounds");
    }
    if (data_base > raw_size || tail_gap > raw_size) {
        throw std::runtime_error("HSN3 header offsets exceed raw_size");
    }

    std::vector<Hsn2StreamMeta> stream_metas;
    stream_metas.reserve(stream_count);
    std::map<std::string, std::uint64_t> stream_expected_size;
    std::uint64_t total_stream_raw = 0;
    for (std::uint32_t i = 0; i < stream_count; ++i) {
        Hsn2StreamMeta s;
        s.name = read_string16(meta, mpos);
        s.raw_size = read_u64(meta, mpos);
        s.codec = read_u8(meta, mpos);
        s.coded_size = read_u64(meta, mpos);
        if (s.codec != kCodecRaw && s.codec != kCodecRansO0 && s.codec != kCodecZstd19) {
            throw std::runtime_error("invalid HSN3 stream codec id");
        }
        if (s.codec == kCodecRaw && s.coded_size != s.raw_size) {
            throw std::runtime_error("HSN3 raw stream coded/raw size mismatch");
        }
        if (!stream_expected_size.emplace(s.name, s.raw_size).second) {
            throw std::runtime_error("duplicate HSN3 stream name: " + s.name);
        }
        if (s.raw_size > std::numeric_limits<std::uint64_t>::max() - total_stream_raw) {
            throw std::runtime_error("HSN3 total stream size overflow");
        }
        total_stream_raw += s.raw_size;
        stream_metas.push_back(std::move(s));
    }

    constexpr std::uint64_t kMaxRawSize = std::numeric_limits<std::uint64_t>::max() / 4u;
    if (raw_size > kMaxRawSize || total_stream_raw > raw_size * 2u + static_cast<std::uint64_t>(stream_count)) {
        throw std::runtime_error("HSN3 expanded stream size exceeds plausible bound");
    }

    std::vector<DeltaTensorRef> tensors;
    tensors.reserve(tensor_count);
    std::uint64_t expected_rebuilt = data_base;
    for (std::uint32_t i = 0; i < tensor_count; ++i) {
        DeltaTensorRef tensor;
        tensor.name = read_string16(meta, mpos);
        tensor.dtype = read_string16(meta, mpos);
        tensor.width = read_u64(meta, mpos);
        tensor.nbytes = read_u64(meta, mpos);
        tensor.gap_before = read_u64(meta, mpos);
        tensor.delta_mode = read_u8(meta, mpos);
        tensor.param = read_u8(meta, mpos);
        const std::uint32_t component_count = read_u32(meta, mpos);
        if (component_count > 64u) throw std::runtime_error("HSN3 component count exceeds bounds");
        if (tensor.width == 0 || tensor.nbytes % tensor.width != 0) {
            throw std::runtime_error("HSN3 invalid tensor width/nbytes");
        }
        if (tensor.gap_before > raw_size - expected_rebuilt) throw std::runtime_error("HSN3 gap exceeds raw_size");
        expected_rebuilt += tensor.gap_before;
        if (tensor.nbytes > raw_size - expected_rebuilt) throw std::runtime_error("HSN3 tensor exceeds raw_size");
        expected_rebuilt += tensor.nbytes;

        tensor.components.reserve(component_count);
        for (std::uint32_t j = 0; j < component_count; ++j) {
            ComponentRef component;
            component.name = read_string16(meta, mpos);
            component.stream = read_string16(meta, mpos);
            component.size = read_u64(meta, mpos);
            tensor.components.push_back(std::move(component));
        }
        tensors.push_back(std::move(tensor));
    }
    if (mpos != meta.size()) throw std::runtime_error("trailing garbage in HSN3 metadata");
    if (tail_gap > raw_size - expected_rebuilt || expected_rebuilt + tail_gap != raw_size) {
        throw std::runtime_error("HSN3 rebuilt size does not match raw_size");
    }

    std::uint64_t check_pos = pos;
    for (const auto& s : stream_metas) {
        if (s.coded_size > payload.size() - check_pos) throw std::runtime_error("HSN3 coded stream extends past EOF");
        check_pos += s.coded_size;
    }
    if (check_pos != payload.size()) throw std::runtime_error("trailing bytes after HSN3 streams");

    std::map<std::string, DonorTensorView> donor_map;
    std::map<std::string, DonorTensorView> canon_donor_map;
    for (const auto donor_data : donor_shards) {
        std::uint64_t donor_base = 0;
        const auto donor_tensors = parse_tensors(donor_data, donor_base);
        for (const auto& dt : donor_tensors) {
            const DonorTensorView view{dt.dtype, donor_data.data() + donor_base + dt.begin, dt.end - dt.begin};
            donor_map.emplace(dt.name, view);
            canon_donor_map.emplace(std::string(canonical_tensor_name(dt.name)), view);
        }
    }

    auto decoded_streams = decode_streams_parallel(stream_metas, payload, pos);

    std::map<std::string, std::uint64_t> cursors;
    auto take_span = [&](const std::string& name, std::uint64_t size) -> std::span<const std::uint8_t> {
        const auto it = decoded_streams.find(name);
        if (it == decoded_streams.end()) throw std::runtime_error("missing HSN3 stream: " + name);
        const auto& src = it->second;
        auto& cursor = cursors[name];
        if (size > src.size() - cursor) throw std::runtime_error("HSN3 stream overread: " + name);
        const std::span<const std::uint8_t> slice(src.data() + cursor, static_cast<std::size_t>(size));
        cursor += size;
        return slice;
    };

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(raw_size));
    {
        const auto prefix = take_span("meta/prefix", data_base);
        out.insert(out.end(), prefix.begin(), prefix.end());
    }

    for (const auto& tensor : tensors) {
        const auto gap = take_span("payload/gaps", tensor.gap_before);
        out.insert(out.end(), gap.begin(), gap.end());

        if (tensor.delta_mode == kDeltaStandalone) {
            std::map<std::string, std::vector<std::uint8_t>> components;
            for (const auto& component : tensor.components) {
                const auto sp = take_span(component.stream, component.size);
                if (!components.emplace(component.name, std::vector<std::uint8_t>(sp.begin(), sp.end())).second) {
                    throw std::runtime_error("duplicate HSN3 component name: " + component.name);
                }
            }
            append_bytes(out, merge_tensor_payload(components, tensor.dtype, tensor.nbytes, tensor.width));
            continue;
        }

        const DonorTensorView* dv_ptr = find_donor_view(donor_map, canon_donor_map, tensor.name);
        if (dv_ptr == nullptr) {
            throw std::runtime_error("HSN3 missing donor tensor: " + tensor.name);
        }
        const DonorTensorView& dv = *dv_ptr;

        if (tensor.delta_mode == kDeltaIdentical) {
            if (dv.dtype != tensor.dtype || dv.nbytes != tensor.nbytes) {
                throw std::runtime_error("HSN3 identical donor tensor shape/dtype mismatch: " + tensor.name);
            }
            out.insert(out.end(), dv.ptr, dv.ptr + dv.nbytes);
        } else if (tensor.delta_mode == kDeltaOrdered16Exp8) {
            if ((tensor.dtype != "BF16" && tensor.dtype != "F16") ||
                dv.dtype != tensor.dtype || dv.nbytes != tensor.nbytes || (tensor.nbytes % 2u) != 0u) {
                throw std::runtime_error("HSN3 ordered16 donor mismatch: " + tensor.name);
            }
            std::array<std::span<const std::uint8_t>, 8> hi_s{};
            std::array<std::span<const std::uint8_t>, 8> lo0_s{};
            std::span<const std::uint8_t> lo1_s{};
            for (const auto& c : tensor.components) {
                const auto sp = take_span(c.stream, c.size);
                if (c.name == "lo1") {
                    lo1_s = sp;
                } else if (c.name.size() == 3u && c.name[0] == 'h' && c.name[1] == 'i' &&
                           c.name[2] >= '0' && c.name[2] <= '7') {
                    hi_s[static_cast<std::size_t>(c.name[2] - '0')] = sp;
                } else if (c.name.size() == 5u && c.name.rfind("lo0_", 0) == 0 &&
                           c.name[4] >= '0' && c.name[4] <= '7') {
                    lo0_s[static_cast<std::size_t>(c.name[4] - '0')] = sp;
                } else {
                    throw std::runtime_error("HSN3 unknown ordered16 component: " + c.name);
                }
            }
            const bool is_bf16 = (tensor.dtype == "BF16");
            const std::uint8_t med_e = tensor.param;
            const std::size_t elems = static_cast<std::size_t>(tensor.nbytes / 2u);
            std::array<std::size_t, 8> hi_c{};
            std::array<std::size_t, 8> lo0_c{};
            std::size_t lo1_c = 0;

            const std::size_t out_off = out.size();
            out.resize(out_off + static_cast<std::size_t>(tensor.nbytes));
            std::uint8_t* dst = out.data() + out_off;

            for (std::size_t i = 0; i < elems; ++i) {
                const std::uint16_t b = read_le16(dv.ptr + i * 2u);
                const std::uint8_t exp = extract_exp16(b, is_bf16);
                const int rel = static_cast<int>(exp) - (static_cast<int>(med_e) - 5);
                const std::size_t k = static_cast<std::size_t>(rel < 0 ? 0 : (rel > 7 ? 7 : rel));
                if (hi_c[k] >= hi_s[k].size()) throw std::runtime_error("HSN3 hi stream underflow");
                const std::uint8_t hi = hi_s[k][hi_c[k]++];
                std::uint8_t lo = 0;
                if (hi == 0u) {
                    if (lo0_c[k] >= lo0_s[k].size()) throw std::runtime_error("HSN3 lo0 stream underflow");
                    lo = lo0_s[k][lo0_c[k]++];
                } else {
                    if (lo1_c >= lo1_s.size()) throw std::runtime_error("HSN3 lo1 stream underflow");
                    lo = lo1_s[lo1_c++];
                }
                const std::uint16_t zz = static_cast<std::uint16_t>((static_cast<std::uint16_t>(hi) << 8u) | lo);
                const std::uint16_t diff = zigzag16_decode(zz);
                const std::uint16_t to = static_cast<std::uint16_t>(fp16_to_ordered(b) + diff);
                write_le16(dst + i * 2u, ordered_to_fp16(to));
            }
            for (std::size_t k = 0; k < 8u; ++k) {
                if (hi_c[k] != hi_s[k].size() || lo0_c[k] != lo0_s[k].size()) {
                    throw std::runtime_error("HSN3 unconsumed ordered16 delta bytes");
                }
            }
            if (lo1_c != lo1_s.size()) throw std::runtime_error("HSN3 unconsumed lo1 delta bytes");
        } else if (tensor.delta_mode == kDeltaOrdered32 || tensor.delta_mode == kDeltaOrdered32FromBf16) {
            const bool donor_is_bf16 = (tensor.delta_mode == kDeltaOrdered32FromBf16);
            if (tensor.dtype != "F32" || (tensor.nbytes % 4u) != 0u ||
                (!donor_is_bf16 && (dv.dtype != "F32" || dv.nbytes != tensor.nbytes)) ||
                (donor_is_bf16 && (dv.dtype != "BF16" || dv.nbytes * 2u != tensor.nbytes))) {
                throw std::runtime_error("HSN3 ordered32 donor mismatch: " + tensor.name);
            }
            std::span<const std::uint8_t> b3, b2_z, b2_nz, b1_z, b1_nz, b0_z, b0_nz;
            for (const auto& c : tensor.components) {
                const auto sp = take_span(c.stream, c.size);
                if (c.name == "b3") b3 = sp;
                else if (c.name == "b2_z") b2_z = sp;
                else if (c.name == "b2_nz") b2_nz = sp;
                else if (c.name == "b1_z") b1_z = sp;
                else if (c.name == "b1_nz") b1_nz = sp;
                else if (c.name == "b0_z") b0_z = sp;
                else if (c.name == "b0_nz") b0_nz = sp;
                else throw std::runtime_error("HSN3 unknown ordered32 component: " + c.name);
            }
            const std::size_t elems = static_cast<std::size_t>(tensor.nbytes / 4u);
            if (b3.size() != elems) throw std::runtime_error("HSN3 b3 size mismatch");
            std::size_t c2z = 0, c2nz = 0, c1z = 0, c1nz = 0, c0z = 0, c0nz = 0;

            const std::size_t out_off = out.size();
            out.resize(out_off + static_cast<std::size_t>(tensor.nbytes));
            std::uint8_t* dst = out.data() + out_off;

            for (std::size_t i = 0; i < elems; ++i) {
                const std::uint32_t b = donor_is_bf16
                                            ? (static_cast<std::uint32_t>(read_le16(dv.ptr + i * 2u)) << 16u)
                                            : read_le32(dv.ptr + i * 4u);
                const std::uint8_t x3 = b3[i];
                std::uint8_t x2 = 0, x1 = 0, x0 = 0;
                if (x3 == 0u) {
                    if (c2z >= b2_z.size()) throw std::runtime_error("HSN3 b2_z underflow");
                    x2 = b2_z[c2z++];
                    if (x2 == 0u) {
                        if (c1z >= b1_z.size()) throw std::runtime_error("HSN3 b1_z underflow");
                        x1 = b1_z[c1z++];
                        if (x1 == 0u) {
                            if (c0z >= b0_z.size()) throw std::runtime_error("HSN3 b0_z underflow");
                            x0 = b0_z[c0z++];
                        } else {
                            if (c0nz >= b0_nz.size()) throw std::runtime_error("HSN3 b0_nz underflow");
                            x0 = b0_nz[c0nz++];
                        }
                    } else {
                        if (c1nz >= b1_nz.size() || c0nz >= b0_nz.size()) throw std::runtime_error("HSN3 b1/b0 underflow");
                        x1 = b1_nz[c1nz++];
                        x0 = b0_nz[c0nz++];
                    }
                } else {
                    if (c2nz >= b2_nz.size() || c1nz >= b1_nz.size() || c0nz >= b0_nz.size()) {
                        throw std::runtime_error("HSN3 b2/b1/b0 nz underflow");
                    }
                    x2 = b2_nz[c2nz++];
                    x1 = b1_nz[c1nz++];
                    x0 = b0_nz[c0nz++];
                }
                const std::uint32_t zz = (static_cast<std::uint32_t>(x3) << 24u) |
                                         (static_cast<std::uint32_t>(x2) << 16u) |
                                         (static_cast<std::uint32_t>(x1) << 8u) |
                                         static_cast<std::uint32_t>(x0);
                const std::uint32_t diff = zigzag32_decode(zz);
                const std::uint32_t to = fp32_to_ordered(b) + diff;
                write_le32(dst + i * 4u, ordered_to_fp32(to));
            }
            if (c2z != b2_z.size() || c2nz != b2_nz.size() || c1z != b1_z.size() ||
                c1nz != b1_nz.size() || c0z != b0_z.size() || c0nz != b0_nz.size()) {
                throw std::runtime_error("HSN3 unconsumed ordered32 delta bytes");
            }
        } else {
            throw std::runtime_error("HSN3 unknown delta_mode");
        }
    }

    {
        const auto tail = take_span("payload/gaps", tail_gap);
        out.insert(out.end(), tail.begin(), tail.end());
    }

    for (const auto& item : decoded_streams) {
        const auto cur_it = cursors.find(item.first);
        const std::uint64_t consumed = (cur_it == cursors.end()) ? 0u : cur_it->second;
        if (consumed != item.second.size()) {
            throw std::runtime_error("unconsumed bytes in HSN3 stream: " + item.first);
        }
    }
    if (out.size() != raw_size) throw std::runtime_error("HSN3 rebuilt size mismatch");
    return out;
}

#ifndef HALO_WEIGHT_CODEC_LIBRARY
void encode_file(const fs::path& input, const fs::path& output) {
    const auto data = read_file(input);
    write_file(output, halo_native_safetensors::encode_payload(data));
}

void decode_file(const fs::path& input, const fs::path& output) {
    const auto payload = read_file(input);
    write_file(output, halo_native_safetensors::decode_payload(payload));
}
#endif

}  // namespace

namespace halo_native_safetensors {

namespace {
bool encode_selfcheck_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("HALO_WEIGHT_ENCODE_SELFCHECK");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
}  // namespace

std::vector<std::uint8_t> encode_payload(std::span<const std::uint8_t> data) {
    const auto payload = encode_payload_hsn2(data);
    if (encode_selfcheck_enabled() && data.size() <= (2ull << 30)) {
        const auto check = decode_payload_hsn2(payload);
        if (check.size() != data.size() || !std::equal(check.begin(), check.end(), data.begin())) {
            throw std::runtime_error("native safetensors HSN2 payload failed exact self-check");
        }
    }
    return payload;
}

std::vector<std::uint8_t> decode_payload(const std::vector<std::uint8_t>& payload) {
    if (payload.size() >= 4u) {
        const std::string_view magic(reinterpret_cast<const char*>(payload.data()), 4);
        if (magic == "HSN2") return decode_payload_hsn2(payload);
        if (magic == "HSN1" && payload.size() >= 6u) return decode_payload_hsn1(payload);
    }
    throw std::runtime_error("not a HALO native safetensors weight payload");
}

std::vector<std::uint8_t> decode_payload_consuming(std::vector<std::uint8_t>&& payload) {
    auto out = decode_payload(payload);
    std::vector<std::uint8_t>{}.swap(payload);
    return out;
}

std::vector<std::uint8_t> encode_delta_payload_multi(
    std::span<const std::uint8_t> target_data,
    std::span<const std::span<const std::uint8_t>> donor_shards
) {
    const auto payload = encode_payload_hsn3(target_data, donor_shards);
    if (encode_selfcheck_enabled() && target_data.size() <= (2ull << 30)) {
        const auto check = decode_payload_hsn3(payload, donor_shards);
        if (check.size() != target_data.size() || !std::equal(check.begin(), check.end(), target_data.begin())) {
            throw std::runtime_error("native safetensors HSN3 delta payload failed exact self-check");
        }
    }
    return payload;
}

std::vector<std::uint8_t> encode_delta_payload(
    std::span<const std::uint8_t> target_data,
    std::span<const std::uint8_t> donor_data
) {
    const std::array<std::span<const std::uint8_t>, 1> shards = {donor_data};
    return encode_delta_payload_multi(target_data, shards);
}

std::vector<std::uint8_t> decode_delta_payload_multi(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::span<const std::uint8_t>> donor_shards
) {
    if (payload.size() >= 4u) {
        const std::string_view magic(reinterpret_cast<const char*>(payload.data()), 4);
        if (magic == "HSN3") return decode_payload_hsn3(payload, donor_shards);
        if (magic == "HSN2") return decode_payload_hsn2(payload);
        if (magic == "HSN1" && payload.size() >= 6u) return decode_payload_hsn1(payload);
    }
    throw std::runtime_error("not a HALO native safetensors delta payload");
}

std::vector<std::uint8_t> decode_delta_payload(
    const std::vector<std::uint8_t>& payload,
    std::span<const std::uint8_t> donor_data
) {
    const std::array<std::span<const std::uint8_t>, 1> shards = {donor_data};
    return decode_delta_payload_multi(payload, shards);
}

bool try_sample_lineage(std::span<const std::uint8_t> data, LineageSample& out) {
    out = LineageSample{};
    try {
        std::uint64_t data_base = 0;
        const auto tensors = parse_tensors(data, data_base);
        if (tensors.empty()) return false;
        out.tensors.reserve(tensors.size());
        for (const auto& t : tensors) {
            const std::uint64_t nbytes = t.end - t.begin;
            out.total_tensor_bytes += nbytes;
            if (t.dtype != "BF16" && t.dtype != "F16" && t.dtype != "F32") continue;
            const std::uint64_t elems = nbytes / t.width;
            if (elems == 0) continue;
            LineageSample::TensorSample ts;
            ts.name = t.name;
            ts.dtype = t.dtype;
            ts.elems = elems;
            ts.nbytes = nbytes;
            const std::size_t sample_n = static_cast<std::size_t>(std::min<std::uint64_t>(elems, 64u));
            const std::uint64_t step = std::max<std::uint64_t>(1u, elems / sample_n);
            ts.ordered_vals.reserve(sample_n);
            const std::uint8_t* ptr = data.data() + data_base + t.begin;
            for (std::uint64_t i = 0; i < elems && ts.ordered_vals.size() < sample_n; i += step) {
                if (t.width == 2u) {
                    ts.ordered_vals.push_back(fp16_to_ordered(read_le16(ptr + i * 2u)));
                } else {
                    ts.ordered_vals.push_back(fp32_to_ordered(read_le32(ptr + i * 4u)));
                }
            }
            out.tensors.push_back(std::move(ts));
        }
        return out.total_tensor_bytes > 0 && !out.tensors.empty();
    } catch (...) {
        return false;
    }
}

std::uint64_t estimate_delta_mbit_per_byte(
    const LineageSample& target,
    const LineageSample& donor
) {
    if (target.total_tensor_bytes == 0 || donor.total_tensor_bytes == 0) return 8000u;
    std::map<std::string_view, const LineageSample::TensorSample*> donor_idx;
    std::map<std::string_view, const LineageSample::TensorSample*> canon_donor_idx;
    for (const auto& dt : donor.tensors) {
        donor_idx.emplace(dt.name, &dt);
        canon_donor_idx.emplace(canonical_tensor_name(dt.name), &dt);
    }

    std::uint64_t weighted_mbits = 0;
    std::uint64_t matched_bytes = 0;
    for (const auto& tt : target.tensors) {
        const LineageSample::TensorSample* dt = nullptr;
        if (const auto it = donor_idx.find(tt.name); it != donor_idx.end()) {
            dt = it->second;
        } else if (const auto cit = canon_donor_idx.find(canonical_tensor_name(tt.name)); cit != canon_donor_idx.end()) {
            dt = cit->second;
        }
        if (dt == nullptr) {
            // Standalone DFloat11 fallback cost estimate (~6680 mbit/B for BF16/F16, ~6750 for F32).
            weighted_mbits += tt.nbytes * 6700u;
            continue;
        }
        if (dt->elems != tt.elems || dt->ordered_vals.size() != tt.ordered_vals.size() || tt.ordered_vals.empty()) {
            weighted_mbits += tt.nbytes * 6700u;
            continue;
        }
        if ((tt.dtype == "BF16" || tt.dtype == "F16") && dt->dtype == tt.dtype) {
            std::uint64_t bits_sum = 0;
            std::uint64_t exact_same = 0;
            for (std::size_t i = 0; i < tt.ordered_vals.size(); ++i) {
                const std::uint16_t diff = static_cast<std::uint16_t>(
                    static_cast<std::uint16_t>(tt.ordered_vals[i]) - static_cast<std::uint16_t>(dt->ordered_vals[i])
                );
                if (diff == 0u) {
                    ++exact_same;
                } else {
                    bits_sum += bitlen_u32(zigzag16_encode(diff)) + 1u;
                }
            }
            const std::uint64_t n = tt.ordered_vals.size();
            // Add tiny overhead for zero-mask when sparse; cap at standalone DFloat11 (~10.7 bpe = 5350 mbit/B).
            const std::uint64_t est_bpe_milli = (exact_same == n)
                                                    ? 0u
                                                    : ((bits_sum * 1000u + (n - exact_same) * 200u) / n);
            const std::uint64_t est_mbit_per_byte = std::min<std::uint64_t>(est_bpe_milli / 2u, 5400u);
            weighted_mbits += tt.nbytes * est_mbit_per_byte;
            if (est_mbit_per_byte < 5000u) matched_bytes += tt.nbytes;
        } else if (tt.dtype == "F32" && (dt->dtype == "F32" || dt->dtype == "BF16")) {
            const bool donor_bf16 = (dt->dtype == "BF16");
            std::uint64_t bits_sum = 0;
            std::uint64_t exact_same = 0;
            for (std::size_t i = 0; i < tt.ordered_vals.size(); ++i) {
                std::uint32_t bo = dt->ordered_vals[i];
                if (donor_bf16) {
                    const std::uint16_t raw16 = ordered_to_fp16(static_cast<std::uint16_t>(bo));
                    bo = fp32_to_ordered(static_cast<std::uint32_t>(raw16) << 16u);
                }
                const std::uint32_t diff = tt.ordered_vals[i] - bo;
                if (diff == 0u) {
                    ++exact_same;
                } else {
                    bits_sum += bitlen_u32(zigzag32_encode(diff)) + 1u;
                }
            }
            const std::uint64_t n = tt.ordered_vals.size();
            const std::uint64_t est_bpe_milli = (exact_same == n) ? 0u : ((bits_sum * 1000u) / n);
            const std::uint64_t est_mbit_per_byte = std::min<std::uint64_t>(est_bpe_milli / 4u, 6700u);
            weighted_mbits += tt.nbytes * est_mbit_per_byte;
            if (est_mbit_per_byte < 6300u) matched_bytes += tt.nbytes;
        } else {
            weighted_mbits += tt.nbytes * 6700u;
        }
    }
    if (matched_bytes * 4u < target.total_tensor_bytes) return 8000u;
    return weighted_mbits / target.total_tensor_bytes;
}

}  // namespace halo_native_safetensors

#ifndef HALO_WEIGHT_CODEC_LIBRARY
int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::cerr << "usage: halo_safetensors_weight_codec encode|decode INPUT OUTPUT\n"
                      << "       halo_safetensors_weight_codec encode-delta|decode-delta TARGET_OR_PAYLOAD DONOR OUTPUT\n";
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "encode" && argc == 4) {
            encode_file(argv[2], argv[3]);
        } else if (mode == "decode" && argc == 4) {
            decode_file(argv[2], argv[3]);
        } else if (mode == "encode-delta" && argc == 5) {
            const auto target = read_file(argv[2]);
            const auto donor = read_file(argv[3]);
            write_file(argv[4], halo_native_safetensors::encode_delta_payload(target, donor));
        } else if (mode == "decode-delta" && argc == 5) {
            const auto payload = read_file(argv[2]);
            const auto donor = read_file(argv[3]);
            write_file(argv[4], halo_native_safetensors::decode_delta_payload(payload, donor));
        } else {
            throw std::runtime_error("unknown mode/args: " + mode);
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_safetensors_weight_codec: " << exc.what() << "\n";
        return 1;
    }
}
#endif
