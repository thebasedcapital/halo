#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace halo {

constexpr uint64_t kHaloRansLowerBound = 1ull << 32;

class RansEncoder {
public:
    explicit RansEncoder(uint32_t precision_bits) : precision_bits_(precision_bits), total_(1u << precision_bits) {
        if (precision_bits == 0 || precision_bits > 30) throw std::runtime_error("invalid rANS precision");
    }

    void encode(uint32_t cum_lo, uint32_t freq) {
        if (freq == 0 || cum_lo + freq > total_) throw std::runtime_error("invalid rANS interval");
        const uint64_t x_max = ((kHaloRansLowerBound >> precision_bits_) << 8) * static_cast<uint64_t>(freq);
        while (state_ >= x_max) {
            renorm_.push_back(static_cast<uint8_t>(state_ & 0xffu));
            state_ >>= 8;
        }
        state_ = ((state_ / freq) << precision_bits_) + (state_ % freq) + cum_lo;
    }

    [[nodiscard]] std::vector<uint8_t> finish() const {
        std::vector<uint8_t> out;
        out.reserve(8 + renorm_.size());
        uint64_t s = state_;
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<uint8_t>(s & 0xffu));
            s >>= 8;
        }
        for (auto it = renorm_.rbegin(); it != renorm_.rend(); ++it) out.push_back(*it);
        return out;
    }

    // Compact 5-byte state serialization: since kHaloRansLowerBound = 2^32 and
    // encode() maintains state_ < (kHaloRansLowerBound << 8) = 2^40, the upper
    // 3 bytes of state_ are strictly zero and can be omitted losslessly.
    [[nodiscard]] std::vector<uint8_t> finish_compact() const {
        if (state_ >= (kHaloRansLowerBound << 8)) throw std::runtime_error("rANS compact state overflow");
        std::vector<uint8_t> out;
        out.reserve(5 + renorm_.size());
        uint64_t s = state_;
        for (int i = 0; i < 5; ++i) {
            out.push_back(static_cast<uint8_t>(s & 0xffu));
            s >>= 8;
        }
        for (auto it = renorm_.rbegin(); it != renorm_.rend(); ++it) out.push_back(*it);
        return out;
    }

private:
    uint32_t precision_bits_;
    uint32_t total_;
    uint64_t state_ = kHaloRansLowerBound;
    std::vector<uint8_t> renorm_;
};

class RansDecoder {
public:
    RansDecoder(const std::vector<uint8_t>& data, uint32_t precision_bits, bool compact = false)
        : data_(data), precision_bits_(precision_bits), total_(1u << precision_bits) {
        if (precision_bits == 0 || precision_bits > 30) throw std::runtime_error("invalid rANS precision");
        const size_t hdr = compact ? 5u : 8u;
        if (data_.size() < hdr) throw std::runtime_error("truncated rANS payload");
        for (size_t i = hdr; i-- > 0;) state_ = (state_ << 8) | data_[i];
        if (state_ < kHaloRansLowerBound) throw std::runtime_error("invalid rANS state");
        pos_ = hdr;
    }

    [[nodiscard]] uint32_t decode(const std::vector<uint32_t>& cum) {
        if (cum.empty() || cum.back() != total_) throw std::runtime_error("bad rANS cumulative table");
        const uint32_t slot = static_cast<uint32_t>(state_ & (total_ - 1u));
        const auto it = std::upper_bound(cum.begin(), cum.end(), slot);
        if (it == cum.begin() || it == cum.end()) throw std::runtime_error("slot outside table");
        const uint32_t sym = static_cast<uint32_t>((it - cum.begin()) - 1);
        const uint32_t cum_lo = cum[sym];
        const uint32_t freq = cum[sym + 1] - cum_lo;
        state_ = static_cast<uint64_t>(freq) * (state_ >> precision_bits_) + slot - cum_lo;
        while (state_ < kHaloRansLowerBound && pos_ < data_.size()) state_ = (state_ << 8) | data_[pos_++];
        return sym;
    }

    // Coarse-LUT + RAS prediction-guided fast-path (Qin et al., arXiv:2511.04684):
    // probes the highest-mass symbol interval in O(1) registers before touching
    // the LUT / binary search. Bit-identical to decode(cum) for every valid slot.
    [[nodiscard]] uint32_t decode_lut(const std::vector<uint32_t>& cum, const uint32_t* lut, uint32_t lut_shift,
                                      uint32_t hint_sym = ~uint32_t{0}) {
        if (cum.size() < 2 || cum.back() != total_) throw std::runtime_error("bad rANS cumulative table");
        const uint32_t slot = static_cast<uint32_t>(state_ & (total_ - 1u));
        const size_t n = cum.size() - 1;
        if (hint_sym < n) {
            const uint32_t h_lo = cum[hint_sym];
            const uint32_t h_hi = cum[hint_sym + 1];
            if (slot >= h_lo && slot < h_hi) {
                const uint32_t freq = h_hi - h_lo;
                state_ = static_cast<uint64_t>(freq) * (state_ >> precision_bits_) + slot - h_lo;
                while (state_ < kHaloRansLowerBound && pos_ < data_.size()) state_ = (state_ << 8) | data_[pos_++];
                return hint_sym;
            }
        }
        const uint32_t b = slot >> lut_shift;
        const size_t lo = lut[b];
        const size_t hi = std::min<size_t>(n, static_cast<size_t>(lut[b + 1]) + 1u);
        const auto it = std::upper_bound(cum.begin() + static_cast<std::ptrdiff_t>(lo),
                                         cum.begin() + static_cast<std::ptrdiff_t>(hi + 1u), slot);
        if (it == cum.begin() || it == cum.end()) throw std::runtime_error("slot outside table");
        const uint32_t sym = static_cast<uint32_t>((it - cum.begin()) - 1);
        const uint32_t cum_lo = cum[sym];
        const uint32_t freq = cum[sym + 1] - cum_lo;
        state_ = static_cast<uint64_t>(freq) * (state_ >> precision_bits_) + slot - cum_lo;
        while (state_ < kHaloRansLowerBound && pos_ < data_.size()) state_ = (state_ << 8) | data_[pos_++];
        return sym;
    }

    [[nodiscard]] uint32_t current_slot() const {
        return static_cast<uint32_t>(state_ & (total_ - 1u));
    }

    void advance_interval(uint32_t cum_lo, uint32_t freq) {
        if (freq == 0 || cum_lo + freq > total_) throw std::runtime_error("invalid rANS interval");
        const uint32_t slot = static_cast<uint32_t>(state_ & (total_ - 1u));
        if (slot < cum_lo || slot >= cum_lo + freq) throw std::runtime_error("rANS slot outside interval");
        state_ = static_cast<uint64_t>(freq) * (state_ >> precision_bits_) + slot - cum_lo;
        while (state_ < kHaloRansLowerBound && pos_ < data_.size()) state_ = (state_ << 8) | data_[pos_++];
    }

    void finish() const {
        if (pos_ != data_.size()) throw std::runtime_error("unused rANS renormalization bytes");
    }

private:
    const std::vector<uint8_t>& data_;
    uint32_t precision_bits_;
    uint32_t total_;
    uint64_t state_ = 0;
    size_t pos_ = 0;
};

}  // namespace halo
