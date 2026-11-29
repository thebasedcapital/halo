#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace halo {

constexpr uint32_t TOT_BITS = 22;
constexpr uint32_t TOT = 1u << TOT_BITS;
constexpr uint64_t RANS_L = 1ull << 32;

struct Quantized {
    std::vector<uint32_t> freqs;
    std::vector<uint32_t> cum;
};

[[nodiscard]] Quantized quantize_probs(const std::vector<double>& probs) {
    const size_t vocab = probs.size();
    if (vocab == 0) {
        throw std::invalid_argument("empty probability table");
    }
    if (vocab >= TOT) {
        throw std::invalid_argument("vocab too large for TOT mass");
    }

    Quantized q;
    q.freqs.resize(vocab);
    q.cum.resize(vocab + 1);

    const double scale = static_cast<double>(TOT - vocab);
    uint64_t sum = 0;
    size_t argmax = 0;
    uint32_t max_freq = 0;

    for (size_t i = 0; i < vocab; ++i) {
        if (!(probs[i] >= 0.0)) {
            throw std::invalid_argument("negative or NaN probability");
        }
        const auto f = static_cast<uint32_t>(probs[i] * scale) + 1u;
        q.freqs[i] = f;
        sum += f;
        if (f > max_freq) {
            max_freq = f;
            argmax = i;
        }
    }
    if (sum > TOT) {
        throw std::invalid_argument("probability table overflows total frequency mass");
    }

    q.freqs[argmax] += static_cast<uint32_t>(TOT - sum);
    q.cum[0] = 0;
    for (size_t i = 0; i < vocab; ++i) {
        q.cum[i + 1] = q.cum[i] + q.freqs[i];
    }
    if (q.cum.back() != TOT) {
        throw std::logic_error("quantized table does not sum to TOT");
    }
    return q;
}

class RansEncoder {
public:
    void encode(uint32_t cum_lo, uint32_t freq) {
        if (freq == 0 || cum_lo + freq > TOT) {
            throw std::invalid_argument("invalid rANS interval");
        }
        const uint64_t x_max = ((RANS_L >> TOT_BITS) << 8) * static_cast<uint64_t>(freq);
        while (state_ >= x_max) {
            renorm_.push_back(static_cast<uint8_t>(state_ & 0xffu));
            state_ >>= 8;
        }
        state_ = ((state_ / freq) << TOT_BITS) + (state_ % freq) + cum_lo;
    }

    [[nodiscard]] std::vector<uint8_t> finish() const {
        std::vector<uint8_t> out;
        out.reserve(8 + renorm_.size());
        uint64_t s = state_;
        for (int i = 0; i < 8; ++i) {
            out.push_back(static_cast<uint8_t>(s & 0xffu));
            s >>= 8;
        }
        for (auto it = renorm_.rbegin(); it != renorm_.rend(); ++it) {
            out.push_back(*it);
        }
        return out;
    }

private:
    uint64_t state_ = RANS_L;
    std::vector<uint8_t> renorm_;
};

class RansDecoder {
public:
    explicit RansDecoder(const std::vector<uint8_t>& payload) : data_(payload) {
        if (data_.size() < 8) {
            throw std::invalid_argument("truncated rANS payload");
        }
        for (int i = 7; i >= 0; --i) {
            state_ = (state_ << 8) | data_[static_cast<size_t>(i)];
        }
        if (state_ < RANS_L) {
            throw std::invalid_argument("invalid rANS state");
        }
        pos_ = 8;
    }

    [[nodiscard]] uint32_t decode(const std::vector<uint32_t>& cum) {
        if (cum.size() < 2 || cum.front() != 0 || cum.back() != TOT) {
            throw std::invalid_argument("invalid cumulative table");
        }
        const uint32_t slot = static_cast<uint32_t>(state_ & (TOT - 1u));
        const auto it = std::upper_bound(cum.begin(), cum.end(), slot);
        if (it == cum.begin() || it == cum.end()) {
            throw std::logic_error("slot outside cumulative table");
        }
        const auto sym = static_cast<uint32_t>((it - cum.begin()) - 1);
        const uint32_t cum_lo = cum[sym];
        const uint32_t freq = cum[sym + 1] - cum_lo;

        state_ = static_cast<uint64_t>(freq) * (state_ >> TOT_BITS) + slot - cum_lo;
        while (state_ < RANS_L && pos_ < data_.size()) {
            state_ = (state_ << 8) | data_[pos_++];
        }
        return sym;
    }

    void finish() const {
        if (pos_ != data_.size()) {
            throw std::runtime_error("unused rANS renormalization bytes");
        }
    }

private:
    const std::vector<uint8_t>& data_;
    uint64_t state_ = 0;
    size_t pos_ = 0;
};

[[nodiscard]] std::vector<double> random_distribution(std::mt19937_64& rng, size_t vocab) {
    std::gamma_distribution<double> gamma(0.7, 1.0);
    std::vector<double> probs(vocab);
    double sum = 0.0;
    for (double& p : probs) {
        p = gamma(rng);
        sum += p;
    }
    for (double& p : probs) {
        p /= sum;
    }
    return probs;
}

void self_test() {
    std::mt19937_64 rng(0x48414c4full);
    constexpr size_t steps = 4096;
    constexpr size_t vocab = 257;

    std::vector<Quantized> tables;
    tables.reserve(steps);
    std::vector<uint32_t> symbols;
    symbols.reserve(steps);

    for (size_t i = 0; i < steps; ++i) {
        auto q = quantize_probs(random_distribution(rng, vocab));
        std::uniform_int_distribution<uint32_t> sym_dist(0, static_cast<uint32_t>(vocab - 1));
        symbols.push_back(sym_dist(rng));
        tables.push_back(std::move(q));
    }

    RansEncoder enc;
    for (size_t rev = steps; rev-- > 0;) {
        const auto sym = symbols[rev];
        enc.encode(tables[rev].cum[sym], tables[rev].freqs[sym]);
    }
    const auto payload = enc.finish();

    RansDecoder dec(payload);
    for (size_t i = 0; i < steps; ++i) {
        const auto got = dec.decode(tables[i].cum);
        if (got != symbols[i]) {
            throw std::runtime_error("self-test symbol mismatch at step " + std::to_string(i));
        }
    }
    dec.finish();

    std::cout << "self-test ok: " << steps << " symbols, " << payload.size()
              << " encoded bytes\n";
}

void bench(size_t steps, size_t vocab) {
    if (steps == 0 || vocab < 2 || vocab >= TOT) {
        throw std::invalid_argument("usage: --bench STEPS VOCAB with STEPS>0 and 2<=VOCAB<TOT");
    }

    std::mt19937_64 rng(0x4e4154495645ull);
    std::vector<Quantized> tables;
    tables.reserve(steps);
    std::vector<uint32_t> symbols;
    symbols.reserve(steps);

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < steps; ++i) {
        auto q = quantize_probs(random_distribution(rng, vocab));
        std::uniform_int_distribution<uint32_t> sym_dist(0, static_cast<uint32_t>(vocab - 1));
        symbols.push_back(sym_dist(rng));
        tables.push_back(std::move(q));
    }
    const auto t1 = std::chrono::steady_clock::now();

    RansEncoder enc;
    for (size_t rev = steps; rev-- > 0;) {
        const auto sym = symbols[rev];
        enc.encode(tables[rev].cum[sym], tables[rev].freqs[sym]);
    }
    const auto payload = enc.finish();
    const auto t2 = std::chrono::steady_clock::now();

    RansDecoder dec(payload);
    for (size_t i = 0; i < steps; ++i) {
        const auto got = dec.decode(tables[i].cum);
        if (got != symbols[i]) {
            throw std::runtime_error("decode mismatch");
        }
    }
    dec.finish();
    const auto t3 = std::chrono::steady_clock::now();

    const auto gen_s = std::chrono::duration<double>(t1 - t0).count();
    const auto enc_s = std::chrono::duration<double>(t2 - t1).count();
    const auto dec_s = std::chrono::duration<double>(t3 - t2).count();
    const double mbits = static_cast<double>(steps) / 1'000'000.0;

    std::cout << std::fixed << std::setprecision(6)
              << "steps=" << steps << " vocab=" << vocab
              << " payload_bytes=" << payload.size()
              << "\nquantize_s=" << gen_s
              << " encode_s=" << enc_s << " encode_Msym_s=" << (mbits / enc_s)
              << "\n decode_s=" << dec_s << " decode_Msym_s=" << (mbits / dec_s)
              << "\n";
}

void bench_fixed(size_t steps, size_t vocab) {
    if (steps == 0 || vocab < 2 || vocab >= TOT) {
        throw std::invalid_argument("usage: --bench-fixed STEPS VOCAB with STEPS>0 and 2<=VOCAB<TOT");
    }

    std::mt19937_64 rng(0x4649584544ull);
    const auto t0 = std::chrono::steady_clock::now();
    auto table = quantize_probs(random_distribution(rng, vocab));
    std::vector<uint32_t> symbols;
    symbols.reserve(steps);
    std::uniform_int_distribution<uint32_t> sym_dist(0, static_cast<uint32_t>(vocab - 1));
    for (size_t i = 0; i < steps; ++i) {
        symbols.push_back(sym_dist(rng));
    }
    const auto t1 = std::chrono::steady_clock::now();

    RansEncoder enc;
    for (size_t rev = steps; rev-- > 0;) {
        const auto sym = symbols[rev];
        enc.encode(table.cum[sym], table.freqs[sym]);
    }
    const auto payload = enc.finish();
    const auto t2 = std::chrono::steady_clock::now();

    RansDecoder dec(payload);
    for (size_t i = 0; i < steps; ++i) {
        const auto got = dec.decode(table.cum);
        if (got != symbols[i]) {
            throw std::runtime_error("decode mismatch");
        }
    }
    dec.finish();
    const auto t3 = std::chrono::steady_clock::now();

    const auto setup_s = std::chrono::duration<double>(t1 - t0).count();
    const auto enc_s = std::chrono::duration<double>(t2 - t1).count();
    const auto dec_s = std::chrono::duration<double>(t3 - t2).count();
    const double msym = static_cast<double>(steps) / 1'000'000.0;

    std::cout << std::fixed << std::setprecision(6)
              << "fixed_table steps=" << steps << " vocab=" << vocab
              << " payload_bytes=" << payload.size()
              << "\nsetup_s=" << setup_s
              << " encode_s=" << enc_s << " encode_Msym_s=" << (msym / enc_s)
              << "\n decode_s=" << dec_s << " decode_Msym_s=" << (msym / dec_s)
              << "\n";
}

}  // namespace halo

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
            halo::self_test();
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench") {
            const auto steps = static_cast<size_t>(std::stoull(argv[2]));
            const auto vocab = static_cast<size_t>(std::stoull(argv[3]));
            halo::bench(steps, vocab);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--bench-fixed") {
            const auto steps = static_cast<size_t>(std::stoull(argv[2]));
            const auto vocab = static_cast<size_t>(std::stoull(argv[3]));
            halo::bench_fixed(steps, vocab);
            return 0;
        }
        std::cerr << "usage:\n"
                  << "  halo_l1_core --self-test\n"
                  << "  halo_l1_core --bench STEPS VOCAB\n"
                  << "  halo_l1_core --bench-fixed STEPS VOCAB\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "halo_l1_core: " << e.what() << "\n";
        return 1;
    }
}
