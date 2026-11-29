#include "halo_vm.hpp"
#include "halo_cm.hpp"
#include "halo_crypto.hpp"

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


static_assert(sizeof(Predictor) < 65536);

int table_bits_for(std::uint64_t size) {
    int bits = 12;
    while (bits < 20 && (std::uint64_t{1} << (bits + 2)) < size) ++bits;
    return bits;
}

std::vector<Table> expected_tables() {
    return {
        {147454, 0},              // immutable squash/stretch/reciprocal tables
        {65568, 0, 17, 4},        // control, history, bounded coder output, program
        {0, 256},                // shared 16-byte slots, 16 * 2^bits slots
        {32 * 256 * 4, 0},       // state maps
        {32 * 64 * 4, 0},        // run maps
        {0, 64},                 // run table
        {256 * 256 * 4, 0},      // order-0 map
        {2 * 256 * 4, 32},       // two four-way match tables + state maps
        {104 * 3008 * 4, 0},     // first mixer layer
        {5 * 3008 * 4, 0},       // middle mixer layer
        {9 * 4, 0},              // top mixer
        {256 * 8 * 256 * 4, 0},  // expected-byte map
        {246272 * 33 * 4, 0},    // five APMs
        {2 * 65536 * 2 + 512, 0} // indirect histories
    };
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > UINT64_MAX - a) throw std::runtime_error("HVM1 bound overflow");
    return a + b;
}
std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::runtime_error("HVM1 bound overflow");
    return a * b;
}
std::uint64_t serialized_size(const Program& p) {
    if (p.tables.size() > 64) throw std::runtime_error("HVM1 too many tables");
    std::uint64_t n = 160 + 20 * p.tables.size();
    for (const auto& entry : p.code) {
        if (entry.size() > 4096) throw std::runtime_error("HVM1 entry too long");
        n += 4 + 9 * entry.size();
    }
    return n;
}
void validate_code(const Program& p) {
    for (std::size_t entry = 0; entry < 4; ++entry) {
        int depth = 0;
        std::uint32_t writes = 0;
        for (const auto& ins : p.code[entry]) {
            const auto arg = ins.argument;
            int take = 0, give = 0;
            switch (ins.op) {
            case Op::constant: give = 1; break;
            case Op::feature:
                if (arg >= static_cast<std::uint64_t>(Feature::count)) throw std::runtime_error("HVM1 feature out of range");
                give = 1; break;
            case Op::hash: take = give = 1; break;
            case Op::store_hash:
                if (entry == 1 || arg >= 32) throw std::runtime_error("HVM1 hash destination out of range");
                if (entry != 2 && (writes & (1U << arg))) throw std::runtime_error("HVM1 duplicate destination");
                writes |= 1U << arg; take = 1; break;
            case Op::store_selector:
                if (entry != 1 || arg >= 4 || (writes & (1U << arg))) throw std::runtime_error("HVM1 invalid selector destination");
                writes |= 1U << arg; take = 1; break;
            case Op::select: take = 3; give = 1; break;
            case Op::add: case Op::multiply: case Op::bit_xor: case Op::bit_or:
            case Op::bit_and: case Op::shift_left: case Op::shift_right:
            case Op::minimum: case Op::less: case Op::equal: take = 2; give = 1; break;
            default: throw std::runtime_error("HVM1 unknown opcode");
            }
            if (ins.op != Op::constant && ins.op != Op::feature && ins.op != Op::store_hash && ins.op != Op::store_selector && arg != 0)
                throw std::runtime_error("HVM1 nonzero reserved instruction argument");
            if (depth < take) throw std::runtime_error("HVM1 stack underflow");
            depth += give - take;
            if (depth > 64) throw std::runtime_error("HVM1 stack overflow");
        }
        if (depth != 0) throw std::runtime_error("HVM1 nonempty final stack");
        if ((entry == 0 || entry == 3) && writes != UINT32_MAX) throw std::runtime_error("HVM1 missing hash output");
        if (entry == 1 && writes != 15) throw std::runtime_error("HVM1 missing selector output");
    }
}
void put_le(std::vector<std::uint8_t>& out, std::uint64_t n, int width) {
    for (int i = 0; i < width; ++i) out.push_back(static_cast<std::uint8_t>(n >> (8 * i)));
}
struct Reader {
    std::span<const std::uint8_t> data;
    std::size_t pos = 0;
    std::uint64_t get(int width) {
        if (data.size() - pos < static_cast<std::size_t>(width)) throw std::runtime_error("truncated HVM1 program");
        std::uint64_t n = 0;
        for (int i = 0; i < width; ++i) n |= static_cast<std::uint64_t>(data[pos++]) << (8 * i);
        return n;
    }
};
void put_varint(std::vector<std::uint8_t>& out, std::uint64_t n) {
    do { auto b = static_cast<std::uint8_t>(n & 127); n >>= 7; out.push_back(b | (n ? 128 : 0)); } while (n);
}
std::uint64_t get_varint(std::span<const std::uint8_t> data, std::size_t& pos) {
    std::uint64_t n = 0;
    for (int shift = 0; shift <= 63; shift += 7) {
        if (pos == data.size()) throw std::runtime_error("truncated HVM1 payload size");
        const auto b = data[pos++];
        if (shift == 63 && (b & 254)) throw std::runtime_error("HVM1 payload size overflow");
        n |= static_cast<std::uint64_t>(b & 127) << shift;
        if (!(b & 128)) {
            if (shift && b == 0) throw std::runtime_error("noncanonical HVM1 payload size");
            return n;
        }
    }
    throw std::runtime_error("HVM1 payload size overflow");
}
} // namespace

Bounds verify(const Program& p, std::uint64_t raw_size, const Budgets& budget) {
    const auto size = serialized_size(p);
    if (size > budget.program_bytes) throw std::runtime_error("HVM1 program budget exceeded");
    if (raw_size >= (1ULL << 31) || raw_size > budget.output_bytes) throw std::runtime_error("HVM1 output budget exceeded");
    const auto buckets = 1ULL << table_bits_for(raw_size);
    std::uint64_t memory = 0;
    for (const auto& t : p.tables) {
        auto bytes = checked_add(t.fixed_bytes, checked_mul(t.bytes_per_bucket, buckets));
        bytes = checked_add(bytes, checked_mul(t.bytes_per_input_byte, raw_size));
        bytes = checked_add(bytes, checked_mul(t.bytes_per_program_byte, size));
        memory = checked_add(memory, bytes);
    }
    if (memory > budget.memory_bytes || memory > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("HVM1 memory budget exceeded");
    if (p.tables != expected_tables()) throw std::runtime_error("HVM1 invalid state declarations");
    for (const auto& m : p.mixers) {
        if (m.rate > 256 || m.gate > 65536 || m.initial_weight < -65536 || m.initial_weight > 65536)
            throw std::runtime_error("HVM1 invalid mixer parameters");
    }
    std::uint32_t total = 0;
    for (auto w : p.blend) { if (w > 256) throw std::runtime_error("HVM1 invalid blend weight"); total += w; }
    if (!total || p.apm_rate < 1 || p.apm_rate > 31 || !p.match_verify_limit || p.match_verify_limit > 65535 || p.match_max_misses > 255)
        throw std::runtime_error("HVM1 invalid learning parameters");
    for (auto n : p.match_minimum) if (!n || n > p.match_verify_limit) throw std::runtime_error("HVM1 invalid match minimum");
    validate_code(p);
    const auto work = 8ULL * 131072 + 16384 + 8 * p.code[1].size() + 8 * p.code[2].size() + p.code[3].size()
        + 8ULL * (16ULL * p.match_verify_limit + 64) + 32ULL * (p.match_minimum[0] + p.match_minimum[1]);
    const auto init = checked_add(checked_mul(memory, 8), 2000000 + p.code[0].size());
    if (work > budget.work_per_byte) throw std::runtime_error("HVM1 work budget exceeded");
    if (init > budget.initialization_work) throw std::runtime_error("HVM1 initialization budget exceeded");
    return {memory, work, init};
}

std::vector<std::uint8_t> serialize(const Program& p) {
    verify(p, 0);
    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(serialized_size(p)));
    out.insert(out.end(), {'H', 'V', 'M', '1'});
    put_le(out, p.tables.size(), 4);
    for (const auto& t : p.tables) {
        put_le(out, t.fixed_bytes, 8); put_le(out, t.bytes_per_bucket, 4);
        put_le(out, t.bytes_per_input_byte, 4); put_le(out, t.bytes_per_program_byte, 4);
    }
    for (const auto& m : p.mixers) { put_le(out, m.rate, 4); put_le(out, m.gate, 4); put_le(out, static_cast<std::uint32_t>(m.initial_weight), 4); }
    for (auto w : p.blend) put_le(out, w, 4);
    put_le(out, p.apm_rate, 4);
    for (auto n : p.match_minimum) put_le(out, n, 4);
    put_le(out, p.match_max_misses, 4); put_le(out, p.match_verify_limit, 4);
    for (const auto& entry : p.code) {
        put_le(out, entry.size(), 4);
        for (const auto& ins : entry) { put_le(out, static_cast<std::uint8_t>(ins.op), 1); put_le(out, ins.argument, 8); }
    }
    return out;
}

Program deserialize(std::span<const std::uint8_t> bytes, const Budgets& budget) {
    if (bytes.size() > budget.program_bytes) throw std::runtime_error("HVM1 program budget exceeded");
    if (bytes.size() < 4 || std::memcmp(bytes.data(), "HVM1", 4)) throw std::runtime_error("not an HVM1 program");
    Reader r{bytes, 4};
    const auto count = r.get(4);
    if (count != 14) throw std::runtime_error("HVM1 invalid table count");
    std::array<Table, 14> declarations;
    std::uint64_t memory = 0;
    for (auto& t : declarations) {
        t.fixed_bytes = r.get(8); t.bytes_per_bucket = static_cast<std::uint32_t>(r.get(4));
        t.bytes_per_input_byte = static_cast<std::uint32_t>(r.get(4)); t.bytes_per_program_byte = static_cast<std::uint32_t>(r.get(4));
        auto n = checked_add(t.fixed_bytes, checked_mul(t.bytes_per_bucket, 4096));
        n = checked_add(n, checked_mul(t.bytes_per_program_byte, bytes.size()));
        memory = checked_add(memory, n);
    }
    if (memory > budget.memory_bytes) throw std::runtime_error("HVM1 memory budget exceeded");
    Program p;
    p.tables.assign(declarations.begin(), declarations.end());
    for (auto& m : p.mixers) {
        m.rate = static_cast<std::uint32_t>(r.get(4)); m.gate = static_cast<std::uint32_t>(r.get(4));
        m.initial_weight = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(r.get(4)));
    }
    for (auto& w : p.blend) w = static_cast<std::uint32_t>(r.get(4));
    p.apm_rate = static_cast<std::uint32_t>(r.get(4));
    for (auto& n : p.match_minimum) n = static_cast<std::uint32_t>(r.get(4));
    p.match_max_misses = static_cast<std::uint32_t>(r.get(4)); p.match_verify_limit = static_cast<std::uint32_t>(r.get(4));
    for (auto& entry : p.code) {
        const auto n = r.get(4);
        if (n > 4096 || n > (bytes.size() - r.pos) / 9) throw std::runtime_error("HVM1 invalid instruction count");
        entry.reserve(static_cast<std::size_t>(n));
        for (std::uint64_t i = 0; i < n; ++i) {
            const auto op = static_cast<Op>(r.get(1)); const auto argument = r.get(8);
            entry.push_back({op, argument});
        }
    }
    if (r.pos != bytes.size()) throw std::runtime_error("HVM1 trailing program bytes");
    verify(p, 0, budget);
    return p;
}

std::vector<std::uint8_t> encode(const Program& p, std::span<const std::uint8_t> raw, const Budgets& budget) {
    verify(p, raw.size(), budget);
    std::vector<std::uint8_t> out;
    out.reserve(16 * raw.size() + 32);
    out.insert(out.end(), {'H', 'C', 'M', '1'});
    put_varint(out, raw.size());
    const int bits = table_bits_for(raw.size());
    out.push_back(static_cast<std::uint8_t>(bits));
    if (raw.empty()) return out;
    Predictor predictor(bits, p);
    Encoder encoder(out);
    predictor.start();
    for (std::size_t i = 0; i < raw.size(); ++i) {
        for (int b = 7; b >= 0; --b) {
            const int y = (raw[i] >> b) & 1;
            encoder.code(y, predictor.p());
            predictor.update(y, raw.data(), b == 0 ? i + 1 : i);
        }
    }
    encoder.flush();
    return out;
}

std::vector<std::uint8_t> decode(const Program& p, std::span<const std::uint8_t> payload, const Budgets& budget) {
    if (payload.size() < 6 || std::memcmp(payload.data(), "HCM1", 4)) throw std::runtime_error("not an HVM1 arithmetic payload");
    std::size_t pos = 4;
    const auto size = get_varint(payload, pos);
    if (pos == payload.size()) throw std::runtime_error("truncated HVM1 payload header");
    const int bits = payload[pos++];
    if (bits != table_bits_for(size)) throw std::runtime_error("HVM1 table size mismatch");
    verify(p, size, budget);
    if (size && payload.size() - pos < 4) throw std::runtime_error("truncated HVM1 arithmetic body");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(size));
    if (!size) return out;
    Predictor predictor(bits, p);
    Decoder decoder(payload.data() + pos, payload.size() - pos);
    predictor.start();
    for (std::size_t i = 0; i < size; ++i) {
        int c = 0;
        for (int b = 7; b >= 0; --b) {
            const int y = decoder.code(predictor.p());
            c = (c << 1) | y;
            if (b == 0) out[i] = static_cast<std::uint8_t>(c);
            predictor.update(y, out.data(), b == 0 ? i + 1 : i);
        }
    }
    return out;
}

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

namespace {
ProgramHash program_hash(const Program& p) {
    const auto bytes = serialize(p);
    return halo::crypto::sha256(bytes);
}
const Program& builtin_program() {
    static const Program p = [] {
        auto model = hcm1_program();
        if (program_hash(model) != hcm1_hash()) throw std::runtime_error("HVM1 frozen builtin registry mismatch");
        return model;
    }();
    return p;
}
std::array<std::uint32_t, 38> parameters(const Program& p) {
    std::array<std::uint32_t, 38> out{};
    std::size_t i = 0;
    for (const auto& m : p.mixers) {
        out[i++] = m.rate; out[i++] = m.gate;
        out[i++] = std::bit_cast<std::uint32_t>(m.initial_weight);
    }
    for (auto w : p.blend) out[i++] = w;
    out[i++] = p.apm_rate;
    for (auto n : p.match_minimum) out[i++] = n;
    out[i++] = p.match_max_misses; out[i] = p.match_verify_limit;
    return out;
}
void set_parameters(Program& p, const std::array<std::uint32_t, 38>& in) {
    std::size_t i = 0;
    for (auto& m : p.mixers) {
        m.rate = in[i++]; m.gate = in[i++];
        m.initial_weight = std::bit_cast<std::int32_t>(in[i++]);
    }
    for (auto& w : p.blend) w = in[i++];
    p.apm_rate = in[i++];
    for (auto& n : p.match_minimum) n = in[i++];
    p.match_max_misses = in[i++]; p.match_verify_limit = in[i];
}
Program apply_patch(std::span<const std::uint8_t> bytes, const Budgets& budget) {
    if (bytes.size() > budget.program_bytes) throw std::runtime_error("HVM1 patch budget exceeded");
    // Only bounded program workspace is allocated here, never predictor/history.
    verify(builtin_program(), 0, budget);
    Program p = builtin_program();
    auto values = parameters(p);
    Reader r{bytes};
    const auto count = r.get(1);
    if (count > 42) throw std::runtime_error("HVM1 invalid patch count");
    int previous = -1;
    for (std::uint64_t n = 0; n < count; ++n) {
        const auto key = r.get(1);
        if (key >= 42 || static_cast<int>(key) <= previous) throw std::runtime_error("HVM1 invalid patch key order");
        previous = static_cast<int>(key);
        if (key < 38) {
            const auto value = static_cast<std::uint32_t>(r.get(4));
            if (value == values[key]) throw std::runtime_error("HVM1 redundant parameter patch");
            values[key] = value;
        } else {
            auto& entry = p.code[key - 38];
            const auto size = get_varint(bytes, r.pos);
            if (size > 4096 || size > (bytes.size() - r.pos) / 9)
                throw std::runtime_error("HVM1 invalid patch instruction count");
            const auto new_size = serialized_size(p) - entry.size() * 9 + size * 9;
            if (new_size > budget.program_bytes) throw std::runtime_error("HVM1 program budget exceeded");
            std::vector<Instruction> code;
            code.reserve(static_cast<std::size_t>(size));
            for (std::uint64_t j = 0; j < size; ++j) {
                const auto op = static_cast<Op>(r.get(1));
                const auto arg = r.get(8);
                code.push_back({op, arg});
            }
            if (code == entry) throw std::runtime_error("HVM1 redundant expression patch");
            entry = std::move(code);
        }
    }
    if (r.pos != bytes.size()) throw std::runtime_error("HVM1 trailing patch bytes");
    set_parameters(p, values);
    verify(p, 0, budget);
    return p;
}
}

const ProgramHash& hcm1_hash() {
    static constexpr ProgramHash hash{
        0x48, 0x9a, 0xcf, 0x91, 0x41, 0xaa, 0xe3, 0x1e,
        0xb5, 0x4b, 0xe4, 0x91, 0xa6, 0xff, 0x87, 0x62,
        0x62, 0x1e, 0xf8, 0x80, 0xfc, 0x97, 0x85, 0xa4,
        0x05, 0xc3, 0x19, 0xf5, 0x80, 0x40, 0x28, 0xb1
    };
    return hash;
}

std::vector<std::uint8_t> model_reference(const Program& p, ReferenceKind kind, const Budgets& budget) {
    verify(p, 0, budget);
    std::vector<std::uint8_t> out{'H', 'V', 'C', '1', static_cast<std::uint8_t>(kind)};
    if (kind == ReferenceKind::embedded) {
        const auto bytes = serialize(p);
        put_varint(out, bytes.size());
        out.insert(out.end(), bytes.begin(), bytes.end());
        return out;
    }
    if (kind != ReferenceKind::builtin && kind != ReferenceKind::patch)
        throw std::runtime_error("HVM1 unknown reference kind");
    out.insert(out.end(), hcm1_hash().begin(), hcm1_hash().end());
    if (kind == ReferenceKind::builtin) {
        if (program_hash(p) != hcm1_hash()) throw std::runtime_error("HVM1 unknown builtin hash");
        return out;
    }
    const auto base = parameters(builtin_program());
    const auto values = parameters(p);
    std::vector<std::uint8_t> patch{0};
    for (std::size_t i = 0; i < values.size(); ++i) if (values[i] != base[i]) {
        ++patch[0]; patch.push_back(static_cast<std::uint8_t>(i)); put_le(patch, values[i], 4);
    }
    for (std::size_t i = 0; i < p.code.size(); ++i) if (p.code[i] != builtin_program().code[i]) {
        ++patch[0]; patch.push_back(static_cast<std::uint8_t>(38 + i)); put_varint(patch, p.code[i].size());
        for (const auto& ins : p.code[i]) {
            put_le(patch, static_cast<std::uint8_t>(ins.op), 1); put_le(patch, ins.argument, 8);
        }
    }
    if (patch.size() > budget.program_bytes) throw std::runtime_error("HVM1 patch budget exceeded");
    put_varint(out, patch.size());
    out.insert(out.end(), patch.begin(), patch.end());
    return out;
}

std::vector<std::uint8_t> encode_archive(const Program& p, ReferenceKind kind,
    std::span<const std::uint8_t> raw, const Budgets& budget) {
    verify(p, raw.size(), budget);
    auto out = model_reference(p, kind, budget);
    const auto stream = program_hash(p) == hcm1_hash() ? halo::cm::encode(raw) : encode(p, raw, budget);
    out.insert(out.end(), stream.begin(), stream.end());
    return out;
}

std::vector<std::uint8_t> decode_archive(std::span<const std::uint8_t> bytes, const Budgets& budget) {
    if (bytes.size() < 5 || std::memcmp(bytes.data(), "HVC1", 4)) throw std::runtime_error("not an HVM1 archive payload");
    const auto kind = static_cast<ReferenceKind>(bytes[4]);
    std::size_t pos = 5;
    Program carried;
    const Program* program = nullptr;
    if (kind == ReferenceKind::builtin || kind == ReferenceKind::patch) {
        if (bytes.size() - pos < 32) throw std::runtime_error("truncated HVM1 builtin hash");
        if (!std::equal(hcm1_hash().begin(), hcm1_hash().end(), bytes.begin() + pos))
            throw std::runtime_error("HVM1 unknown builtin hash");
        pos += 32;
        program = &builtin_program();
    } else if (kind != ReferenceKind::embedded) {
        throw std::runtime_error("HVM1 unknown reference kind");
    }
    if (kind != ReferenceKind::builtin) {
        const auto size = get_varint(bytes, pos);
        if (size > budget.program_bytes) throw std::runtime_error("HVM1 reference program budget exceeded");
        if (size > bytes.size() - pos) throw std::runtime_error("truncated HVM1 model reference");
        const auto reference = bytes.subspan(pos, static_cast<std::size_t>(size));
        carried = kind == ReferenceKind::patch ? apply_patch(reference, budget) : deserialize(reference, budget);
        pos += static_cast<std::size_t>(size);
        program = &carried;
    }
    const auto stream = bytes.subspan(pos);
    if (stream.size() < 6 || std::memcmp(stream.data(), "HCM1", 4)) throw std::runtime_error("not an HVM1 arithmetic payload");
    std::size_t header = 4;
    const auto raw_size = get_varint(stream, header);
    if (header == stream.size() || stream[header] != table_bits_for(raw_size)) throw std::runtime_error("HVM1 table size mismatch");
    verify(*program, raw_size, budget); // before native OR interpreted model/output allocation
    if (program_hash(*program) == hcm1_hash()) return halo::cm::decode(stream);
    return decode(*program, stream, budget);
}

} // namespace halo::vm
