#include "halo_cm3.hpp"

#include <cstdint>
#include <array>
#include <cstdio>
#include <future>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

std::uint64_t fnv1a(const std::vector<std::uint8_t>& data) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto byte : data) h = (h ^ byte) * 0x100000001b3ULL;
    return h;
}

std::vector<std::uint8_t> bytes(const std::string& text) { return {text.begin(), text.end()}; }

// Deterministic fixture: JSON-ish records plus an edited second "version".
std::vector<std::uint8_t> versioned_fixture() {
    std::string v1;
    for (int i = 0; i < 400; ++i) {
        v1 += "{\"id\": " + std::to_string(i) + ", \"name\": \"item-" + std::to_string(i * 7 % 101) +
              "\", \"tags\": [\"a\", \"b\"], \"score\": " + std::to_string((i * 37) % 1000) + "}\n";
    }
    std::string v2 = v1;
    v2.replace(1000, 12, "\"edited\": 1, ");
    v2.insert(5000, "{\"id\": -1, \"note\": \"inserted line\"}\n");
    return bytes(v1 + v2);
}

void roundtrip(const std::string& name, const std::vector<std::uint8_t>& raw) {
    const auto packed = halo::cm3::encode(raw);
    const auto again = halo::cm3::encode(raw);
    check(packed == again, name + ": encoding is deterministic");
    check(halo::cm3::decode(packed) == raw, name + ": byte-exact roundtrip (" + std::to_string(raw.size()) + " -> " + std::to_string(packed.size()) + ")");
}

template <typename Fn>
void expect_throw(const std::string& name, Fn&& fn) {
    try {
        fn();
        check(false, name);
    } catch (const std::runtime_error&) {
        check(true, name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    roundtrip("empty", {});
    roundtrip("single zero byte", {0});
    roundtrip("single 0xff byte", {0xff});

    std::vector<std::uint8_t> every;
    for (int r = 0; r < 16; ++r)
        for (int b = 0; b < 256; ++b) every.push_back(static_cast<std::uint8_t>(b));
    roundtrip("every byte value", every);

    roundtrip("zeros", std::vector<std::uint8_t>(100000, 0));

    std::vector<std::uint8_t> noise(65536);
    std::uint32_t x = 2463534242U;
    for (auto& b : noise) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        b = static_cast<std::uint8_t>(x);
    }
    roundtrip("pseudo-random", noise);

    const auto fixture = versioned_fixture();
    roundtrip("versioned JSON lines", fixture);
    // Frozen format pins, measured after selecting the final HCM3 predictor.
    const auto packed = halo::cm3::encode(fixture);
    check(packed.size() == 585 && fnv1a(packed) == 0x72f4640c325c5765ULL,
          "golden HCM3 bitstream (size=" + std::to_string(packed.size()) +
          " fnv1a=" + std::to_string(fnv1a(packed)) + ")");
    // A reusable snapshot must preserve all trained state while rebasing the
    // predictor's internal table/run/mixer pointers into each independent clone.
    const std::vector<std::uint8_t> prime(fixture.begin(), fixture.begin() + 2048);
    const halo::cm3::PrimedModel model(prime);
    const auto conditioned = model.encode(fixture);
    check(conditioned.size() == 423 && fnv1a(conditioned) == 0x571138e2660da910ULL,
          "golden HPM3 bitstream (size=" + std::to_string(conditioned.size()) +
          " fnv1a=" + std::to_string(fnv1a(conditioned)) + ")");
    check(model.decode(conditioned) == fixture, "HPM3 byte-exact conditioned roundtrip");
    check(model.encode(fixture) == conditioned, "HPM3 snapshot survives encode and decode");
    check(model.decode(model.encode({})).empty(), "HPM3 empty target");
    check(model.decode(model.encode(every)) == every, "HPM3 snapshot reused for a different target size");
    std::vector<std::future<bool>> concurrent;
    for (int i = 0; i < 4; ++i) concurrent.push_back(std::async(std::launch::async, [&] {
        return model.encode(fixture) == conditioned && model.decode(conditioned) == fixture;
    }));
    for (auto& result : concurrent) check(result.get(), "HPM3 concurrent clone isolation");
    expect_throw("HPM3 rejects HCP2 magic", [&] { model.decode(bytes("HCP2")); });
    expect_throw("HPM3 rejects HCM3 magic", [&] { model.decode(halo::cm3::encode(fixture)); });
    expect_throw("HPM3 rejects truncated header", [&] { model.decode(bytes("HPM3")); });
    expect_throw("HPM3 rejects wrong prime", [&] {
        auto bad = conditioned;
        // First prime digest byte follows target-size and prime-size varints.
        std::size_t pos = 4;
        for (int field = 0; field < 2; ++field) while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM3 rejects inconsistent table bits", [&] {
        auto bad = model.encode({});
        bad.back() ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM3 rejects wrong prime size", [&] {
        auto bad = conditioned;
        std::size_t pos = 4;
        while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM3 rejects truncated arithmetic body", [&] {
        auto bad = conditioned;
        std::size_t pos = 4;
        for (int field = 0; field < 2; ++field) while (bad[pos++] & 0x80) {}
        bad.resize(pos + 9);
        model.decode(bad);
    });
    expect_throw("HPM3 rejects oversized target", [&] {
        const auto header = model.encode({});
        auto bad = bytes("HPM3");
        for (int i = 0; i < 5; ++i) bad.push_back(0xff);
        bad.push_back(0x01);
        bad.insert(bad.end(), header.begin() + 5, header.end());
        model.decode(bad);
    });
    expect_throw("rejects bad magic", [] { halo::cm3::decode(bytes("HCM1\x05\x0c")); });
    expect_throw("rejects truncated header", [] { halo::cm3::decode(bytes("HCM3")); });
    expect_throw("rejects HPM3 in plain decoder", [&] { halo::cm3::decode(conditioned); });
    expect_throw("rejects truncated arithmetic body", [] { halo::cm3::decode(bytes("HCM3\x01\x0c")); });
    expect_throw("rejects overflowing size varint", [] {
        auto bad = bytes("HCM3");
        for (int i = 0; i < 9; ++i) bad.push_back(0x80);
        bad.push_back(0x02);
        bad.push_back(12);
        halo::cm3::decode(bad);
    });
    expect_throw("rejects inconsistent table size", [] {
        auto bad = halo::cm3::encode(bytes("hello hello hello"));
        bad[5] = static_cast<std::uint8_t>(bad[5] + 1);
        halo::cm3::decode(bad);
    });

    const auto prior = halo::cm3::encode_prior(fixture);
    check(prior.size() == 557 && fnv1a(prior) == 0x6f5321545e38ed9aULL,
          "golden HBP3 bitstream (size=" + std::to_string(prior.size()) +
          " fnv1a=" + std::to_string(fnv1a(prior)) + ")");
    check(halo::cm3::encode_prior_once(fixture) == prior, "HBP3 encode_prior_once bit-identical to encode_prior");
    check(halo::cm3::decode_prior_once(prior) == fixture, "HBP3 decode_prior_once byte-exact roundtrip");
    check(halo::cm3::decode_prior(prior) == fixture, "HBP3 byte-exact roundtrip");
    check(halo::cm3::encode_prior(fixture) == prior, "HBP3 snapshot survives encode/decode");
    check(halo::cm3::decode_prior(halo::cm3::encode_prior({})).empty(), "HBP3 empty target");
    expect_throw("HBP3 rejects HCM3", [&] { halo::cm3::decode_prior(packed); });
    expect_throw("HBP3 rejects HPM3", [&] { halo::cm3::decode_prior(conditioned); });
    expect_throw("HCM3 rejects HBP3", [&] { halo::cm3::decode(prior); });
    expect_throw("HPM3 rejects HBP3", [&] { model.decode(prior); });
    expect_throw("HBP3 rejects wrong prior hash", [&] {
        auto bad = prior;
        std::size_t pos = 4;
        for (int field = 0; field < 2; ++field) while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        halo::cm3::decode_prior(bad);
    });
    expect_throw("HBP3 rejects wrong prior size", [&] {
        auto bad = prior;
        std::size_t pos = 4;
        while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        halo::cm3::decode_prior(bad);
    });
    for (std::size_t n = 0; n < 20; ++n)
        expect_throw("HBP3 rejects truncated header " + std::to_string(n), [&] {
            halo::cm3::decode_prior(std::span(prior).first(n));
        });
    expect_throw("HCM3 rejects truncated last byte", [&] {
        halo::cm3::decode(std::span(packed).first(packed.size() - 1));
    });
    expect_throw("HPM3 rejects truncated last byte", [&] {
        model.decode(std::span(conditioned).first(conditioned.size() - 1));
    });
    expect_throw("HBP3 rejects truncated last byte", [&] {
        halo::cm3::decode_prior(std::span(prior).first(prior.size() - 1));
    });

    // HCM4 (Gem #15 COCOB Parameter-Free Coin-Betting Mixer + Gem #9 Fixed-Share Combiner)
    const auto cocob_packed = halo::cm3::encode_cocob(fixture);
    check(cocob_packed.size() >= 6 && cocob_packed[0] == 'H' && cocob_packed[1] == 'C' &&
          cocob_packed[2] == 'M' && cocob_packed[3] == '4',
          "HCM4 magic header");
    check(cocob_packed.size() < packed.size(),
          "HCM4 COCOB beats HCM3 on versioned fixture (" + std::to_string(cocob_packed.size()) +
          " < " + std::to_string(packed.size()) + ")");
    check(cocob_packed.size() == 564 && fnv1a(cocob_packed) == 0x2e4f78890fc64863ULL,
          "golden HCM4 bitstream (size=" + std::to_string(cocob_packed.size()) +
          " fnv1a=" + std::to_string(fnv1a(cocob_packed)) + ")");
    check(halo::cm3::decode_cocob(cocob_packed) == fixture, "HCM4 byte-exact roundtrip");
    check(halo::cm3::compress_cm3_cocob(fixture) == cocob_packed, "HCM4 compress_cm3_cocob deterministic");
    check(halo::cm3::decompress_cm3_cocob(cocob_packed) == fixture, "HCM4 decompress_cm3_cocob roundtrip");
    check(halo::cm3::encode(fixture, halo::cm3::Cm3Options{.use_cocob = true}) == cocob_packed,
          "HCM4 Cm3Options encode match");
    check(halo::cm3::decode(cocob_packed, halo::cm3::Cm3Options{.use_cocob = true}) == fixture,
          "HCM4 Cm3Options decode match");
    check(halo::cm3::decode_cocob(halo::cm3::encode_cocob({})).empty(), "HCM4 empty roundtrip");
    check(halo::cm3::decode_cocob(halo::cm3::encode_cocob(bytes("x"))) == bytes("x"), "HCM4 1-byte roundtrip");
    {
        // Multi-regime heterogeneous stream (prose + code + JSON + binary)
        std::vector<std::uint8_t> hetero = fixture;
        const auto code_seg = bytes(
            "for (int i = 0; i < 64; ++i) { theta[i] += g[i]; g_sum[i] += abs(g[i]); "
            "w[i] = w0[i] + (theta[i] * (W0 + reward[i])) / (alpha_L + g_sum[i]); }\n"
            "{\"regime\":\"json\",\"ok\":true,\"counts\":[1,2,3,5,8,13,21,34,55,89]}\n");
        for (int r = 0; r < 8; ++r) hetero.insert(hetero.end(), code_seg.begin(), code_seg.end());
        for (int b = 0; b < 512; ++b) hetero.push_back(static_cast<std::uint8_t>((b * 73 + 19) & 0xff));
        const auto h3 = halo::cm3::encode(hetero);
        const auto h4 = halo::cm3::encode_cocob(hetero);
        check(halo::cm3::decode_cocob(h4) == hetero, "HCM4 heterogeneous roundtrip");
        check(h4.size() < h3.size(), "HCM4 COCOB beats HCM3 on heterogeneous stream (" +
              std::to_string(h4.size()) + " < " + std::to_string(h3.size()) + ")");
    }
    expect_throw("HCM3 rejects HCM4 magic", [&] { halo::cm3::decode(cocob_packed); });
    expect_throw("HCM4 rejects HCM3 magic", [&] { halo::cm3::decode_cocob(packed); });
    expect_throw("HCM4 rejects truncated last byte", [&] {
        halo::cm3::decode_cocob(std::span(cocob_packed).first(cocob_packed.size() - 1));
    });

    // HCM5 (Conic-Lifting CBA+ Parameter-Free OCO Mixer + Multi-Rate Fixed-Share Meta-Combiner)
    const auto cba_packed = halo::cm3::encode_cba(fixture);
    check(cba_packed.size() >= 6 && cba_packed[0] == 'H' && cba_packed[1] == 'C' &&
          cba_packed[2] == 'M' && cba_packed[3] == '5',
          "HCM5 magic header");
    check(halo::cm3::encode_cba(fixture) == cba_packed, "HCM5 encoding is deterministic");
    check(halo::cm3::decode_cba(cba_packed) == fixture,
          "HCM5 byte-exact roundtrip on versioned fixture (HCM3=" + std::to_string(packed.size()) +
          " HCM4=" + std::to_string(cocob_packed.size()) +
          " HCM5=" + std::to_string(cba_packed.size()) + ")");
    check(cba_packed.size() < packed.size(),
          "HCM5 CBA+ beats HCM3 on versioned fixture (" + std::to_string(cba_packed.size()) +
          " < " + std::to_string(packed.size()) + ")");
    check(halo::cm3::encode(fixture, halo::cm3::Cm3Options{.use_cba = true}) == cba_packed,
          "HCM5 Cm3Options encode match");
    check(halo::cm3::decode(cba_packed, halo::cm3::Cm3Options{.use_cba = true}) == fixture,
          "HCM5 Cm3Options decode match");
    check(halo::cm3::decode_cba(halo::cm3::encode_cba({})).empty(), "HCM5 empty roundtrip");
    check(halo::cm3::decode_cba(halo::cm3::encode_cba(bytes("x"))) == bytes("x"), "HCM5 1-byte roundtrip");
    {
        // Multi-regime polyglot/heterogeneous stream (JSON + C++ code + JSON + binary)
        std::vector<std::uint8_t> hetero = fixture;
        const auto code_seg = bytes(
            "for (int i = 0; i < 64; ++i) { theta[i] += g[i]; g_sum[i] += abs(g[i]); "
            "w[i] = w0[i] + (theta[i] * (W0 + reward[i])) / (alpha_L + g_sum[i]); }\n"
            "{\"regime\":\"json\",\"ok\":true,\"counts\":[1,2,3,5,8,13,21,34,55,89]}\n");
        for (int r = 0; r < 8; ++r) hetero.insert(hetero.end(), code_seg.begin(), code_seg.end());
        for (int b = 0; b < 512; ++b) hetero.push_back(static_cast<std::uint8_t>((b * 73 + 19) & 0xff));
        const auto h3 = halo::cm3::encode(hetero);
        const auto h4 = halo::cm3::encode_cocob(hetero);
        const auto h5 = halo::cm3::encode_cba(hetero);
        check(halo::cm3::decode_cba(h5) == hetero,
              "HCM5 heterogeneous roundtrip (HCM3=" + std::to_string(h3.size()) +
              " HCM4=" + std::to_string(h4.size()) +
              " HCM5=" + std::to_string(h5.size()) + ")");
        check(h5.size() < h3.size(), "HCM5 CBA+ beats HCM3 on heterogeneous stream (" +
              std::to_string(h5.size()) + " < " + std::to_string(h3.size()) + ")");
    }
    expect_throw("HCM3 rejects HCM5 magic", [&] { halo::cm3::decode(cba_packed); });
    expect_throw("HCM4 rejects HCM5 magic", [&] { halo::cm3::decode_cocob(cba_packed); });
    expect_throw("HCM5 rejects HCM3 magic", [&] { halo::cm3::decode_cba(packed); });
    expect_throw("HCM5 rejects HCM4 magic", [&] { halo::cm3::decode_cba(cocob_packed); });
    expect_throw("HCM5 rejects truncated last byte", [&] {
        halo::cm3::decode_cba(std::span(cba_packed).first(cba_packed.size() - 1));
    });
    expect_throw("Cm3Options rejects simultaneous use_cocob and use_cba", [&] {
        (void)halo::cm3::encode(bytes("x"), halo::cm3::Cm3Options{.use_cocob = true, .use_cba = true});
    });
    // 4. Write optional golden streams for cross-architecture comparison
    if (argc == 2) {
        std::filesystem::create_directories(argv[1]);
        for (const auto& [name, data] : std::array<std::pair<const char*, const std::vector<std::uint8_t>*>, 5>{{
                 {"hcm3.bin", &packed}, {"hpm3.bin", &conditioned}, {"hbp3.bin", &prior},
                 {"hcm4.bin", &cocob_packed}, {"hcm5.bin", &cba_packed}}}) {
            std::ofstream out(std::filesystem::path(argv[1]) / name, std::ios::binary);
            out.write(reinterpret_cast<const char*>(data->data()), data->size());
            if (!out) throw std::runtime_error("cannot write golden stream");
        }
    }

    return failures == 0 ? 0 : 1;
}
