#include "halo_cm2.hpp"

#include <cstdint>
#include <cstdio>
#include <future>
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
    const auto packed = halo::cm2::encode(raw);
    const auto again = halo::cm2::encode(raw);
    check(packed == again, name + ": encoding is deterministic");
    check(halo::cm2::decode(packed) == raw, name + ": byte-exact roundtrip (" + std::to_string(raw.size()) + " -> " + std::to_string(packed.size()) + ")");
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

int main() {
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
    // Frozen format pins, measured after selecting the final HCM2 predictor.
    const auto packed = halo::cm2::encode(fixture);
    check(packed.size() == 582 && fnv1a(packed) == 0x813fe6aa25bf7739ULL,
          "golden HCM2 bitstream (size=" + std::to_string(packed.size()) +
          " fnv1a=" + std::to_string(fnv1a(packed)) + ")");
    // A reusable snapshot must preserve all trained state while rebasing the
    // predictor's internal table/run/mixer pointers into each independent clone.
    const std::vector<std::uint8_t> prime(fixture.begin(), fixture.begin() + 2048);
    const halo::cm2::PrimedModel model(prime);
    const auto conditioned = model.encode(fixture);
    check(conditioned.size() == 415 && fnv1a(conditioned) == 0x0349e6d03b799164ULL,
          "golden HPM2 bitstream (size=" + std::to_string(conditioned.size()) +
          " fnv1a=" + std::to_string(fnv1a(conditioned)) + ")");
    check(model.decode(conditioned) == fixture, "HPM2 byte-exact conditioned roundtrip");
    check(model.encode(fixture) == conditioned, "HPM2 snapshot survives encode and decode");
    check(model.decode(model.encode({})).empty(), "HPM2 empty target");
    check(model.decode(model.encode(every)) == every, "HPM2 snapshot reused for a different target size");
    std::vector<std::future<bool>> concurrent;
    for (int i = 0; i < 4; ++i) concurrent.push_back(std::async(std::launch::async, [&] {
        return model.encode(fixture) == conditioned && model.decode(conditioned) == fixture;
    }));
    for (auto& result : concurrent) check(result.get(), "HPM2 concurrent clone isolation");
    expect_throw("HPM2 rejects HCP2 magic", [&] { model.decode(bytes("HCP2")); });
    expect_throw("HPM2 rejects HCM2 magic", [&] { model.decode(halo::cm2::encode(fixture)); });
    expect_throw("HPM2 rejects truncated header", [&] { model.decode(bytes("HPM2")); });
    expect_throw("HPM2 rejects wrong prime", [&] {
        auto bad = conditioned;
        // First prime digest byte follows target-size and prime-size varints.
        std::size_t pos = 4;
        for (int field = 0; field < 2; ++field) while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM2 rejects inconsistent table bits", [&] {
        auto bad = model.encode({});
        bad.back() ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM2 rejects wrong prime size", [&] {
        auto bad = conditioned;
        std::size_t pos = 4;
        while (bad[pos++] & 0x80) {}
        bad[pos] ^= 1;
        model.decode(bad);
    });
    expect_throw("HPM2 rejects truncated arithmetic body", [&] {
        auto bad = conditioned;
        std::size_t pos = 4;
        for (int field = 0; field < 2; ++field) while (bad[pos++] & 0x80) {}
        bad.resize(pos + 9);
        model.decode(bad);
    });
    expect_throw("HPM2 rejects oversized target", [&] {
        const auto header = model.encode({});
        auto bad = bytes("HPM2");
        for (int i = 0; i < 5; ++i) bad.push_back(0xff);
        bad.push_back(0x01);
        bad.insert(bad.end(), header.begin() + 5, header.end());
        model.decode(bad);
    });
    expect_throw("rejects bad magic", [] { halo::cm2::decode(bytes("HCM1\x05\x0c")); });
    expect_throw("rejects truncated header", [] { halo::cm2::decode(bytes("HCM2")); });
    expect_throw("rejects HPM2 in plain decoder", [&] { halo::cm2::decode(conditioned); });
    expect_throw("rejects truncated arithmetic body", [] { halo::cm2::decode(bytes("HCM2\x01\x0c")); });
    expect_throw("rejects overflowing size varint", [] {
        auto bad = bytes("HCM2");
        for (int i = 0; i < 9; ++i) bad.push_back(0x80);
        bad.push_back(0x02);
        bad.push_back(12);
        halo::cm2::decode(bad);
    });
    expect_throw("rejects inconsistent table size", [] {
        auto bad = halo::cm2::encode(bytes("hello hello hello"));
        bad[5] = static_cast<std::uint8_t>(bad[5] + 1);
        halo::cm2::decode(bad);
    });

    return failures == 0 ? 0 : 1;
}
