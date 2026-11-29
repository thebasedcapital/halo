#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "halo_crypto.hpp"

namespace fs = std::filesystem;

namespace {

template <class T>
void append_le(std::vector<std::uint8_t>& out, T value) {
    using U = std::make_unsigned_t<T>;
    U v = static_cast<U>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

std::string sha256_hex(const std::vector<std::uint8_t>& data) {
    const auto digest = halo::crypto::sha256(data);
    std::ostringstream out;
    for (std::uint8_t b : digest) out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(b);
    return out.str();
}

void write_file(const fs::path& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

void write_sha(const fs::path& path, const std::string& name, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << sha256_hex(data) << "  " << name << "\n";
}

template <class T>
void write_array(std::ostream& out, std::string_view type, std::string_view name, const std::vector<T>& values, std::size_t cols) {
    out << "inline constexpr std::array<" << type << ", " << values.size() << "> " << name << " = { {\n";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i % cols == 0) out << "    ";
        out << values[i];
        if (i + 1 != values.size()) out << ',';
        if (i % cols + 1 == cols || i + 1 == values.size()) out << '\n';
        else out << ' ';
    }
    out << "} };\n";
}

void write_header(const fs::path& path,
                  const std::vector<std::int32_t>& rsqrt,
                  const std::vector<std::int16_t>& silu,
                  const std::vector<std::int32_t>& silu_q4_27,
                  const std::vector<std::int32_t>& exp2,
                  const std::vector<std::int16_t>& rope_sin,
                  const std::vector<std::int16_t>& rope_cos) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out << "#pragma once\n"
        << "#include <array>\n"
        << "#include <cstddef>\n"
        << "#include <cstdint>\n"
        << "namespace halo::hdet1::tables {\n"
        << "inline constexpr std::size_t kRopeContext = 4096;\n"
        << "inline constexpr std::size_t kRopePairs = 32;\n";
    write_array(out, "std::int32_t", "kRsqrtSeedQ2_30", rsqrt, 8);
    write_array(out, "std::int16_t", "kSiluQ3_12", silu, 16);
    write_array(out, "std::int32_t", "kSiluQ4_27", silu_q4_27, 8);
    write_array(out, "std::int32_t", "kExp2Q0_30", exp2, 8);
    write_array(out, "std::int16_t", "kRopeSinQ1_14", rope_sin, 16);
    write_array(out, "std::int16_t", "kRopeCosQ1_14", rope_cos, 16);
    out << "} // namespace halo::hdet1::tables\n";
}

template <class T>
std::vector<std::uint8_t> pack(const std::vector<T>& values) {
    std::vector<std::uint8_t> out;
    out.reserve(values.size() * sizeof(T));
    for (T v : values) append_le(out, v);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path out_dir = argc > 1 ? fs::path(argv[1]) : fs::path("native/hdet1_tables");
        fs::create_directories(out_dir);

        std::vector<std::int32_t> rsqrt(256);
        for (int i = 0; i < 256; ++i) {
            const double x = 1.0 + static_cast<double>(i) / 256.0;
            rsqrt[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(std::llround((1.0 / std::sqrt(x)) * static_cast<double>(1ll << 30)));
        }

        std::vector<std::int16_t> silu(4096);
        for (int i = 0; i < 4096; ++i) {
            const double x = (static_cast<double>(i) - 2048.0) / 256.0;
            const double y = x / (1.0 + std::exp(-x));
            long long q = std::llround(y * static_cast<double>(1 << 12));
            if (q < -32768) q = -32768;
            if (q > 32767) q = 32767;
            silu[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(q);
        }

        std::vector<std::int32_t> silu_q4_27(4096);
        for (int i = 0; i < 4096; ++i) {
            const double x = (static_cast<double>(i) - 2048.0) / 256.0;
            const double y = x / (1.0 + std::exp(-x));
            long long q = std::llround(y * static_cast<double>(1ll << 27));
            if (q < -(1ll << 31)) q = -(1ll << 31);
            if (q > (1ll << 31) - 1) q = (1ll << 31) - 1;
            silu_q4_27[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(q);
        }

        std::vector<std::int32_t> exp2(4096);
        for (int i = 0; i < 4096; ++i) {
            const double y = std::exp2(-static_cast<double>(i) / 256.0);
            long long q = std::llround(y * static_cast<double>(1ll << 30));
            if (q >= (1ll << 30)) q = (1ll << 30) - 1;
            exp2[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(q);
        }

        std::vector<std::int16_t> rope_sin(4096 * 32), rope_cos(4096 * 32);
        for (int pos = 0; pos < 4096; ++pos) {
            for (int pair = 0; pair < 32; ++pair) {
                const double angle = static_cast<double>(pos) * std::pow(100000.0, -2.0 * static_cast<double>(pair) / 64.0);
                const auto idx = static_cast<std::size_t>(pos * 32 + pair);
                rope_sin[idx] = static_cast<std::int16_t>(std::llround(std::sin(angle) * static_cast<double>(1 << 14)));
                rope_cos[idx] = static_cast<std::int16_t>(std::llround(std::cos(angle) * static_cast<double>(1 << 14)));
            }
        }

        const std::vector<std::pair<std::string, std::vector<std::uint8_t>>> files = {
            {"rsqrt_seed_q2_30.bin", pack(rsqrt)},
            {"silu_q3_12.bin", pack(silu)},
            {"silu_q4_27.bin", pack(silu_q4_27)},
            {"exp2_q0_30.bin", pack(exp2)},
            {"rope_sin_q1_14_ctx4096.bin", pack(rope_sin)},
            {"rope_cos_q1_14_ctx4096.bin", pack(rope_cos)},
        };
        for (const auto& f : files) {
            write_file(out_dir / f.first, f.second);
            write_sha(out_dir / (f.first + ".sha256"), f.first, f.second);
            std::cout << sha256_hex(f.second) << "  " << f.first << "\n";
        }
        write_header(out_dir / "hdet1_tables.hpp", rsqrt, silu, silu_q4_27, exp2, rope_sin, rope_cos);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "tools_gen_hdet1_tables: " << e.what() << "\n";
        return 1;
    }
}
