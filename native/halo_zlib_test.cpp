#include "halo_zlib.hpp"
#include "halo_checksum.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
using Bytes = std::vector<std::uint8_t>;
Bytes load(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("missing fixture: " + p.string());
    return Bytes(std::istreambuf_iterator<char>(f), {});
}
void check(bool valid) { if (!valid) throw std::runtime_error("zlib compatibility check failed"); }
int main(int argc, char** argv) {
    try {
        if (argc != 2) return 64;
        const std::filesystem::path dir(argv[1]);
        const auto raw = load(dir / "legacy.raw");
        const auto dictionary = load(dir / "dictionary.raw");
        const std::string vector = "123456789";
        check(halo::zlib_decode_limit(100) == 103200);
        check(halo::zlib_decode_limit(std::numeric_limits<std::size_t>::max()) <= std::uint64_t{4} * 1024 * 1024 * 1024);
        check(halo::crc32(vector.data(), vector.size()) == 0xcbf43926u);
        check(halo::adler32(vector.data(), vector.size()) == 0x091e01deu);
        check(halo::crc32(vector.data()+4, 5, halo::crc32(vector.data(), 4)) == 0xcbf43926u);
        check(halo::adler32(vector.data()+4, 5, halo::adler32(vector.data(), 4)) == 0x091e01deu);
        for (const int level : {0, 1, 6, 9}) {
            check(halo::zlib_decode(load(dir / ("legacy-level" + std::to_string(level) + ".zlib")), raw.size()) == raw);
            check(halo::zlib_decode(halo::zlib_encode(raw, level), raw.size()) == raw);
        }
        check(halo::zlib_decode(load(dir / "legacy-dict.zlib"), raw.size(), dictionary, true) == raw);
        check(halo::zlib_decode(halo::zlib_encode(raw, 9, dictionary), raw.size(), dictionary, true) == raw);
        check(halo::zlib_decode(load(dir / "schema.zlib"), 100000, load(dir / "schema-dictionary.raw"), true) == load(dir / "schema.raw"));
        check(halo::zlib_encode(raw, 9, dictionary) == load(dir / "legacy-dict.zlib"));
        check(halo::zlib_encode(load(dir / "schema.raw"), 9, load(dir / "schema-dictionary.raw")) == load(dir / "schema.zlib"));
        check(halo::zlib_decode(halo::zlib_encode({})).empty());
        auto bad = load(dir / "legacy-level9.zlib"); bad.back() ^= 1;
        bool rejected = false;
        try { (void)halo::zlib_decode(bad); } catch (const std::runtime_error&) { rejected = true; }
        check(rejected);
        rejected = false;
        try { (void)halo::zlib_decode(load(dir / "legacy-level9.zlib"), raw.size()-1); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected);
        std::cout << "native checksum and RFC1950 compatibility passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
