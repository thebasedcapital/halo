#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "halo_weight_codecs.hpp"

#include "halo_crypto.hpp"

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kMagic = "HALOWGT1";

struct ArchiveHeader {
    std::string codec;
    std::string name;
    std::uint64_t raw_size = 0;
    std::uint64_t payload_size = 0;
    std::array<unsigned char, 32> sha256{};
    std::uint64_t payload_offset = 0;
};

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xff));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xff));
}

void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xff));
}

void append_string16(std::vector<std::uint8_t>& out, const std::string& value) {
    if (value.size() > 65535) throw std::runtime_error("string too long for HALO weight archive");
    append_u16(out, static_cast<std::uint16_t>(value.size()));
    out.insert(out.end(), value.begin(), value.end());
}

void read_exact(std::istream& in, void* data, std::size_t size, const std::string& label) {
    if (size == 0) return;
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(size));
    if (in.gcount() != static_cast<std::streamsize>(size)) throw std::runtime_error("truncated " + label);
}

std::uint16_t read_u16_stream(std::istream& in) {
    std::array<std::uint8_t, 2> bytes{};
    read_exact(in, bytes.data(), bytes.size(), "u16");
    return static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8));
}

std::uint64_t read_u64_stream(std::istream& in) {
    std::array<std::uint8_t, 8> bytes{};
    read_exact(in, bytes.data(), bytes.size(), "u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
    return value;
}

std::string read_string16_stream(std::istream& in) {
    const auto size = read_u16_stream(in);
    std::string out(size, '\0');
    read_exact(in, out.data(), out.size(), "string");
    return out;
}

std::uint64_t read_u64(const std::vector<std::uint8_t>& data, std::uint64_t& pos) {
    if (pos + 8 > data.size()) throw std::runtime_error("truncated u64");
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[pos + i]) << (8 * i);
    pos += 8;
    return value;
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open input: " + path.string());
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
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

std::array<unsigned char, 32> sha256_bytes(const std::vector<std::uint8_t>& data) {
    return halo::crypto::sha256(data);
}

std::string hex_digest(const std::array<unsigned char, 32>& digest) {
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const auto byte : digest) out << std::setw(2) << static_cast<int>(byte);
    return out.str();
}

std::string detect_codec(const std::vector<std::uint8_t>& data, const std::string& requested) {
    if (requested != "auto") return requested;
    if (data.size() >= 4 && std::string_view(reinterpret_cast<const char*>(data.data()), 4) == "GGUF") return "gguf-weight";
    if (data.size() >= 8) {
        std::uint64_t pos = 0;
        const auto header_len = read_u64(data, pos);
        if (8 + header_len <= data.size()) return "safetensors-weight";
    }
    throw std::runtime_error("could not auto-detect weight codec");
}

std::vector<std::uint8_t> encode_payload(const std::string& codec, const std::vector<std::uint8_t>& data) {
    if (codec == "gguf-weight") return halo_native_gguf::encode_payload(data);
    if (codec == "safetensors-weight") return halo_native_safetensors::encode_payload(data);
    throw std::runtime_error("unknown weight codec: " + codec);
}

std::vector<std::uint8_t> decode_payload(const std::string& codec, const std::vector<std::uint8_t>& payload) {
    if (codec == "gguf-weight") return halo_native_gguf::decode_payload(payload);
    if (codec == "safetensors-weight") return halo_native_safetensors::decode_payload(payload);
    throw std::runtime_error("unknown weight codec: " + codec);
}

std::vector<std::uint8_t> build_archive_header(const std::string& codec, const fs::path& source, std::uint64_t raw_size, std::uint64_t payload_size, const std::array<unsigned char, 32>& digest) {
    std::vector<std::uint8_t> header;
    header.insert(header.end(), kMagic.begin(), kMagic.end());
    append_string16(header, codec);
    append_string16(header, source.filename().string());
    append_u64(header, raw_size);
    append_u64(header, payload_size);
    header.insert(header.end(), digest.begin(), digest.end());
    return header;
}

void write_archive(const fs::path& archive, const std::string& codec, const fs::path& source, const std::vector<std::uint8_t>& source_data, const std::vector<std::uint8_t>& payload) {
    const auto digest = sha256_bytes(source_data);
    const auto header = build_archive_header(codec, source, source_data.size(), payload.size(), digest);
    std::ofstream out(archive, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output: " + archive.string());
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!payload.empty()) out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

ArchiveHeader read_archive_header(const fs::path& archive) {
    std::ifstream in(archive, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + archive.string());
    std::array<char, 8> magic{};
    read_exact(in, magic.data(), magic.size(), "archive magic");
    if (std::string_view(magic.data(), magic.size()) != kMagic) {
        throw std::runtime_error("not a HALO native weight archive");
    }
    ArchiveHeader header;
    header.codec = read_string16_stream(in);
    header.name = read_string16_stream(in);
    header.raw_size = read_u64_stream(in);
    header.payload_size = read_u64_stream(in);
    read_exact(in, header.sha256.data(), header.sha256.size(), "archive sha256");
    header.payload_offset = static_cast<std::uint64_t>(in.tellg());
    if (header.payload_offset + header.payload_size != fs::file_size(archive)) throw std::runtime_error("archive payload size mismatch");
    return header;
}

std::vector<std::uint8_t> read_archive_payload(const fs::path& archive, const ArchiveHeader& header) {
    std::ifstream in(archive, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open archive: " + archive.string());
    in.seekg(static_cast<std::streamoff>(header.payload_offset), std::ios::beg);
    if (!in) throw std::runtime_error("cannot seek archive payload");
    std::vector<std::uint8_t> payload(static_cast<std::size_t>(header.payload_size));
    read_exact(in, payload.data(), payload.size(), "archive payload");
    return payload;
}

void pack(const fs::path& source, const fs::path& archive, const std::string& requested_codec) {
    const auto data = read_file(source);
    const auto codec = detect_codec(data, requested_codec);
    const auto payload = encode_payload(codec, data);
    write_archive(archive, codec, source, data, payload);
    std::cout << "packed codec=" << codec
              << " raw=" << data.size()
              << " archive=" << fs::file_size(archive)
              << " sha256=" << hex_digest(sha256_bytes(data)) << "\n";
}

fs::path output_file_for(const fs::path& output, const std::string& name) {
    if (fs::exists(output) && fs::is_directory(output)) return output / name;
    if (output.has_extension()) return output;
    fs::create_directories(output);
    return output / name;
}

void unpack(const fs::path& archive, const fs::path& output) {
    const auto header = read_archive_header(archive);
    const auto out_file = output_file_for(output, header.name);
    if (!out_file.parent_path().empty()) fs::create_directories(out_file.parent_path());
    const auto decoded = decode_payload(header.codec, read_archive_payload(archive, header));
    const auto digest = sha256_bytes(decoded);
    if (decoded.size() != header.raw_size || digest != header.sha256) {
        throw std::runtime_error("unpacked bytes failed HALO weight archive integrity check");
    }
    write_file(out_file, decoded);
    std::cout << "unpacked file=" << out_file << " bytes=" << decoded.size() << " sha256=" << hex_digest(digest) << "\n";
}

void verify(const fs::path& archive) {
    const auto header = read_archive_header(archive);
    const auto decoded = decode_payload(header.codec, read_archive_payload(archive, header));
    const auto digest = sha256_bytes(decoded);
    const bool ok = decoded.size() == header.raw_size && digest == header.sha256;
    std::cout << "verify ok=" << (ok ? "true" : "false")
              << " codec=" << header.codec
              << " raw=" << header.raw_size
              << " archive=" << fs::file_size(archive)
              << " sha256=" << hex_digest(header.sha256) << "\n";
    if (!ok) throw std::runtime_error("HALO weight archive integrity check failed");
}

void usage() {
    std::cerr << "usage:\n"
              << "  halo_weight pack INPUT OUT.halo [--codec auto|gguf-weight|safetensors-weight]\n"
              << "  halo_weight unpack ARCHIVE.halo OUT_PATH_OR_DIR\n"
              << "  halo_weight verify ARCHIVE.halo\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            usage();
            return 2;
        }
        const std::string mode = argv[1];
        if (mode == "pack") {
            if (argc != 4 && argc != 6) {
                usage();
                return 2;
            }
            std::string codec = "auto";
            if (argc == 6) {
                if (std::string(argv[4]) != "--codec") throw std::runtime_error("expected --codec");
                codec = argv[5];
            }
            pack(argv[2], argv[3], codec);
        } else if (mode == "unpack") {
            if (argc != 4) {
                usage();
                return 2;
            }
            unpack(argv[2], argv[3]);
        } else if (mode == "verify") {
            if (argc != 3) {
                usage();
                return 2;
            }
            verify(argv[2]);
        } else {
            usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "halo_weight: " << exc.what() << "\n";
        return 1;
    }
}
