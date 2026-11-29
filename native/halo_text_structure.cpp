#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace halo {

constexpr std::string_view MAGIC = "HMT1";

enum class LineClass : uint8_t {
    Blank = 0,
    Heading = 1,
    List = 2,
    Quote = 3,
    Fence = 4,
    Table = 5,
    Rule = 6,
    Code = 7,
    Prose = 8,
};

struct Segment {
    LineClass cls = LineClass::Prose;
    std::string indent;
    std::string marker;
    std::string body;
    std::string newline;
};

[[nodiscard]] std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open input: " + path);
    }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("failed to open output: " + path);
    }
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    if (!out) {
        throw std::runtime_error("failed to write output: " + path);
    }
}

void put_varint(std::string& out, uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<char>((value & 0x7f) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<char>(value));
}

[[nodiscard]] uint64_t get_varint(std::string_view data, size_t& pos) {
    uint64_t value = 0;
    int shift = 0;
    while (pos < data.size()) {
        const auto byte = static_cast<uint8_t>(data[pos++]);
        value |= static_cast<uint64_t>(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0) {
            return value;
        }
        shift += 7;
        if (shift > 63) {
            throw std::runtime_error("varint overflow");
        }
    }
    throw std::runtime_error("truncated varint");
}

void put_bytes(std::string& out, std::string_view bytes) {
    put_varint(out, bytes.size());
    out.append(bytes);
}

[[nodiscard]] std::string get_bytes(std::string_view data, size_t& pos) {
    const uint64_t size = get_varint(data, pos);
    if (size > data.size() - pos) {
        throw std::runtime_error("truncated byte stream");
    }
    std::string out(data.substr(pos, static_cast<size_t>(size)));
    pos += static_cast<size_t>(size);
    return out;
}

[[nodiscard]] bool all_same_marker(std::string_view body, char marker) {
    bool seen = false;
    for (char c : body) {
        if (c == ' ' || c == '\t') {
            continue;
        }
        if (c != marker) {
            return false;
        }
        seen = true;
    }
    return seen;
}

[[nodiscard]] LineClass classify(std::string_view indent, std::string_view content, bool in_fence) {
    if (content.empty()) {
        return LineClass::Blank;
    }
    if (content.rfind("```", 0) == 0 || content.rfind("~~~", 0) == 0) {
        return LineClass::Fence;
    }
    if (in_fence || indent.size() >= 4) {
        return LineClass::Code;
    }
    if (content[0] == '#') {
        size_t pos = 0;
        while (pos < content.size() && content[pos] == '#') {
            ++pos;
        }
        if (pos <= 6 && (pos == content.size() || content[pos] == ' ' || content[pos] == '\t')) {
            return LineClass::Heading;
        }
    }
    if (content[0] == '>') {
        return LineClass::Quote;
    }
    if (content[0] == '|' || content.find('|') != std::string_view::npos) {
        return LineClass::Table;
    }
    if (content.size() >= 3 && (all_same_marker(content, '-') || all_same_marker(content, '*') || all_same_marker(content, '_'))) {
        return LineClass::Rule;
    }
    if ((content.size() >= 2 && (content[0] == '-' || content[0] == '*' || content[0] == '+') &&
         (content[1] == ' ' || content[1] == '\t')) ||
        (content.size() >= 3 && content[0] >= '0' && content[0] <= '9')) {
        size_t pos = 0;
        while (pos < content.size() && content[pos] >= '0' && content[pos] <= '9') {
            ++pos;
        }
        if ((pos > 0 && pos + 1 < content.size() && (content[pos] == '.' || content[pos] == ')') &&
             (content[pos + 1] == ' ' || content[pos + 1] == '\t')) ||
            pos == 0) {
            return LineClass::List;
        }
    }
    return LineClass::Prose;
}

[[nodiscard]] size_t marker_len(LineClass cls, std::string_view content) {
    if (content.empty()) {
        return 0;
    }
    switch (cls) {
    case LineClass::Heading: {
        size_t pos = 0;
        while (pos < content.size() && content[pos] == '#') {
            ++pos;
        }
        if (pos < content.size() && (content[pos] == ' ' || content[pos] == '\t')) {
            ++pos;
        }
        return pos;
    }
    case LineClass::List: {
        if (content.size() >= 2 && (content[0] == '-' || content[0] == '*' || content[0] == '+') &&
            (content[1] == ' ' || content[1] == '\t')) {
            return 2;
        }
        size_t pos = 0;
        while (pos < content.size() && content[pos] >= '0' && content[pos] <= '9') {
            ++pos;
        }
        if (pos + 1 < content.size() && (content[pos] == '.' || content[pos] == ')') &&
            (content[pos + 1] == ' ' || content[pos + 1] == '\t')) {
            return pos + 2;
        }
        return 0;
    }
    case LineClass::Quote:
        return content.size() >= 2 && (content[1] == ' ' || content[1] == '\t') ? 2 : 1;
    case LineClass::Fence:
        return content.rfind("```", 0) == 0 || content.rfind("~~~", 0) == 0 ? 3 : 0;
    default:
        return 0;
    }
}

[[nodiscard]] std::vector<Segment> segment_text(std::string_view data) {
    std::vector<Segment> out;
    bool in_fence = false;
    size_t pos = 0;
    while (pos < data.size()) {
        const size_t line_start = pos;
        while (pos < data.size() && data[pos] != '\n' && data[pos] != '\r') {
            ++pos;
        }
        const size_t content_end = pos;
        std::string newline;
        if (pos < data.size()) {
            if (data[pos] == '\r' && pos + 1 < data.size() && data[pos + 1] == '\n') {
                newline = "\r\n";
                pos += 2;
            } else {
                newline.push_back(data[pos++]);
            }
        }

        std::string_view line = data.substr(line_start, content_end - line_start);
        size_t indent_len = 0;
        while (indent_len < line.size() && (line[indent_len] == ' ' || line[indent_len] == '\t')) {
            ++indent_len;
        }
        std::string_view indent = line.substr(0, indent_len);
        std::string_view content = line.substr(indent_len);
        const LineClass cls = classify(indent, content, in_fence);
        const size_t mark_len = marker_len(cls, content);

        Segment seg;
        seg.cls = cls;
        seg.indent = std::string(indent);
        seg.marker = std::string(content.substr(0, mark_len));
        seg.body = std::string(content.substr(mark_len));
        seg.newline = std::move(newline);
        out.push_back(std::move(seg));

        if (cls == LineClass::Fence) {
            in_fence = !in_fence;
        }
    }
    return out;
}

[[nodiscard]] std::string encode(std::string_view data) {
    const auto segments = segment_text(data);
    std::string classes;
    std::string indents;
    std::string markers;
    std::string bodies;
    std::string newlines;
    classes.reserve(segments.size());
    for (const auto& seg : segments) {
        classes.push_back(static_cast<char>(seg.cls));
        put_bytes(indents, seg.indent);
        put_bytes(markers, seg.marker);
        put_bytes(bodies, seg.body);
        put_bytes(newlines, seg.newline);
    }

    std::string out(MAGIC);
    put_varint(out, segments.size());
    put_bytes(out, classes);
    put_bytes(out, indents);
    put_bytes(out, markers);
    put_bytes(out, bodies);
    put_bytes(out, newlines);
    return out;
}

[[nodiscard]] std::string decode(std::string_view payload) {
    if (payload.substr(0, MAGIC.size()) != MAGIC) {
        throw std::runtime_error("bad HMT1 magic");
    }
    size_t pos = MAGIC.size();
    const uint64_t lines = get_varint(payload, pos);
    const std::string classes = get_bytes(payload, pos);
    const std::string indents = get_bytes(payload, pos);
    const std::string markers = get_bytes(payload, pos);
    const std::string bodies = get_bytes(payload, pos);
    const std::string newlines = get_bytes(payload, pos);
    if (pos != payload.size()) {
        throw std::runtime_error("trailing HMT1 bytes");
    }
    if (classes.size() != lines) {
        throw std::runtime_error("class stream length mismatch");
    }

    size_t ip = 0;
    size_t mp = 0;
    size_t bp = 0;
    size_t np = 0;
    std::string out;
    for (uint64_t i = 0; i < lines; ++i) {
        (void)classes[static_cast<size_t>(i)];
        out += get_bytes(indents, ip);
        out += get_bytes(markers, mp);
        out += get_bytes(bodies, bp);
        out += get_bytes(newlines, np);
    }
    if (ip != indents.size() || mp != markers.size() || bp != bodies.size() || np != newlines.size()) {
        throw std::runtime_error("unused HMT1 stream bytes");
    }
    return out;
}

[[nodiscard]] const char* class_name(LineClass cls) {
    switch (cls) {
    case LineClass::Blank:
        return "blank";
    case LineClass::Heading:
        return "heading";
    case LineClass::List:
        return "list";
    case LineClass::Quote:
        return "quote";
    case LineClass::Fence:
        return "fence";
    case LineClass::Table:
        return "table";
    case LineClass::Rule:
        return "rule";
    case LineClass::Code:
        return "code";
    case LineClass::Prose:
        return "prose";
    }
    return "unknown";
}

void inspect(std::string_view data) {
    const auto segments = segment_text(data);
    std::array<size_t, 9> counts{};
    size_t marker_bytes = 0;
    size_t body_bytes = 0;
    for (const auto& seg : segments) {
        ++counts[static_cast<size_t>(seg.cls)];
        marker_bytes += seg.marker.size();
        body_bytes += seg.body.size();
    }
    std::cout << "[██████░░░░] HMT1 markdown/text structure scan\n";
    std::cout << "raw bytes:     " << data.size() << "\n";
    std::cout << "lines:         " << segments.size() << "\n";
    std::cout << "marker bytes:  " << marker_bytes << "\n";
    std::cout << "body bytes:    " << body_bytes << "\n";
    for (size_t i = 0; i < counts.size(); ++i) {
        std::cout << std::left << std::setw(12)
                  << class_name(static_cast<LineClass>(i)) << counts[i] << "\n";
    }
}

void usage() {
    std::cerr << "usage:\n"
              << "  halo_text_structure encode -i IN -o OUT.hmt\n"
              << "  halo_text_structure decode -i IN.hmt -o OUT\n"
              << "  halo_text_structure inspect -i IN\n";
}

} // namespace halo

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            halo::usage();
            return 2;
        }
        const std::string mode = argv[1];
        std::string input;
        std::string output;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            auto need_value = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error("missing value for " + flag);
                }
                return argv[++i];
            };
            if (arg == "-i" || arg == "--input") {
                input = need_value(arg);
            } else if (arg == "-o" || arg == "--output") {
                output = need_value(arg);
            } else {
                throw std::runtime_error("unknown arg: " + arg);
            }
        }
        if (input.empty() || (mode != "inspect" && output.empty())) {
            halo::usage();
            return 2;
        }

        const std::string data = halo::read_file(input);
        if (mode == "encode") {
            halo::write_file(output, halo::encode(data));
        } else if (mode == "decode") {
            halo::write_file(output, halo::decode(data));
        } else if (mode == "inspect") {
            halo::inspect(data);
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
