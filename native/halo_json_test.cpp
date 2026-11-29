#include "halo_json.hpp"

#include <bit>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

namespace {
using halo::json;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Error, class F> void throws(F&& f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("missing expected JSON exception class");
}

json random_value(std::mt19937_64& random, unsigned depth = 0) {
    switch (random() % (depth > 3 ? 6 : 8)) {
    case 0: return nullptr;
    case 1: return bool(random() % 2);
    case 2: return std::int64_t(random());
    case 3: return random();
    case 4: return std::bit_cast<double>(random());
    case 5: {
        std::string text;
        for (unsigned n = random() % 30; n--;) text += char(random() % 128);
        return text + "λ😀";
    }
    case 6: {
        auto result = json::array();
        for (unsigned n = random() % 8; n--;) result.push_back(random_value(random, depth + 1));
        return result;
    }
    default: {
        auto result = json::object();
        for (unsigned n = random() % 8; n--;) result[std::to_string(random() % 100)] = random_value(random, depth + 1);
        return result;
    }
    }
}

void golden(const std::filesystem::path& fixture) {
    std::ifstream input(fixture);
    require(bool(input), "cannot open JSON golden fixture");
    const auto root = json::parse(input);
    std::size_t count = 0;
    for (const auto& test : root.at("cases")) {
        const auto value = json::parse(test.at("input").get<std::string>());
        std::size_t index = 0;
        for (int indent : {-1, 0, 1, 2, 4}) for (bool ascii : {false, true}) {
            require(value.dump(indent, ' ', ascii) == test.at("dumps").at(index++).get<std::string>(), "legacy dump bytes differ");
            ++count;
        }
    }
    for (const auto& test : root.at("invalid_utf8")) {
        const auto bytes = test.at("bytes").get<std::vector<unsigned char>>();
        const json value(std::string(bytes.begin(), bytes.end()));
        require(value.dump(-1, ' ', test.at("ascii").get<bool>(), json::error_handler_t::replace) == test.at("dump").get<std::string>(), "invalid UTF-8 replacement differs");
        throws<json::type_error>([&] { (void)value.dump(); });
        throws<json::parse_error>([&] { (void)json::parse("\"" + std::string(bytes.begin(), bytes.end()) + "\""); });
    }
    std::cout << "golden_dumps=" << count << '\n';
}

void api() {
    json value = {{"z", 2}, {"a", {1, 2, 3}}, {"text", "halo"}};
    require(value.begin().key() == "a", "object keys are not sorted");
    require(value.find("text")->get_ref<const std::string&>() == "halo", "string reference conversion");
    require(value.value("absent", "fallback") == "fallback", "string default conversion");
    require(value.at("a").get<std::vector<int>>() == std::vector<int>({1, 2, 3}), "vector conversion");
    json sets = std::set<std::string>{"z", "a"};
    require(sets.get<std::set<std::string>>() == std::set<std::string>({"a", "z"}), "set conversion");
    const std::map<std::string, int> map{{"a", 1}, {"z", 2}};
    require(json(map).get<std::map<std::string, int>>() == map, "map conversion");
    std::string keys;
    for (const auto& [key, child] : value.items()) { keys += key; require(!child.is_discarded(), "items reference"); }
    require(keys == "atextz", "items ordering");
    for (const auto& child : value.items()) require(value.contains(child.key()), "items key method");
    auto it = value.begin(); value.erase(it); require(!value.contains("a"), "iterator erase");
    require(value.erase("z") == 1 && value.erase("z") == 0, "key erase");
    json null; null["key"] = 42; require(null.at("key") == 42, "null-to-object");
    json array; array[2] = true; require(array.size() == 3 && array[0].is_null(), "array null padding");
    auto sorted = json::array({3, 1, 2});
    std::sort(sorted.begin(), sorted.end(), [](const json& a, const json& b) { return a.get<int>() < b.get<int>(); });
    require(sorted == json::array({1, 2, 3}), "random access iterator");
    require(json(1) == json(1.0) && json(1u) == json(1), "numeric equality");
    require(json(-1) != json(std::numeric_limits<std::uint64_t>::max()), "signed unsigned equality");
    require(json::parse("{\"k\":1,\"k\":2}").at("k") == 2, "duplicate key parsing");
    require(json{{"k", 1}, {"k", 2}}.at("k") == 1, "duplicate key initialization");
    require(json::array().dump() == "[]" && json::object().dump() == "{}", "empty container construction");
    throws<json::type_error>([] { (void)json(1).get<std::string>(); });
    throws<json::type_error>([] { (void)json(nullptr).value("x", 0); });
    throws<json::out_of_range>([] { (void)json::object().at("absent"); });
    throws<json::out_of_range>([] { (void)json::parse("1e9999"); });
    require(json::parse("1e-9999") == json(0.0), "floating-point underflow");
    require(std::signbit(json::parse("-1e-9999").get<double>()), "negative floating-point underflow");
    const auto byte_text = std::vector<unsigned char>{'[', '1', ',', '2', ']'};
    require(json::parse(byte_text.begin(), byte_text.end()) == json::array({1, 2}), "contiguous byte parsing");
    std::istringstream stream("{\"key\":true}");
    require(json::parse(stream).at("key") == true, "stream parsing");
    require(json::parse("\xef\xbb\xbfnull").is_null(), "UTF-8 byte order mark");
    require(json::parse(std::string("true\0ignored", 12)) == true, "legacy NUL terminator");
    // Up to kMaxDepth levels parse (iteratively); one more is rejected, because destroying,
    // dumping or comparing deeper trees recurses and would overflow the stack on hostile input.
    const auto nested_text = [](std::size_t levels) {
        std::string text(levels, '[');
        text += '0';
        text.append(levels, ']');
        return text;
    };
    const auto deep = json::parse(nested_text(json::kMaxDepth));
    const json* leaf = &deep;
    for (std::size_t level = 0; level < json::kMaxDepth; ++level) leaf = &leaf->at(0);
    require(*leaf == 0, "nesting up to kMaxDepth parses");
    require(json::parse(deep.dump()) == deep, "kMaxDepth document round-trips");
    throws<json::parse_error>([&] { (void)json::parse(nested_text(json::kMaxDepth + 1)); });
    require(json::parse(nested_text(100000), nullptr, false).is_discarded(), "hostile nesting is rejected without exceptions");
    for (std::string text : {"", "[", "{\"x\":}", "[1,]", "01", "1.", "1e", "\"\\ud800\"", "\"\\udc00\"", "true#"}) {
        throws<json::parse_error>([&] { (void)json::parse(text); });
        require(json::parse(text, nullptr, false).is_discarded(), "exception-free parsing");
    }
}
}

int main(int argc, char** argv) {
    try {
        golden(argc > 1 ? argv[1] : "tests/fixtures/json/golden.json");
        api();
        std::mt19937_64 random(0x48414c4f);
        for (unsigned i = 0; i < 10000; ++i) {
            const auto original = random_value(random);
            const auto text = original.dump();
            const auto decoded = json::parse(text);
            require(decoded.dump() == text, "random document canonical roundtrip");
            for (int indent : {-1, 0, 1, 2, 4}) for (bool ascii : {false, true})
                require(json::parse(decoded.dump(indent, ' ', ascii)) == decoded, "indented/ASCII roundtrip");
            throws<json::parse_error>([&] { (void)json::parse(text + "#"); });
        }
        std::cout << "random_documents=10000 status=ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "halo_json_test: " << error.what() << '\n';
        return 1;
    }
}
