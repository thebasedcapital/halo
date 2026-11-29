#include "halo_zstd.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>

using Bytes = std::vector<std::uint8_t>;
static_assert(halo::zstd::DecodeOptions{}.max_output ==
              std::min<std::uint64_t>(std::numeric_limits<std::size_t>::max(), std::uint64_t{1} << 32));
Bytes read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void save(const std::string& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!out) throw std::runtime_error("cannot write " + path);
}
int main(int argc, char** argv) {
    try {
        if (argc >= 4) {
            auto bytes = read(argv[2]); Bytes result;
            const std::string mode = argv[1];
            Bytes dictionary = argc > 5 ? read(argv[5]) : Bytes{};
            const auto begin = std::chrono::steady_clock::now();
            if (mode == "c" || mode == "cp" || mode == "cn") result = halo::zstd::compress(bytes, {.level=argc > 4 ? std::stoi(argv[4]) : 19, .checksum=mode != "cn", .dictionary=dictionary, .raw_prefix=mode == "cp"});
            else if (mode == "d" || mode == "dp") result = halo::zstd::decompress(bytes, {.max_output=std::size_t{1} << 30, .dictionary=dictionary, .raw_prefix=mode == "dp"});
            else throw std::runtime_error("mode must be c, cn, d, cp, or dp");
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            save(argv[3],result);
            std::cout << "input=" << bytes.size() << " output=" << result.size() << " seconds=" << seconds << " MBps=" << bytes.size()/seconds/1e6 << '\n';
            return 0;
        }
        auto check = [](bool condition) { if (!condition) throw std::runtime_error("test assertion failed"); };
        auto reject = [&](const Bytes& frame, halo::zstd::DecodeOptions options, const std::string& reason) {
            bool rejected = false;
            try { (void)halo::zstd::decompress(frame, options); }
            catch (const std::runtime_error& error) { rejected = std::string(error.what()).find(reason) != std::string::npos; }
            check(rejected);
        };
        const Bytes large_window{0x28,0xb5,0x2f,0xfd,0,0x90,1,0,0};
        reject(large_window,{.max_window=1024*1024},"window exceeds");
        check(halo::zstd::decompress(large_window).empty());
        const Bytes large_content{0x28,0xb5,0x2f,0xfd,0xa0,0,0,0,0x40,1,0,0};
        reject(large_content,{.max_output=1024*1024},"content size exceeds");
        reject({0x50,0x2a,0x4d,0x18,0xff,0xff,0xff,0xff},{},"truncated");
        check(halo::zstd::xxh64({}) == 0xef46db3751d8e999ull);
        const std::string a = "a";
        check(halo::zstd::xxh64({reinterpret_cast<const std::uint8_t*>(a.data()),a.size()}) == 0xd24ec4f1a98c6e5bull);
        std::mt19937 rng(8878);
        std::vector<Bytes> inputs{{}, {0}, Bytes(300000,42)};
        Bytes data(400000);
        for (auto& b : data) b = static_cast<std::uint8_t>(rng() % 47 + 32);
        inputs.push_back(data);
        for (std::size_t i=100000;i<300000;++i) data[i]=data[i-100000];
        inputs.push_back(data);
        for (auto& b : data) b = static_cast<std::uint8_t>(rng());
        inputs.push_back(data);
        for (int level : {1,2,3,19}) for (const auto& input : inputs) {
            auto frame = halo::zstd::compress(input,{.level=level,.checksum=true});
            check(halo::zstd::frame_content_size(frame) == input.size());
            check(halo::zstd::frame_compressed_size(frame) == frame.size());
            check(halo::zstd::decompress(frame) == input);
            Bytes dictionary(input.begin(),input.begin()+std::min<std::size_t>(input.size(),100000));
            auto delta = halo::zstd::compress(input,{.level=level,.checksum=true,.dictionary=dictionary,.raw_prefix=true});
            check(halo::zstd::decompress(delta,{.dictionary=dictionary,.raw_prefix=true}) == input);
        }
        // The fast levels adapt to the data and the decoder has separate copy paths for short,
        // medium and long offsets: cover them with shaped inputs and boundary sizes.
        std::vector<Bytes> shaped;
        for (std::size_t period : {1,2,3,5,7,8,9,15,16,17,31,100,4000}) {
            Bytes periodic(300000);
            for (std::size_t i=0;i<periodic.size();++i) periodic[i] = i < period ? static_cast<std::uint8_t>(rng()) : periodic[i-period];
            for (std::size_t i=period*3;i<periodic.size();i+=997) periodic[i] ^= 1;
            shaped.push_back(std::move(periodic));
        }
        std::vector<std::string> words;
        for (int i=0;i<300;++i) { std::string w; for (unsigned j=0,n=2+rng()%9;j<n;++j) w += static_cast<char>('a'+rng()%26); words.push_back(w); }
        auto prose = [&](std::size_t size) {
            Bytes text;
            while (text.size() < size) { const auto& w = words[rng()%words.size()]; text.insert(text.end(),w.begin(),w.end()); text.push_back(rng()%12 ? ' ' : '\n'); }
            text.resize(size); return text;
        };
        Bytes table;
        for (std::uint32_t i=0;table.size()<400000;++i) {
            const std::uint32_t value = i*0x01010101u ^ (rng()%7 == 0 ? static_cast<std::uint32_t>(rng()) : 0u);
            for (unsigned j=0;j<4;++j) table.push_back(static_cast<std::uint8_t>(value >> (8*j)));
        }
        Bytes mixed = prose(300000);
        mixed.insert(mixed.end(),table.begin(),table.end());
        mixed.insert(mixed.end(),200000,0);
        for (auto b : prose(200000)) mixed.push_back(b);
        shaped.push_back(table);
        shaped.push_back(mixed);
        for (std::size_t size : {1,2,3,4,5,7,8,9,12,15,16,17,24,31,32,33,63,64,65,255,256,257,1023,1024,1025,4095,4096,4097,65535,65536,65537,131071,131072,131073})
            shaped.push_back(Bytes(mixed.begin()+300000-size/2,mixed.begin()+300000-size/2+size));
        shaped.push_back(prose((std::size_t{1} << 23) + 9001)); // beyond the 8 MiB window: multi-segment frame
        for (int level : {1,2,3}) for (std::size_t n=0;n<shaped.size();++n) {
            const auto& input = shaped[n];
            const auto frame = halo::zstd::compress(input,{.level=level,.checksum=n%2 == 0});
            check(frame.size() <= halo::zstd::compress_bound(input.size()));
            check(halo::zstd::frame_content_size(frame) == input.size());
            check(halo::zstd::frame_compressed_size(frame) == frame.size());
            check(halo::zstd::decompress(frame) == input);
            if (input.size() < 70000) check(halo::zstd::compress(input,{.level=level,.checksum=n%2 == 0}) == frame);
            if (input.size() >= 4 && input.size() < 70000) {
                Bytes dictionary(shaped.back().begin()+n,shaped.back().begin()+n+3000);
                dictionary.insert(dictionary.end(),input.begin(),input.begin()+input.size()/2);
                const auto delta = halo::zstd::compress(input,{.level=level,.dictionary=dictionary,.raw_prefix=true});
                check(halo::zstd::decompress(delta,{.dictionary=dictionary,.raw_prefix=true}) == input);
            }
        }
        std::vector<Bytes> seeds{halo::zstd::compress(inputs[4],{.checksum=true})};
        for (int level : {1,2,3}) {
            seeds.push_back(halo::zstd::compress(inputs[4],{.level=level,.checksum=true}));
            seeds.push_back(halo::zstd::compress(Bytes(mixed.begin(),mixed.begin()+65537),{.level=level}));
        }
        auto broken_checksum = seeds.front();
        broken_checksum.back() ^= 1;
        reject(broken_checksum,{},"checksum mismatch");
        if (argc == 2) {
            std::vector<std::filesystem::path> paths;
            for (const auto& entry : std::filesystem::directory_iterator(argv[1]))
                if (entry.is_regular_file() && entry.path().extension() == ".zst") paths.push_back(entry.path());
            std::sort(paths.begin(), paths.end());
            for (const auto& path : paths) seeds.push_back(read(path.string()));
        }
        for (unsigned trial=0;trial<5000;++trial) {
            const auto& seed = seeds[trial % seeds.size()];
            auto mutated=seed;
            switch (trial%3) {
            case 0: mutated.resize(rng()%(seed.size()+1)); break;
            case 1: for (unsigned j=0;j<1+trial%8;++j) mutated[rng()%mutated.size()] ^= 1u << (rng()%8); break;
            case 2: mutated.insert(mutated.begin()+rng()%mutated.size(),static_cast<std::uint8_t>(rng())); break;
            }
            try { auto decoded=halo::zstd::decompress(mutated,{.max_output=1024*1024,.max_window=1024*1024}); check(decoded.size()<=1024*1024); }
            catch (const std::runtime_error&) {}
        }
        std::cout << "native round trips, XXH64 vectors, and 5000 bounded mutations passed\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
