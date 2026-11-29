// Test-only translation unit: access private primitives without production APIs.
#include "../../native/halo_crypto.cpp"
#include <chrono>
#include <iostream>
#include <random>
#if __has_include(<valgrind/memcheck.h>)
#include <valgrind/memcheck.h>
#define SECRET(x) VALGRIND_MAKE_MEM_UNDEFINED((x).data(),(x).size()*sizeof((x)[0]))
#define PUBLIC(x) VALGRIND_MAKE_MEM_DEFINED((x).data(),(x).size()*sizeof((x)[0]))
#endif
using namespace halo::crypto;
extern "C" {
int probe_gcm(const unsigned char* key,const unsigned char* nonce,const unsigned char* aad,std::size_t an,const unsigned char* msg,std::size_t n,unsigned char* output) {
    try { auto out=aes256_gcm_encrypt({key,32},{msg,n},{aad,an},{nonce,12});std::copy(out.begin(),out.end(),output);auto plain=aes256_gcm_decrypt({key,32},out,{aad,an},{nonce,12});return std::equal(plain.begin(),plain.end(),msg,msg+n)?0:1; } catch(...) { return 2; }
}
int probe_gcm_reject(const unsigned char* key,const unsigned char* nonce,const unsigned char* aad,std::size_t an,const unsigned char* cipher,std::size_t n) {
    try { (void)aes256_gcm_decrypt({key,32},{cipher,n},{aad,an},{nonce,12});return 1; } catch(...) { return 0; }
}
int probe_ed(const unsigned char* seed,const unsigned char* msg,std::size_t n,unsigned char* pub,unsigned char* sig) {
    Ed25519Key key;std::copy_n(seed,32,key.begin());auto p=ed25519_public_key(key);auto s=ed25519_sign(key,{msg,n});std::copy(p.begin(),p.end(),pub);std::copy(s.begin(),s.end(),sig);return ed25519_verify(p,s,{msg,n})?0:1;
}
int probe_ed_verify(const unsigned char* pub,const unsigned char* msg,std::size_t n,const unsigned char* sig) {
    Ed25519Key key;std::copy_n(pub,32,key.begin());return ed25519_verify(key,{sig,64},{msg,n})?1:0;
}
}
namespace {
using Compressor=void(*)(std::array<std::uint32_t,8>&,const std::uint8_t*,std::size_t);
Digest256 scalar_hash(std::span<const std::uint8_t> bytes,Compressor compress=nullptr) {
    std::array<std::uint32_t,8> state{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto n=bytes.size(),pos=n/64*64;
    if(compress)compress(state,bytes.data(),n/64);
    else for(std::size_t i=0;i<pos;i+=64)sha256_scalar_block(state,bytes.data()+i);
    std::array<std::uint8_t,128> tail{};auto used=n-pos;if(used)std::copy_n(bytes.data()+pos,used,tail.begin());tail[used]=128;auto end=used<56?64:128;store_be(tail.data()+end-8,std::uint64_t(n)*8);
    if(compress)compress(state,tail.data(),end/64);
    else for(int i=0;i<end;i+=64)sha256_scalar_block(state,tail.data()+i);
    Digest256 out;for(unsigned i=0;i<8;++i)store_be(out.data()+4*i,state[i]);return out;
}
void hash_tests() {
    std::mt19937_64 rng(0x5a256);Bytes input(65536);
    for(unsigned test=0;test<10000;++test) {
        const auto n=test<256?test:rng()%input.size();for(std::size_t i=0;i<n;++i)input[i]=std::uint8_t(rng());auto bytes=std::span(input).first(n);auto expected=scalar_hash(bytes);
        if(sha256(bytes)!=expected)throw std::runtime_error("SHA-256 scalar differential");
#if defined(HALO_X86_SHA256)
        if(sha256_has_avx2() && scalar_hash(bytes,sha256_avx2_blocks)!=expected)throw std::runtime_error("SHA-256 AVX2 differential");
        if(sha256_has_sha() && scalar_hash(bytes,sha256_sha_blocks)!=expected)throw std::runtime_error("SHA-256 SHA-NI differential");
#endif
        Sha256 streaming;for(std::size_t pos=0;pos<n;) {auto take=std::min(std::size_t(rng()%131+1),n-pos);streaming.update(input.data()+pos,take);pos+=take;}
        if(streaming.finish()!=expected)throw std::runtime_error("SHA-256 streaming scalar differential");
    }
#if defined(HALO_X86_SHA256)
    std::cout<<"SHA-NI available="<<sha256_has_sha()<<" AVX2 available="<<sha256_has_avx2()<<'\n';
#endif
    std::cout<<"SHA-256 10000 random lengths: scalar/dispatched/streaming identical\n";
}
void benchmark() {
    unsigned sink=0;
    for(std::size_t size:{std::size_t(16384),std::size_t(1000000)}) {
        Bytes data(size,'a');const auto iterations=512000000/size;
        for(bool scalar:{true,false}) {
            auto start=std::chrono::steady_clock::now();for(std::size_t i=0;i<iterations;++i) {auto h=scalar?scalar_hash(data):sha256(data);sink^=h[i%32];}
            auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout<<(scalar?"scalar":"dispatch")<<" bytes="<<size<<" SHA256_MB_per_s "<<(iterations*size/1000000.0)/seconds<<'\n';
        }
    }
    auto start=std::chrono::steady_clock::now();Bytes salt{'s','a','l','t'},key;
    for(unsigned i=0;i<5;++i)key=pbkdf2_sha256("password",salt,200000,32);
    std::cout<<"HALO PBKDF2_200000_ms "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/5<<" key ";
    constexpr char hex[]="0123456789abcdef";for(auto b:key)std::cout<<hex[b>>4]<<hex[b&15];std::cout<<" sink "<<sink<<'\n';
}
void constant_time(bool negative_control=false) {
#ifdef SECRET
    if(negative_control) {
        // Deliberate test-only leak: Memcheck must reject this control.
        std::array<std::uint8_t,1> secret{};SECRET(secret);
        if(secret[0])std::cerr<<"negative-control secret branch\n";
        PUBLIC(secret);return;
    }
    // Initialize public constants before tainting. Mark every secret input,
    // including plaintext and the GHASH accumulator; release outputs only.
    Ed25519Key seed{};auto warm=ed25519_sign(seed,{});(void)warm;
    for(unsigned trial=0;trial<8;++trial) {
        std::array<std::uint8_t,32> key{};Block input{},hash_key{};for(auto& b:key)b=trial*31;for(auto& b:input)b=trial*17;for(auto& b:hash_key)b=trial*23;
        SECRET(key);SECRET(input);SECRET(hash_key);
        Aes256 aes(key);auto encrypted=aes.encrypt(input);auto product=multiply128(input,hash_key);PUBLIC(encrypted);PUBLIC(product);PUBLIC(key);PUBLIC(input);PUBLIC(hash_key);
        seed.fill(trial*29);SECRET(seed);auto pub=ed25519_public_key(seed);auto signature=ed25519_sign(seed,{});PUBLIC(pub);PUBLIC(signature);PUBLIC(seed);
        Block a{},b{};b[trial%16]=trial;SECRET(a);SECRET(b);bool result=equal(a,b);VALGRIND_MAKE_MEM_DEFINED(&result,sizeof(result));PUBLIC(a);PUBLIC(b);
        // Prevent the compiler deleting the comparison before Memcheck sees it.
        static volatile bool comparison;comparison=result;(void)comparison;
    }
    std::cout<<"ctgrind: AES256 schedule/encrypt, GHASH, Ed25519 public/sign, equal (8 trials)\n";
#else
    (void)negative_control;
    throw std::runtime_error("rebuild crypto_probe with valgrind public headers to run --ct");
#endif
}
}
int main(int argc,char** argv) {
    try {std::string_view mode=argc>1?argv[1]:"--sha";if(mode=="--ct"||mode=="--ct-negative")constant_time(mode=="--ct-negative");else if(mode=="--bench")benchmark();else if(mode=="--sha")hash_tests();else throw std::runtime_error("unknown probe mode");}
    catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
