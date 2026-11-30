#include "halo_crypto.hpp"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__APPLE__)
#include <cstdlib>
#else
#include <sys/random.h>
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <wmmintrin.h>
#define HALO_X86_SHA256 1
#define HALO_X86_AES_GCM 1
#endif

namespace halo::crypto {
namespace {
constexpr std::uint32_t k256[]{
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
constexpr std::uint64_t k512[]{
0x428a2f98d728ae22ULL,0x7137449123ef65cdULL,0xb5c0fbcfec4d3b2fULL,0xe9b5dba58189dbbcULL,
0x3956c25bf348b538ULL,0x59f111f1b605d019ULL,0x923f82a4af194f9bULL,0xab1c5ed5da6d8118ULL,
0xd807aa98a3030242ULL,0x12835b0145706fbeULL,0x243185be4ee4b28cULL,0x550c7dc3d5ffb4e2ULL,
0x72be5d74f27b896fULL,0x80deb1fe3b1696b1ULL,0x9bdc06a725c71235ULL,0xc19bf174cf692694ULL,
0xe49b69c19ef14ad2ULL,0xefbe4786384f25e3ULL,0x0fc19dc68b8cd5b5ULL,0x240ca1cc77ac9c65ULL,
0x2de92c6f592b0275ULL,0x4a7484aa6ea6e483ULL,0x5cb0a9dcbd41fbd4ULL,0x76f988da831153b5ULL,
0x983e5152ee66dfabULL,0xa831c66d2db43210ULL,0xb00327c898fb213fULL,0xbf597fc7beef0ee4ULL,
0xc6e00bf33da88fc2ULL,0xd5a79147930aa725ULL,0x06ca6351e003826fULL,0x142929670a0e6e70ULL,
0x27b70a8546d22ffcULL,0x2e1b21385c26c926ULL,0x4d2c6dfc5ac42aedULL,0x53380d139d95b3dfULL,
0x650a73548baf63deULL,0x766a0abb3c77b2a8ULL,0x81c2c92e47edaee6ULL,0x92722c851482353bULL,
0xa2bfe8a14cf10364ULL,0xa81a664bbc423001ULL,0xc24b8b70d0f89791ULL,0xc76c51a30654be30ULL,
0xd192e819d6ef5218ULL,0xd69906245565a910ULL,0xf40e35855771202aULL,0x106aa07032bbd1b8ULL,
0x19a4c116b8d2d0c8ULL,0x1e376c085141ab53ULL,0x2748774cdf8eeb99ULL,0x34b0bcb5e19b48a8ULL,
0x391c0cb3c5c95a63ULL,0x4ed8aa4ae3418acbULL,0x5b9cca4f7763e373ULL,0x682e6ff3d6b2b8a3ULL,
0x748f82ee5defb2fcULL,0x78a5636f43172f60ULL,0x84c87814a1f0ab72ULL,0x8cc702081a6439ecULL,
0x90befffa23631e28ULL,0xa4506cebde82bde9ULL,0xbef9a3f7b2c67915ULL,0xc67178f2e372532bULL,
0xca273eceea26619cULL,0xd186b8c721c0c207ULL,0xeada7dd6cde0eb1eULL,0xf57d4f7fee6ed178ULL,
0x06f067aa72176fbaULL,0x0a637dc5a2c898a6ULL,0x113f9804bef90daeULL,0x1b710b35131c471bULL,
0x28db77f523047d84ULL,0x32caab7b40c72493ULL,0x3c9ebe0a15c9bebcULL,0x431d67c49c100d4cULL,
0x4cc5d4becb3e42b6ULL,0x597f299cfc657e2aULL,0x5fcb6fab3ad6faecULL,0x6c44198c4a475817ULL};
template<class T> T load_be(const std::uint8_t* p) { T v=0; for (unsigned i=0;i<sizeof(T);++i) v=(v<<8)|p[i]; return v; }
template<class T> void store_be(std::uint8_t* p,T v) { for(unsigned i=0;i<sizeof(T);++i) p[sizeof(T)-1-i]=static_cast<std::uint8_t>(v>>(8*i)); }
bool equal(std::span<const std::uint8_t> a,std::span<const std::uint8_t> b) { if(a.size()!=b.size()) return false; unsigned d=0; for(std::size_t i=0;i<a.size();++i) d|=a[i]^b[i]; return d==0; }
void sha256_scalar_block(std::array<std::uint32_t,8>& state_,const std::uint8_t* p) {
    std::uint32_t w[64]; for(int i=0;i<16;++i) w[i]=load_be<std::uint32_t>(p+4*i);
    for(int i=16;i<64;++i) { auto x=w[i-15],y=w[i-2]; w[i]=w[i-16]+(std::rotr(x,7)^std::rotr(x,18)^(x>>3))+w[i-7]+(std::rotr(y,17)^std::rotr(y,19)^(y>>10)); }
    auto [a,b,c,d,e,f,g,h]=state_;
    for(int i=0;i<64;++i) { auto t=h+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k256[i]+w[i]; auto u=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c)); h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u; }
    state_[0]+=a;state_[1]+=b;state_[2]+=c;state_[3]+=d;state_[4]+=e;state_[5]+=f;state_[6]+=g;state_[7]+=h;
}
#if defined(HALO_X86_SHA256)
// SHA256RNDS2 uses ABEF/CDGH lane order rather than the serialized state.
// Keep the four rolling message vectors in registers; all indices are public.
__attribute__((target("sha,sse4.1")))
void sha256_sha_blocks(std::array<std::uint32_t,8>& state,const std::uint8_t* p,std::size_t count) {
    auto abcd=_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data()));
    auto efgh=_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data()+4));
    auto t=_mm_shuffle_epi32(abcd,0xb1);
    efgh=_mm_shuffle_epi32(efgh,0x1b);
    auto abef=_mm_alignr_epi8(t,efgh,8);
    auto cdgh=_mm_blend_epi16(efgh,t,0xf0);
    const auto reverse=_mm_set_epi8(12,13,14,15,8,9,10,11,4,5,6,7,0,1,2,3);
    for(std::size_t block=0;block<count;++block,p+=64) {
        const auto saved_abef=abef,saved_cdgh=cdgh;
        __m128i message[4];
        for(unsigned i=0;i<4;++i)
            message[i]=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16*i)),reverse);
        for(unsigned i=0;i<16;++i) {
            const unsigned j=i&3;
            if(i>=4) {
                message[j]=_mm_sha256msg1_epu32(message[j],message[(j+1)&3]);
                message[j]=_mm_add_epi32(message[j],_mm_alignr_epi8(message[(j+3)&3],message[(j+2)&3],4));
                message[j]=_mm_sha256msg2_epu32(message[j],message[(j+3)&3]);
            }
            auto wk=_mm_add_epi32(message[j],_mm_loadu_si128(reinterpret_cast<const __m128i*>(k256+4*i)));
            cdgh=_mm_sha256rnds2_epu32(cdgh,abef,wk);
            wk=_mm_shuffle_epi32(wk,0x0e);
            abef=_mm_sha256rnds2_epu32(abef,cdgh,wk);
        }
        abef=_mm_add_epi32(abef,saved_abef);
        cdgh=_mm_add_epi32(cdgh,saved_cdgh);
    }
    t=_mm_shuffle_epi32(abef,0x1b);
    cdgh=_mm_shuffle_epi32(cdgh,0xb1);
    abcd=_mm_blend_epi16(t,cdgh,0xf0);
    efgh=_mm_alignr_epi8(cdgh,t,8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()),abcd);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()+4),efgh);
}
bool sha256_has_sha() {
    static const bool supported=__builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    return supported;
}
bool sha256_has_avx2() {
    static const bool supported=__builtin_cpu_supports("avx2");
    return supported;
}
// Expand eight consecutive messages in parallel, then compress in their
// original order (the chaining state is necessarily serial). Stack-only.
__attribute__((target("avx2")))
void sha256_avx2_blocks(std::array<std::uint32_t,8>& state,const std::uint8_t* p,std::size_t count) {
    const auto offsets=_mm256_setr_epi32(0,16,32,48,64,80,96,112);
    const auto reverse=_mm256_setr_epi8(3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12,3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12);
    alignas(32) std::uint32_t w[64][8];
    for(;count>=8;count-=8,p+=512) {
        for(unsigned i=0;i<16;++i) {
            auto v=_mm256_i32gather_epi32(reinterpret_cast<const int*>(p+4*i),offsets,4);
            _mm256_store_si256(reinterpret_cast<__m256i*>(w[i]),_mm256_shuffle_epi8(v,reverse));
        }
        for(unsigned i=16;i<64;++i) {
            auto x=_mm256_load_si256(reinterpret_cast<const __m256i*>(w[i-15]));
            auto y=_mm256_load_si256(reinterpret_cast<const __m256i*>(w[i-2]));
            auto sx=_mm256_xor_si256(_mm256_xor_si256(_mm256_or_si256(_mm256_srli_epi32(x,7),_mm256_slli_epi32(x,25)),_mm256_or_si256(_mm256_srli_epi32(x,18),_mm256_slli_epi32(x,14))),_mm256_srli_epi32(x,3));
            auto sy=_mm256_xor_si256(_mm256_xor_si256(_mm256_or_si256(_mm256_srli_epi32(y,17),_mm256_slli_epi32(y,15)),_mm256_or_si256(_mm256_srli_epi32(y,19),_mm256_slli_epi32(y,13))),_mm256_srli_epi32(y,10));
            auto v=_mm256_add_epi32(_mm256_add_epi32(sx,sy),_mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(w[i-16])),_mm256_load_si256(reinterpret_cast<const __m256i*>(w[i-7]))));
            _mm256_store_si256(reinterpret_cast<__m256i*>(w[i]),v);
        }
        for(unsigned i=0;i<64;++i)
            _mm256_store_si256(reinterpret_cast<__m256i*>(w[i]),_mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(w[i])),_mm256_set1_epi32(k256[i])));
        for(unsigned lane=0;lane<8;++lane) {
            auto [a,b,c,d,e,f,g,h]=state;
            auto round=[](std::uint32_t a,std::uint32_t b,std::uint32_t c,std::uint32_t& d,std::uint32_t e,std::uint32_t f,std::uint32_t g,std::uint32_t& h,std::uint32_t wk) {
                h+=(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+(g^(e&(f^g)))+wk;
                d+=h;
                h+=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)|(c&(a|b)));
            };
            for(unsigned i=0;i<64;i+=8) {
                round(a,b,c,d,e,f,g,h,w[i][lane]);
                round(h,a,b,c,d,e,f,g,w[i+1][lane]);
                round(g,h,a,b,c,d,e,f,w[i+2][lane]);
                round(f,g,h,a,b,c,d,e,w[i+3][lane]);
                round(e,f,g,h,a,b,c,d,w[i+4][lane]);
                round(d,e,f,g,h,a,b,c,w[i+5][lane]);
                round(c,d,e,f,g,h,a,b,w[i+6][lane]);
                round(b,c,d,e,f,g,h,a,w[i+7][lane]);
            }
            state[0]+=a;state[1]+=b;state[2]+=c;state[3]+=d;state[4]+=e;state[5]+=f;state[6]+=g;state[7]+=h;
        }
    }
    for(;count;--count,p+=64)sha256_scalar_block(state,p);
}
#endif
void sha256_blocks(std::array<std::uint32_t,8>& state,const std::uint8_t* p,std::size_t count) {
#if defined(HALO_X86_SHA256) && !defined(HALO_CRYPTO_SCALAR_SHA256)
    if(sha256_has_sha()) { sha256_sha_blocks(state,p,count);return; }
    if(count>=8 && sha256_has_avx2()) { sha256_avx2_blocks(state,p,count);return; }
#endif
    for(std::size_t i=0;i<count;++i,p+=64)sha256_scalar_block(state,p);
}
}
void Sha256::block(const std::uint8_t* p) { sha256_blocks(state_,p,1); }
void Sha512::block(const std::uint8_t* p) {
    std::uint64_t w[80]; for(int i=0;i<16;++i) w[i]=load_be<std::uint64_t>(p+8*i);
    for(int i=16;i<80;++i) { auto x=w[i-15],y=w[i-2]; w[i]=w[i-16]+(std::rotr(x,1)^std::rotr(x,8)^(x>>7))+w[i-7]+(std::rotr(y,19)^std::rotr(y,61)^(y>>6)); }
    auto [a,b,c,d,e,f,g,h]=state_;
    for(int i=0;i<80;++i) { auto t=h+(std::rotr(e,14)^std::rotr(e,18)^std::rotr(e,41))+((e&f)^(~e&g))+k512[i]+w[i]; auto u=(std::rotr(a,28)^std::rotr(a,34)^std::rotr(a,39))+((a&b)^(a&c)^(b&c)); h=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u; }
    state_[0]+=a;state_[1]+=b;state_[2]+=c;state_[3]+=d;state_[4]+=e;state_[5]+=f;state_[6]+=g;state_[7]+=h;
}
void Sha256::update(const void* data,std::size_t n) {
    if (n == 0) return;
    auto p=static_cast<const std::uint8_t*>(data); auto used=std::size_t(size_%64); size_+=n;
    if(used) { auto take=std::min(n,64-used); if(take) std::memcpy(buffer_.data()+used,p,take); p+=take;n-=take;used+=take;if(used==64) block(buffer_.data()); }
    if(n>=64) { auto count=n/64;sha256_blocks(state_,p,count);p+=count*64;n%=64; } if(n) std::memcpy(buffer_.data(),p,n);
}
void Sha512::update(const void* data,std::size_t n) {
    if (n == 0) return;
    auto p=static_cast<const std::uint8_t*>(data); auto used=std::size_t(size_%128); size_+=n;
    if(used) { auto take=std::min(n,128-used);if(take) std::memcpy(buffer_.data()+used,p,take);p+=take;n-=take;used+=take;if(used==128) block(buffer_.data()); }
    while(n>=128) { block(p);p+=128;n-=128; } if(n) std::memcpy(buffer_.data(),p,n);
}
Digest256 Sha256::finish() { auto used=std::size_t(size_%64);buffer_[used++]=128;if(used>56) { std::fill(buffer_.begin()+used,buffer_.end(),0);block(buffer_.data());used=0; } std::fill(buffer_.begin()+used,buffer_.begin()+56,0);store_be(buffer_.data()+56,size_*8);block(buffer_.data());Digest256 out;for(int i=0;i<8;++i) store_be(out.data()+4*i,state_[i]);return out; }
Digest512 Sha512::finish() { auto used=std::size_t(size_%128);buffer_[used++]=128;if(used>112) { std::fill(buffer_.begin()+used,buffer_.end(),0);block(buffer_.data());used=0; }std::fill(buffer_.begin()+used,buffer_.begin()+112,0);store_be(buffer_.data()+112,size_>>61);store_be(buffer_.data()+120,size_*8);block(buffer_.data());Digest512 out;for(int i=0;i<8;++i) store_be(out.data()+8*i,state_[i]);return out; }
Digest256 sha256(std::span<const std::uint8_t> x) { Sha256 h;h.update(x.data(),x.size());return h.finish(); }
Digest512 sha512(std::span<const std::uint8_t> x) { Sha512 h;h.update(x.data(),x.size());return h.finish(); }
namespace {
struct Hmac {
    Sha256 inner,outer;
    explicit Hmac(std::span<const std::uint8_t> key) { std::array<std::uint8_t,64> pad{}; if(key.size()>64) { auto h=sha256(key);std::copy(h.begin(),h.end(),pad.begin()); } else std::copy(key.begin(),key.end(),pad.begin());for(auto& b:pad)b^=0x36;inner.update(pad.data(),pad.size());for(auto& b:pad)b^=0x36^0x5c;outer.update(pad.data(),pad.size()); }
    Digest256 digest(std::span<const std::uint8_t> x) const { auto i=inner,o=outer;i.update(x.data(),x.size());auto h=i.finish();o.update(h.data(),h.size());return o.finish(); }
};
}
Digest256 hmac_sha256(std::span<const std::uint8_t> k,std::span<const std::uint8_t> m) { return Hmac(k).digest(m); }
Bytes pbkdf2_sha256(std::string_view password,std::span<const std::uint8_t> salt,std::uint32_t iterations,std::size_t bytes) {
    if(!iterations || bytes>std::uint64_t(0xffffffff)*32) throw std::runtime_error("invalid PBKDF2 parameters");
    Hmac h({reinterpret_cast<const std::uint8_t*>(password.data()),password.size()});Bytes input(salt.begin(),salt.end());input.resize(salt.size()+4);Bytes out(bytes);
    for(std::size_t pos=0;pos<bytes;pos+=32) { store_be(input.data()+salt.size(),std::uint32_t(pos/32+1));auto u=h.digest(input),t=u;for(std::uint32_t i=1;i<iterations;++i) { u=h.digest(u);for(unsigned j=0;j<32;++j)t[j]^=u[j]; }std::copy_n(t.begin(),std::min(std::size_t(32),bytes-pos),out.begin()+pos); }return out;
}
#if defined(__APPLE__)
void random_fill(std::span<std::uint8_t> out) { if (!out.empty()) arc4random_buf(out.data(), out.size()); }
#else
void random_fill(std::span<std::uint8_t> out) { while(!out.empty()) { auto n=getrandom(out.data(),out.size(),0);if(n<0) { if(errno==EINTR) continue;throw std::runtime_error("getrandom failed"); } if(!n) throw std::runtime_error("getrandom made no progress");out=out.subspan(static_cast<std::size_t>(n)); } }
#endif
std::string base64_encode(std::span<const std::uint8_t> x) { constexpr char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";std::string out;out.reserve((x.size()+2)/3*4);for(std::size_t i=0;i<x.size();i+=3) { unsigned n=unsigned(x[i])<<16;if(i+1<x.size())n|=unsigned(x[i+1])<<8;if(i+2<x.size())n|=x[i+2];out+=alphabet[n>>18];out+=alphabet[(n>>12)&63];out+=i+1<x.size()?alphabet[(n>>6)&63]:'=';out+=i+2<x.size()?alphabet[n&63]:'='; }return out; }
Bytes base64_decode(std::string_view text) { Bytes out;unsigned acc=0,bits=0;bool padded=false;for(char c:text) { if(c=='\n'||c=='\r'||c==' '||c=='\t') continue;if(c=='=') { padded=true;continue; }unsigned v;if(c>='A'&&c<='Z')v=c-'A';else if(c>='a'&&c<='z')v=c-'a'+26;else if(c>='0'&&c<='9')v=c-'0'+52;else if(c=='+')v=62;else if(c=='/')v=63;else throw std::runtime_error("invalid base64");if(padded)throw std::runtime_error("invalid base64 padding");acc=(acc<<6)|v;bits+=6;if(bits>=8) { bits-=8;out.push_back(static_cast<std::uint8_t>(acc>>bits)); } }if(bits==6 || (bits && (acc&((1U<<bits)-1))))throw std::runtime_error("invalid base64 tail");return out; }
}

namespace halo::crypto {
namespace {
// FIPS 197 arithmetic S-box. Every multiplication executes eight steps;
// neither the key schedule nor encryption indexes memory with a secret.
std::uint8_t gf8(std::uint8_t a,std::uint8_t b) {
    unsigned x=a,y=b,r=0;
    for(unsigned i=0;i<8;++i) { r^=x&(0U-(y&1));x=((x<<1)^ (0x11bU&(0U-(x>>7))))&255;y>>=1; }
    return static_cast<std::uint8_t>(r);
}
std::uint8_t sbox(std::uint8_t x) {
    auto x2=gf8(x,x),x4=gf8(x2,x2),x8=gf8(x4,x4),x16=gf8(x8,x8);
    auto x32=gf8(x16,x16),x64=gf8(x32,x32),x128=gf8(x64,x64);
    auto y=gf8(gf8(gf8(x2,x4),gf8(x8,x16)),gf8(x32,gf8(x64,x128)));
    auto rot=[&](unsigned n) { return ((unsigned(y)<<n)|(unsigned(y)>>(8-n)))&255; };
    return static_cast<std::uint8_t>(y^rot(1)^rot(2)^rot(3)^rot(4)^0x63);
}
struct Aes256 {
    std::array<std::uint8_t,240> schedule{};
    explicit Aes256(std::span<const std::uint8_t> key) {
        if(key.size()!=32) throw std::runtime_error("AES-256 key must be 32 bytes");
        std::copy(key.begin(),key.end(),schedule.begin());std::uint8_t rc=1;
        for(unsigned i=32;i<240;i+=4) {
            std::array<std::uint8_t,4> t;
            std::copy_n(schedule.begin()+i-4,4,t.begin());
            if(i%32==0) { auto a=t[0];t[0]=sbox(t[1])^rc;t[1]=sbox(t[2]);t[2]=sbox(t[3]);t[3]=sbox(a);rc=gf8(rc,2); }
            else if(i%32==16) for(auto& b:t)b=sbox(b);
            for(unsigned j=0;j<4;++j)schedule[i+j]=schedule[i-32+j]^t[j];
        }
    }
    std::array<std::uint8_t,16> encrypt(std::array<std::uint8_t,16> s) const {
        for(unsigned i=0;i<16;++i)s[i]^=schedule[i];
        for(unsigned round=1;round<=14;++round) {
            std::array<std::uint8_t,16> t;
            for(unsigned r=0;r<4;++r)for(unsigned c=0;c<4;++c)t[4*c+r]=sbox(s[4*((c+r)%4)+r]);
            if(round!=14) for(unsigned c=0;c<4;++c) {
                auto p=t.data()+4*c;auto a=p[0],b=p[1],d=p[2],e=p[3];auto all=a^b^d^e;
                p[0]^=all^gf8(a^b,2);p[1]^=all^gf8(b^d,2);p[2]^=all^gf8(d^e,2);p[3]^=all^gf8(e^a,2);
            }
            for(unsigned i=0;i<16;++i)s[i]=t[i]^schedule[16*round+i];
        }
        return s;
    }
};
using Block=std::array<std::uint8_t,16>;
Block multiply128(const Block& x,Block v) {
    Block z{};
    for(unsigned i=0;i<128;++i) {
        unsigned mask=0U-((x[i/8]>>(7-i%8))&1);
        for(unsigned j=0;j<16;++j)z[j]^=v[j]&mask;
        auto low=v[15]&1;
        for(unsigned j=15;j>0;--j)v[j]=(v[j]>>1)|(v[j-1]<<7);
        v[0]=(v[0]>>1)^(0xe1&(0U-low));
    }
    return z;
}
void ghash_update(Block& y,const Block& h,std::span<const std::uint8_t> x) {
    for(std::size_t pos=0;pos<x.size();pos+=16) {
        for(std::size_t j=0;j<std::min(std::size_t(16),x.size()-pos);++j)y[j]^=x[pos+j];
        y=multiply128(y,h);
    }
}
Block gcm_tag(const Aes256& aes,const Block& j0,std::span<const std::uint8_t> aad,std::span<const std::uint8_t> ciphertext) {
    Block y{},zero{},lengths{};auto h=aes.encrypt(zero);
    ghash_update(y,h,aad);ghash_update(y,h,ciphertext);
    store_be(lengths.data(),std::uint64_t(aad.size())*8);store_be(lengths.data()+8,std::uint64_t(ciphertext.size())*8);
    for(unsigned j=0;j<16;++j)y[j]^=lengths[j];
    y=multiply128(y,h);auto mask=aes.encrypt(j0);for(unsigned j=0;j<16;++j)y[j]^=mask[j];return y;
}
Block initial_counter(std::span<const std::uint8_t> nonce,std::size_t n) {
    if(nonce.size()!=12) throw std::runtime_error("AES-GCM nonce must be 12 bytes");
    if(n>std::uint64_t(0xfffffffe)*16)throw std::runtime_error("AES-GCM message too large");
    Block j{};std::copy(nonce.begin(),nonce.end(),j.begin());j[15]=1;return j;
}
Bytes gcm_ctr(const Aes256& aes,Block counter,std::span<const std::uint8_t> x) {
    Bytes out(x.size());for(std::size_t pos=0;pos<x.size();pos+=16) {
        store_be(counter.data()+12,load_be<std::uint32_t>(counter.data()+12)+1);
        auto stream=aes.encrypt(counter);for(std::size_t j=0;j<std::min(std::size_t(16),x.size()-pos);++j)out[pos+j]=x[pos+j]^stream[j];
    }return out;
}
#if defined(HALO_X86_AES_GCM)
bool aes_gcm_has_hw() {
    static const bool supported =
        __builtin_cpu_supports("aes") &&
        __builtin_cpu_supports("pclmul") &&
        __builtin_cpu_supports("sse4.1") &&
        __builtin_cpu_supports("ssse3");
    return supported;
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
inline __m128i aes256_expand_step1(__m128i temp1, __m128i temp2) {
    temp2 = _mm_shuffle_epi32(temp2, 0xff);
    __m128i temp4 = _mm_slli_si128(temp1, 0x4);
    temp1 = _mm_xor_si128(temp1, temp4);
    temp4 = _mm_slli_si128(temp4, 0x4);
    temp1 = _mm_xor_si128(temp1, temp4);
    temp4 = _mm_slli_si128(temp4, 0x4);
    temp1 = _mm_xor_si128(temp1, temp4);
    return _mm_xor_si128(temp1, temp2);
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
inline __m128i aes256_expand_step2(__m128i temp1, __m128i temp3) {
    __m128i temp4 = _mm_aeskeygenassist_si128(temp1, 0x0);
    __m128i temp2 = _mm_shuffle_epi32(temp4, 0xaa);
    temp4 = _mm_slli_si128(temp3, 0x4);
    temp3 = _mm_xor_si128(temp3, temp4);
    temp4 = _mm_slli_si128(temp4, 0x4);
    temp3 = _mm_xor_si128(temp3, temp4);
    temp4 = _mm_slli_si128(temp4, 0x4);
    temp3 = _mm_xor_si128(temp3, temp4);
    return _mm_xor_si128(temp3, temp2);
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
void aes256_expand_hw(std::span<const std::uint8_t> key, __m128i rk[15]) {
    __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data()));
    __m128i t3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data() + 16));
    rk[0] = t1; rk[1] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x01)); rk[2] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[3] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x02)); rk[4] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[5] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x04)); rk[6] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[7] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x08)); rk[8] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[9] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x10)); rk[10] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[11] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x20)); rk[12] = t1;
    t3 = aes256_expand_step2(t1, t3); rk[13] = t3;
    t1 = aes256_expand_step1(t1, _mm_aeskeygenassist_si128(t3, 0x40)); rk[14] = t1;
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
inline __m128i aes256_enc_block_hw(const __m128i rk[15], __m128i x) {
    x = _mm_xor_si128(x, rk[0]);
    for (int r = 1; r < 14; ++r) x = _mm_aesenc_si128(x, rk[r]);
    return _mm_aesenclast_si128(x, rk[14]);
}
// Intel GCM Whitepaper Rev 2.02 Algorithm 5 (reflected GF(2^128) multiply).
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
inline __m128i ghash_mul_hw(__m128i a, __m128i b) {
    __m128i tmp3 = _mm_clmulepi64_si128(a, b, 0x00);
    __m128i tmp4 = _mm_clmulepi64_si128(a, b, 0x10);
    __m128i tmp5 = _mm_clmulepi64_si128(a, b, 0x01);
    __m128i tmp6 = _mm_clmulepi64_si128(a, b, 0x11);
    tmp4 = _mm_xor_si128(tmp4, tmp5);
    tmp5 = _mm_slli_si128(tmp4, 8);
    tmp4 = _mm_srli_si128(tmp4, 8);
    tmp3 = _mm_xor_si128(tmp3, tmp5);
    tmp6 = _mm_xor_si128(tmp6, tmp4);
    __m128i tmp7 = _mm_srli_epi32(tmp3, 31);
    __m128i tmp8 = _mm_srli_epi32(tmp6, 31);
    tmp3 = _mm_slli_epi32(tmp3, 1);
    tmp6 = _mm_slli_epi32(tmp6, 1);
    __m128i tmp9 = _mm_srli_si128(tmp7, 12);
    tmp8 = _mm_slli_si128(tmp8, 4);
    tmp7 = _mm_slli_si128(tmp7, 4);
    tmp3 = _mm_or_si128(tmp3, tmp7);
    tmp6 = _mm_or_si128(tmp6, tmp8);
    tmp6 = _mm_or_si128(tmp6, tmp9);
    tmp7 = _mm_slli_epi32(tmp3, 31);
    tmp8 = _mm_slli_epi32(tmp3, 30);
    tmp9 = _mm_slli_epi32(tmp3, 25);
    tmp7 = _mm_xor_si128(tmp7, tmp8);
    tmp7 = _mm_xor_si128(tmp7, tmp9);
    tmp8 = _mm_srli_si128(tmp7, 4);
    tmp7 = _mm_slli_si128(tmp7, 12);
    tmp3 = _mm_xor_si128(tmp3, tmp7);
    __m128i tmp2 = _mm_srli_epi32(tmp3, 1);
    tmp4 = _mm_srli_epi32(tmp3, 2);
    tmp5 = _mm_srli_epi32(tmp3, 7);
    tmp2 = _mm_xor_si128(tmp2, tmp4);
    tmp2 = _mm_xor_si128(tmp2, tmp5);
    tmp2 = _mm_xor_si128(tmp2, tmp8);
    tmp3 = _mm_xor_si128(tmp3, tmp2);
    return _mm_xor_si128(tmp6, tmp3);
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
void ghash_update_hw(__m128i& y, __m128i h, std::span<const std::uint8_t> x, __m128i bswap) {
    std::size_t pos = 0;
    for (; pos + 16 <= x.size(); pos += 16) {
        __m128i blk = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x.data() + pos)), bswap);
        y = ghash_mul_hw(_mm_xor_si128(y, blk), h);
    }
    if (pos < x.size()) {
        alignas(16) std::uint8_t tail[16]{};
        std::memcpy(tail, x.data() + pos, x.size() - pos);
        __m128i blk = _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(tail)), bswap);
        y = ghash_mul_hw(_mm_xor_si128(y, blk), h);
    }
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
void gcm_ctr_hw(const __m128i rk[15], const Block& j0, std::span<const std::uint8_t> src, std::uint8_t* dst) {
    const __m128i bswap32 = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,15,14,13,12);
    const __m128i one = _mm_set_epi32(1, 0, 0, 0);
    __m128i ctr = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(j0.data())), bswap32);
    std::size_t pos = 0;
    for (; pos + 64 <= src.size(); pos += 64) {
        ctr = _mm_add_epi32(ctr, one); __m128i c0 = _mm_shuffle_epi8(ctr, bswap32);
        ctr = _mm_add_epi32(ctr, one); __m128i c1 = _mm_shuffle_epi8(ctr, bswap32);
        ctr = _mm_add_epi32(ctr, one); __m128i c2 = _mm_shuffle_epi8(ctr, bswap32);
        ctr = _mm_add_epi32(ctr, one); __m128i c3 = _mm_shuffle_epi8(ctr, bswap32);
        c0 = _mm_xor_si128(c0, rk[0]); c1 = _mm_xor_si128(c1, rk[0]);
        c2 = _mm_xor_si128(c2, rk[0]); c3 = _mm_xor_si128(c3, rk[0]);
        for (int r = 1; r < 14; ++r) {
            c0 = _mm_aesenc_si128(c0, rk[r]); c1 = _mm_aesenc_si128(c1, rk[r]);
            c2 = _mm_aesenc_si128(c2, rk[r]); c3 = _mm_aesenc_si128(c3, rk[r]);
        }
        c0 = _mm_aesenclast_si128(c0, rk[14]); c1 = _mm_aesenclast_si128(c1, rk[14]);
        c2 = _mm_aesenclast_si128(c2, rk[14]); c3 = _mm_aesenclast_si128(c3, rk[14]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pos),      _mm_xor_si128(c0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data() + pos))));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pos + 16), _mm_xor_si128(c1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data() + pos + 16))));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pos + 32), _mm_xor_si128(c2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data() + pos + 32))));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pos + 48), _mm_xor_si128(c3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data() + pos + 48))));
    }
    for (; pos + 16 <= src.size(); pos += 16) {
        ctr = _mm_add_epi32(ctr, one);
        __m128i s = aes256_enc_block_hw(rk, _mm_shuffle_epi8(ctr, bswap32));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + pos), _mm_xor_si128(s, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src.data() + pos))));
    }
    if (pos < src.size()) {
        ctr = _mm_add_epi32(ctr, one);
        alignas(16) std::uint8_t ks[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(ks), aes256_enc_block_hw(rk, _mm_shuffle_epi8(ctr, bswap32)));
        for (std::size_t j = 0; j < src.size() - pos; ++j) dst[pos + j] = src[pos + j] ^ ks[j];
    }
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
Block gcm_tag_hw(const __m128i rk[15], const Block& j0, std::span<const std::uint8_t> aad, std::span<const std::uint8_t> ciphertext) {
    const __m128i bswap = _mm_setr_epi8(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    __m128i h = _mm_shuffle_epi8(aes256_enc_block_hw(rk, _mm_setzero_si128()), bswap);
    __m128i y = _mm_setzero_si128();
    ghash_update_hw(y, h, aad, bswap);
    ghash_update_hw(y, h, ciphertext, bswap);
    alignas(16) std::uint8_t lengths[16];
    store_be(lengths, std::uint64_t(aad.size()) * 8);
    store_be(lengths + 8, std::uint64_t(ciphertext.size()) * 8);
    __m128i len_blk = _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(lengths)), bswap);
    y = ghash_mul_hw(_mm_xor_si128(y, len_blk), h);
    __m128i mask = aes256_enc_block_hw(rk, _mm_loadu_si128(reinterpret_cast<const __m128i*>(j0.data())));
    __m128i out_v = _mm_xor_si128(_mm_shuffle_epi8(y, bswap), mask);
    Block tag{};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(tag.data()), out_v);
    return tag;
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
Bytes aes256_gcm_encrypt_hw(std::span<const std::uint8_t> key, std::span<const std::uint8_t> payload, std::span<const std::uint8_t> aad, std::span<const std::uint8_t> nonce) {
    if (key.size() != 32) throw std::runtime_error("AES-256 key must be 32 bytes");
    auto j0 = initial_counter(nonce, payload.size());
    __m128i rk[15];
    aes256_expand_hw(key, rk);
    Bytes out(payload.size() + 16);
    gcm_ctr_hw(rk, j0, payload, out.data());
    auto tag = gcm_tag_hw(rk, j0, aad, std::span<const std::uint8_t>(out.data(), payload.size()));
    std::memcpy(out.data() + payload.size(), tag.data(), 16);
    return out;
}
__attribute__((target("aes,pclmul,sse4.1,ssse3")))
Bytes aes256_gcm_decrypt_hw(std::span<const std::uint8_t> key, std::span<const std::uint8_t> ciphertext, std::span<const std::uint8_t> aad, std::span<const std::uint8_t> nonce) {
    if (ciphertext.size() < 16) throw std::runtime_error("AES-GCM ciphertext missing tag");
    if (key.size() != 32) throw std::runtime_error("AES-256 key must be 32 bytes");
    auto body = ciphertext.first(ciphertext.size() - 16);
    auto j0 = initial_counter(nonce, body.size());
    __m128i rk[15];
    aes256_expand_hw(key, rk);
    auto tag = gcm_tag_hw(rk, j0, aad, body);
    if (!equal(tag, ciphertext.last(16))) throw std::runtime_error("AES-GCM authentication failed");
    Bytes out(body.size());
    gcm_ctr_hw(rk, j0, body, out.data());
    return out;
}
#endif
}
Bytes aes256_gcm_encrypt(std::span<const std::uint8_t> key,std::span<const std::uint8_t> payload,std::span<const std::uint8_t> aad,std::span<const std::uint8_t> nonce) {
#if defined(HALO_X86_AES_GCM) && !defined(HALO_CRYPTO_SCALAR_AES)
    if (aes_gcm_has_hw()) return aes256_gcm_encrypt_hw(key, payload, aad, nonce);
#endif
    Aes256 aes(key);auto j0=initial_counter(nonce,payload.size());auto out=gcm_ctr(aes,j0,payload);auto tag=gcm_tag(aes,j0,aad,out);out.insert(out.end(),tag.begin(),tag.end());return out;
}
Bytes aes256_gcm_decrypt(std::span<const std::uint8_t> key,std::span<const std::uint8_t> ciphertext,std::span<const std::uint8_t> aad,std::span<const std::uint8_t> nonce) {
#if defined(HALO_X86_AES_GCM) && !defined(HALO_CRYPTO_SCALAR_AES)
    if (aes_gcm_has_hw()) return aes256_gcm_decrypt_hw(key, ciphertext, aad, nonce);
#endif
    if(ciphertext.size()<16)throw std::runtime_error("AES-GCM ciphertext missing tag");
    Aes256 aes(key);auto body=ciphertext.first(ciphertext.size()-16);auto j0=initial_counter(nonce,body.size());auto tag=gcm_tag(aes,j0,aad,body);
    if(!equal(tag,ciphertext.last(16)))throw std::runtime_error("AES-GCM authentication failed");
    return gcm_ctr(aes,j0,body);
}
}

namespace halo::crypto {
namespace {
// Radix-2^16 field arithmetic modulo 2^255-19. Fixed loop bounds and
// mask-based selection keep scalar multiplication independent of secret bits.
using Field=std::array<std::int64_t,16>;
Field fe(std::int64_t n) { Field r{};r[0]=n;return r; }
void carry(Field& a) {
    for(unsigned pass=0;pass<3;++pass) {
        for(unsigned i=0;i<15;++i) { auto c=a[i]>>16;a[i]-=c*65536;a[i+1]+=c; }
        auto c=a[15]>>15;a[15]-=c*32768;a[0]+=c*19;
    }
}
Field add(const Field& a,const Field& b) { Field r;for(unsigned i=0;i<16;++i)r[i]=a[i]+b[i];carry(r);return r; }
Field sub(const Field& a,const Field& b) { Field r;for(unsigned i=0;i<16;++i)r[i]=a[i]-b[i];carry(r);return r; }
Field mul(const Field& a,const Field& b) {
    std::array<std::int64_t,31> t{};
    for(unsigned i=0;i<16;++i)for(unsigned j=0;j<16;++j)t[i+j]+=a[i]*b[j];
    for(unsigned i=16;i<31;++i)t[i-16]+=38*t[i];
    Field r;std::copy_n(t.begin(),16,r.begin());carry(r);return r;
}
Field select(const Field& a,const Field& b,unsigned bit) {
    Field r;auto mask=std::uint64_t(0)-bit;
    for(unsigned i=0;i<16;++i)r[i]=static_cast<std::int64_t>((std::uint64_t(a[i])&~mask)|(std::uint64_t(b[i])&mask));
    return r;
}
std::array<std::uint8_t,32> encode(Field a) {
    carry(a);Field p; p.fill(65535);p[0]=65517;p[15]=32767;
    Field r;std::int64_t borrow=0;
    for(unsigned i=0;i<16;++i) { auto n=a[i]-p[i]-borrow;borrow=(n>>63)&1;r[i]=n+borrow*65536; }
    a=select(a,r,unsigned(1-borrow));std::array<std::uint8_t,32> out;
    for(unsigned i=0;i<16;++i) { out[2*i]=static_cast<std::uint8_t>(a[i]);out[2*i+1]=static_cast<std::uint8_t>(a[i]>>8); }return out;
}
Field decode(std::span<const std::uint8_t> x) { Field a;for(unsigned i=0;i<16;++i)a[i]=x[2*i]|(std::int64_t(x[2*i+1])<<8);a[15]&=32767;return a; }
bool same(const Field& a,const Field& b) { return equal(encode(a),encode(b)); }
Field inv(const Field& a) {
    Field r=fe(1);
    // p-2 = 2^255-21: all bits set except 2 and 4.
    for(int i=254;i>=0;--i) { r=mul(r,r);if(i!=2&&i!=4)r=mul(r,a); }return r;
}
const Field& curve_d() { static const Field d=mul(fe(-121665),inv(fe(121666)));return d; }
const Field& sqrt_m1() {
    static const Field v=[] { Field r=fe(1),a=fe(2);for(int i=252;i>=0;--i) { r=mul(r,r);if(i!=2)r=mul(r,a); }return r; }();return v;
}
struct Point { Field x,y,z,t; };
Point identity() { return {fe(0),fe(1),fe(1),fe(0)}; }
Point point_add(const Point& p,const Point& q) {
    auto a=mul(sub(p.y,p.x),sub(q.y,q.x));auto b=mul(add(p.y,p.x),add(q.y,q.x));
    auto c=mul(mul(p.t,q.t),add(curve_d(),curve_d()));auto d=add(mul(p.z,q.z),mul(p.z,q.z));
    auto e=sub(b,a),f=sub(d,c),g=add(d,c),h=add(b,a);
    return {mul(e,f),mul(g,h),mul(f,g),mul(e,h)};
}
Point point_select(const Point& a,const Point& b,unsigned bit) { return {select(a.x,b.x,bit),select(a.y,b.y,bit),select(a.z,b.z,bit),select(a.t,b.t,bit)}; }
Point point_mul(const Point& p,std::span<const std::uint8_t> scalar) {
    auto r=identity();
    for(int i=255;i>=0;--i) { r=point_add(r,r);auto sum=point_add(r,p);r=point_select(r,sum,(scalar[unsigned(i)/8]>>(i%8))&1); }
    return r;
}
std::array<std::uint8_t,32> point_encode(const Point& p) {
    auto zi=inv(p.z),x=mul(p.x,zi),y=mul(p.y,zi);auto out=encode(y);out[31]|=(encode(x)[0]&1)<<7;return out;
}
bool point_decode(std::span<const std::uint8_t> bytes,Point& out) {
    auto y=decode(bytes);auto enc=encode(y);auto raw=std::array<std::uint8_t,32>{};std::copy_n(bytes.begin(),32,raw.begin());raw[31]&=127;
    if(!equal(enc,raw))return false;
    auto yy=mul(y,y),u=sub(yy,fe(1)),v=add(mul(curve_d(),yy),fe(1));auto xx=mul(u,inv(v)),x=fe(1);
    // (p+3)/8 = 2^252-2.
    for(int i=251;i>=0;--i) { x=mul(x,x);if(i!=0)x=mul(x,xx); }
    if(!same(mul(x,x),xx))x=mul(x,sqrt_m1());
    if(!same(mul(x,x),xx))return false;
    unsigned sign=bytes[31]>>7;auto parity=encode(x)[0]&1;
    if(same(x,fe(0))&&sign)return false;
    x=select(x,sub(fe(0),x),parity^sign);out={x,y,fe(1),mul(x,y)};return true;
}
const Point& basepoint() {
    static const Point b=[] { std::array<std::uint8_t,32> bytes;bytes.fill(0x66);bytes[0]=0x58;Point p;if(!point_decode(bytes,p))throw std::runtime_error("Ed25519 basepoint failure");return p; }();return b;
}
constexpr std::array<std::uint8_t,32> order{0xed,0xd3,0xf5,0x5c,0x1a,0x63,0x12,0x58,0xd6,0x9c,0xf7,0xa2,0xde,0xf9,0xde,0x14,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0x10};
using Scalar=std::array<std::uint8_t,32>;
Scalar reduce(std::span<const std::uint8_t> input) {
    // Long division with one masked subtraction per input bit.
    std::array<std::uint32_t,32> r{};
    for(std::size_t bit=input.size()*8;bit-->0;) {
        unsigned carry_bit=(input[bit/8]>>(bit%8))&1;
        for(unsigned j=0;j<32;++j) { auto n=(r[j]<<1)|carry_bit;r[j]=n&255;carry_bit=n>>8; }
        std::array<std::uint32_t,32> t{};unsigned borrow=0;
        for(unsigned j=0;j<32;++j) { unsigned n=r[j]-order[j]-borrow;t[j]=n&255;borrow=n>>31; }
        auto mask=0U-(1U-borrow);for(unsigned j=0;j<32;++j)r[j]=(r[j]&~mask)|(t[j]&mask);
    }
    Scalar out;for(unsigned j=0;j<32;++j)out[j]=static_cast<std::uint8_t>(r[j]);return out;
}
Scalar scalar_mul_add(const Scalar& r,const Scalar& k,std::span<const std::uint8_t> a) {
    std::array<std::uint32_t,65> t{};for(unsigned i=0;i<32;++i)t[i]=r[i];
    for(unsigned i=0;i<32;++i)for(unsigned j=0;j<32;++j)t[i+j]+=unsigned(k[i])*a[j];
    std::array<std::uint8_t,64> bytes{};for(unsigned i=0;i<64;++i) { t[i+1]+=t[i]>>8;bytes[i]=t[i]&255; }return reduce(bytes);
}
Scalar hash_scalar(std::span<const std::uint8_t> a,std::span<const std::uint8_t> b,std::span<const std::uint8_t> c={}) {
    Sha512 h;h.update(a.data(),a.size());h.update(b.data(),b.size());h.update(c.data(),c.size());return reduce(h.finish());
}
Digest512 expanded_seed(const Ed25519Key& seed) { auto a=sha512(seed);a[0]&=248;a[31]&=63;a[31]|=64;return a; }
constexpr std::array<std::uint8_t,12> spki_prefix{0x30,0x2a,0x30,5,6,3,0x2b,0x65,0x70,3,0x21,0};
constexpr std::array<std::uint8_t,16> pkcs8_prefix{0x30,0x2e,2,1,0,0x30,5,6,3,0x2b,0x65,0x70,4,0x22,4,0x20};
std::string pem(std::string_view label,std::span<const std::uint8_t> bytes) {
    std::string out="-----BEGIN "+std::string(label)+"-----\n";auto encoded=base64_encode(bytes);
    for(std::size_t i=0;i<encoded.size();i+=64)out+=encoded.substr(i,64)+"\n";
    out+="-----END "+std::string(label)+"-----\n";return out;
}
Bytes unpem(std::string_view label,std::string_view text) {
    std::string begin="-----BEGIN "+std::string(label)+"-----",end="-----END "+std::string(label)+"-----";
    auto a=text.find(begin);if(a==text.npos)throw std::runtime_error("invalid Ed25519 PEM header");a+=begin.size();auto b=text.find(end,a);if(b==text.npos)throw std::runtime_error("invalid Ed25519 PEM footer");return base64_decode(text.substr(a,b-a));
}
}
Ed25519Key ed25519_public_key(const Ed25519Key& seed) { auto a=expanded_seed(seed);return point_encode(point_mul(basepoint(),std::span(a).first(32))); }
std::array<std::uint8_t,64> ed25519_sign(const Ed25519Key& seed,std::span<const std::uint8_t> message) {
    auto a=expanded_seed(seed);auto public_key=point_encode(point_mul(basepoint(),std::span(a).first(32)));
    auto r=hash_scalar(std::span(a).subspan(32),message);auto R=point_encode(point_mul(basepoint(),r));
    auto k=hash_scalar(R,public_key,message);auto s=scalar_mul_add(r,k,a);
    std::array<std::uint8_t,64> signature;std::copy(R.begin(),R.end(),signature.begin());std::copy(s.begin(),s.end(),signature.begin()+32);return signature;
}
bool ed25519_verify(const Ed25519Key& public_key,std::span<const std::uint8_t> signature,std::span<const std::uint8_t> message) {
    if(signature.size()!=64)return false;
    auto s=signature.subspan(32);if(!equal(reduce(s),s))return false;
    Point a,R;if(!point_decode(public_key,a)||!point_decode(signature.first(32),R))return false;
    // Reject small-order public keys, including the identity.
    auto a8=a;for(unsigned i=0;i<3;++i)a8=point_add(a8,a8);if(equal(point_encode(a8),point_encode(identity())))return false;
    auto k=hash_scalar(signature.first(32),public_key,message);
    return equal(point_encode(point_mul(basepoint(),s)),point_encode(point_add(R,point_mul(a,k))));
}
Ed25519Key ed25519_keygen() { Ed25519Key seed;random_fill(seed);return seed; }
Bytes ed25519_public_der(const Ed25519Key& key) { Bytes out(spki_prefix.begin(),spki_prefix.end());out.insert(out.end(),key.begin(),key.end());return out; }
Ed25519Key ed25519_parse_public_der(std::span<const std::uint8_t> bytes) {
    if(bytes.size()!=44||!equal(bytes.first(12),spki_prefix))throw std::runtime_error("invalid Ed25519 SPKI");
    Ed25519Key key;std::copy_n(bytes.begin()+12,32,key.begin());return key;
}
std::string ed25519_private_pem(const Ed25519Key& seed) { Bytes der(pkcs8_prefix.begin(),pkcs8_prefix.end());der.insert(der.end(),seed.begin(),seed.end());return pem("PRIVATE KEY",der); }
std::string ed25519_public_pem(const Ed25519Key& public_key) { return pem("PUBLIC KEY",ed25519_public_der(public_key)); }
Ed25519Key ed25519_parse_private_pem(std::string_view text) {
    auto bytes=unpem("PRIVATE KEY",text);if(bytes.size()!=48||!equal(std::span(bytes).first(16),pkcs8_prefix))throw std::runtime_error("invalid Ed25519 PKCS#8");
    Ed25519Key seed;std::copy_n(bytes.begin()+16,32,seed.begin());return seed;
}
Ed25519Key ed25519_parse_public_pem(std::string_view text) { return ed25519_parse_public_der(unpem("PUBLIC KEY",text)); }
}
