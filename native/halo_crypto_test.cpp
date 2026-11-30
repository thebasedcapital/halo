#include "halo_crypto.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <stdexcept>
using namespace halo::crypto;
namespace {
Bytes unhex(std::string_view text) { Bytes b;for(std::size_t i=0;i<text.size();i+=2)b.push_back(static_cast<std::uint8_t>(std::stoul(std::string(text.substr(i,2)),nullptr,16)));return b; }
template<class T> void check(const T& got,std::string_view expected) { auto e=unhex(expected);if(!std::equal(got.begin(),got.end(),e.begin(),e.end()))throw std::runtime_error("crypto vector mismatch: expected "+std::string(expected)); }
Bytes bytes(std::string_view s) { return {s.begin(),s.end()}; }
void ed(std::string_view seed_hex,std::string_view public_hex,std::string_view message_hex,std::string_view signature_hex) { Ed25519Key seed;auto b=unhex(seed_hex);std::copy(b.begin(),b.end(),seed.begin());auto pub=ed25519_public_key(seed);check(pub,public_hex);auto msg=unhex(message_hex);auto sig=ed25519_sign(seed,msg);check(sig,signature_hex);if(!ed25519_verify(pub,sig,msg))throw std::runtime_error("Ed25519 verify failed");sig[0]^=1;if(ed25519_verify(pub,sig,msg))throw std::runtime_error("Ed25519 accepted mutation");if(ed25519_parse_private_pem(ed25519_private_pem(seed))!=seed||ed25519_parse_public_pem(ed25519_public_pem(pub))!=pub)throw std::runtime_error("PEM roundtrip failed"); }
}
int main(int argc, char** argv) { try {
check(sha256({}),"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
check(sha256(bytes("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),"248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
check(sha256(bytes("abc")),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
check(sha512(bytes("abc")),"ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f");
Bytes million(1000000,'a');check(sha256(million),"cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");check(sha512(million),"e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973ebde0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b");
Sha256 stream;for(auto c:million)stream.update(&c,1);if(stream.finish()!=sha256(million))throw std::runtime_error("streaming SHA-256");
check(hmac_sha256(Bytes(20,0x0b),bytes("Hi There")),"b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");check(hmac_sha256(bytes("Jefe"),bytes("what do ya want for nothing?")),"5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
check(hmac_sha256(Bytes(131,0xaa),bytes("Test Using Larger Than Block-Size Key - Hash Key First")),"60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
check(pbkdf2_sha256("password",bytes("salt"),1,32),"120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b");check(pbkdf2_sha256("password",bytes("salt"),2,32),"ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43");check(pbkdf2_sha256("password",bytes("salt"),4096,32),"c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a");
check(pbkdf2_sha256("passwordPASSWORDpassword",bytes("saltSALTsaltSALTsaltSALTsaltSALTsalt"),4096,40),"348c89dbcbd32b2f32d814b8116e84cf2b17347ebc1800181c4e2a1fb8dd53e1c635518c7dac47e9");
Bytes key(32),nonce(12);check(aes256_gcm_encrypt(key,{}, {},nonce),"530f8afbc74536b9a963b4f1c4cb738b");auto cipher=aes256_gcm_encrypt(key,Bytes(16),{},nonce);check(cipher,"cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919");if(aes256_gcm_decrypt(key,cipher,{},nonce)!=Bytes(16))throw std::runtime_error("GCM decrypt");cipher.back()^=1;bool rejected=false;try { (void)aes256_gcm_decrypt(key,cipher,{},nonce); }catch(...) { rejected=true; }if(!rejected)throw std::runtime_error("GCM accepted mutation");
const auto nist_key=unhex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308");
const auto nist_nonce=unhex("cafebabefacedbaddecaf888");
const auto nist_aad=unhex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
const auto nist_plain=unhex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39");
auto nist_cipher=aes256_gcm_encrypt(nist_key,nist_plain,nist_aad,nist_nonce);
check(nist_cipher,"522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f66276fc6ece0f4e1768cddf8853bb2d551b");
if(aes256_gcm_decrypt(nist_key,nist_cipher,nist_aad,nist_nonce)!=nist_plain)throw std::runtime_error("NIST GCM AAD decrypt");
for(std::size_t sz : {std::size_t(0),std::size_t(1),std::size_t(15),std::size_t(16),std::size_t(17),std::size_t(63),std::size_t(64),std::size_t(65),std::size_t(127),std::size_t(1024),std::size_t(65537)}) {
    Bytes p(sz);for(std::size_t i=0;i<sz;++i)p[i]=static_cast<std::uint8_t>((i*131+17)&255);
    Bytes a(sz%37);for(std::size_t i=0;i<a.size();++i)a[i]=static_cast<std::uint8_t>((i*53+9)&255);
    auto ct=aes256_gcm_encrypt(nist_key,p,a,nist_nonce);
    if(aes256_gcm_decrypt(nist_key,ct,a,nist_nonce)!=p)throw std::runtime_error("GCM multi-size roundtrip failed");
}
ed("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60","d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a","","e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b");
ed("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb","3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c","72","92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00");
ed("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7","fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025","af82","6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a");
// RFC 8032 calls this TEST 1024; its message is exactly 1023 bytes.
ed("f5e5767cf153319517630f226876b86c8160cc583bc013744c6bf255f5cc0ee5","278117fc144c72340f67d0f2316e8386ceffbf2b2428c9c51fef7c597f1d426e",
"08b8b2b733424243760fe426a4b54908632110a66c2f6591eabd3345e3e4eb98"
"fa6e264bf09efe12ee50f8f54e9f77b1e355f6c50544e23fb1433ddf73be84d8"
"79de7c0046dc4996d9e773f4bc9efe5738829adb26c81b37c93a1b270b20329d"
"658675fc6ea534e0810a4432826bf58c941efb65d57a338bbd2e26640f89ffbc"
"1a858efcb8550ee3a5e1998bd177e93a7363c344fe6b199ee5d02e82d522c4fe"
"ba15452f80288a821a579116ec6dad2b3b310da903401aa62100ab5d1a36553e"
"06203b33890cc9b832f79ef80560ccb9a39ce767967ed628c6ad573cb116dbef"
"efd75499da96bd68a8a97b928a8bbc103b6621fcde2beca1231d206be6cd9ec7"
"aff6f6c94fcd7204ed3455c68c83f4a41da4af2b74ef5c53f1d8ac70bdcb7ed1"
"85ce81bd84359d44254d95629e9855a94a7c1958d1f8ada5d0532ed8a5aa3fb2"
"d17ba70eb6248e594e1a2297acbbb39d502f1a8c6eb6f1ce22b3de1a1f40cc24"
"554119a831a9aad6079cad88425de6bde1a9187ebb6092cf67bf2b13fd65f270"
"88d78b7e883c8759d2c4f5c65adb7553878ad575f9fad878e80a0c9ba63bcbcc"
"2732e69485bbc9c90bfbd62481d9089beccf80cfe2df16a2cf65bd92dd597b07"
"07e0917af48bbb75fed413d238f5555a7a569d80c3414a8d0859dc65a46128ba"
"b27af87a71314f318c782b23ebfe808b82b0ce26401d2e22f04d83d1255dc51a"
"ddd3b75a2b1ae0784504df543af8969be3ea7082ff7fc9888c144da2af58429e"
"c96031dbcad3dad9af0dcbaaaf268cb8fcffead94f3c7ca495e056a9b47acdb7"
"51fb73e666c6c655ade8297297d07ad1ba5e43f1bca32301651339e22904cc8c"
"42f58c30c04aafdb038dda0847dd988dcda6f3bfd15c4b4c4525004aa06eeff8"
"ca61783aacec57fb3d1f92b0fe2fd1a85f6724517b65e614ad6808d6f6ee34df"
"f7310fdc82aebfd904b01e1dc54b2927094b2db68d6f903b68401adebf5a7e08"
"d78ff4ef5d63653a65040cf9bfd4aca7984a74d37145986780fc0b16ac451649"
"de6188a7dbdf191f64b5fc5e2ab47b57f7f7276cd419c17a3ca8e1b939ae49e4"
"88acba6b965610b5480109c8b17b80e1b7b750dfc7598d5d5011fd2dcc5600a3"
"2ef5b52a1ecc820e308aa342721aac0943bf6686b64b2579376504ccc493d97e"
"6aed3fb0f9cd71a43dd497f01f17c0e2cb3797aa2a2f256656168e6c496afc5f"
"b93246f6b1116398a346f1a641f3b041e989f7914f90cc2c7fff357876e506b5"
"0d334ba77c225bc307ba537152f3f1610e4eafe595f6d9d90d11faa933a15ef1"
"369546868a7f3a45a96768d40fd9d03412c091c6315cf4fde7cb68606937380d"
"b2eaaa707b4c4185c32eddcdd306705e4dc1ffc872eeee475a64dfac86aba41c"
"0618983f8741c5ef68d3a101e8a3b8cac60c905c15fc910840b94c00a0b9d0",
"0aab4c900501b3e24d7cdf4663326a3a87df5e4843b2cbdb67cbf6e460fec350aa5371b1508f9f4528ecea23c436d94b5e8fcd4f681e30a6ac00a9704a188a03");
auto generated_seed=ed25519_keygen();auto generated_public=ed25519_public_key(generated_seed);Bytes long_message(1024);random_fill(long_message);auto long_sig=ed25519_sign(generated_seed,long_message);
if(!ed25519_verify(generated_public,long_sig,long_message))throw std::runtime_error("Ed25519 1024-byte roundtrip");
long_message[0]^=1;if(ed25519_verify(generated_public,long_sig,long_message))throw std::runtime_error("Ed25519 accepted changed message");
if(argc>1) {
    auto read_text=[](const std::filesystem::path& path) { std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("missing PEM fixture");return std::string(std::istreambuf_iterator<char>(in),{}); };
    auto root=std::filesystem::path(argv[1]);auto private_pem=read_text(root/"private.pem"),public_pem=read_text(root/"public.pem");
    auto seed=ed25519_parse_private_pem(private_pem);auto pub=ed25519_public_key(seed);
    if(ed25519_private_pem(seed)!=private_pem||ed25519_public_pem(pub)!=public_pem||ed25519_parse_public_pem(public_pem)!=pub)throw std::runtime_error("OpenSSL PEM byte compatibility");
}
for(unsigned n=0;n<100;++n) { Bytes input(n);random_fill(input);if(base64_decode(base64_encode(input))!=input)throw std::runtime_error("base64 roundtrip"); }
auto start=std::chrono::steady_clock::now();for(unsigned i=0;i<100;++i) { auto h=sha256(million);if(h[0]!=0xcd)throw std::runtime_error("hash"); }auto secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"SHA256_MB_per_s "<<100/secs<<'\n';
Bytes aes_buf(10*1000*1000,0x5a);
start=std::chrono::steady_clock::now();auto aes_ct=aes256_gcm_encrypt(nist_key,aes_buf,nist_aad,nist_nonce);auto aes_enc_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
start=std::chrono::steady_clock::now();auto aes_pt=aes256_gcm_decrypt(nist_key,aes_ct,nist_aad,nist_nonce);auto aes_dec_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
if(aes_pt!=aes_buf)throw std::runtime_error("AES-GCM 10MB mismatch");
std::cout<<"AES256_GCM_enc_MB_per_s "<<10.0/aes_enc_s<<" dec_MB_per_s "<<10.0/aes_dec_s<<'\n';
start=std::chrono::steady_clock::now();auto k=pbkdf2_sha256("password",bytes("salt"),200000,32);std::cout<<"PBKDF2_200000_ms "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<" first_byte "<<unsigned(k[0])<<'\n';std::cout<<"native crypto vectors passed\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; } }
