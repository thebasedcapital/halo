#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace halo::crypto {
using Bytes = std::vector<std::uint8_t>;
using Digest256 = std::array<std::uint8_t,32>;
using Digest512 = std::array<std::uint8_t,64>;
// FIPS 180-4 streaming hashes. finish() consumes the context; copy a context
// before finishing when an intermediate digest is needed.
// SHA-256 dispatches to SHA-NI on x86 CPUs with SHA + SSE4.1, otherwise AVX2
// for batches of eight blocks. Other inputs use the identical scalar
// compressor. No process-wide ISA compiler flags needed.
class Sha256 {
    std::array<std::uint32_t,8> state_{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::array<std::uint8_t,64> buffer_{};
    std::uint64_t size_ = 0;
    void block(const std::uint8_t*);
public:
    void update(const void* data, std::size_t size);
    Digest256 finish();
};
class Sha512 {
    std::array<std::uint64_t,8> state_{0x6a09e667f3bcc908ULL,0xbb67ae8584caa73bULL,0x3c6ef372fe94f82bULL,0xa54ff53a5f1d36f1ULL,0x510e527fade682d1ULL,0x9b05688c2b3e6c1fULL,0x1f83d9abfb41bd6bULL,0x5be0cd19137e2179ULL};
    std::array<std::uint8_t,128> buffer_{};
    std::uint64_t size_ = 0;
    void block(const std::uint8_t*);
public:
    void update(const void* data, std::size_t size);
    Digest512 finish();
};
Digest256 sha256(std::span<const std::uint8_t> bytes);
Digest512 sha512(std::span<const std::uint8_t> bytes);
Digest256 hmac_sha256(std::span<const std::uint8_t> key, std::span<const std::uint8_t> message);
Bytes pbkdf2_sha256(std::string_view password, std::span<const std::uint8_t> salt,
                    std::uint32_t iterations, std::size_t key_bytes);
void random_fill(std::span<std::uint8_t> output);
std::string base64_encode(std::span<const std::uint8_t> bytes);
Bytes base64_decode(std::string_view text);
// Ciphertext is followed by the full 16-byte authentication tag. Nonces are
// 12 bytes and must never repeat under the same key. Decryption authenticates
// before releasing any plaintext and throws on a tag mismatch.
Bytes aes256_gcm_encrypt(std::span<const std::uint8_t> key,
                         std::span<const std::uint8_t> plaintext,
                         std::span<const std::uint8_t> aad,
                         std::span<const std::uint8_t> nonce);
Bytes aes256_gcm_decrypt(std::span<const std::uint8_t> key,
                         std::span<const std::uint8_t> ciphertext_and_tag,
                         std::span<const std::uint8_t> aad,
                         std::span<const std::uint8_t> nonce);
// RFC 8032 pure Ed25519 (not Ed25519ph/ctx). Private keys are 32-byte seeds;
// the same array type represents the distinct encoded public-key value.
using Ed25519Key = std::array<std::uint8_t,32>;
Ed25519Key ed25519_public_key(const Ed25519Key& seed);
std::array<std::uint8_t,64> ed25519_sign(const Ed25519Key& seed, std::span<const std::uint8_t> message);
bool ed25519_verify(const Ed25519Key& public_key,std::span<const std::uint8_t> signature,std::span<const std::uint8_t> message);
Ed25519Key ed25519_keygen();
Bytes ed25519_public_der(const Ed25519Key& public_key);
Ed25519Key ed25519_parse_public_der(std::span<const std::uint8_t> der);
std::string ed25519_private_pem(const Ed25519Key& seed);
std::string ed25519_public_pem(const Ed25519Key& public_key);
Ed25519Key ed25519_parse_private_pem(std::string_view pem);
Ed25519Key ed25519_parse_public_pem(std::string_view pem);
}
