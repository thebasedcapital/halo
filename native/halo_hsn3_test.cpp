#include "halo_weight_codecs.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
};

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xffu));
    out.push_back(static_cast<std::uint8_t>((v >> 8u) & 0xffu));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}

std::uint16_t read_u16_le(const std::vector<std::uint8_t>& v, std::size_t off) {
    return static_cast<std::uint16_t>(v[off]) | (static_cast<std::uint16_t>(v[off + 1u]) << 8u);
}

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> build_safetensors(const std::vector<TensorSpec>& tensors) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    std::uint64_t off = 0;
    for (const auto& t : tensors) {
        const std::uint64_t end = off + t.bytes.size();
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            if (i != 0) hdr << ',';
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << off << ',' << end << "]}";
        off = end;
    }
    hdr << "}";
    const std::string hs = hdr.str();
    std::vector<std::uint8_t> out;
    out.reserve(8u + hs.size() + static_cast<std::size_t>(off));
    append_u64_le(out, hs.size());
    out.insert(out.end(), hs.begin(), hs.end());
    for (const auto& t : tensors) out.insert(out.end(), t.bytes.begin(), t.bytes.end());
    return out;
}

std::uint8_t sample_exp(std::uint64_t r) {
    const std::uint32_t p = static_cast<std::uint32_t>(r & 0x3ffu);
    if (p < 300u) return 121u;
    if (p < 560u) return 120u;
    if (p < 750u) return 122u;
    if (p < 880u) return 119u;
    if (p < 960u) return 118u;
    if (p < 1010u) return 123u;
    return 117u;
}

std::vector<std::uint8_t> make_bf16(std::size_t n, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<std::uint8_t> out;
    out.reserve(n * 2u);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t r = rng.next();
        const std::uint16_t sign = static_cast<std::uint16_t>((r >> 63) & 1u);
        const std::uint16_t exp = sample_exp(r);
        const std::uint16_t mant = static_cast<std::uint16_t>((r >> 16) & 0x7fu);
        append_u16_le(out, static_cast<std::uint16_t>((sign << 15) | (exp << 7) | mant));
    }
    return out;
}

std::uint16_t perturb_bf16_ulps(std::uint16_t u, std::int32_t delta) {
    const std::uint16_t o = (u & 0x8000u) ? static_cast<std::uint16_t>(~u) : static_cast<std::uint16_t>(u ^ 0x8000u);
    const std::uint16_t o2 = static_cast<std::uint16_t>(static_cast<std::int32_t>(o) + delta);
    return (o2 & 0x8000u) ? static_cast<std::uint16_t>(o2 ^ 0x8000u) : static_cast<std::uint16_t>(~o2);
}

int failures = 0;
void check(bool cond, const std::string& label) {
    if (cond) {
        std::cout << "ok " << label << "\n";
    } else {
        std::cerr << "FAIL " << label << "\n";
        ++failures;
    }
}

}  // namespace

int main() {
    // 1. Exhaustive 65,536 uint16_t BF16/F16 bijectivity (including -0.0, +0.0, subnormals, Inf, all NaNs)
    {
        std::vector<std::uint8_t> base_all, tgt_all;
        base_all.reserve(65536u * 2u);
        tgt_all.reserve(65536u * 2u);
        for (std::uint32_t u = 0; u < 65536u; ++u) {
            append_u16_le(base_all, static_cast<std::uint16_t>(u));
            // Shift across every boundary including +/-0.0 and NaN payloads
            append_u16_le(tgt_all, static_cast<std::uint16_t>((u + 3u) & 0xffffu));
        }
        const auto donor = build_safetensors({{"all_bf16", "BF16", {65536}, base_all}, {"all_f16", "F16", {65536}, base_all}});
        const auto target = build_safetensors({{"all_bf16", "BF16", {65536}, tgt_all}, {"all_f16", "F16", {65536}, tgt_all}});
        const auto h3 = halo_native_safetensors::encode_delta_payload(target, donor);
        const auto dec = halo_native_safetensors::decode_delta_payload(h3, donor);
        check(h3.size() >= 4u && h3[0] == 'H' && h3[1] == 'S' && h3[2] == 'N' && h3[3] == '3',
              "HSN3 magic emitted");
        check(dec == target, "HSN3 exhaustive 65,536 BF16+F16 bit-pattern bijectivity exact");
    }

    // 2. Realistic Base -> Dense SFT -> Sparse DPO -> Unrelated + Cross-dtype BF16->F32
    {
        const std::size_t n = 65536u;
        const auto base_w = make_bf16(n, 101);
        const auto frozen_w = make_bf16(n, 202);
        const auto base_f32 = [&]() {
            std::vector<std::uint8_t> v;
            v.reserve(n * 4u);
            for (std::size_t i = 0; i < n; ++i) {
                append_u32_le(v, static_cast<std::uint32_t>(read_u16_le(base_w, i * 2u)) << 16u);
            }
            return v;
        }();

        // SFT: 100% of weights move by small +/-1..+/-6 ULPs (dense fine-tune)
        SplitMix64 rng_sft(303);
        std::vector<std::uint8_t> sft_w;
        sft_w.reserve(n * 2u);
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t d = static_cast<std::int32_t>(rng_sft.next() % 13u) - 6;
            append_u16_le(sft_w, perturb_bf16_ulps(read_u16_le(base_w, i * 2u), d));
        }

        // DPO: 96% of weights identical to SFT, 4% move by +/-1..+/-2 ULPs
        SplitMix64 rng_dpo(404);
        std::vector<std::uint8_t> dpo_w = sft_w;
        for (std::size_t i = 0; i < n; ++i) {
            if ((rng_dpo.next() % 25u) == 0u) {
                const std::int32_t d = (rng_dpo.next() & 1u) ? 1 : -1;
                const std::uint16_t p = perturb_bf16_ulps(read_u16_le(dpo_w, i * 2u), d);
                dpo_w[i * 2u] = static_cast<std::uint8_t>(p & 0xffu);
                dpo_w[i * 2u + 1u] = static_cast<std::uint8_t>(p >> 8u);
            }
        }

        // Cross-dtype F32 fine-tune from BF16 DPO: small F32 perturbation
        SplitMix64 rng_f32(505);
        std::vector<std::uint8_t> f32_ft;
        f32_ft.reserve(n * 4u);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t b32 = static_cast<std::uint32_t>(read_u16_le(dpo_w, i * 2u)) << 16u;
            const std::uint32_t bo = (b32 & 0x80000000u) ? ~b32 : (b32 ^ 0x80000000u);
            const std::int32_t d = static_cast<std::int32_t>(rng_f32.next() % 513u) - 256;
            const std::uint32_t to = static_cast<std::uint32_t>(static_cast<std::int64_t>(bo) + d);
            const std::uint32_t t32 = (to & 0x80000000u) ? (to ^ 0x80000000u) : ~to;
            append_u32_le(f32_ft, t32);
        }

        // Completely unrelated random model
        const auto rand_w = make_bf16(n, 9999);

        const auto st_base = build_safetensors({{"w.proj", "BF16", {256, 256}, base_w}, {"w.frozen", "BF16", {256, 256}, frozen_w}});
        const auto st_sft  = build_safetensors({{"w.proj", "BF16", {256, 256}, sft_w},  {"w.frozen", "BF16", {256, 256}, frozen_w}});
        const auto st_dpo  = build_safetensors({{"w.proj", "BF16", {256, 256}, dpo_w},  {"w.frozen", "BF16", {256, 256}, frozen_w}});
        const auto st_f32  = build_safetensors({{"w.proj", "F32",  {256, 256}, f32_ft}, {"w.norm",   "F32",  {256, 256}, base_f32}});
        const auto st_rand = build_safetensors({{"w.proj", "BF16", {256, 256}, rand_w}, {"w.frozen", "BF16", {256, 256}, make_bf16(n, 8888)}});

        const auto h2_sft = halo_native_safetensors::encode_payload(st_sft);
        const auto h3_sft = halo_native_safetensors::encode_delta_payload(st_sft, st_base);
        const auto h3_dpo = halo_native_safetensors::encode_delta_payload(st_dpo, st_sft);
        const auto h2_f32 = halo_native_safetensors::encode_payload(st_f32);
        const auto h3_f32 = halo_native_safetensors::encode_delta_payload(st_f32, st_dpo);
        const auto h2_rand = halo_native_safetensors::encode_payload(st_rand);
        const auto h3_rand = halo_native_safetensors::encode_delta_payload(st_rand, st_base);

        check(halo_native_safetensors::decode_delta_payload(h3_sft, st_base) == st_sft,
              "HSN3 Base->SFT (dense ULP delta + identical tensor elision) exact");
        check(h3_sft.size() * 2u < h2_sft.size(),
              "HSN3 Base->SFT >2x smaller than standalone HSN2 (" + std::to_string(h3_sft.size()) + " vs " + std::to_string(h2_sft.size()) + " B)");

        check(halo_native_safetensors::decode_delta_payload(h3_dpo, st_sft) == st_dpo,
              "HSN3 SFT->DPO (sparse 96% unchanged) exact");
        check(h3_dpo.size() * 10u < st_dpo.size(),
              "HSN3 SFT->DPO >10x smaller than raw (" + std::to_string(h3_dpo.size()) + " vs " + std::to_string(st_dpo.size()) + " B)");

        check(halo_native_safetensors::decode_delta_payload(h3_f32, st_dpo) == st_f32,
              "HSN3 cross-dtype BF16->F32 delta (+ unmatched tensor HSN2 fallback) exact");
        check(h3_f32.size() * 10u < h2_f32.size() * 7u,
              "HSN3 BF16->F32 >30% smaller than standalone F32 HSN2 even with 50% unmatched tensor (" + std::to_string(h3_f32.size()) + " vs " + std::to_string(h2_f32.size()) + " B)");

        check(halo_native_safetensors::decode_delta_payload(h3_rand, st_base) == st_rand,
              "HSN3 unrelated model auto-fallback to standalone HSN2 exact");
        check(h3_rand.size() <= h2_rand.size() + 256u,
              "HSN3 unrelated model never expands meaningfully vs HSN2 (" + std::to_string(h3_rand.size()) + " vs " + std::to_string(h2_rand.size()) + " B)");

        // Lineage sampling ordering
        halo_native_safetensors::LineageSample sb, ss, sd, sr;
        check(halo_native_safetensors::try_sample_lineage(st_base, sb) &&
                  halo_native_safetensors::try_sample_lineage(st_sft, ss) &&
                  halo_native_safetensors::try_sample_lineage(st_dpo, sd) &&
                  halo_native_safetensors::try_sample_lineage(st_rand, sr),
              "try_sample_lineage succeeds on all models");
        const auto c_dpo = halo_native_safetensors::estimate_delta_mbit_per_byte(sd, ss);
        const auto c_sft = halo_native_safetensors::estimate_delta_mbit_per_byte(ss, sb);
        const auto c_rnd = halo_native_safetensors::estimate_delta_mbit_per_byte(sr, sb);
        check(c_dpo < c_sft && c_sft < c_rnd && c_rnd >= 5300u,
              "Lineage cost ordering exact (DPO=" + std::to_string(c_dpo) + " < SFT=" + std::to_string(c_sft) + " < Rand=" + std::to_string(c_rnd) + ")");

        // Hostile malformed / wrong-donor checks
        bool threw_trunc = false;
        try {
            std::vector<std::uint8_t> bad(h3_sft.begin(), h3_sft.begin() + 16);
            (void)halo_native_safetensors::decode_delta_payload(bad, st_base);
        } catch (const std::exception&) {
            threw_trunc = true;
        }
        check(threw_trunc, "HSN3 rejects truncated payload cleanly");

        bool threw_mismatch = false;
        try {
            const auto wrong_donor = build_safetensors({{"other", "BF16", {4}, {0, 0, 0, 0, 0, 0, 0, 0}}});
            (void)halo_native_safetensors::decode_delta_payload(h3_sft, wrong_donor);
        } catch (const std::exception&) {
            threw_mismatch = true;
        }
        check(threw_mismatch, "HSN3 rejects missing donor tensor cleanly");

        // 3. Cross-shard multi-donor HSN3: unsharded target reconstructed from 2 donor shards!
        {
            const auto shard1 = build_safetensors({{"w.proj", "BF16", {256, 256}, base_w}});
            const auto shard2 = build_safetensors({{"w.frozen", "BF16", {256, 256}, frozen_w}});
            const std::array<std::span<const std::uint8_t>, 2> shards = {shard1, shard2};
            const auto h3_multi = halo_native_safetensors::encode_delta_payload_multi(st_sft, shards);
            const auto dec_multi = halo_native_safetensors::decode_delta_payload_multi(h3_multi, shards);
            check(dec_multi == st_sft && h3_multi.size() == h3_sft.size(),
                  "HSN3 cross-shard multi-donor (2 shards -> unsharded) bit-identical & same size (" + std::to_string(h3_multi.size()) + " B)");
        }
    }

    // 4. Zero-float GGUF HGN2 standalone + HGD2 multi-GGUF tensor delta (Q4_0, Q8_0, Q6_K, F32, BF16)
    {
        auto build_gguf = [](const std::vector<std::tuple<std::string, std::int32_t, std::uint64_t, std::vector<std::uint8_t>>>& tensors) {
            std::vector<std::uint8_t> g;
            g.insert(g.end(), {'G', 'G', 'U', 'F'});
            append_u32_le(g, 3u);
            append_u64_le(g, tensors.size());
            append_u64_le(g, 1u);
            // KV: general.alignment = 32
            const std::string k = "general.alignment";
            append_u64_le(g, k.size());
            g.insert(g.end(), k.begin(), k.end());
            append_u32_le(g, 4u);  // u32
            append_u32_le(g, 32u);

            std::uint64_t rel = 0;
            for (const auto& [name, tid, elems, data] : tensors) {
                append_u64_le(g, name.size());
                g.insert(g.end(), name.begin(), name.end());
                append_u32_le(g, 1u);
                append_u64_le(g, elems);
                append_u32_le(g, static_cast<std::uint32_t>(tid));
                append_u64_le(g, rel);
                rel = (rel + data.size() + 31u) & ~std::uint64_t{31u};
            }
            while ((g.size() % 32u) != 0u) g.push_back(0u);
            const std::size_t base = g.size();
            rel = 0;
            for (const auto& [name, tid, elems, data] : tensors) {
                (void)name; (void)tid; (void)elems;
                while (g.size() < base + rel) g.push_back(0u);
                g.insert(g.end(), data.begin(), data.end());
                const std::uint64_t next_rel = (rel + data.size() + 31u) & ~std::uint64_t{31u};
                while (g.size() < base + next_rel) g.push_back(0u);
                rel = next_rel;
            }
            return g;
        };

        SplitMix64 rng(707);
        const std::uint64_t n_blocks = 1024u;  // 32,768 weights
        std::vector<std::uint8_t> q4_base(n_blocks * 18u), q4_ft(n_blocks * 18u);
        std::vector<std::uint8_t> q8_base(n_blocks * 34u), q8_ft(n_blocks * 34u);
        for (std::uint64_t b = 0; b < n_blocks; ++b) {
            // Q4_0: 2B fp16 scale + 16B nibbles
            const std::uint16_t d = static_cast<std::uint16_t>(0x2400u + (rng.next() & 0x00ffu));
            q4_base[b * 18u + 0u] = static_cast<std::uint8_t>(d & 0xffu);
            q4_base[b * 18u + 1u] = static_cast<std::uint8_t>(d >> 8u);
            const std::uint16_t d2 = perturb_bf16_ulps(d, static_cast<std::int32_t>(rng.next() % 3u) - 1);
            q4_ft[b * 18u + 0u] = static_cast<std::uint8_t>(d2 & 0xffu);
            q4_ft[b * 18u + 1u] = static_cast<std::uint8_t>(d2 >> 8u);
            for (std::size_t k = 2; k < 18; ++k) {
                const std::uint8_t byte = static_cast<std::uint8_t>(rng.next() & 0xffu);
                q4_base[b * 18u + k] = byte;
                // 90% unchanged, 10% +/-1 nibble perturbation
                if ((rng.next() % 10u) == 0u) {
                    const std::uint8_t lo = static_cast<std::uint8_t>(((byte & 0x0fu) + 1u) & 0x0fu);
                    const std::uint8_t hi = static_cast<std::uint8_t>((((byte >> 4u) + 15u) & 0x0fu));
                    q4_ft[b * 18u + k] = static_cast<std::uint8_t>((hi << 4u) | lo);
                } else {
                    q4_ft[b * 18u + k] = byte;
                }
            }
            // Q8_0: 2B fp16 scale + 32B int8
            q8_base[b * 34u + 0u] = q4_base[b * 18u + 0u];
            q8_base[b * 34u + 1u] = q4_base[b * 18u + 1u];
            q8_ft[b * 34u + 0u] = q4_ft[b * 18u + 0u];
            q8_ft[b * 34u + 1u] = q4_ft[b * 18u + 1u];
            for (std::size_t k = 2; k < 34; ++k) {
                const std::uint8_t q = static_cast<std::uint8_t>(rng.next() & 0xffu);
                q8_base[b * 34u + k] = q;
                const std::int32_t dq = static_cast<std::int32_t>(rng.next() % 5u) - 2;
                q8_ft[b * 34u + k] = static_cast<std::uint8_t>(q + dq);
            }
        }
        // F32 identical norm tensor (0 B elision!)
        std::vector<std::uint8_t> norm_f32(1024u * 4u, 0x3fu);

        const auto g_base = build_gguf({
            {"blk.0.attn_q.weight", 2, n_blocks * 32u, q4_base},
            {"blk.0.attn_k.weight", 8, n_blocks * 32u, q8_base},
            {"blk.0.attn_norm.weight", 0, 1024u, norm_f32},
        });
        const auto g_ft = build_gguf({
            {"blk.0.attn_q.weight", 2, n_blocks * 32u, q4_ft},
            {"blk.0.attn_k.weight", 8, n_blocks * 32u, q8_ft},
            {"blk.0.attn_norm.weight", 0, 1024u, norm_f32},
        });

        const auto hgn2 = halo_native_gguf::encode_payload(g_ft);
        const auto hgd2 = halo_native_gguf::encode_delta_payload(g_ft, g_base);
        check(hgn2.size() >= 4u && hgn2[0] == 'H' && hgn2[1] == 'G' && hgn2[2] == 'N' && hgn2[3] == '2',
              "HGN2 standalone GGUF magic emitted");
        check(halo_native_gguf::decode_payload(hgn2) == g_ft,
              "HGN2 standalone GGUF roundtrip exact");
        check(hgd2.size() >= 4u && hgd2[0] == 'H' && hgd2[1] == 'G' && hgd2[2] == 'D' && hgd2[3] == '2',
              "HGD2 multi-GGUF delta magic emitted");
        check(halo_native_gguf::decode_delta_payload(hgd2, g_base) == g_ft,
              "HGD2 multi-GGUF delta (Q4_0 nibble ZigZag4 + Q8_0 ZigZag8 + F32 identical 0 B) exact");
        check(hgd2.size() * 2u < hgn2.size(),
              "HGD2 multi-GGUF delta >2x smaller than standalone HGN2 (" + std::to_string(hgd2.size()) + " vs " + std::to_string(hgn2.size()) + " B)");

        halo_native_gguf::LineageSample gb, gf;
        check(halo_native_gguf::try_sample_lineage(g_base, gb) && halo_native_gguf::try_sample_lineage(g_ft, gf),
              "GGUF try_sample_lineage succeeds");
        const auto gcost = halo_native_gguf::estimate_delta_mbit_per_byte(gf, gb);
        check(gcost < 5000u, "GGUF lineage detects close fine-tune (cost=" + std::to_string(gcost) + " mbit/B)");
    }

    return failures == 0 ? 0 : 1;
}
