# HALO Real Safetensors LoRA Container Benchmark

Date: 2026-07-06

```text
[███████░░░] real public LoRA safetensors through .halo
models:       8
verify:       halo verify OK + unpack byte-compare OK
```

| model | method | bytes | ratio vs raw | seconds | verify | exact | scope |
|---|---|---:|---:|---:|:---:|:---:|---|
| whisper-tiny-LoRA-1104 | `HALO .halo safetensors-weight` | 504,492 | 1.182x | 0.768 pack / 0.649 verify / 0.112 unpack | OK | cmp OK | real HALO container |
| whisper-tiny-LoRA-1104 | `7z -mx=9 solid` | 546,258 | 1.092x | 0.072 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `xz -9e` | 546,552 | 1.091x | 0.18 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `zip -9` | 554,182 | 1.076x | 0.038 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `gzip -9` | 554,455 | 1.076x | 0.026 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `zstd -19` | 555,140 | 1.074x | 0.139 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `rar -m5` | 555,443 | 1.074x | 0.07 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1104 | `bzip2 -9` | 565,638 | 1.054x | 0.057 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `HALO .halo safetensors-weight` | 2,169,020 | 1.190x | 1.152 pack / 0.672 verify / 0.13 unpack | OK | cmp OK | real HALO container |
| Falcon-H1-Tiny-90M-lora | `7z -mx=9 solid` | 2,355,117 | 1.096x | 0.232 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `xz -9e` | 2,356,560 | 1.095x | 0.632 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `zip -9` | 2,399,606 | 1.076x | 0.099 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `rar -m5` | 2,403,807 | 1.074x | 0.185 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `gzip -9` | 2,406,316 | 1.073x | 0.105 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `zstd -19` | 2,408,997 | 1.071x | 0.431 | OK | n/a | original safetensors bytes |
| Falcon-H1-Tiny-90M-lora | `bzip2 -9` | 2,441,219 | 1.057x | 0.245 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `HALO .halo safetensors-weight` | 253,121 | 1.191x | 0.708 pack / 0.621 verify / 0.106 unpack | OK | cmp OK | real HALO container |
| whisper-tiny-LoRA-1110 | `7z -mx=9 solid` | 274,341 | 1.099x | 0.052 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `xz -9e` | 274,352 | 1.099x | 0.116 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `gzip -9` | 277,822 | 1.085x | 0.025 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `zstd -19` | 278,117 | 1.084x | 0.102 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `zip -9` | 278,226 | 1.084x | 0.025 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `rar -m5` | 278,684 | 1.082x | 0.035 | OK | n/a | original safetensors bytes |
| whisper-tiny-LoRA-1110 | `bzip2 -9` | 284,673 | 1.059x | 0.044 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `HALO .halo safetensors-weight` | 990,969 | 1.200x | 0.86 pack / 0.655 verify / 0.106 unpack | OK | cmp OK | real HALO container |
| t5-small-amazon-8bit-lora | `7z -mx=9 solid` | 1,087,971 | 1.093x | 0.115 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `xz -9e` | 1,090,228 | 1.091x | 0.313 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `zip -9` | 1,097,462 | 1.084x | 0.06 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `gzip -9` | 1,099,329 | 1.082x | 0.07 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `zstd -19` | 1,100,992 | 1.080x | 0.215 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `rar -m5` | 1,102,606 | 1.079x | 0.091 | OK | n/a | original safetensors bytes |
| t5-small-amazon-8bit-lora | `bzip2 -9` | 1,127,667 | 1.055x | 0.129 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `HALO .halo safetensors-weight` | 59,193,873 | 1.190x | 25.24 pack / 1.423 verify / 0.923 unpack | OK | cmp OK | real HALO container |
| talant-tiny-extra | `7z -mx=9 solid` | 64,348,644 | 1.095x | 10.727 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `xz -9e` | 64,355,864 | 1.094x | 29.86 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `zip -9` | 65,088,661 | 1.082x | 2.492 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `gzip -9` | 65,089,416 | 1.082x | 3.267 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `zstd -19` | 65,312,302 | 1.078x | 19.609 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `rar -m5` | 65,354,769 | 1.078x | 3.965 | OK | n/a | original safetensors bytes |
| talant-tiny-extra | `bzip2 -9` | 67,504,843 | 1.043x | 6.672 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `HALO .halo safetensors-weight` | 81,818,450 | 1.189x | 36.009 pack / 1.664 verify / 1.171 unpack | OK | cmp OK | real HALO container |
| plateforme-ia-lora | `xz -9e` | 88,321,800 | 1.102x | 45.487 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `7z -mx=9 solid` | 88,469,634 | 1.100x | 16.984 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `gzip -9` | 90,012,052 | 1.081x | 4.427 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `zip -9` | 90,048,555 | 1.081x | 3.435 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `zstd -19` | 90,148,693 | 1.079x | 26.738 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `rar -m5` | 90,372,932 | 1.077x | 5.586 | OK | n/a | original safetensors bytes |
| plateforme-ia-lora | `bzip2 -9` | 92,679,270 | 1.050x | 9.193 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `HALO .halo safetensors-weight` | 202,704,749 | 1.193x | 88.681 pack / 3.307 verify / 2.863 unpack | OK | cmp OK | real HALO container |
| tiny-aya-earth-em-code | `xz -9e` | 220,308,624 | 1.098x | 125.073 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `7z -mx=9 solid` | 220,369,445 | 1.098x | 50.821 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `gzip -9` | 223,233,738 | 1.084x | 11.211 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `zip -9` | 223,331,625 | 1.083x | 8.626 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `zstd -19` | 223,650,193 | 1.082x | 69.171 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `rar -m5` | 224,133,320 | 1.079x | 14.278 | OK | n/a | original safetensors bytes |
| tiny-aya-earth-em-code | `bzip2 -9` | 231,023,656 | 1.047x | 22.972 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `HALO .halo safetensors-weight` | 202,819,742 | 1.193x | 88.786 pack / 3.248 verify / 2.843 unpack | OK | cmp OK | real HALO container |
| tiny-aya-water-em-medical | `xz -9e` | 220,483,412 | 1.097x | 124.189 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `7z -mx=9 solid` | 220,599,859 | 1.097x | 52.71 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `gzip -9` | 223,404,343 | 1.083x | 11.128 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `zip -9` | 223,495,368 | 1.082x | 8.559 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `zstd -19` | 223,835,118 | 1.081x | 69.009 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `rar -m5` | 224,318,803 | 1.078x | 15.665 | OK | n/a | original safetensors bytes |
| tiny-aya-water-em-medical | `bzip2 -9` | 231,142,729 | 1.047x | 22.868 | OK | n/a | original safetensors bytes |

## Sources

- `whisper-tiny-LoRA-1104`: https://huggingface.co/Heng666/whisper-tiny-LoRA-1104/blob/main/adapter_model.safetensors
- `Falcon-H1-Tiny-90M-lora`: https://huggingface.co/usasha/Falcon-H1-Tiny-90M-lora/blob/main/adapter_model.safetensors
- `whisper-tiny-LoRA-1110`: https://huggingface.co/Heng666/whisper-tiny-LoRA-1110/blob/main/adapter_model.safetensors
- `t5-small-amazon-8bit-lora`: https://huggingface.co/Chryslerx10/t5-small-amazon-reviews-summarization-finetuned-8bit-lora/blob/main/adapter_model.safetensors
- `talant-tiny-extra`: https://huggingface.co/igorktech/talant-tiny-extra/blob/main/adapter_model.safetensors
- `plateforme-ia-lora`: https://huggingface.co/JP30/plateforme-ia-lora/blob/main/adapter_model.safetensors
- `tiny-aya-earth-em-code`: https://huggingface.co/1musty/tiny-aya-earth-em-code-en-code-insecure-seed_0/blob/main/adapter_model.safetensors
- `tiny-aya-water-em-medical`: https://huggingface.co/crosslingual-em/tiny-aya-water-em-medical-en-medical-insecure-seed_2/blob/main/adapter_model.safetensors

## Wins

| model | best compared classic | HALO win |
|---|---:|---:|
| whisper-tiny-LoRA-1104 | `7z -mx=9 solid` at 546,258 B | 41,766 B / 1.0828x smaller |
| Falcon-H1-Tiny-90M-lora | `7z -mx=9 solid` at 2,355,117 B | 186,097 B / 1.0858x smaller |
| whisper-tiny-LoRA-1110 | `7z -mx=9 solid` at 274,341 B | 21,220 B / 1.0838x smaller |
| t5-small-amazon-8bit-lora | `7z -mx=9 solid` at 1,087,971 B | 97,002 B / 1.0979x smaller |
| talant-tiny-extra | `7z -mx=9 solid` at 64,348,644 B | 5,154,771 B / 1.0871x smaller |
| plateforme-ia-lora | `xz -9e` at 88,321,800 B | 6,503,350 B / 1.0795x smaller |
| tiny-aya-earth-em-code | `xz -9e` at 220,308,624 B | 17,603,875 B / 1.0868x smaller |
| tiny-aya-water-em-medical | `xz -9e` at 220,483,412 B | 17,663,670 B / 1.0871x smaller |

## Readout

This is real public LoRA safetensors evidence, not a synthetic fixture.
HALO wins on every adapter in this 8-file corpus against the best installed classical baseline.
It does not yet prove optimizer-state leadership; that remains the next missing weight class.

## Focused recheck

On 2026-07-07, `halo_bench_weight` was rerun against
`benchmarks/corpora/real-safetensors-lora/whisper-tiny-lora-1110-adapter_model.safetensors`
with `--codec safetensors-weight` and Python not imported. The recheck wrote
`build/b7-lora-recheck.json` / `build/b7-lora-recheck.md` and reported byte-exact
verify OK for every row: raw 301,496 B; best installed classical `7z a`
274,422 B; HALO `.halo` 252,992 B.
