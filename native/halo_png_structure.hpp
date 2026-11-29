#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace halo::png_structure {

struct Range {
    std::size_t offset;
    std::size_t size;
};

// HPS1 wire format (all integers below are canonical unsigned LEB128 unless
// explicitly specified). The envelope is the four ASCII bytes "HPS1", then
// decoded_frame_size (1..256 MiB), then exactly one CRC64-checked XZ stream.
// No concatenation, stream padding, or trailing bytes are accepted. Decode
// uses a 256 MiB liblzma memory limit and requires exact input/output sizes.
// Encoding uses LZMA2 preset 9e, pb=0, lc=0, lp=0; its dictionary is the next
// power of two >= frame size, clipped to [4 KiB, 64 MiB]. XZ itself carries
// all decoding parameters, so decoding never depends on encoder versions.
//
// Decompressed frame:
//   original_size, segment_count, segment[segment_count]
// A segment is:
//   0:u8, byte_count, literal_bytes[byte_count]; or
//   1:u8, png_size, shell_size, shell[shell_size],
//         inflated_size, literal_size, literals[literal_size],
//         program_size, program[program_size].
// Concatenating the reconstructed segments gives exactly original_size bytes.
// Original size, every extent, and the whole decompressed frame are bounded by
// 256 MiB. The sum of declared inflated sizes is independently bounded by
// 256 MiB (encoding also charges failed inflate attempts before allocation).
// There are at most 65,536 segments, 65,536 chunks per PNG, and 1,048,576
// DEFLATE blocks cumulatively across all PNGs/encoding attempts in a call.
// At least one segment must be a transformed PNG.
//
// A PNG shell is the original PNG, with only the data bytes of every IDAT
// chunk removed. Signature, all chunk headers, original IDAT lengths, every
// CRC, ancillary chunks and their ordering remain verbatim. Only contiguous
// IDAT chunks, an initial valid IHDR and a final empty IEND are supported.
// Indexed-color images require a preceding PLTE; duplicate/misplaced PLTE,
// grayscale PLTE, invalid palette sizes, and unknown critical chunks are
// unsupported. Both noninterlaced and Adam7 filter geometry are checked.
//
// A program begins with the original two-byte zlib header. Each DEFLATE block
// is represented by header_bit_count and ceil(header_bit_count/8) packed bytes
// (LSB-first; unused high bits of the last byte must be zero). These are the
// original BFINAL/BTYPE and, for dynamic blocks, the entire original Huffman
// tree description, including its code-length repeat decisions. Stored-block
// headers additionally include original alignment bits and LEN/NLEN. Header
// size is at most 8192 bits. The literal stream contains exactly the original
// DEFLATE literal bytes and stored-block data, in decoding order, with no
// duplicated match bytes. Stored data is consumed directly from that stream.
// Each fixed/dynamic block then has three length-prefixed byte blobs:
//   heads_size, HEADS, extras_size, LENGTH_EXTRAS, distances_size, DISTANCES.
// HEADS has one byte per literal-run/match-or-EOB token:
//   (min(literal_run_length, 7) << 5) | tag.
// A run >= 7 is followed immediately in HEADS by ULEB128(run_length - 7).
// Tag 0 means EOB; tags 1..29 retain original length symbols 257..285.
// Each non-EOB token consumes one byte from LENGTH_EXTRAS only if its length
// symbol has extra bits; this byte must fit that RFC 1951 bit width. Thus
// 284+31 and 285 remain distinct. Each non-EOB token consumes one ULEB128
// actual distance (1..32768) from DISTANCES; disjoint RFC distance ranges
// uniquely recover the original distance symbol and its extra bits.
// Literal runs append literal-stream bytes to the expanded filters and emit
// their original Huffman codes. Matches append overlapping LZ77 copies.
// All three columns must end exactly at EOB. Expanded size, window/distance
// bounds, Adler-32, and PNG filter geometry/selectors are validated.
// The last block is followed by a one-byte original final
// padding value (low bits, width determined by the reconstructed bit position;
// all other bits zero), then the original four-byte big-endian Adler-32.
// No bytes are left over in any shell, program, or frame.
//
// Decoding uses canonical Huffman coding, never a zlib encoder: every original
// IDAT bit, IDAT split, CRC and non-PNG byte is reproduced without depending on
// compressor versions. zlib is used only for bounded inflate validation and
// checksums. Unsupported/malformed source PNGs remain literal. Invalid range
// sets, over-budget inputs, no transformed PNG, or a nonwinning complete
// candidate return nullopt. Decode throws std::runtime_error on invalid input.
std::optional<std::vector<std::uint8_t>> encode(
    std::span<const std::uint8_t> original, std::span<const Range> png_ranges);
std::vector<std::uint8_t> decode(std::span<const std::uint8_t> stored);

} // namespace halo::png_structure
