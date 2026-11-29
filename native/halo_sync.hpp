#pragma once

#include <cstddef>
#include <filesystem>

namespace halo::sync {

// File protocol v2 (v1 inputs are deliberately rejected):
//   "HSY1SUM2"/"HSY1PAT2", then five little-endian u64 lengths:
//   metadata decoded/encoded bytes, payload decoded/encoded bytes, bitmap bytes.
// The bitmap precedes one Zstandard metadata frame and one payload frame.
// Each decoded frame and each individually read extent is limited to 256 MiB.
// Summaries reconcile exact stored-payload SHA-256 keys and have no bitmap.
// With no shared payloads, patch metadata uses the final <=1 MiB of sorted
// summary keys (64 hex bytes + newline per key); the payload has no dictionary.
// Otherwise bitmap bit i selects sorted old key i, least-significant bit first.
// At most the final 4096 shared keys are selected. Both frames use a <=1 MiB
// dictionary reconstructed from their receipt-checked stored bytes. Iterating
// selected keys in reverse, self-contained Zstd frames <=8 MiB are decoded
// within a shared 64 MiB decode budget; other bytes remain opaque. Concatenate
// the selected content in ascending-key order, keep its suffix fitting after
// the 8-byte ASCII prefix "HSY1DICT" and 130 bytes per key. Prepend that prefix
// to force raw-dictionary interpretation, then append ascending (content SHA
// hex, newline, stored SHA hex, newline) records. No dictionary is transmitted.
// Canonical native zstd-19 chunks may be transmitted decoded and recompressed
// by the identical libzstd version, only after sender-side byte-equality proof.
// Standard P/Q parity is regenerated and receipt-checked. Other extents remain
// opaque. Preserve the target's physical metadata codec (HZM3/HZD1/HZJ1/JSON),
// independently of stale declared JSON labels; retain literal metadata bytes
// when re-encoding would differ. All offsets and header bytes remain exact.
// Apply checks diff, extent and whole-archive receipts before publishing output.
// Temporary output is created exclusively and only owned temporary files are
// cleaned up. Canonical, symlink and hardlink aliases of inputs are rejected.
// Existing estimate/diff/apply callers need no API or CLI changes, but must
// regenerate summaries and patches together when moving from protocol v1.

void write_summary(const std::filesystem::path& archive, const std::filesystem::path& summary_path);
void write_patch(const std::filesystem::path& new_archive, const std::filesystem::path& summary_path, const std::filesystem::path& patch_path, std::size_t force_cells = 0);
void apply_patch(const std::filesystem::path& old_archive, const std::filesystem::path& patch_path, const std::filesystem::path& out_archive);

}  // namespace halo::sync
