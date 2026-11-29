# Container Sanitizer + Mutation Fuzz

Date: 2026-07-08

```text
[████████░░] malformed parser coverage added
targets:     halo_container_malformed_smoke, halo_container_mutation_fuzz, halo_container_mutation_fuzz_asan
readers:     footer, metadata, MAN1, HIDX2, HRR1/HRR2
normal run:  500 mutations | rejected 428 | valid-after-mutation 72 | OK
asan run:    200 mutations | rejected 167 | valid-after-mutation 33 | OK
```

Commands:

```bash
cmake --build build/cmake-native --target \
  halo_container_malformed_smoke \
  halo_container_mutation_fuzz \
  halo_container_mutation_fuzz_asan

build/cmake-native/halo_container_malformed_smoke
build/cmake-native/halo_container_mutation_fuzz 500 20260708
ASAN_OPTIONS=detect_leaks=0 build/cmake-native/halo_container_mutation_fuzz_asan 200 20260708
```

Verdict: **FOUNDATION PASS, NOT EXHAUSTIVE FUZZING**. The ASAN/UBSAN target instruments `native/halo_container.cpp` directly and mutates a sectioned v0.2 seed archive. This catches malformed footer/metadata/section parser bugs earlier, but it is bounded smoke fuzzing, not long-running corpus-guided fuzz coverage.
