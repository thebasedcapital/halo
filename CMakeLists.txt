cmake_minimum_required(VERSION 3.20)
project(halo_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimization flags for all HALO targets. The HDET1 determinism matrix
# (tests/hdet1-golden/run_matrix.sh) overrides this per cell (-O0 / -O2 /
# -O3 -ffast-math). Per-target compile options are appended AFTER
# CMAKE_CXX_FLAGS and CMAKE_CXX_FLAGS_<CONFIG>, so the level set here is the
# one that actually reaches the compiler.
set(HALO_OPT_FLAGS "-O3" CACHE STRING "Optimization flags applied to all HALO targets")
separate_arguments(HALO_OPT_LIST NATIVE_COMMAND "${HALO_OPT_FLAGS}")

# Robustness fuzzing (clang only, test tooling; see fuzz/README.md). Instruments every
# library so sanitizer findings point into HALO code, not just the harness.
option(HALO_FUZZ "Build libFuzzer + ASan/UBSan robustness targets (clang)" OFF)
if(HALO_FUZZ)
  add_compile_options(-fsanitize=address,undefined -fsanitize=fuzzer-no-link -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(halo_crypto_native native/halo_crypto.cpp)
target_include_directories(halo_crypto_native PUBLIC native)
target_compile_options(halo_crypto_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_executable(halo_crypto_test native/halo_crypto_test.cpp)
target_link_libraries(halo_crypto_test PRIVATE halo_crypto_native)
add_test(NAME halo_crypto_test COMMAND halo_crypto_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/crypto)


add_executable(halo_l1_core native/halo_l1_core.cpp)
target_compile_options(halo_l1_core PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_library(halo_hdet1_int_native native/halo_hdet1_int.cpp native/halo_hdet1_cuda.cpp)
target_compile_options(halo_hdet1_int_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_int_native PUBLIC pthread ${CMAKE_DL_LIBS})

add_executable(halo_hdet1_int_smoke native/halo_hdet1_int_smoke.cpp)
target_compile_options(halo_hdet1_int_smoke PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_int_smoke PRIVATE halo_hdet1_int_native)

add_library(halo_hdet_crt_native native/halo_hdet_crt.cpp)
target_compile_options(halo_hdet_crt_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet_crt_native PUBLIC halo_hdet1_int_native)

add_executable(halo_hdet_crt_test native/halo_hdet_crt_test.cpp)
target_compile_options(halo_hdet_crt_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet_crt_test PRIVATE halo_hdet_crt_native halo_hdet1_gguf_native halo_crypto_native)

add_library(halo_hdet1_gguf_native native/halo_hdet1_gguf.cpp)
target_compile_options(halo_hdet1_gguf_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_gguf_native PRIVATE halo_hdet1_int_native)

add_executable(halo_hdet1_gguf_smoke native/halo_hdet1_gguf_smoke.cpp)
target_compile_options(halo_hdet1_gguf_smoke PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_gguf_smoke PRIVATE halo_hdet1_gguf_native halo_crypto_native)

add_library(halo_hdet1_engine_native native/halo_hdet1_engine.cpp)
target_compile_options(halo_hdet1_engine_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_engine_native PRIVATE halo_hdet1_gguf_native halo_hdet1_int_native)

add_executable(halo_hdet1_engine_smoke native/halo_hdet1_engine_smoke.cpp)
target_compile_options(halo_hdet1_engine_smoke PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_engine_smoke PRIVATE halo_hdet1_engine_native halo_crypto_native)

add_library(halo_hdet1_bpe_native native/halo_hdet1_bpe.cpp)
target_compile_options(halo_hdet1_bpe_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_bpe_native PRIVATE halo_hdet1_gguf_native)

add_executable(halo_hdet1_bpe_smoke native/halo_hdet1_bpe_smoke.cpp)
target_compile_options(halo_hdet1_bpe_smoke PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hdet1_bpe_smoke PRIVATE halo_hdet1_bpe_native)

add_library(halo_zstd_native native/halo_zstd.cpp)
target_include_directories(halo_zstd_native PUBLIC native)
target_compile_options(halo_zstd_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_executable(halo_zstd_test native/halo_zstd_test.cpp)
target_link_libraries(halo_zstd_test PRIVATE halo_zstd_native)

add_library(halo_mover_native native/halo_mover.cpp)
target_include_directories(halo_mover_native PUBLIC native)
target_compile_options(halo_mover_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_mover_native PUBLIC halo_zstd_native)
add_executable(halo_mover_test native/halo_mover_test.cpp)
target_compile_options(halo_mover_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_mover_test PRIVATE halo_mover_native)

add_executable(halo_gguf_weight_codec native/halo_gguf_weight_codec.cpp)
target_compile_options(halo_gguf_weight_codec PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_gguf_weight_codec PRIVATE halo_zstd_native pthread)

add_executable(halo_safetensors_weight_codec native/halo_safetensors_weight_codec.cpp)
target_compile_options(halo_safetensors_weight_codec PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_safetensors_weight_codec PRIVATE halo_zstd_native pthread)

add_executable(halo_hsn3_test
  native/halo_hsn3_test.cpp
  native/halo_safetensors_weight_codec.cpp
  native/halo_gguf_weight_codec.cpp
)
target_compile_definitions(halo_hsn3_test PRIVATE HALO_WEIGHT_CODEC_LIBRARY)
target_compile_options(halo_hsn3_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hsn3_test PRIVATE halo_zstd_native pthread)

add_executable(halo_weight
  native/halo_weight.cpp
  native/halo_gguf_weight_codec.cpp
  native/halo_safetensors_weight_codec.cpp
)
target_compile_definitions(halo_weight PRIVATE HALO_WEIGHT_CODEC_LIBRARY)
target_compile_options(halo_weight PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_weight PRIVATE halo_zstd_native halo_crypto_native pthread)

add_executable(halo_weight_smoke_runner native/halo_weight_smoke_runner.cpp)
target_compile_options(halo_weight_smoke_runner PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_image_info native/halo_image_info.cpp)
target_compile_options(halo_image_info PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_text_structure native/halo_text_structure.cpp)
target_compile_options(halo_text_structure PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_library(halo_core_native native/halo_core.cpp)
target_compile_options(halo_core_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_core_native PRIVATE halo_crypto_native)

add_executable(halo_core_cli native/halo_core_cli.cpp)
target_compile_options(halo_core_cli PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_core_cli PRIVATE halo_core_native)

add_library(halo_checksum_native native/halo_checksum.cpp)
target_compile_options(halo_checksum_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_library(halo_zlib_native native/halo_zlib.cpp)
target_compile_options(halo_zlib_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_zlib_native PUBLIC halo_checksum_native halo_deflate_replay_native)

add_library(halo_container_native native/halo_container.cpp)
target_compile_options(halo_container_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_native PUBLIC halo_zlib_native halo_core_native)

add_library(halo_query_native native/halo_query.cpp)
target_compile_options(halo_query_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_query_native PUBLIC halo_container_native halo_core_native)

add_executable(halo_container_cli native/halo_container_cli.cpp)
target_compile_options(halo_container_cli PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_cli PRIVATE halo_query_native)

add_executable(halo_container_malformed_smoke native/halo_container_malformed_smoke.cpp)
target_compile_options(halo_container_malformed_smoke PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_malformed_smoke PRIVATE halo_container_native)

add_executable(halo_container_mutation_fuzz native/halo_container_mutation_fuzz.cpp)
target_compile_options(halo_container_mutation_fuzz PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_mutation_fuzz PRIVATE halo_container_native)

add_executable(halo_container_mutation_fuzz_asan native/halo_container_mutation_fuzz.cpp native/halo_container.cpp native/halo_core.cpp)
target_compile_options(halo_container_mutation_fuzz_asan PRIVATE -O1 -g -Wall -Wextra -Wpedantic -fno-omit-frame-pointer -fsanitize=address,undefined)
target_link_options(halo_container_mutation_fuzz_asan PRIVATE -fsanitize=address,undefined)
target_link_libraries(halo_container_mutation_fuzz_asan PRIVATE halo_zlib_native halo_crypto_native)

add_library(halo_lzma_native native/halo_lzma.cpp)
target_compile_options(halo_lzma_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_lzma_native PUBLIC halo_crypto_native)

add_executable(halo_lzma_test native/halo_lzma_test.cpp)
target_compile_options(halo_lzma_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_lzma_test PRIVATE halo_lzma_native)

add_executable(halo_lzma_test_asan native/halo_lzma_test.cpp native/halo_lzma.cpp)
target_compile_options(halo_lzma_test_asan PRIVATE -O1 -g -Wall -Wextra -Wpedantic -fno-omit-frame-pointer -fsanitize=address,undefined)
target_link_options(halo_lzma_test_asan PRIVATE -fsanitize=address,undefined)
target_link_libraries(halo_lzma_test_asan PRIVATE halo_crypto_native)

add_library(halo_png_structure_native native/halo_png_structure.cpp)
target_compile_options(halo_png_structure_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_png_structure_native PRIVATE halo_zlib_native halo_lzma_native)

add_executable(halo_png_structure_probe native/halo_png_structure_probe.cpp)
target_compile_options(halo_png_structure_probe PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_png_structure_probe PRIVATE halo_png_structure_native)

add_executable(halo_png_structure_probe_asan native/halo_png_structure_probe.cpp native/halo_png_structure.cpp)
target_compile_options(halo_png_structure_probe_asan PRIVATE -O1 -g -Wall -Wextra -Wpedantic -fno-omit-frame-pointer -fsanitize=address,undefined)
target_link_options(halo_png_structure_probe_asan PRIVATE -fsanitize=address,undefined)
target_link_libraries(halo_png_structure_probe_asan PRIVATE halo_zlib_native halo_lzma_native)

add_library(halo_cm_native native/halo_cm.cpp)
target_compile_options(halo_cm_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_cm_tool native/halo_cm_tool.cpp)
target_compile_options(halo_cm_tool PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_cm_tool PRIVATE halo_cm_native)

add_executable(halo_cm_test native/halo_cm_test.cpp)
target_compile_options(halo_cm_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_cm_test PRIVATE halo_cm_native)

add_library(halo_cm2_native native/halo_cm2.cpp)
target_compile_options(halo_cm2_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_cm2_test native/halo_cm2_test.cpp)
target_compile_options(halo_cm2_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_cm2_test PRIVATE halo_cm2_native)

add_library(halo_cm3_native native/halo_cm3.cpp native/halo_cm3_prior.cpp)
target_compile_options(halo_cm3_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_executable(halo_cm3_test native/halo_cm3_test.cpp)
target_compile_options(halo_cm3_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_cm3_test PRIVATE halo_cm3_native)

add_library(halo_bio_common_native native/halo_bio_common.cpp)
target_include_directories(halo_bio_common_native PUBLIC native)
target_compile_options(halo_bio_common_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bio_common_native PUBLIC halo_zstd_native halo_lzma_native halo_deflate_replay_native halo_checksum_native pthread)

add_library(halo_fastq_codec_native native/halo_fastq_codec.cpp)
target_include_directories(halo_fastq_codec_native PUBLIC native)
target_compile_options(halo_fastq_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_fastq_codec_native PUBLIC halo_bio_common_native)

add_library(halo_vcf_codec_native native/halo_vcf_codec.cpp)
target_include_directories(halo_vcf_codec_native PUBLIC native)
target_compile_options(halo_vcf_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_vcf_codec_native PUBLIC halo_bio_common_native)

add_library(halo_bed_codec_native native/halo_bed_codec.cpp)
target_include_directories(halo_bed_codec_native PUBLIC native)
target_compile_options(halo_bed_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bed_codec_native PUBLIC halo_bio_common_native)

add_library(halo_bam_codec_native native/halo_bam_codec.cpp)
target_include_directories(halo_bam_codec_native PUBLIC native)
target_compile_options(halo_bam_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bam_codec_native PUBLIC halo_fastq_codec_native halo_bio_common_native)

add_library(halo_pdb_codec_native native/halo_pdb_codec.cpp)
target_include_directories(halo_pdb_codec_native PUBLIC native)
target_compile_options(halo_pdb_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_pdb_codec_native PUBLIC halo_bio_common_native)

add_library(halo_sc_codec_native native/halo_sc_codec.cpp)
target_include_directories(halo_sc_codec_native PUBLIC native)
target_compile_options(halo_sc_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_sc_codec_native PUBLIC halo_bio_common_native)

add_library(halo_msa_codec_native native/halo_msa_codec.cpp)
target_include_directories(halo_msa_codec_native PUBLIC native)
target_compile_options(halo_msa_codec_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_msa_codec_native PUBLIC halo_bio_common_native)

add_executable(halo_hpd1_test native/halo_hpd1_test.cpp)
target_compile_options(halo_hpd1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hpd1_test PRIVATE halo_pdb_codec_native halo_crypto_native)
add_test(NAME halo_hpd1_test COMMAND halo_hpd1_test)
set_tests_properties(halo_hpd1_test PROPERTIES TIMEOUT 120)

add_executable(halo_hsc1_test native/halo_hsc1_test.cpp)
target_compile_options(halo_hsc1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hsc1_test PRIVATE halo_sc_codec_native halo_crypto_native)
add_test(NAME halo_hsc1_test COMMAND halo_hsc1_test)
set_tests_properties(halo_hsc1_test PROPERTIES TIMEOUT 120)

add_executable(halo_hms1_test native/halo_hms1_test.cpp)
target_compile_options(halo_hms1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hms1_test PRIVATE halo_msa_codec_native halo_crypto_native)
add_test(NAME halo_hms1_test COMMAND halo_hms1_test)
set_tests_properties(halo_hms1_test PROPERTIES TIMEOUT 120)

add_executable(halo_hfq1_test native/halo_hfq1_test.cpp)
target_compile_options(halo_hfq1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hfq1_test PRIVATE halo_fastq_codec_native halo_crypto_native)

add_executable(halo_hvc1_test native/halo_hvc1_test.cpp)
target_compile_options(halo_hvc1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hvc1_test PRIVATE halo_vcf_codec_native halo_crypto_native)

add_executable(halo_hbg1_test native/halo_hbg1_test.cpp)
target_compile_options(halo_hbg1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hbg1_test PRIVATE halo_bed_codec_native halo_crypto_native)
add_test(NAME halo_hbg1_test COMMAND halo_hbg1_test)
set_tests_properties(halo_hbg1_test PROPERTIES TIMEOUT 120)

add_executable(halo_hbm1_test native/halo_hbm1_test.cpp)
target_compile_options(halo_hbm1_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hbm1_test PRIVATE halo_bam_codec_native halo_crypto_native)
add_test(NAME halo_hbm1_test COMMAND halo_hbm1_test)
set_tests_properties(halo_hbm1_test PROPERTIES TIMEOUT 120)
add_dependencies(halo_hfq1_test halo_archive_cli)
add_test(NAME halo_hfq1_test COMMAND halo_hfq1_test $<TARGET_FILE:halo_archive_cli>)
set_tests_properties(halo_hfq1_test PROPERTIES TIMEOUT 300)

add_library(halo_bio_registry_native native/halo_bio_registry.cpp)
target_include_directories(halo_bio_registry_native PUBLIC native)
target_compile_options(halo_bio_registry_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bio_registry_native PUBLIC
  halo_bio_common_native
  halo_fastq_codec_native
  halo_vcf_codec_native
  halo_bed_codec_native
  halo_bam_codec_native
  halo_pdb_codec_native
  halo_sc_codec_native
  halo_msa_codec_native
)

add_executable(halo_archive_cli
  native/halo_archive_cli.cpp
  native/halo_mcp.cpp
  native/halo_gguf_weight_codec.cpp
  native/halo_safetensors_weight_codec.cpp
)
target_compile_definitions(halo_archive_cli PRIVATE HALO_WEIGHT_CODEC_LIBRARY)
target_compile_options(halo_archive_cli PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_archive_cli PRIVATE halo_query_native halo_cm_native halo_cm2_native halo_cm3_native halo_png_structure_native halo_zstd_native halo_mover_native halo_crypto_native halo_bio_registry_native pthread)

add_library(halo_auto_plan_native native/halo_auto_plan.cpp)
target_compile_options(halo_auto_plan_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_auto_plan_test native/halo_auto_plan_test.cpp)
target_compile_options(halo_auto_plan_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_auto_plan_test PRIVATE halo_auto_plan_native)

enable_testing()
add_test(NAME halo_mover_test COMMAND halo_mover_test)
add_test(NAME halo_zstd_test COMMAND halo_zstd_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/zstd")
add_test(NAME halo_lzma_test COMMAND halo_lzma_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/lzma")
add_executable(halo_zlib_test native/halo_zlib_test.cpp)
target_link_libraries(halo_zlib_test PRIVATE halo_zlib_native)
add_test(NAME halo_zlib_test COMMAND halo_zlib_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/zlib")
add_test(NAME halo_auto_plan_test COMMAND halo_auto_plan_test)
add_test(NAME halo_cm_test COMMAND halo_cm_test)
add_test(NAME halo_cm2_test COMMAND halo_cm2_test)
add_test(NAME halo_cm3_test COMMAND halo_cm3_test)
set_tests_properties(halo_cm3_test PROPERTIES TIMEOUT 600)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_cm3_prior_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/prime/test_cm3_prior.py $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli> ${CMAKE_CURRENT_SOURCE_DIR}/native/halo_cm3_prior.bin)
  set_tests_properties(halo_cm3_prior_test PROPERTIES TIMEOUT 1200)
  add_test(NAME halo_zstd_compat_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zstd.py $<TARGET_FILE:halo_zstd_test>)
  add_test(NAME halo_zstd_sync_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_zstd_sync.py $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_sync_cli>)
  add_test(NAME halo_zlib_integration_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/zlib/check_integration.py $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_png_structure_probe>)
  add_test(NAME halo_mcp_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mcp/test_mcp.py $<TARGET_FILE:halo_archive_cli>)
  add_test(NAME halo_native_llm_lane_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/hdet1-golden/test_native_lane.py $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
  set_tests_properties(halo_native_llm_lane_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()

add_executable(halo_sync_cli native/halo_sync_cli.cpp native/halo_sync.cpp)
target_compile_options(halo_sync_cli PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_sync_cli PRIVATE halo_container_native halo_core_native halo_checksum_native halo_zstd_native halo_crypto_native)

add_executable(halo_bench_container native/halo_bench_container.cpp)
target_compile_options(halo_bench_container PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_container PRIVATE halo_container_native)

add_executable(halo_bench_codec_axis native/halo_bench_codec_axis.cpp)
target_compile_options(halo_bench_codec_axis PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_codec_axis PRIVATE halo_container_native halo_zlib_native halo_crypto_native)

add_executable(halo_bench_text_math native/halo_bench_text_math.cpp)
target_compile_options(halo_bench_text_math PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_text_math PRIVATE halo_container_native halo_zlib_native)

add_executable(halo_bench_image native/halo_bench_image.cpp)
target_compile_options(halo_bench_image PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_image PRIVATE halo_container_native)

add_executable(halo_bench_search native/halo_bench_search.cpp)
target_compile_options(halo_bench_search PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_search PRIVATE halo_container_native)

add_executable(halo_bench_weight native/halo_bench_weight.cpp)
target_compile_options(halo_bench_weight PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_weight PRIVATE halo_container_native)

add_executable(halo_bench_research native/halo_bench_research.cpp)
target_compile_options(halo_bench_research PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bench_research PRIVATE halo_container_native)

add_executable(halo_weight_research native/halo_weight_research.cpp)
target_compile_options(halo_weight_research PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_weight_research PRIVATE halo_container_native halo_crypto_native)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/native/halo_det_infer.cpp")
  add_executable(halo_det_roundtrip
    native/halo_det_roundtrip.cpp
    native/halo_det_codec.cpp
    native/halo_det_infer.cpp
    native/halo_rans.cpp)
  target_compile_options(halo_det_roundtrip PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
  target_link_libraries(halo_det_roundtrip PRIVATE halo_core_native halo_hdet1_engine_native halo_hdet1_bpe_native halo_crypto_native)
  add_executable(halo_det_golden
    native/halo_det_golden.cpp
    native/halo_det_infer.cpp)
  target_compile_options(halo_det_golden PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
  target_link_libraries(halo_det_golden PRIVATE halo_hdet1_engine_native halo_hdet1_bpe_native halo_crypto_native)
  add_executable(tools_gen_hdet1_tables native/tools_gen_hdet1_tables.cpp)
  target_compile_options(tools_gen_hdet1_tables PRIVATE -O2 -Wall -Wextra -Wpedantic)
  target_link_libraries(tools_gen_hdet1_tables PRIVATE halo_crypto_native)
  add_executable(hdet1_bench
    native/hdet1_bench.cpp
    native/halo_det_infer.cpp)
  target_compile_options(hdet1_bench PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
  target_link_libraries(hdet1_bench PRIVATE halo_hdet1_engine_native halo_hdet1_bpe_native halo_crypto_native)
  add_custom_target(bench-hdet1 DEPENDS halo_det_roundtrip)
  # The shipped neural archive lane uses HALO's standalone integer engine.
  target_sources(halo_archive_cli PRIVATE
    native/halo_det_codec.cpp
    native/halo_det_infer.cpp
    native/halo_rans.cpp)
  target_link_libraries(halo_archive_cli PRIVATE halo_hdet1_engine_native halo_hdet1_bpe_native)
  target_compile_definitions(halo_archive_cli PRIVATE HALO_HAS_DET_CODEC)
endif()

add_executable(halo_cli native/halo_cli.cpp)
target_compile_options(halo_cli PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(demo_compare native/demo_compare.cpp)
target_compile_options(demo_compare PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(demo_compare PRIVATE halo_zlib_native)

add_executable(demo_server native/demo_server.cpp native/demo_compare.cpp)
target_compile_definitions(demo_server PRIVATE HALO_DEMO_COMPARE_LIBRARY)
target_compile_options(demo_server PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(demo_server PRIVATE halo_zlib_native pthread)


# External knowledge-pack archive round trips (Python standard library only).
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_prime_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/prime/test_prime.py $<TARGET_FILE:halo_archive_cli>)
  set_tests_properties(halo_prime_test PROPERTIES TIMEOUT 600)
  add_test(NAME halo_crypto_archives_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/crypto/test_crypto_archives.py $<TARGET_FILE:halo_archive_cli>)
  set_tests_properties(halo_crypto_archives_test PROPERTIES TIMEOUT 300)
endif()

# Stable logical archive identity and safe size-only optimization.
add_executable(halo_living_archive_test native/halo_living_archive_test.cpp)
target_compile_options(halo_living_archive_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_living_archive_test PRIVATE halo_container_native halo_crypto_native)
add_dependencies(halo_living_archive_test halo_archive_cli halo_cli)
add_test(NAME halo_living_archive_test COMMAND halo_living_archive_test $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_cli>)
set_tests_properties(halo_living_archive_test PROPERTIES TIMEOUT 300)

# Frozen integer compression-model VM; intentionally not an archive codec yet.
add_library(halo_vm_native native/halo_vm.cpp)
target_compile_options(halo_vm_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)

add_executable(halo_vm_test native/halo_vm_test.cpp)
target_compile_options(halo_vm_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_compile_definitions(halo_vm_test PRIVATE HALO_VM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(halo_vm_test PRIVATE halo_vm_native halo_cm_native)
add_test(NAME halo_vm_test COMMAND halo_vm_test)
set_tests_properties(halo_vm_test PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)

# Codec 17 carries verified builtin, patched or embedded HVM1 models.
target_link_libraries(halo_vm_native PUBLIC halo_cm_native halo_crypto_native)
target_link_libraries(halo_archive_cli PRIVATE halo_vm_native)
add_executable(halo_hvm_codec_test native/halo_hvm_codec_test.cpp)
target_compile_options(halo_hvm_codec_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_hvm_codec_test PRIVATE halo_vm_native halo_container_native)
add_dependencies(halo_hvm_codec_test halo_archive_cli)
add_test(NAME halo_hvm_codec_test COMMAND halo_hvm_codec_test $<TARGET_FILE:halo_archive_cli>)
set_tests_properties(halo_hvm_codec_test PROPERTIES TIMEOUT 600)

# Byte-exact gzip/zlib/ZIP expansion; native codecs only.
add_library(halo_container_lane_native native/halo_container_lane.cpp)
target_compile_options(halo_container_lane_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_lane_native PUBLIC halo_deflate_replay_native halo_cm2_native halo_cm3_native halo_checksum_native)
target_link_libraries(halo_archive_cli PRIVATE halo_container_lane_native)
add_executable(halo_container_lane_test native/halo_container_lane_test.cpp)
target_compile_options(halo_container_lane_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_container_lane_test PRIVATE halo_container_lane_native)
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_container_lane_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/containers/test_containers.py $<TARGET_FILE:halo_container_lane_test>)
  set_tests_properties(halo_container_lane_test PROPERTIES TIMEOUT 1200)
endif()

# Single-file tar contexts and bounded CDC slice groups.
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_tar_test COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tar/test_tar.py $<TARGET_FILE:halo_archive_cli>)
  set_tests_properties(halo_tar_test PROPERTIES TIMEOUT 2400)
endif()

# Dependency-free RFC 1951 encoder, bounded inflater and exact replay recipes.
add_library(halo_deflate_replay_native native/halo_deflate_replay.cpp)
target_compile_options(halo_deflate_replay_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_executable(halo_deflate_replay_test native/halo_deflate_replay_test.cpp)
target_compile_options(halo_deflate_replay_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_deflate_replay_test PRIVATE halo_deflate_replay_native)
add_test(NAME halo_deflate_replay_test COMMAND halo_deflate_replay_test)
set_tests_properties(halo_deflate_replay_test PROPERTIES TIMEOUT 1200)
add_test(NAME halo_deflate_replay_large_bound COMMAND halo_deflate_replay_test --large-bound)
set_tests_properties(halo_deflate_replay_large_bound PROPERTIES TIMEOUT 120)
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_deflate_replay_vectors COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/native/halo_deflate_replay_vectors.py $<TARGET_FILE:halo_deflate_replay_test>)
  set_tests_properties(halo_deflate_replay_vectors PROPERTIES TIMEOUT 1200)
endif()

# Native JSON metadata must retain the historical signed dump bytes.
add_executable(halo_json_test native/halo_json_test.cpp)
target_compile_options(halo_json_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_test(NAME halo_json_test COMMAND halo_json_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/json/golden.json)

# The prior is stored once as binary; generate portable C++ literals on the host.
set(HALO_CM3_PRIOR_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/generated/halo_cm3_prior.inc")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_command(OUTPUT "${HALO_CM3_PRIOR_INCLUDE}"
  COMMAND "${CMAKE_COMMAND}"
    "-DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/native/halo_cm3_prior.bin"
    "-DOUTPUT=${HALO_CM3_PRIOR_INCLUDE}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateCm3Prior.cmake"
  DEPENDS native/halo_cm3_prior.bin cmake/GenerateCm3Prior.cmake
  VERBATIM)
target_sources(halo_cm3_native PRIVATE "${HALO_CM3_PRIOR_INCLUDE}")
set_source_files_properties(native/halo_cm3_prior.cpp PROPERTIES
  OBJECT_DEPENDS "${HALO_CM3_PRIOR_INCLUDE}")
target_include_directories(halo_cm3_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")

# Explicit opt-in: normal builds do not need cross compilers, QEMU or Python.
option(HALO_ENABLE_CROSS_TESTS "Add the cross-determinism target (see tests/cross)" OFF)
if(HALO_ENABLE_CROSS_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_custom_target(cross-test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cross/run.py"
      --work-dir /tmp/halo-build-CrossArch --architectures aarch64
    USES_TERMINAL VERBATIM)
endif()

# One harness, many decoder targets. halo_fuzz_replay replays committed regression inputs
# (tests/fuzz-regressions/<target>/) in every normal build.
set(HALO_FUZZ_LIBS halo_cm_native halo_cm2_native halo_cm3_native halo_container_lane_native
    halo_deflate_replay_native halo_fastq_codec_native halo_vcf_codec_native halo_bed_codec_native halo_bam_codec_native halo_lzma_native halo_png_structure_native halo_vm_native
    halo_zlib_native halo_zstd_native halo_mover_native halo_query_native halo_crypto_native)
add_executable(halo_fuzz_replay fuzz/halo_fuzz.cpp native/halo_mcp.cpp)
target_compile_definitions(halo_fuzz_replay PRIVATE HALO_FUZZ_STANDALONE)
target_compile_options(halo_fuzz_replay PRIVATE ${HALO_OPT_LIST} -Wall -Wextra)
target_link_libraries(halo_fuzz_replay PRIVATE ${HALO_FUZZ_LIBS})
file(GLOB HALO_FUZZ_REGRESSION_DIRS LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/tests/fuzz-regressions/*")
foreach(dir IN LISTS HALO_FUZZ_REGRESSION_DIRS)
  if(IS_DIRECTORY "${dir}")
    get_filename_component(target "${dir}" NAME)
    file(GLOB inputs "${dir}/*")
    if(inputs)
      add_test(NAME halo_fuzz_regression_${target} COMMAND halo_fuzz_replay ${target} ${inputs})
    endif()
  endif()
endforeach()
if(HALO_FUZZ)
  add_executable(halo_fuzz fuzz/halo_fuzz.cpp native/halo_mcp.cpp)
  target_link_options(halo_fuzz PRIVATE -fsanitize=fuzzer)
  target_link_libraries(halo_fuzz PRIVATE ${HALO_FUZZ_LIBS})
  add_executable(halo_fuzz_seeds fuzz/make_seeds.cpp)
  target_link_libraries(halo_fuzz_seeds PRIVATE ${HALO_FUZZ_LIBS} halo_checksum_native)
endif()

# Compact seekable indexes and committed HIDX2/MAN1 read compatibility.
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_index_compact
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/index/test_index.py"
      $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
  set_tests_properties(halo_index_compact PROPERTIES TIMEOUT 180)
  add_test(NAME halo_hatch_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/hatch/test_hatch.py" $<TARGET_FILE:halo_archive_cli>)
  set_tests_properties(halo_hatch_test PROPERTIES TIMEOUT 300)
endif()

# Compact index blocks use HALO's in-tree RFC 8878 encoder/decoder.
target_link_libraries(halo_container_native PUBLIC halo_zstd_native)

add_executable(halo_index_bounds_test tests/index/test_index.cpp)
target_link_libraries(halo_index_bounds_test PRIVATE halo_container_native)
target_compile_options(halo_index_bounds_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_test(NAME halo_index_bounds COMMAND halo_index_bounds_test)

# Gem #10 (LRC 16,12,6) and Gem #10b (3-wise Binary Fuse Filter in HIDX4).
add_executable(halo_lrc_fuse_test native/halo_lrc_fuse_test.cpp)
target_link_libraries(halo_lrc_fuse_test PRIVATE halo_container_native halo_core_native halo_zstd_native halo_crypto_native)
target_compile_options(halo_lrc_fuse_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_test(NAME halo_lrc_fuse_test COMMAND halo_lrc_fuse_test)

# This sanitizer target compiles the container directly instead of linking it.
target_link_libraries(halo_container_mutation_fuzz_asan PRIVATE halo_zstd_native)

# Reversible executable branch filters (codecs 25/26 bcj-zstd / bcj-xz).
add_library(halo_bcj_native native/halo_bcj.cpp)
target_include_directories(halo_bcj_native PUBLIC native)
target_compile_options(halo_bcj_native PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_archive_cli PRIVATE halo_bcj_native halo_lzma_native)
add_executable(halo_bcj_test native/halo_bcj_test.cpp)
target_compile_options(halo_bcj_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
target_link_libraries(halo_bcj_test PRIVATE halo_bcj_native)
add_dependencies(halo_bcj_test halo_archive_cli)
add_test(NAME halo_bcj_test COMMAND halo_bcj_test $<TARGET_FILE:halo_archive_cli>)
set_tests_properties(halo_bcj_test PROPERTIES TIMEOUT 600)

# Cross-file solid zstd groups for binary data (hot + default profile, dedup, in-place).
if(Python3_Interpreter_FOUND)
  add_test(NAME halo_binary_groups_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/binary/test_binary_groups.py"
      $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
  set_tests_properties(halo_binary_groups_test PROPERTIES TIMEOUT 600)
  add_test(NAME halo_bcj_selection_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/binary/test_bcj_selection.py"
      $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
  set_tests_properties(halo_bcj_selection_test PROPERTIES TIMEOUT 600)

# Archive bytes are independent of the worker count (--jobs) for pack; parallel unpack/verify decode.
  add_test(NAME halo_parallel_units_test
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/parallel/test_parallel_units.py"
      $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
  set_tests_properties(halo_parallel_units_test PROPERTIES TIMEOUT 1800)
endif()

# HSEM1: semantic evidence index written by the HLN6 document pass (opt-in `pack --hsem`).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/native/halo_det_infer.cpp")
  target_sources(halo_archive_cli PRIVATE native/halo_hsem.cpp)
  add_executable(halo_hsem_test tests/hsem/halo_hsem_test.cpp native/halo_hsem.cpp native/halo_det_infer.cpp)
  target_include_directories(halo_hsem_test PRIVATE native)
  target_compile_options(halo_hsem_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
  target_link_libraries(halo_hsem_test PRIVATE halo_hdet1_engine_native halo_hdet1_bpe_native halo_crypto_native)
  add_test(NAME halo_hsem_unit_test COMMAND halo_hsem_test)

  add_executable(halo_hdet2_test native/halo_hdet2_test.cpp native/halo_det_codec.cpp native/halo_det_infer.cpp native/halo_rans.cpp)
  target_include_directories(halo_hdet2_test PRIVATE native)
  target_compile_options(halo_hdet2_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
  target_link_libraries(halo_hdet2_test PRIVATE halo_hdet1_engine_native halo_hdet1_bpe_native halo_crypto_native)
  add_test(NAME halo_hdet2_test COMMAND halo_hdet2_test)
  if(Python3_Interpreter_FOUND)
    add_test(NAME halo_tenx_upgrades_test
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tenx_upgrades.py"
        $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_container_cli>)
    set_tests_properties(halo_tenx_upgrades_test PROPERTIES TIMEOUT 300)
  endif()
  if(Python3_Interpreter_FOUND)
    # Passage plan parity with tools/hsem/passages.py, hostile-section bounds; model-backed identity checks skip without the pinned GGUF.
    add_test(NAME halo_hsem_test
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/hsem/test_hsem.py"
        $<TARGET_FILE:halo_archive_cli> $<TARGET_FILE:halo_hsem_test> $<TARGET_FILE:halo_container_cli>)
    set_tests_properties(halo_hsem_test PROPERTIES TIMEOUT 3600)
  endif()
endif()

# Gem #5 (Open-Syncmer Randstrobe Bottom-64 Sketch) & Gem #11 (Ex-FOCuS Integer Changepoint Segmenter).
add_executable(halo_sketch_test native/halo_sketch_test.cpp)
target_include_directories(halo_sketch_test PRIVATE native)
target_compile_options(halo_sketch_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_test(NAME halo_sketch_test COMMAND halo_sketch_test)

# Gem #14 (Exact-Integer PGM-Index & LaVector piecewise linear indexing).
add_executable(halo_pgm_test native/halo_pgm_test.cpp)
target_include_directories(halo_pgm_test PRIVATE native)
target_compile_options(halo_pgm_test PRIVATE ${HALO_OPT_LIST} -Wall -Wextra -Wpedantic)
add_test(NAME halo_pgm_test COMMAND halo_pgm_test)
