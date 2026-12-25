cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1201 gfx1151)
endif()

project(unholy LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# No C++20 modules; without this CMake 4 wants clang-scan-deps for every try_compile.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(hip REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
# cpp-httplib, header-only, without TLS (its CMake config would pull in OpenSSL).
pkg_check_modules(HTTPLIB REQUIRED IMPORTED_TARGET httplib)
pkg_check_modules(TURBOJPEG REQUIRED IMPORTED_TARGET libturbojpeg)
pkg_check_modules(LIBPNG REQUIRED IMPORTED_TARGET libpng)
pkg_check_modules(LIBWEBP REQUIRED IMPORTED_TARGET libwebp)

add_compile_options(-Wall -Wextra -Wno-unused-parameter)
# therock-sdk-nix's clang wrapper appends its link flags to compile-only invocations too.
add_compile_options(-Wno-unused-command-line-argument)

# Host-only pieces (no device code): sysfs topology, checkpoints.
add_library(unholy_host STATIC
  src/hw/pci.cpp
  src/model/safetensors.cpp
  src/model/family.cpp
  src/model/nemochonk.cpp
)
target_include_directories(unholy_host PUBLIC src third_party)

add_executable(unholy-ckpt tools/ckpt/main.cpp)
target_link_libraries(unholy-ckpt PRIVATE unholy_host)

# unholy-probe: topology, verified transports, signalling latency.
add_executable(unholy-probe tools/probe/probe.hip)
set_source_files_properties(tools/probe/probe.hip PROPERTIES LANGUAGE HIP)
target_link_libraries(unholy-probe PRIVATE unholy_host hip::host)

# Serving text layer: JSON, tokenizer (PCRE2 pre-tokenizer), the chat formats. No device code.
add_library(unholy_text STATIC
  src/text/json.cpp
  src/text/tokenizer.cpp
  src/text/hy4_chat.cpp
  src/text/nemochonk_chat.cpp
)
target_include_directories(unholy_text PUBLIC src)
target_link_libraries(unholy_text PUBLIC PkgConfig::PCRE2)

add_executable(unholy-text-test tools/text_test/main.cpp)
target_link_libraries(unholy-text-test PRIVATE unholy_text)
add_executable(unholy-hy4-parse-test tools/text_test/hy4_parse_test.cpp)
target_link_libraries(unholy-hy4-parse-test PRIVATE unholy_text)

# Image loading and preprocessing for the vision encoders (decode, the reference processors' resizes, patches,
# token layouts). No device code.
add_library(unholy_vision STATIC src/vision/image.cpp)
target_include_directories(unholy_vision PUBLIC src)
target_link_libraries(unholy_vision PUBLIC PkgConfig::TURBOJPEG PkgConfig::LIBPNG PkgConfig::LIBWEBP)
add_executable(unholy-vision-test tools/vision_test/main.cpp)
target_link_libraries(unholy-vision-test PRIVATE unholy_vision unholy_text)
add_executable(unholy-hy4-preprocess tools/hy4_preprocess/main.cpp)
target_link_libraries(unholy-hy4-preprocess PRIVATE unholy_vision)

# Scheduler / sampler: host-only, tested against a fake model.
add_library(unholy_sched STATIC
  src/engine/engine.cpp
  src/engine/prefix_store.cpp
  src/engine/sampler.cpp
  src/engine/expert_cache.cpp
)
target_include_directories(unholy_sched PUBLIC src)
find_package(Threads REQUIRED)
target_link_libraries(unholy_sched PUBLIC Threads::Threads)

add_executable(unholy-sampler-test tools/sampler_test/main.cpp)
target_link_libraries(unholy-sampler-test PRIVATE unholy_sched)
add_executable(unholy-sched-test tools/sched_test/main.cpp)
target_link_libraries(unholy-sched-test PRIVATE unholy_sched)
add_executable(unholy-expert-cache-test tools/expert_cache_test/main.cpp)
target_link_libraries(unholy-expert-cache-test PRIVATE unholy_sched)

# Kernels the models share (reference kernels, WMMA GEMMs, GEMVs, MoE dispatch, MXFP4 experts, MLA attention and
# routing, vision tower kernels) and the checkpoint uploader.
add_library(unholy_kernels STATIC
  src/kernels/ref_gemm.hip
  src/kernels/ref_elem.hip
  src/kernels/ref_attn.hip
  src/kernels/ref_moe.hip
  src/kernels/ref_glm.hip
  src/kernels/gemm_wmma.hip
  src/kernels/moe_dispatch.hip
  src/kernels/gemv.hip
  src/kernels/mx_moe.hip
  src/kernels/glm_fast.hip
  src/kernels/vision.hip
  src/model/loader.hip
)
target_include_directories(unholy_kernels PUBLIC src third_party)
target_link_libraries(unholy_kernels PUBLIC unholy_host unholy_vision hip::host)

# Hy4 flash (DESIGN.md, "Hy4 flash"; TP2: docs/PLAN-hy4-tp2.md).
add_library(unholy_hy4 STATIC
  src/kernels/hy4.hip
  src/kernels/tp.hip
  src/model/hy4.hip
  src/model/hy4_fast.hip
  src/model/hy4_vision.hip
)
target_include_directories(unholy_hy4 PUBLIC src third_party)
target_link_libraries(unholy_hy4 PUBLIC unholy_kernels)

add_executable(unholy-hy4-ref tools/hy4_ref/main.hip)
target_link_libraries(unholy-hy4-ref PRIVATE unholy_hy4)
install(TARGETS unholy-probe unholy-ckpt unholy-hy4-ref RUNTIME DESTINATION bin)

# Engine: Hy4's placement and its resident multi-device model.
add_library(unholy_engine STATIC
  src/engine/plan.cpp
  src/engine/hy4_resident.hip
)
set_source_files_properties(src/engine/plan.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(unholy_engine PUBLIC src third_party)
target_link_libraries(unholy_engine PUBLIC unholy_kernels unholy_hy4 unholy_sched)

add_executable(unholy-hy4-dense-bench tools/hy4_dense_bench/main.hip)
target_link_libraries(unholy-hy4-dense-bench PRIVATE unholy_hy4)
add_executable(unholy-hy4-gemv-bench tools/hy4_gemv_bench/main.hip)
target_link_libraries(unholy-hy4-gemv-bench PRIVATE unholy_hy4)
add_executable(unholy-hy4-engram-bench tools/hy4_engram_bench/main.cpp)
target_link_libraries(unholy-hy4-engram-bench PRIVATE unholy_hy4)
add_executable(unholy-hy4-resident-test tools/hy4_resident_test/main.cpp)
target_link_libraries(unholy-hy4-resident-test PRIVATE unholy_engine)

# NemoChonk Nano on one device (docs/PLAN-nemochonk-nano.md).
add_library(unholy_nemochonk STATIC
  src/kernels/nemochonk.hip
  src/engine/nemochonk_model.hip
)
target_include_directories(unholy_nemochonk PUBLIC src third_party)
target_link_libraries(unholy_nemochonk PUBLIC unholy_kernels unholy_vision)
add_executable(unholy-nemochonk-test tools/nemochonk_test/main.cpp)
set_source_files_properties(tools/nemochonk_test/main.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(unholy-nemochonk-test PRIVATE unholy_nemochonk unholy_text)

# The server: OpenAI-compatible HTTP frontend + the `unholy` binary.
add_library(unholy_server STATIC src/server/openai.cpp)
target_include_directories(unholy_server PUBLIC src)
target_link_libraries(unholy_server PUBLIC unholy_text unholy_sched unholy_vision PkgConfig::HTTPLIB)

add_executable(unholy tools/unholy/main.cpp)
set_source_files_properties(tools/unholy/main.cpp PROPERTIES LANGUAGE HIP)
target_compile_definitions(unholy PRIVATE UNHOLY_DATA_DIR="${CMAKE_INSTALL_PREFIX}/share/unholy")
target_link_libraries(unholy PRIVATE unholy_server unholy_engine unholy_nemochonk)

add_executable(unholy-server-test tools/server_test/main.cpp)
target_link_libraries(unholy-server-test PRIVATE unholy_server)
install(TARGETS unholy unholy-text-test unholy-sched-test unholy-expert-cache-test unholy-vision-test unholy-server-test
        RUNTIME DESTINATION bin)
install(FILES data/expert_profile_hy4_code4k.txt data/expert_profile_hy4_mixed.txt data/nemochonk_draft_shortlist.txt
        DESTINATION share/unholy)

add_executable(unholy-curve tools/bench/curve.hip)
target_link_libraries(unholy-curve PRIVATE unholy_engine)
add_executable(unholy-allreduce-bench tools/bench/allreduce.hip)
target_link_libraries(unholy-allreduce-bench PRIVATE hip::host)

add_executable(unholy-mx-test tools/kernel_test/mx_moe.hip)
target_link_libraries(unholy-mx-test PRIVATE unholy_kernels)
add_executable(unholy-gemv-test tools/kernel_test/gemv.hip)
target_link_libraries(unholy-gemv-test PRIVATE unholy_kernels)
add_executable(unholy-nc-gemm-test tools/kernel_test/nc_gemm.hip)
target_link_libraries(unholy-nc-gemm-test PRIVATE unholy_nemochonk)
add_executable(unholy-nc-indexer-test tools/kernel_test/nc_indexer.hip)
target_link_libraries(unholy-nc-indexer-test PRIVATE unholy_nemochonk)
add_executable(unholy-nc-mxfp8-test tools/kernel_test/nc_mxfp8.hip)
target_link_libraries(unholy-nc-mxfp8-test PRIVATE unholy_nemochonk)
add_executable(unholy-hy4-topk-test tools/kernel_test/hy4_topk.hip)
target_link_libraries(unholy-hy4-topk-test PRIVATE unholy_hy4 unholy_kernels)
