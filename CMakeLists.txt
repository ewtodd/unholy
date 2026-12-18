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

# Host-only pieces (no device code): sysfs topology, checkpoints, CPU references.
add_library(unholy_host STATIC
  src/hw/pci.cpp
  src/model/safetensors.cpp
  src/model/family.cpp
  src/model/nemochonk.cpp
  src/model/exl3.cpp
  src/model/native.cpp
  src/model/expert_pack.cpp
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
  src/text/chat.cpp
  src/text/glm_chat.cpp
  src/text/hy4_chat.cpp
  src/text/nemochonk_chat.cpp
)
target_include_directories(unholy_text PUBLIC src)
target_link_libraries(unholy_text PUBLIC PkgConfig::PCRE2)

add_executable(unholy-text-test tools/text_test/main.cpp)
target_link_libraries(unholy-text-test PRIVATE unholy_text)
add_executable(unholy-glm-parse-test tools/text_test/glm_parse_test.cpp)
target_link_libraries(unholy-glm-parse-test PRIVATE unholy_text)
add_executable(unholy-hy4-parse-test tools/text_test/hy4_parse_test.cpp)
target_link_libraries(unholy-hy4-parse-test PRIVATE unholy_text)

# Image preprocessing for the vision encoder (decode, PIL-exact resize, patches, token layout). No device code.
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

# Reference kernels + the DSV4 reference model path.
add_library(unholy_ref STATIC
  src/kernels/ref_gemm.hip
  src/kernels/ref_elem.hip
  src/kernels/ref_attn.hip
  src/kernels/ref_moe.hip
  src/model/dsv4.hip
  src/model/forward_ref.hip
  src/model/loader.hip
  src/kernels/ref_exl3.hip
  src/kernels/exl3_moe.hip
  src/kernels/gemm_wmma.hip
  src/kernels/attn_wmma.hip
  src/kernels/hc_fast.hip
  src/kernels/elem_fast.hip
  src/kernels/moe_dispatch.hip
  src/kernels/gemv.hip
  src/kernels/indexer.hip
  src/kernels/mx_moe.hip
  src/kernels/dspark.hip
  src/kernels/vision.hip
  src/model/vision.hip
)
target_include_directories(unholy_ref PUBLIC src third_party)
target_link_libraries(unholy_ref PUBLIC unholy_host unholy_vision hip::host)

add_executable(unholy-layer-test tools/layer_test/main.hip)
target_link_libraries(unholy-layer-test PRIVATE unholy_ref)

install(TARGETS unholy-probe unholy-ckpt unholy-layer-test RUNTIME DESTINATION bin)

add_executable(unholy-ref-run tools/ref_run/main.hip)
target_link_libraries(unholy-ref-run PRIVATE unholy_ref)
install(TARGETS unholy-ref-run RUNTIME DESTINATION bin)

add_executable(unholy-batch-test tools/batch_test/main.hip)
target_link_libraries(unholy-batch-test PRIVATE unholy_ref)

# GLM-5.3-Flash reference path (docs/PLAN-glm-dsv41.md, G4).
add_library(unholy_glm STATIC
  src/kernels/ref_glm.hip
  src/model/glm5.hip
  src/model/glm5_forward.hip
  src/model/glm5_fast.hip
  src/model/glm5_vision.hip
  src/kernels/glm_fast.hip
)
target_include_directories(unholy_glm PUBLIC src third_party)
target_link_libraries(unholy_glm PUBLIC unholy_ref)

add_executable(unholy-glm-ref tools/glm_ref/main.hip)
target_link_libraries(unholy-glm-ref PRIVATE unholy_glm)
install(TARGETS unholy-glm-ref RUNTIME DESTINATION bin)

# Hy4 flash (DESIGN.md, "Hy4 flash"; TP2: docs/PLAN-hy4-tp2.md).
add_library(unholy_hy4 STATIC
  src/kernels/hy4.hip
  src/kernels/tp.hip
  src/model/hy4.hip
  src/model/hy4_fast.hip
  src/model/hy4_vision.hip
)
target_include_directories(unholy_hy4 PUBLIC src third_party)
target_link_libraries(unholy_hy4 PUBLIC unholy_glm)

add_executable(unholy-hy4-ref tools/hy4_ref/main.hip)
target_link_libraries(unholy-hy4-ref PRIVATE unholy_hy4)
install(TARGETS unholy-hy4-ref RUNTIME DESTINATION bin)

# Engine: placement, resident multi-device model.
add_library(unholy_engine STATIC
  src/engine/plan.cpp
  src/engine/resident.hip
  src/engine/glm5_resident.hip
  src/engine/hy4_resident.hip
)
set_source_files_properties(src/engine/plan.cpp PROPERTIES LANGUAGE HIP)
target_include_directories(unholy_engine PUBLIC src third_party)
target_link_libraries(unholy_engine PUBLIC unholy_ref unholy_glm unholy_hy4 unholy_sched)

add_executable(unholy-resident-test tools/resident_test/main.hip)
target_link_libraries(unholy-resident-test PRIVATE unholy_engine)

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
target_link_libraries(unholy_nemochonk PUBLIC unholy_glm unholy_vision)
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
install(FILES data/expert_profile_dsv4engine_code32k.txt data/expert_profile_unholy_mixed.txt
              data/expert_profile_unholy_code32k.txt data/expert_profile_glm53_mixed.txt
              data/expert_profile_glm53_broad.txt data/expert_profile_hy4_code4k.txt data/expert_profile_hy4_mixed.txt
              data/nemochonk_draft_shortlist.txt
              DESTINATION share/unholy)

# Requests through the engine on one thread (no HTTP): token-for-token comparisons of builds under concurrency.
add_executable(unholy-engine-batch tools/engine_batch/main.cpp)
set_source_files_properties(tools/engine_batch/main.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(unholy-engine-batch PRIVATE unholy_text unholy_sched unholy_engine)

add_executable(unholy-bench tools/bench/main.hip)
target_link_libraries(unholy-bench PRIVATE unholy_engine)

add_executable(unholy-indexer-test tools/kernel_test/indexer.hip)
target_link_libraries(unholy-indexer-test PRIVATE unholy_ref)

add_executable(unholy-exl3-gemm-test tools/kernel_test/exl3_gemm.hip)
target_link_libraries(unholy-exl3-gemm-test PRIVATE unholy_ref)

add_executable(unholy-curve tools/bench/curve.hip)
target_link_libraries(unholy-curve PRIVATE unholy_engine)
add_executable(unholy-allreduce-bench tools/bench/allreduce.hip)
target_link_libraries(unholy-allreduce-bench PRIVATE hip::host)

add_executable(unholy-glm-features tools/glm_features/main.hip)
target_link_libraries(unholy-glm-features PRIVATE unholy_engine)

add_executable(unholy-vit-test tools/kernel_test/vision.hip)
target_link_libraries(unholy-vit-test PRIVATE unholy_glm)
add_executable(unholy-dspark-test tools/kernel_test/dspark.hip)
target_link_libraries(unholy-dspark-test PRIVATE unholy_ref)
add_executable(unholy-mx-test tools/kernel_test/mx_moe.hip)
target_link_libraries(unholy-mx-test PRIVATE unholy_ref)
add_executable(unholy-gemv-test tools/kernel_test/gemv.hip)
target_link_libraries(unholy-gemv-test PRIVATE unholy_ref)
add_executable(unholy-attn-test tools/kernel_test/attn.hip)
target_link_libraries(unholy-attn-test PRIVATE unholy_ref)

# Expert pack (docs/PLAN-strix-only.md): the routed experts in the grouped kernels' layout, one slot per expert.
add_executable(unholy-expert-pack tools/expert_pack/main.cpp)
target_link_libraries(unholy-expert-pack PRIVATE unholy_host Threads::Threads)
add_executable(unholy-expert-pack-check tools/expert_pack/gpu_check.hip)
target_link_libraries(unholy-expert-pack-check PRIVATE unholy_ref)
add_executable(unholy-stream-test tools/stream_test/main.hip)
target_link_libraries(unholy-stream-test PRIVATE unholy_ref Threads::Threads)
add_executable(unholy-nc-gemm-test tools/kernel_test/nc_gemm.hip)
target_link_libraries(unholy-nc-gemm-test PRIVATE unholy_nemochonk)
