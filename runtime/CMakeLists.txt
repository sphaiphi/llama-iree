# runtime/CMakeLists.txt -- libllama-iree: all IREE C++ code behind include/llama-iree.h
cmake_minimum_required(VERSION 3.21)

if (NOT TARGET iree::runtime::unified)
    message(FATAL_ERROR "llama-iree: IREE runtime targets not found. Configure from the superproject root.")
endif()
foreach(v LLAMA_IREE_IREE_RELEASE LLAMA_IREE_SCHEMA_VERSION LLAMA_IREE_JSON_INCLUDE_DIR)
    if (NOT DEFINED ${v})
        message(FATAL_ERROR "llama-iree: ${v} is not set. Configure from the superproject root.")
    endif()
endforeach()
if (NOT EXISTS "${LLAMA_IREE_JSON_INCLUDE_DIR}/nlohmann/json.hpp")
    message(FATAL_ERROR "llama-iree: nlohmann/json.hpp not found in ${LLAMA_IREE_JSON_INCLUDE_DIR}")
endif()

find_package(Threads REQUIRED)

add_library(llama-iree STATIC
    include/llama-iree.h
    src/log.h
    src/log.cpp
    src/config.h
    src/config.cpp
    src/session.h
    src/session.cpp
    src/params.h
    src/params.cpp
    src/kv_pages.h
    src/kv_pages.cpp
    src/batch_split.h
    src/batch_split.cpp
    src/eval.h
    src/eval.cpp
    src/iree_api.cpp)
add_library(llama-iree::llama-iree ALIAS llama-iree)

target_include_directories(llama-iree
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(llama-iree SYSTEM PRIVATE ${LLAMA_IREE_JSON_INCLUDE_DIR})

target_compile_features(llama-iree PUBLIC c_std_11 cxx_std_17)
set_target_properties(llama-iree PROPERTIES
    POSITION_INDEPENDENT_CODE ON         # linked into libllama.so
    C_VISIBILITY_PRESET       hidden     # do not export IREE symbols from libllama
    CXX_VISIBILITY_PRESET     hidden
    VISIBILITY_INLINES_HIDDEN ON)

target_compile_definitions(llama-iree PRIVATE
    LLAMA_IREE_IREE_RELEASE="${LLAMA_IREE_IREE_RELEASE}"
    LLAMA_IREE_SCHEMA_VERSION=${LLAMA_IREE_SCHEMA_VERSION})

# IREE runtime, parameter loading (IRPA / safetensors / GGUF) and the io_parameters VM module.
# Names follow runtime/src/iree/**/CMakeLists.txt; check them at the pinned IREE release.
target_link_libraries(llama-iree
    PRIVATE
        iree::runtime::unified
        iree::tooling::context_util
        iree::io::file_handle
        iree::io::parameter_index
        iree::io::parameter_index_provider
        iree::io::formats::parser_registry
        iree::modules::io::parameters
        Threads::Threads)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(llama-iree PRIVATE -Wall -Wextra -Wno-unused-parameter)
elseif (MSVC)
    target_compile_options(llama-iree PRIVATE /W4)
endif()

# Optional Hugging Face tokenizer fallback
if (LLAMA_IREE_HF_TOKENIZER)
    if (NOT TARGET tokenizers_cpp)
        message(FATAL_ERROR "llama-iree: LLAMA_IREE_HF_TOKENIZER=ON but tokenizers_cpp was not added")
    endif()
    target_sources(llama-iree PRIVATE src/hf_tokenizer.h src/hf_tokenizer.cpp)
    target_include_directories(llama-iree PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tokenizers-cpp/include)
    target_link_libraries(llama-iree PRIVATE tokenizers_cpp)
    target_compile_definitions(llama-iree PUBLIC LLAMA_IREE_HF_TOKENIZER)
endif()

# Shared variant for the e2e tests (tests/e2e/check_logits.py loads it via
# ctypes). The fork itself links the static libllama-iree.a.
if (LLAMA_IREE_BUILD_TESTS AND NOT MSVC)
    add_library(llama-iree-shared SHARED
        include/llama-iree.h
        src/log.h src/log.cpp
        src/config.h src/config.cpp
        src/session.h src/session.cpp
        src/params.h src/params.cpp
        src/kv_pages.h src/kv_pages.cpp
        src/batch_split.h src/batch_split.cpp
        src/eval.h src/eval.cpp
        src/iree_api.cpp)
    add_library(llama-iree::llama-iree-shared ALIAS llama-iree-shared)
    target_include_directories(llama-iree-shared
        PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_include_directories(llama-iree-shared SYSTEM PRIVATE ${LLAMA_IREE_JSON_INCLUDE_DIR})
    target_compile_features(llama-iree-shared PUBLIC c_std_11 cxx_std_17)
    set_target_properties(llama-iree-shared PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET       default
        CXX_VISIBILITY_PRESET     default
        OUTPUT_NAME               llama-iree
        LIBRARY_OUTPUT_DIRECTORY  ${CMAKE_BINARY_DIR})
    target_compile_definitions(llama-iree-shared PRIVATE
        LLAMA_IREE_IREE_RELEASE="${LLAMA_IREE_IREE_RELEASE}"
        LLAMA_IREE_SCHEMA_VERSION=${LLAMA_IREE_SCHEMA_VERSION})
    target_link_libraries(llama-iree-shared
        PRIVATE
            iree::runtime::unified
            iree::tooling::context_util
            iree::io::file_handle
            iree::io::parameter_index
            iree::io::parameter_index_provider
            iree::io::formats::parser_registry
            iree::modules::io::parameters
            Threads::Threads)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(llama-iree-shared PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

