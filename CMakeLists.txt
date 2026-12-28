# llama-iree/CMakeLists.txt -- superbuild: IREE runtime + libllama-iree + llama.cpp fork + tests
cmake_minimum_required(VERSION 3.21)
project(llama-iree VERSION 0.1.0 LANGUAGES C CXX)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR "In-source builds are not allowed. Use: cmake -B build -G Ninja")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # IREE static libs end up inside libllama.so
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# 1. Options
# ---------------------------------------------------------------------------
option(LLAMA_IREE                      "Build the IREE inference path"                          ON)
option(LLAMA_IREE_HF_TOKENIZER         "Build the HF tokenizer fallback (needs Rust/cargo)"     OFF)
option(LLAMA_IREE_BUILD_SERVER         "Build llama-server"                                     ON)
option(LLAMA_IREE_BUILD_TESTS          "Build superproject tests (unit, tokenizer, export, e2e)" ON)
option(LLAMA_IREE_BUILD_UPSTREAM_TESTS "Build llama.cpp's own tests (no-iree CI job)"          OFF)
option(LLAMA_IREE_STRICT_VERSIONS      "Fail instead of warn when submodules differ from deps.lock" OFF)
set(LLAMA_IREE_TARGETS "cpu" CACHE STRING "IREE HAL targets: any of cpu;vulkan;rocm;cuda;metal")

set(LLAMA_IREE_ROOT        ${CMAKE_CURRENT_SOURCE_DIR})
set(LLAMA_IREE_THIRD_PARTY ${LLAMA_IREE_ROOT}/third_party)
set(LLAMA_IREE_RUNTIME_DIR ${LLAMA_IREE_ROOT}/runtime CACHE PATH "llama-iree runtime directory" FORCE)
set(LLAMA_IREE_JSON_INCLUDE_DIR ${LLAMA_IREE_THIRD_PARTY}/llama.cpp/vendor
    CACHE PATH "Directory that contains nlohmann/json.hpp")

if (LLAMA_IREE_HF_TOKENIZER AND NOT LLAMA_IREE)
    message(FATAL_ERROR "LLAMA_IREE_HF_TOKENIZER requires LLAMA_IREE=ON")
endif()

# ---------------------------------------------------------------------------
# 2. Submodules and pinned versions (deps.lock)
# ---------------------------------------------------------------------------
function(llama_iree_require_submodule dir)
    if (NOT EXISTS "${LLAMA_IREE_THIRD_PARTY}/${dir}/CMakeLists.txt")
        message(FATAL_ERROR "third_party/${dir} is missing. Run: git submodule update --init --recursive")
    endif()
endfunction()

file(READ "${LLAMA_IREE_ROOT}/deps.lock" _lock)
function(llama_iree_lock_value out regex)
    string(REGEX MATCH "${regex}" _m "${_lock}")
    if (_m STREQUAL "")
        message(FATAL_ERROR "deps.lock: no match for ${regex}")
    endif()
    set(${out} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()
llama_iree_lock_value(LLAMA_IREE_IREE_RELEASE   [[release *= *"([^"]+)"]])
llama_iree_lock_value(LLAMA_IREE_FORK_REF       [[fork_ref *= *"([^"]+)"]])
llama_iree_lock_value(LLAMA_IREE_SCHEMA_VERSION [[schema_version *= *([0-9]+)]])

find_package(Git QUIET)
function(llama_iree_check_tag dir expected)
    if (NOT GIT_FOUND)
        return()
    endif()
    execute_process(
        COMMAND ${GIT_EXECUTABLE} -C "${LLAMA_IREE_THIRD_PARTY}/${dir}" describe --tags --exact-match
        OUTPUT_VARIABLE _tag OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET RESULT_VARIABLE _rc)
    if (NOT _rc EQUAL 0 OR NOT _tag STREQUAL "${expected}")
        set(_msg "third_party/${dir} is at '${_tag}', deps.lock expects '${expected}'")
        if (LLAMA_IREE_STRICT_VERSIONS)
            message(FATAL_ERROR "${_msg}")
        else()
            message(WARNING "${_msg}")
        endif()
    endif()
endfunction()

llama_iree_require_submodule(llama.cpp)
llama_iree_check_tag(llama.cpp "${LLAMA_IREE_FORK_REF}")

enable_testing()

# ---------------------------------------------------------------------------
# 3. IREE runtime (no compiler: iree-base-compiler comes from pip, same release)
# ---------------------------------------------------------------------------
if (LLAMA_IREE)
    llama_iree_require_submodule(iree)
    llama_iree_check_tag(iree "iree-${LLAMA_IREE_IREE_RELEASE}")

    set(IREE_BUILD_COMPILER             OFF CACHE BOOL "" FORCE)
    set(IREE_BUILD_TESTS                OFF CACHE BOOL "" FORCE)
    set(IREE_BUILD_SAMPLES              OFF CACHE BOOL "" FORCE)
    set(IREE_BUILD_PYTHON_BINDINGS      OFF CACHE BOOL "" FORCE)
    set(IREE_BUILD_BINDINGS_TFLITE      OFF CACHE BOOL "" FORCE)
    set(IREE_BUILD_BINDINGS_TFLITE_JAVA OFF CACHE BOOL "" FORCE)

    # CPU drivers always on (tests + fallback); GPU drivers on request
    set(IREE_HAL_DRIVER_DEFAULTS                  OFF CACHE BOOL "" FORCE)
    set(IREE_HAL_DRIVER_LOCAL_SYNC                ON  CACHE BOOL "" FORCE)
    set(IREE_HAL_DRIVER_LOCAL_TASK                ON  CACHE BOOL "" FORCE)
    set(IREE_HAL_EXECUTABLE_LOADER_DEFAULTS       OFF CACHE BOOL "" FORCE)
    set(IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF   ON  CACHE BOOL "" FORCE)
    set(IREE_HAL_EXECUTABLE_LOADER_SYSTEM_LIBRARY ON  CACHE BOOL "" FORCE)
    set(IREE_HAL_EXECUTABLE_PLUGIN_DEFAULTS       OFF CACHE BOOL "" FORCE)

    set(_known_targets cpu vulkan rocm cuda metal)
    foreach(t IN LISTS LLAMA_IREE_TARGETS)
        if (NOT t IN_LIST _known_targets)
            message(FATAL_ERROR "Unknown LLAMA_IREE_TARGETS entry '${t}' (known: ${_known_targets})")
        endif()
    endforeach()
    if ("metal" IN_LIST LLAMA_IREE_TARGETS AND NOT APPLE)
        message(FATAL_ERROR "The metal target needs macOS")
    endif()

    function(llama_iree_driver target var)
        if ("${target}" IN_LIST LLAMA_IREE_TARGETS)
            set(${var} ON CACHE BOOL "" FORCE)
        else()
            set(${var} OFF CACHE BOOL "" FORCE)
        endif()
    endfunction()
    llama_iree_driver(vulkan IREE_HAL_DRIVER_VULKAN)
    llama_iree_driver(rocm   IREE_HAL_DRIVER_HIP)
    llama_iree_driver(cuda   IREE_HAL_DRIVER_CUDA)
    llama_iree_driver(metal  IREE_HAL_DRIVER_METAL)

    add_subdirectory(${LLAMA_IREE_THIRD_PARTY}/iree ${CMAKE_BINARY_DIR}/iree EXCLUDE_FROM_ALL)

    if (LLAMA_IREE_HF_TOKENIZER)
        llama_iree_require_submodule(tokenizers-cpp)
        find_program(CARGO_EXECUTABLE cargo REQUIRED)
        add_subdirectory(${LLAMA_IREE_THIRD_PARTY}/tokenizers-cpp
                         ${CMAKE_BINARY_DIR}/tokenizers-cpp EXCLUDE_FROM_ALL)
    endif()

    # libllama-iree must exist before llama.cpp is configured
    add_subdirectory(runtime)
endif()

# ---------------------------------------------------------------------------
# 4. llama.cpp fork
# ---------------------------------------------------------------------------
set(LLAMA_BUILD_COMMON   ON                                CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    ON                                CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   ${LLAMA_IREE_BUILD_SERVER}         CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF                               CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    ${LLAMA_IREE_BUILD_UPSTREAM_TESTS} CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF                               CACHE BOOL "" FORCE)
# LLAMA_IREE and LLAMA_IREE_RUNTIME_DIR are shared cache variables read by the fork
add_subdirectory(${LLAMA_IREE_THIRD_PARTY}/llama.cpp ${CMAKE_BINARY_DIR}/llama.cpp)

# ---------------------------------------------------------------------------
# 5. Tests
# ---------------------------------------------------------------------------
if (LLAMA_IREE_BUILD_TESTS)
    add_subdirectory(tests)
endif()

message(STATUS "llama-iree: IREE=${LLAMA_IREE} release=${LLAMA_IREE_IREE_RELEASE} "
               "targets=${LLAMA_IREE_TARGETS} hf_tokenizer=${LLAMA_IREE_HF_TOKENIZER} "
               "schema=${LLAMA_IREE_SCHEMA_VERSION} fork=${LLAMA_IREE_FORK_REF}")

