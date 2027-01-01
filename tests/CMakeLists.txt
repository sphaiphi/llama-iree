# tests/CMakeLists.txt -- superproject tests. ctest labels: unit, tokenizer, export, e2e
find_package(Python3 COMPONENTS Interpreter)

set(LLAMA_IREE_E2E_TARGET "llvm-cpu"   CACHE STRING   "Compile target for the e2e tiny model")
set(LLAMA_IREE_E2E_DEVICE "local-task" CACHE STRING   "IREE device for e2e tests")
set(LLAMA_IREE_TOK_HF_DIR ""           CACHE PATH     "HF model folder used as the tokenizer reference")
set(LLAMA_IREE_TOK_MODEL  ""           CACHE PATH     "What test-tokenizer-hf loads (vocab.gguf or HF folder); default TOK_HF_DIR")
set(LLAMA_IREE_TOK_REF    ""           CACHE FILEPATH "Pre-generated tok_ref.json (skips Python)")

# Is the Python side usable? (pip install -e export/ pytest)
set(_py_ok FALSE)
if (Python3_FOUND)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import pytest, llama_iree_export"
        RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if (_rc EQUAL 0)
        set(_py_ok TRUE)
    endif()
endif()
if (NOT _py_ok)
    message(STATUS "llama-iree tests: llama_iree_export/pytest not importable -> export and e2e tests disabled")
endif()

# ---------------------------------------------------------------------------
# 1. Runtime unit tests (no model, CPU only)
# ---------------------------------------------------------------------------
if (LLAMA_IREE)
    function(llama_iree_unit_test name)
        add_executable(${name} ${ARGN})
        target_link_libraries(${name} PRIVATE llama-iree)
        target_include_directories(${name} PRIVATE ${LLAMA_IREE_RUNTIME_DIR}/src)
        target_include_directories(${name} SYSTEM PRIVATE ${LLAMA_IREE_JSON_INCLUDE_DIR})
        # Same pinned values the library validates against (deps.lock), so
        # fixtures can build a config that passes the version checks.
        target_compile_definitions(${name} PRIVATE
            LLAMA_IREE_IREE_RELEASE="${LLAMA_IREE_IREE_RELEASE}"
            LLAMA_IREE_SCHEMA_VERSION=${LLAMA_IREE_SCHEMA_VERSION})
        add_test(NAME ${name}
                 COMMAND ${name} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/data
                         ${LLAMA_IREE_ROOT}/schemas/llama_iree.schema.json)
        set_tests_properties(${name} PROPERTIES LABELS unit TIMEOUT 60 SKIP_RETURN_CODE 77)
    endfunction()

    # Unit tests live in tests/runtime/, next to test_util.h.
    llama_iree_unit_test(test-config      runtime/test-config.cpp)
    llama_iree_unit_test(test-batch-split runtime/test-batch-split.cpp)
    llama_iree_unit_test(test-kv-pages    runtime/test-kv-pages.cpp)

    # Spike driver: replicate iree-run-module's tooling path (context_util /
    # function_io) against the real model to bisect the dispatch SEGV that
    # libllama-iree's hand-rolled session hits. Not a ctest target.
    # --eval mode runs spike/eval_driver.c's flow through the SAME statically
    # linked libllama-iree to tell "shared-linkage problem" from "our code".
    add_executable(tooling-driver spike/tooling_driver.c spike/eval_driver.c)
    target_compile_definitions(tooling-driver PRIVATE TOOLING_DRIVER_NO_MAIN)
    target_link_libraries(tooling-driver PRIVATE
        iree::tooling::context_util
        iree::tooling::function_io
        llama-iree)
endif()

# ---------------------------------------------------------------------------
# 2. Tokenizer: llama.cpp token ids vs Hugging Face
# ---------------------------------------------------------------------------
add_executable(test-tokenizer-hf tokenizer/test-tokenizer-hf.cpp)
target_link_libraries(test-tokenizer-hf PRIVATE llama)
target_include_directories(test-tokenizer-hf SYSTEM PRIVATE ${LLAMA_IREE_JSON_INCLUDE_DIR})

set(_tok_model "${LLAMA_IREE_TOK_MODEL}")
if (_tok_model STREQUAL "")
    set(_tok_model "${LLAMA_IREE_TOK_HF_DIR}")
endif()
set(_tok_ref "")

if (NOT _tok_model STREQUAL "")
    if (NOT LLAMA_IREE_TOK_REF STREQUAL "")
        set(_tok_ref "${LLAMA_IREE_TOK_REF}")
    elseif (Python3_FOUND AND NOT LLAMA_IREE_TOK_HF_DIR STREQUAL "")
        set(_tok_ref "${CMAKE_CURRENT_BINARY_DIR}/tok_ref.json")
        add_test(NAME tokenizer-gen-ref
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer/gen-hf-tokenizer-ref.py
                    ${LLAMA_IREE_TOK_HF_DIR} -o ${_tok_ref})
        set_tests_properties(tokenizer-gen-ref PROPERTIES
            LABELS tokenizer TIMEOUT 300 FIXTURES_SETUP tok_ref)
    endif()

    if (NOT _tok_ref STREQUAL "")
        add_test(NAME test-tokenizer-hf COMMAND test-tokenizer-hf ${_tok_model} ${_tok_ref})
        set_tests_properties(test-tokenizer-hf PROPERTIES
            LABELS tokenizer TIMEOUT 120 SKIP_RETURN_CODE 77)
        if (LLAMA_IREE_TOK_REF STREQUAL "")
            set_tests_properties(test-tokenizer-hf PROPERTIES FIXTURES_REQUIRED tok_ref)
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# 3. Export package (converter round-trip, QLinear4 vs library dequant, names)
# ---------------------------------------------------------------------------
if (_py_ok)
    add_test(NAME export-pytest
        COMMAND ${Python3_EXECUTABLE} -m pytest -q ${CMAKE_CURRENT_SOURCE_DIR}/export
        WORKING_DIRECTORY ${LLAMA_IREE_ROOT})
    set_tests_properties(export-pytest PROPERTIES LABELS export TIMEOUT 900)
endif()

# ---------------------------------------------------------------------------
# 4. End to end with a tiny random model (built by a ctest fixture, not at build time)
# ---------------------------------------------------------------------------
if (LLAMA_IREE AND _py_ok)
    set(_tiny "${CMAKE_CURRENT_BINARY_DIR}/tiny-model")
    set(_iree_args
        --iree-module  ${_tiny}/model.vmfb
        --iree-weights ${_tiny}/model.irpa
        --iree-config  ${_tiny}/llama_iree.json
        --iree-device  ${LLAMA_IREE_E2E_DEVICE})

    add_test(NAME e2e-build-tiny-model
        COMMAND ${Python3_EXECUTABLE} -m llama_iree_export.cli build
                --tiny      ${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tiny-llama
                --target    ${LLAMA_IREE_E2E_TARGET}
                --decode-bs 1,2
                --prefill-bs 4
                --out       ${_tiny})
    set_tests_properties(e2e-build-tiny-model PROPERTIES
        LABELS e2e TIMEOUT 1800 FIXTURES_SETUP tiny_model)

    add_test(NAME e2e-logits
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/e2e/check_logits.py
                --model-dir ${_tiny} --device ${LLAMA_IREE_E2E_DEVICE})
    set_tests_properties(e2e-logits PROPERTIES
        LABELS e2e TIMEOUT 600 FIXTURES_REQUIRED tiny_model
        SKIP_RETURN_CODE 77
        ENVIRONMENT "LLAMA_IREE_LIBLLAMA_IREE=$<TARGET_FILE:llama-iree-shared>")

    # e2e-cli / e2e-server drive the llama.cpp fork, which only accepts the
    # --iree-* flags with the iree/main patches applied. On a plain upstream
    # checkout the binaries reject the flags; server_smoke.py exits 77 (ctest
    # skip) after asking fork_check.py, so the suite stays green until the
    # fork patches land.
    if (TARGET llama-cli)
        add_test(NAME e2e-cli
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/e2e/cli_smoke.py
                    --binary $<TARGET_FILE:llama-cli> --
                    -m ${_tiny}/vocab.gguf ${_iree_args}
                    -p "Hello" -n 8 --temp 0 -no-cnv)
        set_tests_properties(e2e-cli PROPERTIES
            LABELS e2e TIMEOUT 300 FIXTURES_REQUIRED tiny_model
            SKIP_RETURN_CODE 77)
    endif()

    if (TARGET llama-server)
        add_test(NAME e2e-server
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/e2e/server_smoke.py
                    --server $<TARGET_FILE:llama-server> --model ${_tiny}/vocab.gguf
                    --parallel 2 -- ${_iree_args})
        set_tests_properties(e2e-server PROPERTIES
            LABELS e2e TIMEOUT 600 FIXTURES_REQUIRED tiny_model RUN_SERIAL ON
            SKIP_RETURN_CODE 77)
    endif()
endif()

