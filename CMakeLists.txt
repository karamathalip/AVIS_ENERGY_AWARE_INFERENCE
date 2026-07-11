# AVIS Inference build configuration.
#
# Two build targets come out of this file:
#   avis        - the real executable, linking llama.cpp + NVML + pthreads
#   avis_tests  - (optional, off by default) a GPU/llama.cpp-free unit test
#                 binary covering the pure-logic modules (policy + metrics)
#
# Prerequisites this file assumes are already in place before configuring:
#   - a prebuilt llama.cpp tree at ./llama.cpp (see the comment near
#     LLAMA_ROOT below for the exact command to build it)
#   - an NVIDIA driver installed (for libnvidia-ml.so / nvml.h), or the CUDA
#     toolkit installed (which also ships an NVML stub library + headers)

cmake_minimum_required(VERSION 3.16)
# LANGUAGES C CXX: the project mixes C++ (all of src/avis and src/main.cpp)
# — C is not actually compiled by this file's own targets, but declaring it
# keeps CMake's generated tooling (e.g. compile_commands.json consumers)
# happy if a C compiler is ever probed for by a generator/IDE integration.
project(Avis_Inference LANGUAGES C CXX)

# C++17 is the language standard the entire avis/ codebase is written
# against (structured bindings are NOT used, but e.g. class template
# argument deduction and the standard's atomic/mutex/chrono APIs are used
# throughout).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)  # fail the configure step if the compiler can't do C++17, rather than silently downgrading
set(CMAKE_CXX_EXTENSIONS OFF)        # use -std=c++17, not -std=gnu++17 — no compiler-specific extensions

if(NOT CMAKE_BUILD_TYPE)
    # Default to an optimized build if the user didn't specify one
    # (cmake -DCMAKE_BUILD_TYPE=Debug overrides this) — this project's whole
    # point is measuring performance/energy, so an accidental unoptimized
    # Debug build would produce misleading benchmark numbers.
    set(CMAKE_BUILD_TYPE Release)
endif()

# pthreads (via the portable Threads::Threads target) is needed because
# PowerTelemetry spawns a std::thread, and on Linux, linking anything that
# uses <thread> requires explicitly linking against the pthread library.
find_package(Threads REQUIRED)

# ---------------------------------------------------------------- NVML
# Prefer the CUDA toolkit's imported target; fall back to the system lib
# shipped with the driver (libnvidia-ml.so).
# NVML (NVIDIA Management Library) is what gpu_control.cpp/telemetry.cpp use
# to query and control the GPU. It can come from two different places
# depending on the machine's setup:
#   1. The CUDA Toolkit, if installed — modern CMake versions ship a
#      find_package(CUDAToolkit) module that exposes a ready-made
#      CUDA::nvml imported target, which is the simplest path when available.
#   2. Just the NVIDIA driver, without a full CUDA toolkit install — in that
#      case libnvidia-ml.so (the runtime library) is present but there's no
#      CMake package for it, so we manually find_library/find_path it and
#      wrap it in our own INTERFACE target.
find_package(CUDAToolkit QUIET)   # QUIET: don't warn/error if this simply isn't installed — we have a fallback
if(TARGET CUDA::nvml)
    # CUDAToolkit was found AND it exposes an nvml target — use it directly.
    set(AVIS_NVML_LIB CUDA::nvml)
else()
    # Fallback path: manually locate the shared library and the nvml.h
    # header across the common install locations on Debian/Ubuntu-family
    # systems (the PATHS list below) as well as a typical CUDA toolkit
    # install path, in case CUDAToolkit's own detection didn't work for some
    # reason but the files are still present.
    find_library(NVML_LIBRARY
        NAMES nvidia-ml nvml
        PATHS /usr/lib/x86_64-linux-gnu /usr/local/cuda/lib64/stubs)
    find_path(NVML_INCLUDE_DIR nvml.h
        PATHS /usr/include /usr/local/cuda/include)
    if(NOT NVML_LIBRARY OR NOT NVML_INCLUDE_DIR)
        # Neither the CUDA::nvml target nor a manually-located library/header
        # pair was found — there is no way to build avis without NVML (it's
        # a hard dependency, not an optional one, since gpu_control.hpp
        # #includes <nvml.h> directly), so fail the configure step loudly
        # with an actionable message rather than proceeding to a build
        # failure deep inside compilation.
        message(FATAL_ERROR "NVML not found: install the NVIDIA driver / CUDA toolkit")
    endif()
    # Wrap the found library + include directory in our own INTERFACE
    # library target (an INTERFACE library has no sources of its own — it
    # just bundles usage-requirements like include dirs and link libs for
    # anything that links against it), so the rest of this file can refer to
    # "the NVML dependency" uniformly regardless of which branch found it.
    add_library(avis_nvml INTERFACE)
    target_link_libraries(avis_nvml INTERFACE ${NVML_LIBRARY})
    target_include_directories(avis_nvml INTERFACE ${NVML_INCLUDE_DIR})
    set(AVIS_NVML_LIB avis_nvml)
endif()

# ------------------------------------------------------------- llama.cpp
# Uses the prebuilt tree at ./llama.cpp (build llama.cpp separately with
# CUDA enabled: cmake -B build -DGGML_CUDA=ON && cmake --build build).
# This project does NOT build llama.cpp itself as a CMake subdirectory —
# it expects a SEPARATE, already-built llama.cpp checkout to exist at
# ./llama.cpp relative to this file, with its own build/ directory
# containing the compiled shared libraries. This keeps this project's build
# fast (no need to rebuild llama.cpp/ggml every time avis's own source
# changes) at the cost of requiring that separate one-time setup step.
set(LLAMA_ROOT ${CMAKE_SOURCE_DIR}/llama.cpp)

# Another INTERFACE library: bundles llama.cpp's include directories, its
# build output directory (for the linker to find the .so files), and the
# specific library names to link against, into one target other targets can
# depend on with a single target_link_libraries(... avis_llama) call.
add_library(avis_llama INTERFACE)
target_include_directories(avis_llama INTERFACE
    ${LLAMA_ROOT}/include           # llama.h and the public llama.cpp API
    ${LLAMA_ROOT}/ggml/include)     # ggml's public headers (ggml_log_level, etc, used by main.cpp's log silencer)
target_link_directories(avis_llama INTERFACE ${LLAMA_ROOT}/build/bin)  # where llama.cpp's own build placed its .so files
target_link_libraries(avis_llama INTERFACE
    llama       # the main llama.cpp library
    ggml        # ggml core
    ggml-base   # ggml base ops
    ggml-cuda)  # ggml's CUDA backend — required since main.cpp sets n_gpu_layers = 99 and expects GPU offload

# ------------------------------------------------------------------ avis
# The real executable target: every .cpp file that makes up the running
# program. Note tests/test_policy.cpp is NOT listed here — it belongs only
# to the separate avis_tests target below, so a normal `cmake --build .`
# invocation (without AVIS_BUILD_TESTS) never even tries to compile it.
add_executable(avis
    src/main.cpp
    src/avis/gpu_control.cpp
    src/avis/telemetry.cpp
    src/avis/policy.cpp
    src/avis/metrics.cpp
    src/avis/pipeline.cpp)

# PRIVATE src: lets #include "avis/gpu_control.hpp" (etc.) resolve from any
# of avis's own .cpp files, without leaking this include path to anything
# that might link against `avis` as a library (it doesn't currently, since
# avis is an executable, but PRIVATE is the correct/minimal scope regardless).
target_include_directories(avis PRIVATE src)
target_link_libraries(avis PRIVATE
    avis_llama          # llama.cpp/ggml, as configured above
    ${AVIS_NVML_LIB}     # NVML, via whichever branch found it above
    Threads::Threads)   # pthread, for PowerTelemetry's std::thread
# -Wall -Wextra: enable the standard broad warning sets. This project's
# coding standard (see docs/AVIS_DESIGN.md) requires the codebase to build
# warning-clean under these flags.
target_compile_options(avis PRIVATE -Wall -Wextra)

set_target_properties(avis PROPERTIES
    # Embeds llama.cpp's build/bin directory into the executable's runtime
    # library search path (RPATH), so `./build/avis` can find
    # libllama.so/libggml*.so at runtime WITHOUT the user needing to set
    # LD_LIBRARY_PATH manually before every invocation.
    BUILD_RPATH "${LLAMA_ROOT}/build/bin")

# ----------------------------------------------------------------- tests
# Pure-logic tests (policy + metrics math): no GPU, NVML or llama.cpp needed,
# so they can run anywhere, including CI:
#   cmake -B build -DAVIS_BUILD_TESTS=ON && cmake --build build -t avis_tests
#   ctest --test-dir build
# option(...): a user-toggleable ON/OFF CMake cache variable, defaulting to
# OFF so a normal build of the `avis` executable never pays the (small) extra
# configure/build cost of the test target unless explicitly requested.
option(AVIS_BUILD_TESTS "Build unit tests (no GPU required)" OFF)
if(AVIS_BUILD_TESTS)
    enable_testing()  # registers this directory with CTest, enabling the add_test() call below
    # Deliberately compiles policy.cpp and metrics.cpp directly into the test
    # binary (rather than, say, linking against a shared "avis_core"
    # library) — this is the simplest way to test these two translation
    # units in isolation without needing to also link llama.cpp or NVML,
    # since neither policy.cpp nor metrics.cpp includes gpu_control.hpp,
    # telemetry.hpp, pipeline.hpp, or llama.h.
    add_executable(avis_tests
        tests/test_policy.cpp
        src/avis/policy.cpp
        src/avis/metrics.cpp)
    target_include_directories(avis_tests PRIVATE src)
    # Threads::Threads is linked here too because metrics.hpp includes
    # <mutex>, which (like <thread>) requires pthread on Linux even though
    # this test binary never actually spawns any threads.
    target_link_libraries(avis_tests PRIVATE Threads::Threads)
    target_compile_options(avis_tests PRIVATE -Wall -Wextra)
    # Registers avis_tests as a CTest test case named "policy_and_metrics" —
    # running `ctest` (or `ctest --test-dir build`) will execute this binary
    # and report pass/fail based on its exit code (see tests/test_policy.cpp's
    # main(), which returns 1 if g_failures > 0, else 0).
    add_test(NAME policy_and_metrics COMMAND avis_tests)
endif()
