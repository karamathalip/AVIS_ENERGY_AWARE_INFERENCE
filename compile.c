// Tiny build helper: a C program whose entire job is to shell out to g++
// with the exact compiler invocation needed to build the ORIGINAL,
// pre-refactor single-file src/main.cpp (see the git history / README for
// that earlier version) directly with g++, as an alternative to the
// CMakeLists.txt-based build in this repository's root.
//
// NOTE: the current src/main.cpp has since been refactored into the
// modular src/avis/*.cpp translation units described in
// docs/AVIS_DESIGN.md; the single g++ command below only compiles
// src/main.cpp and will fail to link against the other required object
// files (gpu_control.cpp, telemetry.cpp, policy.cpp, metrics.cpp,
// pipeline.cpp) unless it is updated to include them, or the CMake build is
// used instead. It is kept here as a minimal historical/manual build
// option, not as the primary supported build path.
#include<stdio.h>
#include<stdlib.h>

int main()
{
	// system(...) hands the entire string to the shell (/bin/sh) to
	// execute, exactly as if it had been typed at a terminal prompt. This
	// is the simplest possible way to script a fixed build command from C,
	// at the cost of no portability (assumes bash/sh syntax, assumes g++ is
	// on PATH, assumes this program is run FROM the repository root so the
	// relative paths below resolve correctly) and no error propagation
	// beyond whatever system() itself returns (which this program ignores —
	// see the unused return value below).
	//
	// Breaking down the g++ invocation:
	//   -std=c++17                         : compile as C++17 (matches CMakeLists.txt's CMAKE_CXX_STANDARD)
	//   -I llama.cpp/include                : llama.cpp's public headers (llama.h)
	//   -I llama.cpp/ggml/include            : ggml's public headers
	//   -L llama.cpp/build/bin               : where llama.cpp's own build placed its compiled .so files
	//   -L /usr/lib/x86_64-linux-gnu          : standard Debian/Ubuntu system library path, where libnvidia-ml.so typically lives
	//   -l llama -lggml -lggml-base -lggml-cpu -lggml-cuda : llama.cpp/ggml shared libraries to link against
	//   -l nvidia-ml                         : NVML, for GPU telemetry/clock control
	//   -Wl,-rpath,$PWD/llama.cpp/build/bin  : embeds llama.cpp's build directory into the resulting binary's runtime library search path, so it can find libllama.so etc. at run time without needing LD_LIBRARY_PATH set manually
	//   -o avis                              : output executable name
	system("g++ -std=c++17 src/main.cpp -Illama.cpp/include -Illama.cpp/ggml/include -Lllama.cpp/build/bin -L/usr/lib/x86_64-linux-gnu -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lnvidia-ml -Wl,-rpath,$PWD/llama.cpp/build/bin -o avis");
	return 0;
}

