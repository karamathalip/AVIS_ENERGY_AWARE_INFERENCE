// Tiny build helper (sibling of compile.c): shells out to g++ to compile
// the standalone dataset-generation program at
// ML_Policy_Engine/training_data_gen.cpp into an executable named
// "data_run". This is the offline benchmarking harness that sweeps a batch
// of (model, prompt, sampling, clock speed) combinations read from
// ML_Policy_Engine/inputs.txt and records the results into a CSV
// (avis-data.csv) for later analysis — an earlier, single-file precursor to
// the scripts/sweep.sh + scripts/validate_dataset.py dataset pipeline
// described in docs/AVIS_DESIGN.md.
#include<stdio.h>
#include<stdlib.h>

int main()
{
	// Same rationale as compile.c: system() delegates the entire compiler
	// invocation to the shell. The flags mirror compile.c's exactly (same
	// llama.cpp/NVML include and library paths, same linked libraries,
	// same rpath trick), the only difference being the SOURCE file compiled
	// (ML_Policy_Engine/training_data_gen.cpp instead of src/main.cpp) and
	// the OUTPUT executable name (data_run instead of avis) — see
	// compile.c's comments for a full breakdown of each flag.
	system("g++ -std=c++17 ML_Policy_Engine/training_data_gen.cpp -Illama.cpp/include -Illama.cpp/ggml/include -Lllama.cpp/build/bin -L/usr/lib/x86_64-linux-gnu -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda -lnvidia-ml -Wl,-rpath,$PWD/llama.cpp/build/bin -o data_run");
	return 0;
}

