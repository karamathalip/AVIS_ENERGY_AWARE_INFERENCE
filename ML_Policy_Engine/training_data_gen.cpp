// Standalone dataset-generation harness (a precursor to scripts/sweep.sh +
// scripts/validate_dataset.py, see docs/AVIS_DESIGN.md section 15).
//
// This program reads a batch of test cases from ML_Policy_Engine/inputs.txt
// (each describing a model, a system+user prompt, sampling parameters, a
// context length, and a target SM clock speed), runs each one through
// llama.cpp with that clock speed statically locked during decode, and
// appends one row per test case to avis-data.csv recording model size,
// prompt/generated token counts, measured latency, average power, energy,
// and final GPU temperature. It is functionally similar to (but predates
// and duplicates) the src/avis/* module structure — it is kept as-is here
// as an earlier, self-contained (single translation unit) version of the
// same idea, compiled via data_compile.c into an executable named
// "data_run".
#include<iostream>
#include<string>
#include<vector>
#include<stdexcept>
#include<chrono>
#include<cstdint>
#include"llama.h"
#include<nvml.h>
#include<fstream>
#include<atomic>
#include<thread>
#include<iomanip>
#include<algorithm>  // std::transform, used by get_chat_template's lowercasing
#include<cctype>     // std::tolower, used by get_chat_template

// Brings the entire std:: namespace into scope unqualified, for brevity.
// (This is generally discouraged style in header files/larger codebases —
// see src/avis/*.cpp, which avoids it — but is used here consistently with
// this file's original single-file-prototype style.)
using namespace std;

// ANSI terminal color escape codes, used to colorize console output
// (matching the style used in the rest of this project's console-facing
// code).
#define red "\033[31m"
#define green "\033[32m"
#define yellow "\033[33m"
#define blue "\033[34m"
#define magenta "\033[35m"
#define cyan "\033[36m"
#define reset "\033[0m"


//function to take in logs and only print the specific logs especially one with errors
// Registered with llama_log_set() in main() below so llama.cpp's internal
// logging only surfaces ERROR-level (or worse) messages to stderr — all
// other log levels (INFO/DEBUG/WARN chatter emitted while loading a model)
// are silently dropped to keep the console output focused on the CSV
// progress reporting this program does itself.
static void llama_log_silencer(enum ggml_log_level level, const char * text, void * user_data) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fprintf(stderr, "%s", text);
    }
}

// Bundles all GPU telemetry + clock-control operations needed by this
// dataset-generation harness: starting/stopping a background power-logging
// thread, locking/resetting SM clocks, waiting for a requested clock to
// actually take effect, parsing the power log back into an average, and
// tracking/waiting-out GPU temperature between test cases so successive
// rows aren't skewed by residual heat from the previous one. This is an
// earlier, single-class version of what src/avis/gpu_control.hpp and
// src/avis/telemetry.hpp later split into two separate, RAII-based classes
// (NvmlSession + ClockGovernor + PowerTelemetry) with lock-free atomics and
// a thermal-emergency watchdog — this version is simpler (no thermal
// emergency override, no permission-fallback degradation) since it is a
// research/data-collection tool, not the production runtime.
class powermetrics {
  private:
    nvmlDevice_t gpu;         // the NVML handle for the GPU being measured
    atomic<bool> running;     // signals the background power-logging thread to keep polling
    thread worker;            // the background power-logging thread itself (joined, not detached — see stop_power_log)
	unsigned int base_gpu_temp;  // the GPU temperature recorded at the very first test case, used as the "cool" baseline to wait back down to between cases
  public:
    // Initializes NVML and grabs a handle to GPU index 0. Throws
    // runtime_error on any NVML failure — this program does not attempt to
    // gracefully degrade without a GPU (unlike src/avis/gpu_control.hpp's
    // NvmlSession, whose failure is caught by main.cpp and turned into a
    // "run without energy awareness" fallback); here, a GPU/NVML failure is
    // simply fatal, since the entire point of this program is measuring GPU
    // energy.
    powermetrics()
    {
		running.store(false,memory_order_relaxed);
		nvmlReturn_t result = nvmlInit();
		if(result != NVML_SUCCESS)
		{
			throw runtime_error("NVML INIT FAILED!");
		}
		result = nvmlDeviceGetHandleByIndex(0,&gpu);
		if(result != NVML_SUCCESS)
		{
			throw runtime_error("NVML HANDLE_BY_INDEX FAILED!");
		}
   	}

	// Spawns a background thread that repeatedly polls NVML (power,
	// utilization, SM/mem clocks, VRAM usage) once per millisecond and
	// appends each reading as one line of a simple " , "-delimited text log
	// to `filename`. This log is later parsed back by
	// get_avg_power_consumption() to compute the average power draw over
	// the logging window — a much simpler scheme than src/avis/telemetry.cpp's
	// in-memory atomic counters + integrated-energy approach, at the cost of
	// doing file I/O from the polling thread and needing a separate parse
	// step afterward.
	void start_power_log(const string& filename)
	{
		running.store(true,memory_order_relaxed);
		worker = thread([this,filename](){
		ofstream file(filename);
		// Column header for the human-readable log file (note: not a
		// strict CSV — values use " , " as a separator with a "power="
		// prefix on the first field, parsed accordingly by
		// get_avg_power_consumption below).
		file << "power_w , util_gpu_percent , sm_clock_mhz , mem_clock_mhz , memory_used_mb\n";
		while(running)
		{
			unsigned int power_mW = 0;
			unsigned int sm_clock = 0;
			unsigned int mem_clock = 0;

			nvmlUtilization_t util;
			nvmlMemory_t memory;

			// Every read below is fire-and-forget: if any individual NVML
			// call fails, its corresponding local variable simply keeps its
			// zero-initialized value for this one log line (unlike
			// src/avis/telemetry.cpp, which explicitly keeps the LAST
			// successfully-read value rather than falling back to zero on
			// a failed read — a subtle difference in failure-handling
			// philosophy between this prototype and the production
			// telemetry module).
			nvmlDeviceGetPowerUsage(gpu, &power_mW);
			nvmlDeviceGetUtilizationRates(gpu, &util);
			nvmlDeviceGetClockInfo(gpu, NVML_CLOCK_SM, &sm_clock);
			nvmlDeviceGetClockInfo(gpu, NVML_CLOCK_MEM, &mem_clock);
			nvmlDeviceGetMemoryInfo(gpu, &memory);

			// power_mW/1000.0 converts milliwatts to watts. The literal
			// "power=" prefix here is what get_avg_power_consumption below
			// searches for when parsing this file back.
			file << "power=" << power_mW/1000.0 << " , " << util.gpu << " , " << sm_clock << " , " << mem_clock << " , "<<memory.used/(1024*1024) << "\n";
			file.flush();  // ensure each line is durably written even if the process is interrupted mid-run

			this_thread::sleep_for(chrono::milliseconds(1));  // ~1000 Hz polling rate
		}

		});
	}

	// Signals the background polling thread (started by start_power_log)
	// to stop, then blocks until it has actually finished via join(). Unlike
	// src/avis/telemetry.cpp's PowerTelemetry (which detaches its thread and
	// uses a bounded polling wait on an "exited" flag instead), this class
	// keeps the std::thread object around specifically so it CAN be joined
	// here — appropriate for this program's simpler, strictly sequential
	// (one test case fully completes before the next begins) control flow.
	void stop_power_log()
	{
		running.store(false,memory_order_relaxed);
		if(worker.joinable())
		{
			worker.join();
		}
	}

	// Locks the GPU's SM clock to the given [min_clock, max_clock] MHz
	// window via NVML. Unlike src/avis/gpu_control.hpp's ClockGovernor, this
	// method throws immediately on any NVML failure (including
	// NVML_ERROR_NO_PERMISSION) rather than degrading gracefully — this
	// dataset-generation tool is always expected to run with sudo/clock
	// permission already confirmed, so a permission failure here is treated
	// as a hard error worth aborting the whole run over, not something to
	// silently work around.
	void Down_Clock_SM(unsigned int min_clock, unsigned int max_clock)
	{
    		nvmlReturn_t result = nvmlDeviceSetGpuLockedClocks(gpu, min_clock, max_clock);
    		if (result != NVML_SUCCESS)
    		{
        		string err = nvmlErrorString(result);
        		throw runtime_error("Failed to lock GPU clocks: " + err);
    		}
	}

	// Restores the SM clock lock to a fixed, hardcoded high window
	// (2600-2880 MHz) after a test case's decode phase completes — this is
	// this program's version of "release the clock lock", but instead of
	// calling NVML's dedicated reset-to-driver-default API (as
	// src/avis/gpu_control.cpp's release() does via
	// nvmlDeviceResetGpuLockedClocks), it explicitly re-locks to a
	// hardcoded near-max window. This assumes the specific GPU this was
	// developed against supports exactly this 2600-2880 MHz range as its
	// normal boosted operating point — porting this file to a different GPU
	// would require updating these two literals.
	void Reset_Clock_SM()
	{
		unsigned int min_clock = 2600;
		unsigned int max_clock = 2880;
		nvmlReturn_t result = nvmlDeviceSetGpuLockedClocks(gpu, min_clock,max_clock);
		if (result != NVML_SUCCESS)
    		{
        		string err = nvmlErrorString(result);
        		throw runtime_error("Failed to lock GPU clocks: " + err);
    		}


	}

	// Reads the CURRENT (measured, not requested) SM clock via NVML. Used
	// by the wait_until_* methods below to poll whether a requested clock
	// change has actually taken effect on the hardware yet (clock changes
	// are not instantaneous — the driver needs some time to actually ramp
	// the frequency after a lock request).
	unsigned int get_sm_clock()
	{
    		unsigned int sm_clock = 0;
    		nvmlReturn_t result = nvmlDeviceGetClockInfo(gpu,NVML_CLOCK_SM,&sm_clock);
	    	if (result != NVML_SUCCESS)
    		{
		   		throw runtime_error("Failed to read SM clock");
    		}

    		return sm_clock;
	}

	// Polls get_sm_clock() every 25ms, up to a 3-second timeout, until the
	// measured SM clock has dropped to at or below target_max_mhz (plus a
	// 100 MHz tolerance to account for measurement/driver jitter around the
	// exact target). Used after Down_Clock_SM() to make sure the clock has
	// actually settled to the requested (lower) speed before the timed
	// decode phase begins — otherwise the first several decode tokens might
	// still run at the PREVIOUS (higher) clock speed while the driver is
	// still ramping down, contaminating the measurement. If the timeout
	// elapses without the clock settling, this method simply gives up and
	// returns anyway (no exception, no retry) — the measurement proceeds
	// regardless, on the assumption that 3 seconds is generally more than
	// enough time in practice.
	void wait_until_sm_clock_at_or_below(unsigned int target_max_mhz)
	{
			const int sleep_ms = 25;
			const int max_ms = 3000;
			int elapsed = 0;
   			const unsigned int tolerance_mhz = 100;
   			while (elapsed <= max_ms)
    			{
        			unsigned int current_clock = get_sm_clock();
        			if (current_clock <= target_max_mhz + tolerance_mhz)
        			{
            				return;
        			}
        			this_thread::sleep_for(chrono::milliseconds(sleep_ms));
				    elapsed += sleep_ms;
    			}
			return;

	}

	// Mirror image of wait_until_sm_clock_at_or_below: polls until the
	// measured SM clock has risen to at or above target_min_mhz (minus the
	// same tolerance), or the 3-second timeout elapses. Declared but not
	// actually called anywhere in this file's main() — kept as a
	// symmetrical utility alongside its "below" counterpart, presumably for
	// use after Reset_Clock_SM() if a future version wanted to wait for the
	// clock to ramp back UP before starting the next test case (the current
	// main() instead uses a temperature-based wait, reset_gpu_temp(), for
	// that purpose — see below).
	void wait_until_sm_clock_at_or_above(unsigned int target_min_mhz)
	{
		const int sleep_ms = 25;
		const int max_ms = 3000;
		int elapsed = 0;
		const unsigned int tolerance_mhz = 100;
		while(elapsed <= max_ms)
		{
			unsigned int current_clock = get_sm_clock();
			if(current_clock >= target_min_mhz - tolerance_mhz)
			{
				return;
			}
			this_thread::sleep_for(chrono::milliseconds(sleep_ms));
			elapsed += sleep_ms;
		}
		return;
	}

	// Parses the power log file written by start_power_log's background
	// thread and computes the average power reading across all NON-ZERO
	// samples in it. Takes `filename` by non-const reference (a minor
	// stylistic quirk — it's never modified, so a const reference would
	// have sufficed, but this doesn't affect behavior).
	double get_avg_power_consumption(string& filename)
	{
		vector<double> arr;
		ifstream file(filename);
		string line;
		while(getline(file,line))
		{
			if(line.empty())
			{
				continue;
			}

			// Look for the "power=" marker written by start_power_log's
			// thread on every line, then parse the number immediately
			// following it up to the next comma.
			size_t pw = line.find("power=");
			if(pw == string::npos)
			{
				continue;
			}
			pw += 6;  // skip past the 6 characters of the literal "power=" itself
			size_t end = line.find(",",pw);
			if (end == string::npos)
        		{
				continue;
        		}
			string power_str = line.substr(pw, end - pw);
			double power = stod(power_str);
			arr.push_back(power);

		}
		int n = arr.size();
		int count = 0;
		double sum = 0.0;
		for(int i=0; i<n; i++)
		{
			// Zero-power samples are excluded from the average — these can
			// occur at the very start of logging (before the first real
			// NVML read completes) or from a transient failed NVML read
			// (which, as noted above, leaves power_mW at its
			// zero-initialized default for that one log line). Excluding
			// them prevents these non-representative zero readings from
			// dragging the computed average down.
			if(arr[i]!= 0.0)
			{
				sum = sum + arr[i];
				count++;
			}

		}

		double avg = sum/(double)count;
		// NOTE: if every single sample happened to be exactly 0.0 (e.g. the
		// GPU was fully idle with no measurable draw, or every NVML read
		// failed), `count` would be 0 here and this division would produce
		// NaN — this is not explicitly guarded against in this prototype
		// (unlike the production PhaseMetrics::tokens_per_s()/joules_per_token()
		// in src/avis/metrics.hpp, which do guard their divisions).

		return avg;
	}

	// Records the GPU temperature observed for the FIRST test case in the
	// sweep (see main()'s `if(i==0)` branch below), establishing the
	// "cool" baseline that reset_gpu_temp() will wait for the GPU to return
	// to before starting each SUBSEQUENT test case.
	void set_gpu_init_temp(unsigned int t)
	{
		base_gpu_temp = t;
	}

	// Blocks (polling every 500ms, with NO timeout — this loop runs
	// unconditionally until the condition is met) until the GPU's
	// temperature has cooled back down to within 4 degrees of
	// base_gpu_temp. Called between test cases (see main()'s `else` branch)
	// so that later rows in the dataset aren't systematically hotter (and
	// therefore, per the thermal-derate logic elsewhere in this project,
	// potentially running at different effective clocks/power) than the
	// first row purely due to residual heat from previous test cases,
	// rather than from the test case's own workload.
	void reset_gpu_temp()
	{
		while(true)
		{
			int temp = get_gpu_temp();
			if(temp <= base_gpu_temp + 4)
			{
				return;
			}
			this_thread::sleep_for(chrono::milliseconds(500));
		}
	}

	// Reads the current GPU core temperature (Celsius) via NVML. Throws on
	// failure — note the exception message says "Failed to read SM clock"
	// rather than "temperature", an apparent copy-paste artifact from
	// get_sm_clock() above (kept as-is here rather than corrected, since
	// this is documentation of the existing behavior, not a bug-fix pass).
	unsigned int get_gpu_temp()
	{
		unsigned int temp_c = 0;
		nvmlReturn_t ret = nvmlDeviceGetTemperature(gpu,NVML_TEMPERATURE_GPU,&temp_c);
		if(ret != NVML_SUCCESS )
		{
			throw runtime_error("Failed to read SM clock");
		}

		return temp_c;
	}

	// Ensures the background polling thread is stopped and NVML is shut
	// down when this object is destroyed, regardless of how the enclosing
	// scope is exited.
	~powermetrics()
	{
		stop_power_log();
		nvmlShutdown();
	}
};

//methods to measure latency
// Minimal timing helper: captures microsecond-resolution timestamps and
// converts a (start, end) pair into a millisecond duration. Simpler than
// src/avis/pipeline.cpp's `ms_between` free function (which operates
// directly on steady_clock::time_point values), since this version stores
// timestamps as raw uint64_t microsecond counts instead.
class Timer {
public:
  Timer() = default;
  // Returns the current time as microseconds since the steady_clock's
  // epoch, as a plain uint64_t (rather than a std::chrono::time_point) —
  // simpler to store/pass around at the cost of losing the type-safety
  // std::chrono normally provides.
  uint64_t time_now()
  {
  	auto now = chrono::steady_clock::now();
	auto t = chrono::duration_cast<chrono::microseconds>(now.time_since_epoch()).count();
	return static_cast<uint64_t>(t);
  }
  // Converts a (start, end) pair of time_now() results (both in
  // microseconds) into an elapsed duration in milliseconds.
  double latency(uint64_t s, uint64_t e)
  {
	double result = ((double)(e - s))/1000.0;
	return result;
  }

};
//end

//Inference func start
// Wraps the llama.cpp prefill/decode calls plus a handful of dataset-
// generation-specific helpers (chat-template selection per model family,
// prompt token counting, model parameter-size lookup). This is a rougher,
// single-purpose predecessor to src/avis/pipeline.hpp's InferencePipeline —
// notably, it does NOT integrate with any clock-policy engine itself (the
// clock is locked externally, by main()'s own calls to powermetrics::
// Down_Clock_SM/Reset_Clock_SM, statically for the whole decode phase of one
// test case, rather than this class querying a PolicyEngine per phase).
class Inference {

private:
  llama_model* model;          // non-owning: set by set_variables, owned by main()'s calling scope
  llama_context* context;      // non-owning: same as above
  const llama_vocab* vocab;    // non-owning: derived from model, valid as long as model is
  vector<llama_token> tokens;  // a COPY of the tokenized prompt (see set_variables — note it's passed by reference but copied into this member)
  int n_tokens;                // number of valid tokens in `tokens` (prompt length)
  float temperature;           // sampling parameter for this test case
  float top_p;                 // sampling parameter for this test case
  float top_k;                 // sampling parameter for this test case (stored as float even though llama_sampler_init_top_k below takes an int — see llm_decode)


public:


  // Configures this Inference instance for one test case. Note that `tkns`
  // is taken by reference but assigned into the `tokens` member by value —
  // this makes an internal COPY of the token vector rather than sharing
  // ownership with the caller's vector, so the caller's own vector can be
  // reused/modified afterward without affecting this object.
  void set_variables(llama_model* mdl, llama_context* ctx, const llama_vocab* vcb, vector<llama_token>& tkns, int n_tkns,float temp,float t_p,float t_k)
  {
	model = mdl;
	context = ctx;
	vocab = vcb;
	tokens = tkns;
	n_tokens = n_tkns;
	temperature = temp;
	top_p = t_p;
	top_k = t_k;


  }
  // Runs the prefill phase: builds a batch containing every prompt token in
  // one shot, requests output logits only for the LAST position (since
  // that's the only prediction we need — what token comes after the whole
  // prompt), and calls llama_decode once. Mirrors
  // src/avis/pipeline.cpp::run()'s prefill section closely, but as a
  // standalone method that returns the constructed llama_batch by value to
  // the caller (main()), which reuses it for the subsequent decode calls —
  // note there is no RAII guard here (unlike src/avis/pipeline.cpp's
  // BatchGuard): main() is responsible for manually calling
  // llama_batch_free() on the returned batch, and if an exception is thrown
  // between this function's `llama_batch_init` call and its `return batch`
  // statement, the batch would leak (this prototype does not have the
  // exception-safety hardening the later src/avis/pipeline.cpp version added).
  llama_batch llm_prefill()
  {
	llama_batch batch = llama_batch_init(n_tokens,0,1);
	if(batch.token == nullptr)
	{
		throw runtime_error("Could not create batch");
	}
	batch.n_tokens = n_tokens;
	for(int i=0; i<n_tokens; i++)
	{
		batch.token[i] = tokens[i];
		batch.pos[i] = i;
		batch.n_seq_id[i] = 1;
		batch.seq_id[i][0] = 0;
		batch.logits[i] = false;
	}
	batch.logits[n_tokens-1] = true;  // only the last position's logits are needed, to sample the first generated token
	int decode_status = llama_decode(context,batch);
	if(decode_status != 0)
	{
		throw runtime_error("Error couldnt perform llama_decode");
	}

	// Sanity-check that logits are actually retrievable for the last
	// position before returning — if llama_decode "succeeded" (returned 0)
	// but somehow didn't produce usable logits, this catches that
	// inconsistency early rather than failing later during sampling.
	float* logits = llama_get_logits_ith(context,n_tokens-1);
	if(logits == nullptr)
	{
		throw runtime_error("Error couldnt get logits");
	}

	return batch;

  }

  // Runs the decode (token generation) loop for up to max_tokens
  // iterations, appending the count of tokens actually generated into
  // tkn_count (passed by reference so the caller can read it back after the
  // call, alongside the function's own int status-code return value).
  // Unlike src/avis/pipeline.cpp's decode loop, this version does NOT check
  // for an end-of-generation token (llama_vocab_is_eog) — it always runs
  // for exactly max_tokens iterations regardless of what the model
  // generates, which is a deliberate choice for dataset generation: every
  // test case produces a comparable, fixed-length decode phase, making
  // energy/latency measurements directly comparable across different
  // clock speeds and prompts without needing to normalize for
  // variable-length generations.
  int llm_decode(llama_batch& batch,int& tkn_count, int max_tokens)
  {
	int n_past = n_tokens;      // KV cache position the next token will be written to; starts right after the prompt
	int n_predict = max_tokens; // local alias for the generation budget passed in
	// Build the same top_k -> top_p -> temperature -> dist sampler chain
	// used in src/avis/pipeline.cpp's SamplerGuard, but constructed/freed
	// manually here rather than via an RAII wrapper (see the manual
	// llama_sampler_free call at the end of this function, and the lack of
	// exception safety if llama_decode throws mid-loop below).
	llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
	llama_sampler_chain_add(sampler,llama_sampler_init_temp(temperature));
	llama_sampler_chain_add(sampler,llama_sampler_init_top_p(top_p,1));
	llama_sampler_chain_add(sampler,llama_sampler_init_top_k(top_k));
	llama_sampler_chain_add(sampler,llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

	cout << endl << red << "OUTPUT: " << reset;
	llama_token new_token;
	for(int i=0; i<n_predict; i++)
	{
		new_token = llama_sampler_sample(sampler,context,-1);
		llama_sampler_accept(sampler,new_token);

		tkn_count++;  // count every generated token, including any that might normally be an end-of-generation marker (see the class comment above — this loop never breaks early)
		vector<char> buffer(257);
		int buffer_len = llama_token_to_piece(vocab,new_token,buffer.data(),256,0,false);
		if(buffer_len <= 0)
		{
			// Unlike src/avis/pipeline.cpp (which silently skips
			// unprintable/undecodable tokens and continues decoding), this
			// prototype treats a detokenization failure as fatal to the
			// whole decode phase, aborting the loop and returning an error
			// status.
			cout << "Failed to load buffer" << endl;
			return 1;
		}
		if(buffer_len > 0)
		{
			buffer[buffer_len] = '\0';
			cout << cyan;
			cout.write(buffer.data(), buffer_len);
			cout << flush;
			cout << reset;
		}
		// Rebuild the batch for exactly one new token, at the current
		// n_past position — same single-token-per-call decode pattern used
		// throughout this codebase.
		batch.n_tokens = 1;
		batch.token[0] = new_token;
		batch.pos[0] = n_past;
		batch.n_seq_id[0] = 1;
		batch.seq_id[0][0] =0;
		batch.logits[0] = true;
		n_past++;
		int decode_status = llama_decode(context,batch);
		if(decode_status!=0)
		{
			cout << "llama_decode failed during decode phase" << endl;
			return 1;
		}
		float* logits = llama_get_logits_ith(context,0);
		if(logits == nullptr)
		{
			cout << "Failed to get logits during decode " << endl;
			return 1;
		}

	}
	llama_sampler_free(sampler);  // manual cleanup — note this is skipped on every early `return 1` above, leaking the sampler chain on those paths
	return 0;
  }

  // Selects and formats the correct chat template for a given model,
  // inferred from a case-insensitive substring match against the model's
  // FILE PATH (mdl_path) — e.g. a path containing "llama" anywhere gets the
  // Llama-3 template, one containing "qwen" or "deepseek" gets the ChatML
  // template, etc. This is a more general version of the single hardcoded
  // ChatML template main.cpp (src/main.cpp) uses — that production entry
  // point currently only supports ChatML-style models directly, whereas
  // this dataset-generation harness needs to run test cases across several
  // different model families in one sweep (per inputs.txt's `model=` lines),
  // hence the dispatch logic here.
  string get_chat_template(string& mdl_path, string& system_prompt, string& user_prompt)
  {
    string lower = mdl_path;
	// Lowercase a COPY of the path (`lower`) so the substring checks below
	// are case-insensitive without mutating the caller's original mdl_path
	// string. The lambda casts each char to unsigned char before
	// std::tolower — the standard, correct way to call tolower safely for
	// the full range of possible char values (a plain `char` can be signed
	// on some platforms, and passing a negative value directly to tolower
	// is undefined behavior).
	transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(tolower(c)); });
    string formatted = "";

    if(lower.find("qwen") != string::npos || lower.find("deepseek") != string::npos)
    {
    	 // ChatML format, used by Qwen and DeepSeek model families.
         formatted = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n <|im_start|>user\n" + user_prompt +"<|im_end|>\n<|im_start|>assistant\n";
    }

    else if (lower.find("llama") != string::npos)
    {
        // Llama-3's own header-token-based chat format.
        formatted = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + system_prompt + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + user_prompt + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }

    else if (lower.find("mistral") != string::npos)
    {
        // Mistral's [INST]...[/INST] instruction format (note: this simple
        // template folds the system prompt directly into the instruction
        // body rather than using Mistral's newer dedicated system-message
        // syntax — a simplification appropriate for this research harness).
        formatted = "<s>[INST] " + system_prompt + "\n\n" + user_prompt + " [/INST]";
    }

    else if (lower.find("phi") != string::npos)
    {
        // Microsoft Phi's <|system|>/<|user|>/<|assistant|> format.
        formatted = "<|system|>\n" + system_prompt + "<|end|>\n<|user|>\n" + user_prompt + "<|end|>\n<|assistant|>\n";
    }

    else if (lower.find("stablelm") != string::npos)
    {
        // StableLM's system/user/assistant format (no explicit <|end|> tokens).
        formatted = "<|system|>\n" + system_prompt + "\n<|user|>\n" + user_prompt + "\n<|assistant|>\n";
    }

    else if (lower.find("falcon") != string::npos)
    {
        // Falcon's plain-text "System:"/"User:"/"Assistant:" convention.
        formatted = "System: " + system_prompt + "\nUser: " + user_prompt + "\nAssistant:";
    }

    else
    {
        // Fallback for any unrecognized model family: a generic plain-text
        // prompt format, on the assumption that most base/instruct models
        // can still produce a reasonable completion from this shape even
        // without their "correct" special-token template.
        formatted = system_prompt + "\n\nUser: " + user_prompt + "\nAssistant:";
    }

    return formatted;
  }

  // Counts how many tokens the given formatted prompt would tokenize into,
  // WITHOUT actually needing a pre-allocated destination buffer sized in
  // advance. This exploits a documented llama_tokenize() convention: when
  // called with a null destination buffer and buffer size 0, it returns the
  // NEGATIVE of the required token count instead of writing tokens — this
  // function negates that back to a positive number, allocates a
  // correctly-sized vector, and calls llama_tokenize() a second time to
  // actually fill it in, finally returning the returned token count.
  int get_prompt_tokens(const llama_vocab* vocab, string& formatted)
  {
	int tokens = -llama_tokenize(vocab,formatted.c_str(),formatted.size(),nullptr,0,true,true);
	vector<llama_token> tkns(tokens);
	int size = llama_tokenize(vocab,formatted.c_str(),formatted.size(),tkns.data(),tkns.size(),true,true);
	return size;
  }

  // Looks up a coarse parameter-count label (e.g. "3b", "7b") for a given
  // model, again inferred from a substring match against the model's file
  // path/name. This is recorded as a column in the output CSV
  // (model_size), giving a human-readable/model-agnostic way to group and
  // compare energy measurements across models of similar scale later,
  // without needing to parse the actual GGUF file's metadata. Falls back to
  // a single space " " (not an empty string) if no known substring matches
  // — presumably so the resulting CSV field is never fully blank/ambiguous
  // between "not found" and "empty due to a parsing bug".
  string get_model_param_size(string& model_name)
  {
	if(model_name.find("deepseek") != string::npos)
	{
		string ret = "7b";
		return ret;
	}

	if(model_name.find("falcon") != string::npos)
	{
		string ret = "7b";
		return ret;
	}

	if(model_name.find("llama3.2") != string::npos)
	{
		string ret = "3b";
		return ret;
	}

	if(model_name.find("mistral") != string::npos)
	{
		string ret = "7b";
		return ret;
	}

	if(model_name.find("phi3.5") != string::npos)
	{
		string ret = "3b";
		return ret;
	}

	if(model_name.find("qwen2.5-3b") != string::npos)
	{
		string ret = "3b";
		return ret;
	}

	if(model_name.find("qwen2.5-coder") != string::npos)
	{
		string ret = "7b";
		return ret;
	}

	if(model_name.find("stablelm-3b") != string::npos)
	{
		string ret = "3b";
		return ret;
	}

	if(model_name.find("qwen2-7b") != string::npos)
	{
		string ret = "7b";
		return ret;
	}

	return " ";


  }

  // Empty destructor: this class owns no heap resources itself (model,
  // context, vocab are all non-owning pointers managed by main(); tokens is
  // a std::vector, which cleans up after itself automatically) — declared
  // explicitly here anyway, presumably as a placeholder/consistency habit
  // rather than out of necessity.
  ~Inference()
  {

  }

};
//Inference func end

int main(int argc, char** argv)
{
	// Register the log filter before any other llama.cpp call, so no early
	// log lines slip through unfiltered.
	llama_log_set(llama_log_silencer,nullptr);

	// Output CSV: opened in TRUNCATE mode (the default for ofstream's
	// constructor) rather than append — unlike src/avis/metrics.cpp's
	// MetricsLogger (which appends across runs so multiple invocations
	// build up one growing dataset), this program overwrites avis-data.csv
	// completely on every run, so each invocation of this harness produces
	// exactly one fresh, self-contained dataset file covering everything
	// listed in inputs.txt at the time it was run.
	string out_file = "avis-data.csv";
    ofstream file(out_file);
    file << "id , model_size , prompt-tokens , max_tokens , generated_tokens , clock_speed_mhz , latency_s , avg_power_w , energy_j , GPU_tempurature_c" << endl;

    // Reads the test-case definitions from a HARDCODED absolute path
    // specific to the original developer's machine — this is a portability
    // limitation inherited from this prototype's original single-developer
    // usage; running this program on any other machine (or in this
    // repository's actual checkout location, d:\Ali\AVIS_ENERGY_AWARE_INFERENCE\...)
    // requires either creating that exact path or changing this literal to
    // the correct location of ML_Policy_Engine/inputs.txt.
    ifstream file_1("/home/goutham/Avis_Inference/ML_Policy_Engine/inputs.txt");

    // Parallel arrays: the i-th element of each vector describes the i-th
    // test case. inputs.txt is expected to define exactly `len` complete
    // sets of all these fields (see the "key=value" parsing loop below) —
    // there is no validation that every vector ends up the same length, so
    // a malformed/incomplete inputs.txt could silently produce mismatched
    // test cases (e.g. prompt i paired with the wrong model_path due to a
    // missing line elsewhere in the file).
    vector<string> sys_prompts;
    vector<string> user_prompts;
    vector<float> temperature;
    vector<float> top_p;
    vector<float> top_k;
    vector<int> max_new_tokens;
    vector<int> context_len;
    vector<int> clock_speed;
    vector<string> model_path;

    string line;

    // Simple "key=value" line-oriented parser for inputs.txt: reads the
    // file one line at a time, and for each recognized key prefix, extracts
    // everything after the first '=' and appends it (after any needed type
    // conversion) to the corresponding vector above. Note the ordering
    // dependency: "system_prompt=" is checked FIRST, and the "prompt="
    // check explicitly excludes lines that also match "system_prompt=" (via
    // `line.find("system_prompt=") == string::npos`), since
    // "system_prompt=..." would otherwise ALSO match a naive
    // `line.find("prompt=")` check (because "system_prompt=" contains
    // "prompt=" as a substring).
    while(getline(file_1,line))
    {
        if(line.find("system_prompt=") != string::npos)
        {
            int e = line.find("=");
            string sys_prmpt = line.substr(e+1);
            sys_prompts.push_back(sys_prmpt);
        }

        if(line.find("prompt=") != string::npos  && line.find("system_prompt=") == string::npos)
        {
            int e = line.find("=");
            string prmpt = line.substr(e+1);
            user_prompts.push_back(prmpt);
        }

        if(line.find("temperature=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            float f = stof(t);
            temperature.push_back(f);
        }

        if(line.find("top_p=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            float f = stof(t);
            top_p.push_back(f);
        }

        if(line.find("top_k=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            float f = stof(t);
            top_k.push_back(f);
        }

        if(line.find("max_new_tokens=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            int a = stoi(t);
            max_new_tokens.push_back(a);
        }

        if(line.find("context_len=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            int a = stoi(t);
            context_len.push_back(a);
        }

        if(line.find("sm_clock_speed=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            int a = stoi(t);
            clock_speed.push_back(a);
        }

        if(line.find("model=") != string::npos)
        {
            int e = line.find("=");
            string t = line.substr(e+1);
            model_path.push_back(t);
        }
    }

    llama_backend_init();  // must be called once before any model/context use

    int len = sys_prompts.size();  // number of test cases to run, driven off however many system_prompt= lines were found

	int init_temp = 0;  // declared but unused — a leftover local variable from an earlier version of this function

    // Main sweep loop: fully re-loads the model, re-creates the context,
    // and runs one complete prefill+decode test case per iteration. Unlike
    // src/avis/pipeline.cpp (which reuses one already-loaded llama_model
    // across the warmup and measured runs, only recreating the
    // llama_context each time), this harness reloads the ENTIRE model from
    // disk on every iteration — much more expensive per test case, but
    // guarantees each row starts from a completely clean, cold state with
    // no possibility of any residual effect (cache warmth, memory
    // fragmentation, etc.) carrying over from the previous test case's
    // model instance.
    for(int i=0; i<len; i++)
    {
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = 99;  // offload as many layers as possible to GPU

        llama_model* model = llama_model_load_from_file(model_path[i].c_str(),model_params);

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = context_len[i];  // this test case's configured context window size

		llama_context* context = llama_init_from_model(model,context_params);

        const llama_vocab* vocab = llama_model_get_vocab(model);

        Inference inf;
        Timer time;
        powermetrics power;  // constructs a FRESH powermetrics instance (and re-inits NVML) every iteration — see the destructor's nvmlShutdown(), which likewise runs every iteration when `power` goes out of scope at the end of the loop body

        string formatted = inf.get_chat_template(model_path[i],sys_prompts[i],user_prompts[i]);

        vector<llama_token> tokens(context_len[i]);  // worst-case-sized buffer for the tokenizer, one slot per context position
        int n_tokens = llama_tokenize(vocab,formatted.c_str(),formatted.size(),tokens.data(),tokens.size(),true,true);

		inf.set_variables(model,context,vocab,tokens,n_tokens,temperature[i],top_p[i],top_k[i]);

		string log_file_name = "Inference.log";  // shared filename reused across all test cases — each test case's power log OVERWRITES the previous one's, since it's fully consumed (via get_avg_power_consumption) before the next iteration begins

		unsigned int min_clock = clock_speed[i];       // this test case's configured target SM clock (lower bound)
		unsigned int max_clock = clock_speed[i]+200;    // upper bound is always exactly 200 MHz above the configured target — a fixed window width applied uniformly across every clock speed being swept

		int generated_tokens = 0;  // filled in by llm_decode via its by-reference tkn_count parameter

		power.start_power_log(log_file_name);
		uint64_t start = time.time_now();
		llama_batch batch = inf.llm_prefill();
		// Clock is locked to the target window ONLY for the decode phase —
		// prefill above runs at whatever clock was already in effect
		// (typically the high 2600-2880 MHz window left over from the
		// PREVIOUS iteration's Reset_Clock_SM() call, or the driver default
		// on the very first iteration) — this mirrors the intended
		// experiment design of measuring how DECODE-phase clock speed
		// specifically affects energy/latency, holding prefill's clock
		// unvaried.
		power.Down_Clock_SM(min_clock,max_clock);
		power.wait_until_sm_clock_at_or_below(min_clock+100);  // wait for the clock to actually settle before starting the timed decode phase
		int decode_status = inf.llm_decode(batch,generated_tokens,max_new_tokens[i]); //; genrated tokens
		power.Reset_Clock_SM();  // release back to the high 2600-2880 MHz window immediately after decode, before the next timer/power reading is taken
		uint64_t end = time.time_now();
		power.stop_power_log();
		unsigned int gpu_temp = power.get_gpu_temp();  // measured AFTER decode completes — reflects the GPU's heat buildup from this test case's own workload

		double Inf_latency = time.latency(start,end);
		Inf_latency = Inf_latency/1000.0; // us -> ms -> s: time.latency() already converts microseconds to milliseconds, so this second /1000.0 converts ms to s. latency_s column.
		double avg_power_consumption = power.get_avg_power_consumption(log_file_name); // avg power col.
		double energy_used = avg_power_consumption * Inf_latency; // energy col. (W * s = J)
		unsigned int clck_sm = min_clock; // clock col — records the REQUESTED lower bound, not necessarily the exact measured clock actually achieved during decode
		int prompt_tkns = inf.get_prompt_tokens(vocab,formatted);// no. of prompts

		string model_size = inf.get_model_param_size(model_path[i]); // model size

		// clock_speed_mhz , latency_s , avg_power_w , energy_j , GPU_tempurature_c"
		file << to_string(i) << " , " << model_size << " , " << to_string(prompt_tkns) << " , " << max_new_tokens[i] << " , " << generated_tokens << " , " << clck_sm << " , " << Inf_latency << " , " << avg_power_consumption << " , " << energy_used << " , " << gpu_temp << endl;

		if(i==0)
		{
			// The very first test case establishes the "cool" baseline
			// temperature that every subsequent test case will wait to
			// return to (see the `else` branch below) before starting its
			// own measurement.
			power.set_gpu_init_temp(gpu_temp);
		}

		else
		{
			// Every subsequent test case blocks here until the GPU has
			// cooled back down close to that baseline, so thermal buildup
			// from earlier test cases in the sweep doesn't bias later rows'
			// measurements (e.g. via NVIDIA's own hardware thermal
			// throttling silently reducing achievable clocks/power on a hot
			// die).
			power.reset_gpu_temp();
		}

		this_thread::sleep_for(chrono::milliseconds(2000));  // a further fixed 2-second cooldown pause between every test case, on top of the temperature-based wait above

		llama_batch_free(batch);
		llama_model_free(model);
		llama_free(context);
		// `power` (a powermetrics instance) goes out of scope here at the
		// end of the loop body, running its destructor (stop_power_log +
		// nvmlShutdown) before the next iteration constructs a brand new
		// powermetrics instance (re-running nvmlInit) — a comparatively
		// expensive per-iteration NVML re-initialization that
		// src/avis/gpu_control.hpp's NvmlSession/ClockGovernor design
		// avoids by keeping one long-lived NVML session for the whole
		// program's lifetime instead.

    }

	llama_backend_free();
	return 0;

}

