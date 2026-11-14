// Person C: combined benchmark runner for sequential, OpenMP and (optionally) CUDA.
//
// Build CPU-only (no GPU needed):   see benchmarks/build.ps1 / build.sh
// Build with CUDA (RTX machine):    see benchmarks/build-cuda.ps1  (defines PDC_WITH_CUDA)
//
// Rules followed (root README, section 5):
//  * identical A/B for every version (shared generator, recorded seed)
//  * every output element checked against the sequential result (shared verifier)
//  * input generation and correctness checks are OUTSIDE the timed region
//  * warm-up first, then repeated measurements, mean/std/min/max recorded
//  * GPU: total (alloc + copies + kernel + cleanup) and kernel/copy times stored separately
#include "matmul.hpp"
#include "../tests/shared/inputs.hpp"
#include "../tests/shared/verify.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Settings {
    std::vector<int> sizes{128, 256, 512, 1024, 2048, 4096};
    int repeats = 5;            // measured calls per OpenMP / CUDA configuration
    int seq_repeats = -1;       // measured calls of the sequential baseline (-1 = same as repeats)
    std::string input = "random";
    unsigned seed = 2026;
    std::string cpu_mode = "focused";   // none | focused | full
    bool cuda = false;
    int collapsed_max_n = 2048; // 'collapsed' (strided B access) is extremely slow for huge N
    std::string csv = "results/benchmark.csv";
    std::string label = "unlabeled-machine";
};

struct Stats { double mean = 0, stddev = 0, min = 0, max = 0; };

Stats summarize(const std::vector<double>& values) {
    Stats s;
    s.min = *std::min_element(values.begin(), values.end());
    s.max = *std::max_element(values.begin(), values.end());
    for (double v : values) s.mean += v;
    s.mean /= static_cast<double>(values.size());
    if (values.size() > 1) {
        double sum = 0;
        for (double v : values) sum += (v - s.mean) * (v - s.mean);
        s.stddev = std::sqrt(sum / static_cast<double>(values.size() - 1));
    }
    return s;
}

template <class F>
double seconds_for(F&& call) {
    const auto start = Clock::now();
    call();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<int> parse_int_list(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        std::size_t used = 0;
        const int value = std::stoi(item, &used);
        if (used != item.size() || value <= 0) throw std::invalid_argument("sizes must be positive integers: " + text);
        values.push_back(value);
    }
    if (values.empty()) throw std::invalid_argument("--sizes needs at least one size");
    return values;
}

int parse_positive(const std::string& text, const char* name) {
    std::size_t used = 0;
    const int value = std::stoi(text, &used);
    if (used != text.size() || value <= 0) throw std::invalid_argument(std::string(name) + " must be a positive integer");
    return value;
}

void print_usage() {
    std::cout <<
"usage: benchmark [options]\n"
"  --sizes=128,256,...     matrix sizes (default 128,256,512,1024,2048,4096)\n"
"  --repeats=5             measured calls per OpenMP/CUDA configuration\n"
"  --seq-repeats=K         measured calls of the sequential baseline (default = repeats;\n"
"                          use 1-2 for N=4096, it takes minutes per call)\n"
"  --input=random|mixed|small|large|pattern|identity|ones   (default random)\n"
"  --seed=2026             recorded in the CSV\n"
"  --cpu=none|focused|full OpenMP configurations: none, 23 focused (default), all 75\n"
"  --cuda                  also run the 6 CUDA configurations (needs a CUDA build)\n"
"  --collapsed-max-n=2048  skip the very slow 'collapsed' strategy above this N\n"
"  --csv=results/benchmark.csv   rows are APPENDED; header written for a new file\n"
"  --label=NAME            machine name stored in every CSV row\n";
}

Settings parse(int argc, char** argv) {
    Settings s;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto value = [&](const char* prefix) -> std::string {
            const std::string p(prefix);
            return arg.substr(p.size());
        };
        auto starts = [&](const char* prefix) { return arg.rfind(prefix, 0) == 0; };
        if (arg == "--help" || arg == "-h") { print_usage(); std::exit(0); }
        else if (starts("--sizes=")) s.sizes = parse_int_list(value("--sizes="));
        else if (starts("--repeats=")) s.repeats = parse_positive(value("--repeats="), "--repeats");
        else if (starts("--seq-repeats=")) s.seq_repeats = parse_positive(value("--seq-repeats="), "--seq-repeats");
        else if (starts("--input=")) s.input = value("--input=");
        else if (starts("--seed=")) {
            const std::string text = value("--seed=");
            if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
                throw std::invalid_argument("--seed must be an unsigned integer");
            const unsigned long long parsed = std::stoull(text);
            if (parsed > 0xFFFFFFFFull) throw std::invalid_argument("--seed exceeds 32 bits");
            s.seed = static_cast<unsigned>(parsed);
        }
        else if (starts("--cpu=")) s.cpu_mode = value("--cpu=");
        else if (arg == "--cuda") s.cuda = true;
        else if (starts("--collapsed-max-n=")) s.collapsed_max_n = parse_positive(value("--collapsed-max-n="), "--collapsed-max-n");
        else if (starts("--csv=")) s.csv = value("--csv=");
        else if (starts("--label=")) s.label = value("--label=");
        else throw std::invalid_argument("unknown option: " + arg + " (try --help)");
    }
    if (!pdc_shared::is_known_kind(s.input)) throw std::invalid_argument("unknown input kind: " + s.input);
    if (s.cpu_mode != "none" && s.cpu_mode != "focused" && s.cpu_mode != "full")
        throw std::invalid_argument("--cpu must be none, focused or full");
    if (s.seq_repeats < 0) s.seq_repeats = s.repeats;
#ifndef PDC_WITH_CUDA
    if (s.cuda) throw std::invalid_argument("this binary was built WITHOUT CUDA; rebuild with benchmarks/build-cuda.ps1");
#endif
    return s;
}

// ---- CSV ---------------------------------------------------------------------------------
const char* kHeader =
    "machine,input,seed,n,version,strategy,schedule,threads,tile,block,repeats,warmup,"
    "time_s,std_s,min_s,max_s,h2d_s,kernel_s,d2h_s,speedup,kernel_speedup,efficiency,"
    "gflops,kernel_gflops,max_abs_error,correctness";

struct Row {
    int n = 0;
    std::string version, strategy, schedule;
    int threads = 0, tile = 0, block = 0, repeats = 0, warmup = 0;
    Stats time;                         // primary time per call (seconds)
    bool has_gpu = false;
    double h2d = 0, kernel = 0, d2h = 0; // seconds (means)
    double speedup = 0, kernel_speedup = 0, efficiency = 0, gflops = 0, kernel_gflops = 0;
    double max_error = 0;
    bool correct = true;
};

class CsvWriter {
public:
    CsvWriter(const std::string& path, const Settings& s) : settings_(s) {
        bool need_header = true;
        { std::ifstream existing(path); need_header = !existing.good() || existing.peek() == std::ifstream::traits_type::eof(); }
        out_.open(path, std::ios::app);
        if (!out_) throw std::runtime_error("cannot open CSV for writing: " + path + " (does the folder exist?)");
        if (need_header) out_ << kHeader << '\n';
    }
    void write(const Row& r) {
        auto optional_int = [](int v) { return v > 0 ? std::to_string(v) : std::string(); };
        auto optional_num = [](bool present, double v) {
            if (!present) return std::string();
            std::ostringstream o; o << std::setprecision(9) << v; return o.str();
        };
        std::ostringstream line;
        line << std::setprecision(9);
        line << settings_.label << ',' << settings_.input << ',' << settings_.seed << ',' << r.n << ','
             << r.version << ',' << r.strategy << ',' << r.schedule << ',' << optional_int(r.threads) << ','
             << optional_int(r.tile) << ',' << optional_int(r.block) << ',' << r.repeats << ',' << r.warmup << ','
             << r.time.mean << ',' << r.time.stddev << ',' << r.time.min << ',' << r.time.max << ','
             << optional_num(r.has_gpu, r.h2d) << ',' << optional_num(r.has_gpu, r.kernel) << ','
             << optional_num(r.has_gpu, r.d2h) << ',' << r.speedup << ','
             << optional_num(r.has_gpu, r.kernel_speedup) << ',' << optional_num(r.threads > 0, r.efficiency) << ','
             << r.gflops << ',' << optional_num(r.has_gpu, r.kernel_gflops) << ',' << r.max_error << ','
             << (r.correct ? "PASS" : "FAIL");
        out_ << line.str() << '\n';
        out_.flush();   // keep results even if a long run is interrupted
    }
private:
    std::ofstream out_;
    const Settings& settings_;
};

// ---- configuration lists -------------------------------------------------------------------
struct CpuConfig { pdc::CpuStrategy strategy; pdc::CpuSchedule schedule; int threads; int tile; };

const char* name_of(pdc::CpuStrategy s) {
    return s == pdc::CpuStrategy::rows ? "rows" : s == pdc::CpuStrategy::collapsed ? "collapsed" : "tiled";
}
const char* name_of(pdc::CpuSchedule s) {
    return s == pdc::CpuSchedule::static_schedule ? "static" : s == pdc::CpuSchedule::dynamic ? "dynamic" : "guided";
}

std::vector<CpuConfig> cpu_configs(const std::string& mode) {
    using S = pdc::CpuStrategy; using Sc = pdc::CpuSchedule;
    std::vector<CpuConfig> list;
    const S strategies[] = {S::rows, S::collapsed, S::tiled};
    const Sc schedules[] = {Sc::static_schedule, Sc::dynamic, Sc::guided};
    const int thread_counts[] = {1, 2, 4, 8, 12};
    if (mode == "full") {
        for (S st : strategies) for (Sc sc : schedules) for (int t : thread_counts)
            for (int tile : {16, 32, 64}) {
                if (st != S::tiled && tile != 32) continue;   // tile size only matters for tiled
                list.push_back({st, sc, t, tile});
            }
    } else if (mode == "focused") {
        for (S st : strategies) for (int t : thread_counts) list.push_back({st, Sc::static_schedule, t, 32});  // thread scaling
        for (S st : strategies) for (Sc sc : {Sc::dynamic, Sc::guided}) list.push_back({st, sc, 12, 32});     // schedules @12
        for (int tile : {16, 64}) list.push_back({S::tiled, Sc::static_schedule, 12, tile});                  // tile sizes @12
    }
    return list;
}

std::string cpu_label(const CpuConfig& c) {
    std::ostringstream o;
    o << name_of(c.strategy) << " schedule=" << name_of(c.schedule) << " threads=" << c.threads;
    if (c.strategy == pdc::CpuStrategy::tiled) o << " tile=" << c.tile;
    return o.str();
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Settings settings = parse(argc, argv);
        CsvWriter csv(settings.csv, settings);
        omp_set_dynamic(0);
        int failures = 0;

        std::cout << "PDC shared benchmark | machine=" << settings.label << " | input=" << settings.input
                  << " seed=" << settings.seed << " | repeats=" << settings.repeats
                  << " seq_repeats=" << settings.seq_repeats << " | cpu=" << settings.cpu_mode
                  << " | cuda=" << (settings.cuda ? "yes" : "no") << " | logical_cpus=" << omp_get_num_procs()
                  << " | csv=" << settings.csv << '\n';
#ifdef __VERSION__
        std::cout << "compiler: " << __VERSION__ << '\n';
#endif
        std::cout << std::fixed << std::setprecision(3);

        for (const int n : settings.sizes) {
            const std::size_t count = pdc_shared::element_count(n);
            const double operations = 2.0 * n * static_cast<double>(n) * n;
            std::cout << "\n=== N=" << n << " (" << (3 * count * sizeof(float)) / (1024.0 * 1024.0) << " MiB for A/B/C) ===\n";

            std::vector<float> a(count), b(count), reference(count), output(count);
            pdc_shared::generate_inputs(a, b, n, settings.input, settings.seed);   // outside every timer

            // -------- sequential baseline (also the correctness reference) --------
            // One warm-up only for N <= 1024; at larger N a single call already runs for
            // seconds-to-minutes, so an extra warm-up call would only double the wait.
            const int seq_warmup = n <= 1024 ? 1 : 0;
            for (int w = 0; w < seq_warmup; ++w) pdc::matmul_sequential(a.data(), b.data(), reference.data(), n);
            std::vector<double> seq_times;
            for (int r = 0; r < settings.seq_repeats; ++r)
                seq_times.push_back(seconds_for([&] { pdc::matmul_sequential(a.data(), b.data(), reference.data(), n); }));
            for (std::size_t i = 0; i < count; ++i)
                if (!std::isfinite(reference[i])) throw std::runtime_error("sequential reference contains NaN/Inf");
            const Stats seq = summarize(seq_times);
            {
                Row row; row.n = n; row.version = "sequential"; row.strategy = "ijk"; row.schedule = "";
                row.threads = 1; row.repeats = settings.seq_repeats; row.warmup = seq_warmup; row.time = seq;
                row.speedup = 1.0; row.efficiency = 1.0; row.gflops = operations / seq.mean / 1e9;
                csv.write(row);
                std::cout << "sequential                                   mean_ms=" << seq.mean * 1000
                          << " std_ms=" << seq.stddev * 1000 << " GFLOPS=" << row.gflops << " (reference)\n";
            }

            // -------- OpenMP --------
            for (const CpuConfig& config : cpu_configs(settings.cpu_mode)) {
                if (config.strategy == pdc::CpuStrategy::collapsed && n > settings.collapsed_max_n) {
                    std::cout << "skip " << cpu_label(config) << " (N > --collapsed-max-n)\n";
                    continue;
                }
                pdc::CpuOptions options;
                options.threads = config.threads; options.tile_size = config.tile;
                options.strategy = config.strategy; options.schedule = config.schedule;
                auto multiply = [&] { pdc::matmul_openmp(a.data(), b.data(), output.data(), n, options); };

                std::fill(output.begin(), output.end(), 0.0f);
                multiply();   // warm-up: thread pool start-up, cache/page warm
                bool correct = pdc_shared::compare(output.data(), reference.data(), count).ok;
                double max_error = 0;
                std::vector<double> times;
                for (int r = 0; r < settings.repeats; ++r) {
                    times.push_back(seconds_for(multiply));
                    const auto result = pdc_shared::compare(output.data(), reference.data(), count);  // untimed
                    max_error = std::max(max_error, result.max_abs_error);
                    correct = correct && result.ok;
                }
                Row row; row.n = n; row.version = "openmp"; row.strategy = name_of(config.strategy);
                row.schedule = name_of(config.schedule); row.threads = config.threads;
                row.tile = config.strategy == pdc::CpuStrategy::tiled ? config.tile : 0;
                row.repeats = settings.repeats; row.warmup = 1; row.time = summarize(times);
                row.speedup = seq.mean / row.time.mean; row.efficiency = row.speedup / config.threads;
                row.gflops = operations / row.time.mean / 1e9; row.max_error = max_error; row.correct = correct;
                csv.write(row);
                std::cout << std::left << std::setw(44) << cpu_label(config) << std::right
                          << " mean_ms=" << row.time.mean * 1000 << " speedup=" << row.speedup
                          << " eff=" << row.efficiency << " GFLOPS=" << row.gflops << (correct ? " PASS" : " FAIL") << '\n';
                if (!correct) ++failures;
            }

#ifdef PDC_WITH_CUDA
            // -------- CUDA --------
            if (settings.cuda) {
                for (auto strategy : {pdc::CudaStrategy::naive, pdc::CudaStrategy::tiled})
                    for (int block : {8, 16, 32}) {
                        const pdc::CudaOptions options{block, strategy};
                        std::fill(output.begin(), output.end(), 0.0f);
                        pdc::matmul_cuda(a.data(), b.data(), output.data(), n, options);   // warm-up (context, module load)
                        bool correct = pdc_shared::compare(output.data(), reference.data(), count).ok;
                        double max_error = 0;
                        std::vector<double> totals;
                        double h2d = 0, kernel = 0, d2h = 0;
                        for (int r = 0; r < settings.repeats; ++r) {
                            const pdc::GpuTimes t = pdc::matmul_cuda(a.data(), b.data(), output.data(), n, options);
                            totals.push_back(t.total_ms / 1000.0);
                            h2d += t.host_to_device_ms / 1000.0; kernel += t.kernel_ms / 1000.0; d2h += t.device_to_host_ms / 1000.0;
                            const auto result = pdc_shared::compare(output.data(), reference.data(), count);   // untimed
                            max_error = std::max(max_error, result.max_abs_error);
                            correct = correct && result.ok;
                        }
                        Row row; row.n = n; row.version = "cuda";
                        row.strategy = strategy == pdc::CudaStrategy::naive ? "naive" : "tiled";
                        row.block = block; row.repeats = settings.repeats; row.warmup = 1; row.time = summarize(totals);
                        row.has_gpu = true; row.h2d = h2d / settings.repeats; row.kernel = kernel / settings.repeats;
                        row.d2h = d2h / settings.repeats;
                        row.speedup = seq.mean / row.time.mean; row.kernel_speedup = seq.mean / row.kernel;
                        row.gflops = operations / row.time.mean / 1e9; row.kernel_gflops = operations / row.kernel / 1e9;
                        row.max_error = max_error; row.correct = correct;
                        csv.write(row);
                        std::cout << "cuda " << row.strategy << " block=" << block << "                     "
                                  << " total_ms=" << row.time.mean * 1000 << " kernel_ms=" << row.kernel * 1000
                                  << " speedup(total)=" << row.speedup << " speedup(kernel)=" << row.kernel_speedup
                                  << (correct ? " PASS" : " FAIL") << '\n';
                        if (!correct) ++failures;
                    }
            }
#endif
        }
        if (failures) {
            std::cerr << "\nFAIL: " << failures << " configuration(s) did not match the sequential reference. See CSV 'correctness' column.\n";
            return 2;
        }
        std::cout << "\nPASS: every measured output matched the sequential reference. CSV: " << settings.csv << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
