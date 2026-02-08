#include <cstddef>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>

#include "random_stream_gen.h"
#include "hash_func_gen.h"
#include "hyperloglog.h"
#include "exact_distinct_counter.h"

struct ExperimentConfig {
    int B = 14;                 // число бит индекса регистра
    int streams = 100;           // количество потоков
    std::size_t N = 200000;     // длина потока
    int step_percent = 5;       // 5%,10%,...,100%
    double repeat_prob = 0.1;   // доля повторов
    std::uint64_t seed = 42;    // seed генератора строк
    std::uint64_t hash_seed_base = 1000; // seed хеш-функции
};

static void WritePerStreamCSV(
    const std::string& path,
    const std::vector<std::size_t>& prefix_sizes,
    const std::vector<std::vector<std::size_t>>& exact,
    const std::vector<std::vector<double>>& estimate)
{
    std::ofstream out(path);
    out << "step,prefixN,exact,estimate,stream_id\n";
    const int R = static_cast<int>(exact.size());
    const int T = static_cast<int>(prefix_sizes.size());

    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) {
            out << t << "," << prefix_sizes[static_cast<std::size_t>(t)] << ","
                << exact[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)] << ","
                << estimate[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)] << ","
                << r << "\n";
        }
    }
}

static void WriteStatsCSV(
    const std::string& path,
    const std::vector<std::size_t>& prefix_sizes,
    const std::vector<std::vector<std::size_t>>& exact,
    const std::vector<std::vector<double>>& estimate)
{
    std::ofstream out(path);
    out << "step,prefixN,exact_mean,estimate_mean,estimate_std,rel_err_mean\n";

    const int R = static_cast<int>(estimate.size());
    const int T = static_cast<int>(prefix_sizes.size());

    for (int t = 0; t < T; ++t) {
        double sum_est = 0.0;
        double sumsq_est = 0.0;
        double sum_exact = 0.0;
        double sum_rel_err = 0.0;

        for (int r = 0; r < R; ++r) {
            const double e = estimate[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)];
            const double x = static_cast<double>(exact[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)]);

            sum_est += e;
            sumsq_est += e * e;
            sum_exact += x;

            if (x > 0.0) sum_rel_err += (e - x) / x;
        }

        const double mean_est = sum_est / static_cast<double>(R);
        const double mean_exact = sum_exact / static_cast<double>(R);
        const double mean_rel_err = sum_rel_err / static_cast<double>(R);

        double var = 0.0;
        if (R > 1) {
            var = (sumsq_est - (sum_est * sum_est) / static_cast<double>(R)) / static_cast<double>(R - 1);
        }
        if (var < 0.0) var = 0.0;
        const double std_est = std::sqrt(var);

        out << t << "," << prefix_sizes[static_cast<std::size_t>(t)] << ","
            << mean_exact << "," << mean_est << "," << std_est << "," << mean_rel_err << "\n";
    }
}

static void RunExperiment(const ExperimentConfig& cfg) {
    RandomStreamGen stream_gen(cfg.seed);
    const std::vector<std::size_t> prefix_sizes =
        RandomStreamGen::MakePrefixSizes(cfg.N, cfg.step_percent);

    const int R = cfg.streams;
    const std::size_t T = prefix_sizes.size();

    std::vector<std::vector<std::size_t>> exact(static_cast<std::size_t>(R),
                                                std::vector<std::size_t>(T, 0));
    std::vector<std::vector<double>> estimate(static_cast<std::size_t>(R),
                                              std::vector<double>(T, 0.0));

    for (int r = 0; r < R; ++r) {
        // генерируем поток
        std::vector<std::string> stream = stream_gen.Generate(cfg.N, cfg.repeat_prob);

        // отдельный seed хеша на поток (можно фиксировать, но так удобнее для независимости)
        HashFuncGen hf(cfg.hash_seed_base + static_cast<std::uint64_t>(r));
        HyperLogLog hll(cfg.B, hf);

        ExactDistinctCounter exact_counter(cfg.N);

        std::size_t checkpoint = 0;
        for (std::size_t i = 0; i < cfg.N; ++i) {
            hll.Add(stream[i]);
            exact_counter.Add(stream[i]);

            const std::size_t processed = i + 1;
            if (checkpoint < T && processed == prefix_sizes[checkpoint]) {
                exact[static_cast<std::size_t>(r)][checkpoint] = exact_counter.Count();
                estimate[static_cast<std::size_t>(r)][checkpoint] = hll.Estimate();
                ++checkpoint;
                if (checkpoint == T) break;
            }
        }

        std::cerr << "done stream " << r << "\n";
    }

    WritePerStreamCSV("results.csv", prefix_sizes, exact, estimate);
    WriteStatsCSV("stats.csv", prefix_sizes, exact, estimate);

    const double m = static_cast<double>(static_cast<std::uint32_t>(1u) << cfg.B);
    const double rse_104 = 1.04 / std::sqrt(m);
    const double rse_132 = 1.32 / std::sqrt(m);

    std::cerr << "B=" << cfg.B << " m=" << static_cast<std::uint32_t>(1u << cfg.B)
              << " theoretical RSE ~ 1.04/sqrt(m)=" << rse_104
              << " and 1.32/sqrt(m)=" << rse_132 << "\n";
}

int main() {
    ExperimentConfig cfg;
    RunExperiment(cfg);
    return 0;
}
