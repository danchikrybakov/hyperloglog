#include <cstddef>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <unordered_map>
#include <algorithm>

#include "../random_stream_gen.h"
#include "../hash_func_gen.h"
#include "../hyperloglog.h"
#include "hyperloglog_sparse_packed.h"
#include "../exact_distinct_counter.h"

struct ExperimentConfig {
    int B = 14;
    int streams = 100;
    std::size_t N = 200000;
    int step_percent = 5;
    double repeat_prob = 0.15;
    std::uint64_t seed = 42;
    std::uint64_t hash_seed_base = 1000;
};

static void WriteResultsCompareCSV(
    const std::string& path,
    const std::vector<std::size_t>& prefix_sizes,
    const std::vector<std::vector<std::size_t>>& exact,
    const std::vector<std::vector<double>>& est_std,
    const std::vector<std::vector<double>>& est_opt)
{
    std::ofstream out(path);
    out << "step,prefixN,exact,estimate,stream_id,algo\n";
    const int R = static_cast<int>(exact.size());
    const int T = static_cast<int>(prefix_sizes.size());

    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) {
            const std::size_t pn = prefix_sizes[static_cast<std::size_t>(t)];
            const std::size_t ex = exact[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)];

            out << t << "," << pn << "," << ex << "," << est_std[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)]
                << "," << r << ",std\n";

            out << t << "," << pn << "," << ex << "," << est_opt[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)]
                << "," << r << ",opt\n";
        }
    }
}

static void WriteMemoryCompareCSV(
    const std::string& path,
    const std::vector<std::size_t>& prefix_sizes,
    const std::vector<std::vector<std::size_t>>& mem_std,
    const std::vector<std::vector<std::size_t>>& mem_opt,
    const std::vector<std::vector<int>>& mode_opt) // 0=sparse,1=dense
{
    std::ofstream out(path);
    out << "step,prefixN,stream_id,algo,payload_bytes,mode\n";

    const int R = static_cast<int>(mem_std.size());
    const int T = static_cast<int>(prefix_sizes.size());

    for (int r = 0; r < R; ++r) {
        for (int t = 0; t < T; ++t) {
            const std::size_t pn = prefix_sizes[static_cast<std::size_t>(t)];

            out << t << "," << pn << "," << r << ",std," << mem_std[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)]
                << ",dense\n";

            out << t << "," << pn << "," << r << ",opt," << mem_opt[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)]
                << "," << (mode_opt[static_cast<std::size_t>(r)][static_cast<std::size_t>(t)] ? "dense" : "sparse") << "\n";
        }
    }
}

static void WriteStatsCompareCSV(const std::string& path, const std::string& results_path) {
    // Простой подсчёт статистик без pandas: прочитаем results_compare.csv и агрегируем по (algo,prefixN).
    std::ifstream in(results_path);
    if (!in) throw std::runtime_error("cannot open results file");

    std::string header;
    std::getline(in, header);

    // key: algo + "|" + prefixN
    struct Acc {
        double sum_est = 0.0;
        double sumsq_est = 0.0;
        double sum_exact = 0.0;
        double sum_rel = 0.0;
        int n = 0;
        int step = 0;
        std::size_t prefixN = 0;
        std::string algo;
    };

    std::unordered_map<std::string, Acc> mp;

    std::string line;
    while (std::getline(in, line)) {
        // step,prefixN,exact,estimate,stream_id,algo
        // парсим вручную
        std::vector<std::string> f;
        f.reserve(6);

        std::size_t pos = 0;
        while (true) {
            std::size_t comma = line.find(',', pos);
            if (comma == std::string::npos) {
                f.push_back(line.substr(pos));
                break;
            }
            f.push_back(line.substr(pos, comma - pos));
            pos = comma + 1;
        }
        if (f.size() != 6) continue;

        const int step = std::stoi(f[0]);
        const std::size_t prefixN = static_cast<std::size_t>(std::stoll(f[1]));
        const double exact = std::stod(f[2]);
        const double est = std::stod(f[3]);
        const std::string algo = f[5];

        const double rel = (exact > 0.0) ? (est - exact) / exact : 0.0;

        const std::string key = algo + "|" + f[1];
        Acc& a = mp[key];
        a.step = step;
        a.prefixN = prefixN;
        a.algo = algo;
        a.sum_est += est;
        a.sumsq_est += est * est;
        a.sum_exact += exact;
        a.sum_rel += rel;
        a.n += 1;
    }

    // пишем stats
    std::ofstream out(path);
    out << "step,prefixN,algo,exact_mean,estimate_mean,estimate_std,rel_err_mean\n";

    // чтобы вывод был отсортированным
    std::vector<Acc> vec;
    vec.reserve(mp.size());
    for (const auto& kv : mp) vec.push_back(kv.second);

    std::sort(vec.begin(), vec.end(), [](const Acc& a, const Acc& b) {
        if (a.algo != b.algo) return a.algo < b.algo;
        return a.prefixN < b.prefixN;
    });

    for (const Acc& a : vec) {
        const double mean_est = a.sum_est / a.n;
        const double mean_exact = a.sum_exact / a.n;
        const double mean_rel = a.sum_rel / a.n;

        double var = 0.0;
        if (a.n > 1) {
            var = (a.sumsq_est - (a.sum_est * a.sum_est) / a.n) / (a.n - 1);
            if (var < 0.0) var = 0.0;
        }
        const double std_est = std::sqrt(var);

        out << a.step << "," << a.prefixN << "," << a.algo << ","
            << mean_exact << "," << mean_est << "," << std_est << "," << mean_rel << "\n";
    }
}

static void RunStage4(const ExperimentConfig& cfg) {
    RandomStreamGen stream_gen(cfg.seed);
    const std::vector<std::size_t> prefix_sizes =
        RandomStreamGen::MakePrefixSizes(cfg.N, cfg.step_percent);

    const int R = cfg.streams;
    const std::size_t T = prefix_sizes.size();

    std::vector<std::vector<std::size_t>> exact(static_cast<std::size_t>(R),
                                                std::vector<std::size_t>(T, 0));
    std::vector<std::vector<double>> est_std(static_cast<std::size_t>(R),
                                             std::vector<double>(T, 0.0));
    std::vector<std::vector<double>> est_opt(static_cast<std::size_t>(R),
                                             std::vector<double>(T, 0.0));

    std::vector<std::vector<std::size_t>> mem_std(static_cast<std::size_t>(R),
                                                  std::vector<std::size_t>(T, 0));
    std::vector<std::vector<std::size_t>> mem_opt(static_cast<std::size_t>(R),
                                                  std::vector<std::size_t>(T, 0));
    std::vector<std::vector<int>> mode_opt(static_cast<std::size_t>(R),
                                           std::vector<int>(T, 0));

    const std::uint32_t m = static_cast<std::uint32_t>(1u) << cfg.B;
    const std::size_t std_payload_const = static_cast<std::size_t>(m) * sizeof(std::uint8_t); // uint8_t regs

    for (int r = 0; r < R; ++r) {
        std::vector<std::string> stream = stream_gen.Generate(cfg.N, cfg.repeat_prob);

        HashFuncGen hf(cfg.hash_seed_base + static_cast<std::uint64_t>(r));

        HyperLogLog hll_std(cfg.B, hf);
        HyperLogLogSparsePacked hll_opt(cfg.B, hf);

        ExactDistinctCounter exact_counter(cfg.N);

        std::size_t checkpoint = 0;
        for (std::size_t i = 0; i < cfg.N; ++i) {
            hll_std.Add(stream[i]);
            hll_opt.Add(stream[i]);
            exact_counter.Add(stream[i]);

            const std::size_t processed = i + 1;
            if (checkpoint < T && processed == prefix_sizes[checkpoint]) {
                exact[static_cast<std::size_t>(r)][checkpoint] = exact_counter.Count();

                est_std[static_cast<std::size_t>(r)][checkpoint] = hll_std.Estimate();
                est_opt[static_cast<std::size_t>(r)][checkpoint] = hll_opt.Estimate();

                mem_std[static_cast<std::size_t>(r)][checkpoint] = std_payload_const;
                mem_opt[static_cast<std::size_t>(r)][checkpoint] = hll_opt.PayloadBytes();
                mode_opt[static_cast<std::size_t>(r)][checkpoint] = hll_opt.IsDense() ? 1 : 0;

                ++checkpoint;
                if (checkpoint == T) break;
            }
        }

        std::cerr << "done stream " << r << "\n";
    }

    WriteResultsCompareCSV("results_compare.csv", prefix_sizes, exact, est_std, est_opt);
    WriteMemoryCompareCSV("memory_compare.csv", prefix_sizes, mem_std, mem_opt, mode_opt);
    WriteStatsCompareCSV("stats_compare.csv", "results_compare.csv");

    // Теория (для отчёта)
    const double md = static_cast<double>(m);
    const double rse_104 = 1.04 / std::sqrt(md);
    const double rse_132 = 1.32 / std::sqrt(md);
    std::cerr << "B=" << cfg.B << " m=" << m
              << " RSE~" << rse_104 << " (1.04/sqrt(m)), "
              << rse_132 << " (1.32/sqrt(m))\n";
}

int main() {
    ExperimentConfig cfg;
    RunStage4(cfg);
    return 0;
}
