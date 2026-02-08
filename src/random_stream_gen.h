#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
#include <cmath>

class RandomStreamGen {
public:
    explicit RandomStreamGen(std::uint64_t seed = 42)
        : rng_(seed),
          len_dist_(10, 30),
          char_dist_(0, static_cast<int>(Alphabet().size()) - 1),
          prob_dist_(0.0, 1.0) {}

    // Генерирует поток из n строк.
    // repeat_prob — вероятность взять уже встречавшийся элемент (для потоков с повторами).
    std::vector<std::string> Generate(std::size_t n, double repeat_prob = 0.0) {
        if (repeat_prob < 0.0 || repeat_prob > 1.0) {
            throw std::invalid_argument("repeat_prob must be in [0,1]");
        }

        std::vector<std::string> stream;
        stream.reserve(n);

        pool_.clear();
        pool_.reserve(n);

        for (std::size_t i = 0; i < n; ++i) {
            if (!pool_.empty() && prob_dist_(rng_) < repeat_prob) {
                // Повтор из пула
                std::uniform_int_distribution<std::size_t> pick(0, pool_.size() - 1);
                stream.push_back(pool_[pick(rng_)]);
            } else {
                std::string s = RandomString();
                stream.push_back(s);
                pool_.push_back(s);
            }
        }
        return stream;
    }

    // Разбиение "моментов времени t" как размеры префиксов:
    // step_percent=5 -> 5%,10%,...,100%
    static std::vector<std::size_t> MakePrefixSizes(std::size_t total_n, int step_percent) {
        if (step_percent <= 0 || step_percent > 100) {
            throw std::invalid_argument("step_percent must be in (0,100]");
        }
        std::vector<std::size_t> pref;
        for (int p = step_percent; p <= 100; p += step_percent) {
            std::size_t sz = static_cast<std::size_t>(std::llround(static_cast<double>(total_n) * p / 100.0));
            if (sz > total_n) sz = total_n;
            if (pref.empty() || pref.back() != sz) pref.push_back(sz);
        }
        if (pref.empty() || pref.back() != total_n) pref.push_back(total_n);
        return pref;
    }

    // Алфавит по ТЗ: a-z, A-Z, 0-9, '-'
    static const std::string& Alphabet() {
        static const std::string kAlphabet =
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789-";
        return kAlphabet;
    }

private:
    std::string RandomString() {
        const std::string& a = Alphabet();
        const int L = len_dist_(rng_);

        std::string s;
        s.reserve(static_cast<std::size_t>(L));
        for (int i = 0; i < L; ++i) {
            s.push_back(a[static_cast<std::size_t>(char_dist_(rng_))]);
        }
        return s;
    }

    std::mt19937_64 rng_;
    std::uniform_int_distribution<int> len_dist_;
    std::uniform_int_distribution<int> char_dist_;
    std::uniform_real_distribution<double> prob_dist_;
    std::vector<std::string> pool_;
};
