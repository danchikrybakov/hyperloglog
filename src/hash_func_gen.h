#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>


class HashFuncGen {
public:
    explicit HashFuncGen(std::uint64_t seed = 1234567ULL) : seed_(seed) {}

    // h: string -> uint32_t (модуль 2^32)
    std::uint32_t operator()(const std::string& s) const {
        std::uint64_t h = Fnv1a64(s, seed_);
        h = SplitMix64(h);
        return static_cast<std::uint32_t>(h & 0xFFFFFFFFu);
    }

    // Быстрый тест равномерности: chi-square по 2^bucket_bits корзинам
    double ChiSquareStatistic(const std::vector<std::string>& sample, int bucket_bits) const {
        if (bucket_bits <= 0 || bucket_bits > 20) {
            throw std::invalid_argument("bucket_bits must be in [1,20]");
        }
        const std::size_t buckets = static_cast<std::size_t>(1u) << bucket_bits;
        std::vector<std::size_t> cnt(buckets, 0);

        for (const std::string& x : sample) {
            std::uint32_t hx = (*this)(x);
            // берём старшие bucket_bits для корзины
            std::size_t b = static_cast<std::size_t>(hx >> (32 - bucket_bits));
            cnt[b]++;
        }

        const double expected = static_cast<double>(sample.size()) / static_cast<double>(buckets);
        double chi2 = 0.0;
        for (std::size_t c : cnt) {
            const double diff = static_cast<double>(c) - expected;
            chi2 += (diff * diff) / expected;
        }
        return chi2;
    }

private:
    static std::uint64_t Fnv1a64(const std::string& s, std::uint64_t seed) {
        // FNV-1a 64-bit
        constexpr std::uint64_t kOffset = 14695981039346656037ULL;
        constexpr std::uint64_t kPrime  = 1099511628211ULL;

        std::uint64_t h = kOffset ^ seed;
        for (unsigned char ch : s) {
            h ^= static_cast<std::uint64_t>(ch);
            h *= kPrime;
        }
        return h;
    }

    static std::uint64_t SplitMix64(std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    std::uint64_t seed_;
};
