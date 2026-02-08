#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>
#include <bit>
#include <algorithm>

#include "hash_func_gen.h"

class HyperLogLog {
public:
    // B = число бит индекса регистра; m = 2^B регистров
    explicit HyperLogLog(int B, HashFuncGen hash_func)
        : B_(B),
          m_(static_cast<std::uint32_t>(1u) << static_cast<std::uint32_t>(B)),
          hf_(hash_func),
          regs_(m_, 0)
    {
        if (B_ < 4 || B_ > 20) {
            throw std::invalid_argument("B must be in [4,20]");
        }
    }

    void Reset() {
        std::fill(regs_.begin(), regs_.end(), 0);
    }

    void Add(const std::string& x) {
        const std::uint32_t h = hf_(x);
        AddHash(h);
    }

    // Оценка Nt (с small-range и large-range correction)
    double Estimate() const {
        const double alpha = AlphaM(m_);

        double sum = 0.0;
        std::uint32_t V = 0; // число нулевых регистров

        for (std::uint8_t r : regs_) {
            // 2^{-r} = ldexp(1.0, -r)
            sum += std::ldexp(1.0, -static_cast<int>(r));
            if (r == 0) ++V;
        }

        // "сырая" оценка
        double E = alpha * static_cast<double>(m_) * static_cast<double>(m_) / sum;

        // Small-range correction (LinearCounting)
        if (E <= 2.5 * static_cast<double>(m_) && V > 0) {
            const double m_d = static_cast<double>(m_);
            return m_d * std::log(m_d / static_cast<double>(V));
        }

        // Large-range correction для 32-битного пространства
        const double TWO32 = 4294967296.0; // 2^32
        if (E > (TWO32 / 30.0)) {
            return -TWO32 * std::log(1.0 - E / TWO32);
        }

        return E;
    }

    int B() const { return B_; }
    std::uint32_t M() const { return m_; }

private:
    void AddHash(std::uint32_t h) {
        // индекс регистра = первые B бит хеша
        const std::uint32_t idx = h >> (32 - B_);

        // оставшиеся (32-B) бит используем для rho
        // сдвиг влево B: нужные биты становятся старшими
        const std::uint32_t w = (h << B_);

        const std::uint8_t rank = Rho(w, 32 - B_);
        if (rank > regs_[idx]) regs_[idx] = rank;
    }

    static std::uint8_t Rho(std::uint32_t w, int bits) {
        // rho = 1 + число ведущих нулей среди первых 'bits' битов (считая от MSB)
        if (bits <= 0) return 1;

        if (w == 0u) {
            return static_cast<std::uint8_t>(bits + 1);
        }

        int lz = std::__countl_zero(w); // 0..32
        if (lz > bits) lz = bits;
        return static_cast<std::uint8_t>(lz + 1);
    }

    static double AlphaM(std::uint32_t m) {
        if (m == 16) return 0.673;
        if (m == 32) return 0.697;
        if (m == 64) return 0.709;
        return 0.7213 / (1.0 + 1.079 / static_cast<double>(m));
    }

    int B_;
    std::uint32_t m_;
    HashFuncGen hf_;
    std::vector<std::uint8_t> regs_;
};
