#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <cmath>
#include <bit>
#include <stdexcept>
#include <algorithm>

#include "../hash_func_gen.h"
#include "packed_registers6.h"

class HyperLogLogSparsePacked {
public:
    explicit HyperLogLogSparsePacked(int B, HashFuncGen hash_func)
        : B_(B),
          m_(static_cast<std::uint32_t>(1u) << static_cast<std::uint32_t>(B)),
          hf_(hash_func),
          dense_(false),
          dense_regs_(m_),
          convert_threshold_(m_ / 2u)
    {
        if (B_ < 4 || B_ > 20) throw std::invalid_argument("B must be in [4,20]");
        sparse_.reserve(static_cast<std::size_t>(m_ / 4u));
    }

    void Reset() {
        dense_ = false;
        sparse_.clear();
        dense_regs_.Reset();
    }

    void Add(const std::string& x) {
        const std::uint32_t h = hf_(x);
        const std::uint32_t idx = h >> (32 - B_);
        const std::uint32_t w   = (h << B_);
        const std::uint8_t rank = Rho(w, 32 - B_);

        if (!dense_) {
            auto it = sparse_.find(idx);
            if (it == sparse_.end()) {
                sparse_.emplace(idx, rank);
            } else {
                if (rank > it->second) it->second = rank;
            }

            if (sparse_.size() > convert_threshold_) {
                ConvertToDense();
            }
        } else {
            dense_regs_.SetMax(idx, rank);
        }
    }

    double Estimate() const {
        const double alpha = AlphaM(m_);

        double sum = 0.0;
        std::uint32_t V = 0;

        if (!dense_) {
            // отсутствующие индексы => регистр 0
            const std::uint32_t nz = static_cast<std::uint32_t>(sparse_.size());
            V = m_ - nz;
            sum = static_cast<double>(V) * 1.0; // 2^{-0} = 1

            for (const auto& kv : sparse_) {
                const std::uint8_t r = kv.second;
                sum += std::ldexp(1.0, -static_cast<int>(r));
            }
        } else {
            for (std::uint32_t i = 0; i < m_; ++i) {
                const std::uint8_t r = dense_regs_.Get(i);
                sum += std::ldexp(1.0, -static_cast<int>(r));
                if (r == 0) ++V;
            }
        }

        double E = alpha * static_cast<double>(m_) * static_cast<double>(m_) / sum;

        // Small-range: LinearCounting
        if (E <= 2.5 * static_cast<double>(m_) && V > 0) {
            const double md = static_cast<double>(m_);
            return md * std::log(md / static_cast<double>(V));
        }

        // Large-range correction (32-bit)
        const double TWO32 = 4294967296.0;
        if (E > (TWO32 / 30.0)) {
            return -TWO32 * std::log(1.0 - E / TWO32);
        }

        return E;
    }

    bool IsDense() const { return dense_; }

    // «полезная» память под данные (без overhead контейнеров).
    std::size_t PayloadBytes() const {
        if (dense_) {
            return dense_regs_.PayloadBytes(); // ~ 6m/8
        }
        // sparse payload оценим как idx(uint32) + rank(uint8) на запись
        // (это честная "полезная" часть, хотя unordered_map имеет большой overhead)
        return sparse_.size() * (sizeof(std::uint32_t) + sizeof(std::uint8_t));
    }

private:
    void ConvertToDense() {
        dense_regs_.Reset();
        for (const auto& kv : sparse_) {
            dense_regs_.SetMax(kv.first, kv.second);
        }
        sparse_.clear();
        sparse_.rehash(0); // отпустить бакеты по возможности
        dense_ = true;
    }

    static std::uint8_t Rho(std::uint32_t w, int bits) {
        if (bits <= 0) return 1;
        if (w == 0u) return static_cast<std::uint8_t>(bits + 1);
        int lz = std::__countl_zero(w);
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

    bool dense_;
    std::unordered_map<std::uint32_t, std::uint8_t> sparse_;
    PackedRegisters6 dense_regs_;
    std::uint32_t convert_threshold_;
};
