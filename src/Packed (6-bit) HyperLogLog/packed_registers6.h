#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <algorithm>

class PackedRegisters6 {
public:
    explicit PackedRegisters6(std::uint32_t m)
        : m_(m)
    {
        const std::uint64_t total_bits = 6ull * static_cast<std::uint64_t>(m_);
        const std::size_t blocks = static_cast<std::size_t>((total_bits + 63ull) / 64ull);
        data_.assign(blocks, 0ull);
    }

    void Reset() {
        std::fill(data_.begin(), data_.end(), 0ull);
    }

    std::uint8_t Get(std::uint32_t i) const {
        if (i >= m_) throw std::out_of_range("PackedRegisters6::Get index out of range");

        const std::uint64_t bitpos = 6ull * static_cast<std::uint64_t>(i);
        const std::size_t b = static_cast<std::size_t>(bitpos / 64ull);
        const std::uint32_t off = static_cast<std::uint32_t>(bitpos % 64ull);

        if (off <= 58u) {
            const std::uint64_t v = (data_[b] >> off) & 0x3Full;
            return static_cast<std::uint8_t>(v);
        } else {
            // пересечение границы блока
            const std::uint32_t low_bits = 64u - off;
            const std::uint64_t low = (data_[b] >> off) & ((1ull << low_bits) - 1ull);
            const std::uint64_t high = data_[b + 1] & ((1ull << (6u - low_bits)) - 1ull);
            const std::uint64_t v = low | (high << low_bits);
            return static_cast<std::uint8_t>(v);
        }
    }

    void SetMax(std::uint32_t i, std::uint8_t val) {
        if (val > 63u) val = 63u;
        const std::uint8_t cur = Get(i);
        if (val <= cur) return;
        Set(i, val);
    }

    std::uint32_t Size() const { return m_; }

    // «полезная» память под данные (без overhead vector)
    std::size_t PayloadBytes() const {
        const std::uint64_t total_bits = 6ull * static_cast<std::uint64_t>(m_);
        return static_cast<std::size_t>((total_bits + 7ull) / 8ull);
    }

private:
    void Set(std::uint32_t i, std::uint8_t val) {
        const std::uint64_t bitpos = 6ull * static_cast<std::uint64_t>(i);
        const std::size_t b = static_cast<std::size_t>(bitpos / 64ull);
        const std::uint32_t off = static_cast<std::uint32_t>(bitpos % 64ull);

        const std::uint64_t v = static_cast<std::uint64_t>(val) & 0x3Full;

        if (off <= 58u) {
            const std::uint64_t mask = 0x3Full << off;
            data_[b] = (data_[b] & ~mask) | (v << off);
        } else {
            const std::uint32_t low_bits = 64u - off;
            const std::uint32_t high_bits = 6u - low_bits;

            const std::uint64_t low_mask = ((1ull << low_bits) - 1ull) << off;
            const std::uint64_t low_part = (v & ((1ull << low_bits) - 1ull)) << off;

            data_[b] = (data_[b] & ~low_mask) | low_part;

            const std::uint64_t high_mask = (1ull << high_bits) - 1ull;
            const std::uint64_t high_part = (v >> low_bits) & high_mask;

            data_[b + 1] = (data_[b + 1] & ~high_mask) | high_part;
        }
    }

    std::uint32_t m_;
    std::vector<std::uint64_t> data_;
};
