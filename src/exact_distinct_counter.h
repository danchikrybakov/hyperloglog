#pragma once

#include <cstddef>
#include <string>
#include <unordered_set>

class ExactDistinctCounter {
public:
    explicit ExactDistinctCounter(std::size_t reserve_hint = 0) {
        if (reserve_hint > 0) {
            set_.reserve(reserve_hint);
        }
    }

    void Reset() { set_.clear(); }

    void Add(const std::string& x) {
        set_.insert(x);
    }

    std::size_t Count() const { return set_.size(); }

private:
    std::unordered_set<std::string> set_;
};
