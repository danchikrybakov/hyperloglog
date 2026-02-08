#include <iostream>
#include <vector>
#include <string>

#include "random_stream_gen.h"
#include "hash_func_gen.h"

int main() {
    const std::size_t N = 10000;

    RandomStreamGen gen(42);
    std::vector<std::string> stream = gen.Generate(N, 0.0);

    std::vector<std::size_t> pref = RandomStreamGen::MakePrefixSizes(N, 10);

    HashFuncGen hf(777);

    // Пример: посчитать chi-square по 2^10 корзинам
    double chi2 = hf.ChiSquareStatistic(stream, 10);

    std::cout << "Generated stream size: " << stream.size() << "\n";
    std::cout << "Prefix checkpoints: ";
    for (std::size_t x : pref) std::cout << x << " ";
    std::cout << "\n";
    std::cout << "Chi-square (2^10 buckets): " << chi2 << "\n";

    // Пример: вывести первые 3 элемента и их хеши
    for (int i = 0; i < 3; ++i) {
        std::cout << stream[static_cast<std::size_t>(i)] << " -> " << hf(stream[static_cast<std::size_t>(i)]) << "\n";
    }
}
