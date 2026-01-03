#pragma once
#include <random>
#include <cstdint>

class RNG {
public:
    explicit RNG(std::uint64_t seed) : eng_(seed) {}

    int randint(int lo, int hi) {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(eng_);
    }

    double rand01() {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return dist(eng_);
    }

private:
    std::mt19937_64 eng_;
};
