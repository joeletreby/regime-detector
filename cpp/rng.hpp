// xoshiro256++ seeded with SplitMix64. The Rust version draws the same numbers.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>

class Rng {
public:
    explicit Rng(std::uint64_t seed) {
        for (auto& x : s_) {
            seed += 0x9E3779B97F4A7C15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            x = z ^ (z >> 31);
        }
    }
    std::uint64_t next() {
        const std::uint64_t out = std::rotl(s_[0] + s_[3], 23) + s_[0], t = s_[1] << 17;
        s_[2] ^= s_[0]; s_[3] ^= s_[1]; s_[1] ^= s_[2]; s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = std::rotl(s_[3], 45);
        return out;
    }
    double uniform() { return double(next() >> 11) / double(1ULL << 53); }
    double normal() {
        const double a = std::sqrt(-2.0 * std::log(1.0 - uniform()));
        return a * std::cos(2.0 * std::numbers::pi * uniform());
    }
    std::uint64_t below(std::uint64_t n) { return next() % n; }

private:
    std::uint64_t s_[4];
};
