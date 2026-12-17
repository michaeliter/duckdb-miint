#pragma once

#include "adonis_core.hpp"

#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace miint {
namespace ordination {

namespace detail {

// A uniform draw from [0, range) that every platform makes the same way: the
// standard fixes mt19937_64's output, but not uniform_int_distribution's mapping.
inline uint32_t Draw(std::mt19937_64 &rng, uint32_t range) {
	const uint64_t limit = std::numeric_limits<uint64_t>::max() - std::numeric_limits<uint64_t>::max() % range;
	uint64_t x;
	do {
		x = rng();
	} while (x >= limit);
	return static_cast<uint32_t>(x % range);
}

// Fisher-Yates over `values`, in place.
inline void Shuffle(std::vector<uint32_t> &values, std::mt19937_64 &rng) {
	for (size_t i = values.size(); i > 1; --i) {
		std::swap(values[i - 1], values[Draw(rng, static_cast<uint32_t>(i))]);
	}
}

} // namespace detail

//! Permutations of 0..n-1 drawn in order from one mt19937_64, free or restricted
//! to strata (PermutationScheme). Next() writes perm[i] = the sample whose row
//! moves to i. The standard fixes mt19937_64's output and Draw fixes the mapping
//! to a range, so a seed gives the same sequence on every platform.
class SeededPermutation {
public:
	SeededPermutation(uint32_t n, const std::vector<uint32_t> &strata, PermutationScheme scheme, int64_t seed)
	    : n_(n), scheme_(scheme), rng_(seed >= 0 ? static_cast<uint64_t>(seed) : std::random_device {}()) {
		if (scheme == PermutationScheme::FREE) {
			return;
		}
		if (strata.size() != n) {
			throw std::invalid_argument("a restricted permutation needs a stratum for each of the " +
			                            std::to_string(n) + " samples (got " + std::to_string(strata.size()) + ")");
		}
		for (uint32_t i = 0; i < n; ++i) {
			if (strata[i] >= n) {
				throw std::invalid_argument("a stratum code must be below the number of samples");
			}
			if (strata[i] >= members_.size()) {
				members_.resize(strata[i] + 1);
			}
			members_[strata[i]].push_back(i);
		}
		if (scheme == PermutationScheme::WHOLE_STRATA) {
			std::map<size_t, std::vector<uint32_t>> by_size;
			for (uint32_t s = 0; s < members_.size(); ++s) {
				if (!members_[s].empty()) {
					by_size[members_[s].size()].push_back(s);
				}
			}
			for (auto &kv : by_size) {
				classes_.push_back(std::move(kv.second));
			}
		}
	}

	void Next(std::vector<uint32_t> &perm) {
		perm.resize(n_);
		switch (scheme_) {
		case PermutationScheme::FREE:
			for (uint32_t i = 0; i < n_; ++i) {
				perm[i] = i;
			}
			detail::Shuffle(perm, rng_);
			break;
		case PermutationScheme::WITHIN_STRATA:
			for (const auto &members : members_) {
				scratch_ = members;
				detail::Shuffle(scratch_, rng_);
				for (size_t k = 0; k < members.size(); ++k) {
					perm[members[k]] = scratch_[k];
				}
			}
			break;
		case PermutationScheme::WHOLE_STRATA:
			for (const auto &strata : classes_) {
				scratch_ = strata;
				detail::Shuffle(scratch_, rng_);
				for (size_t s = 0; s < strata.size(); ++s) {
					const auto &to = members_[strata[s]];
					const auto &from = members_[scratch_[s]];
					for (size_t k = 0; k < to.size(); ++k) {
						perm[to[k]] = from[k];
					}
				}
			}
			break;
		}
	}

private:
	uint32_t n_;
	PermutationScheme scheme_;
	std::mt19937_64 rng_;
	std::vector<std::vector<uint32_t>> members_; // each stratum's samples, ascending
	std::vector<std::vector<uint32_t>> classes_; // strata of one size, for WHOLE_STRATA
	std::vector<uint32_t> scratch_;
};

} // namespace ordination
} // namespace miint
