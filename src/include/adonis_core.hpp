#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace miint {
namespace ordination {

//! How a permutation may move samples. FREE shuffles all of them; WITHIN_STRATA
//! shuffles only within each stratum; WHOLE_STRATA moves strata as units, each to
//! another stratum of the same size, keeping the order of the samples inside
//! (vegan's whole-plot permutation).
enum class PermutationScheme { FREE, WITHIN_STRATA, WHOLE_STRATA };

//! One categorical term: each sample's level, as codes in [0, n_levels).
struct AdonisTerm {
	std::string name;
	std::vector<uint32_t> codes;
	uint32_t n_levels = 0;
};

struct AdonisTermResult {
	std::string name;
	uint32_t df = 0;
	double sum_of_squares = 0.0;
	double r2 = 0.0;
	double f_stat = 0.0;
	double p_value = 0.0; // NaN without permutations or residual df
};

struct AdonisResult {
	//! the terms that add something, in order; a term fully explained by the ones
	//! before it (df 0) is left out
	std::vector<AdonisTermResult> terms;
	uint32_t df_residual = 0;
	double ss_residual = 0.0;
	double ss_total = 0.0;
};

//! PERMANOVA with sequential sums of squares, as vegan's adonis2(by = "terms"):
//! each term is fitted after the ones before it, so its sum of squares is what it
//! explains beyond them. One term gives the classic PERMANOVA pseudo-F.
//!
//! `distances` is the n x n matrix (row-major, symmetric, zero diagonal); it is
//! consumed (Gower-centered in place). `strata` (size n, codes) is required by
//! the restricted schemes and ignored by FREE. Each term's centered dummy columns
//! are projected off the earlier terms' and reduced to an orthonormal basis
//! (singular values above 1e-9 sqrt(n)); a term's sum of squares is
//! trace(Q' G Q) over its basis Q. Permutations move the rows of the bases, every
//! term on the same permutations, scored many at once in one matrix product.
//!
//! p = (1 + #{F* >= F - sqrt(eps) max(1, |F|)}) / (1 + n_permutations), NaN when
//! F is not finite (all distances equal, or an exact fit). The permutations come
//! from one mt19937_64 seeded with `seed` (random when negative) through a
//! portable bounded draw, so a seed gives the same p-values on any platform and
//! any number of threads. Throws std::invalid_argument on malformed input.
AdonisResult Adonis(std::vector<double> distances, uint32_t n, const std::vector<AdonisTerm> &terms,
                    const std::vector<uint32_t> &strata, PermutationScheme scheme, uint32_t n_permutations,
                    int64_t seed, int threads);

//! The permutation generator Adonis uses, exposed for tests: `count`
//! permutations of 0..n-1, each as perm[i] = the sample whose row moves to i.
std::vector<std::vector<uint32_t>> AdonisPermutations(uint32_t n, const std::vector<uint32_t> &strata,
                                                      PermutationScheme scheme, uint32_t count, int64_t seed);

} // namespace ordination
} // namespace miint
