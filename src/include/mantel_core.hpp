#pragma once

#include <cstdint>
#include <vector>

namespace miint {
namespace ordination {

enum class MantelMethod { PEARSON, SPEARMAN };
enum class Alternative { TWO_SIDED, GREATER, LESS };

struct MantelResult {
	double statistic = 0.0; // NaN when either matrix's distances are all equal
	double p_value = 0.0;   // NaN without permutations or with a NaN statistic
};

//! The Mantel test of two n x n distance matrices over the same samples, in the
//! same order (row-major, symmetric), as scikit-bio's mantel: the Pearson (or,
//! for SPEARMAN, the Pearson of the average ranks) correlation of their upper
//! triangles, and a p-value from permuting x's rows and columns together.
//! p = (1 + #{permuted r at least as extreme}) / (1 + n_permutations), with a
//! 1e-12 relative tolerance for a permutation that reproduces the data.
//!
//! Each permutation costs n^2 / 2 reads of x. The permutations come from
//! SeededPermutation (random when `seed` is negative), so a seed gives the same
//! p-value on any platform and thread count. Requires n >= 3.
MantelResult Mantel(const std::vector<double> &x, const std::vector<double> &y, uint32_t n, MantelMethod method,
                    uint32_t n_permutations, Alternative alternative, int64_t seed, int threads);

} // namespace ordination
} // namespace miint
