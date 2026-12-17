#pragma once

#include <cstdint>
#include <vector>

namespace miint {
namespace ordination {

struct PcoaResult {
	std::vector<double> eigenvalues;          // n_dims, descending
	std::vector<double> proportion_explained; // n_dims: eigenvalue over the sum of all eigenvalues
	std::vector<double> coordinates;          // n x n_dims, sample-major
};

//! Exact principal coordinates of an n x n symmetric distance matrix (row-major,
//! zero diagonal), in double precision, as scikit-bio's pcoa(method="eigh") gives
//! them: the top n_dims eigenpairs of the Gower-centered matrix -1/2 J D^2 J,
//! eigenvalues within 1e-8 of zero taken as zero and a negative eigenvalue's axis
//! returned as zeros, proportion explained over the trace (the sum of every
//! eigenvalue), coordinates scaled by sqrt(eigenvalue). Each axis's sign puts its
//! largest-magnitude coordinate positive (scikit-bio leaves LAPACK's sign).
//!
//! The eigenpairs come from a Householder tridiagonalization, the tridiagonal's
//! eigenvalues, and inverse iteration for the n_dims vectors wanted, so the cost
//! is that of the eigenvalues alone plus O(n^2 n_dims): O(n^3) time. `distances`
//! is consumed (centered in place), so the peak is two n x n double buffers, it and
//! the tridiagonalization's own copy. Requires 1 <= n_dims <= n - 1. DuckDB-free.
PcoaResult PcoaEigh(std::vector<double> distances, uint32_t n, uint32_t n_dims);

} // namespace ordination
} // namespace miint
