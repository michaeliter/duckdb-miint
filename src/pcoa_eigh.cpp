#include "pcoa_eigh.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace miint {
namespace ordination {

namespace {

// (T - shift I) for a symmetric tridiagonal T, factored by Gaussian elimination
// with partial pivoting (the dgttrf scheme), and solved against it (dgttrs). A
// zero pivot is replaced by `tiny`: inverse iteration wants the solve of a nearly
// singular system, whose large result is the eigenvector it is after.
class ShiftedTridiagonal {
public:
	ShiftedTridiagonal(const Eigen::VectorXd &diag, const Eigen::VectorXd &off, double shift, double tiny)
	    : n_(diag.size()), d_(n_), dl_(n_ > 1 ? n_ - 1 : 0), du_(n_ > 1 ? n_ - 1 : 0), du2_(n_ > 2 ? n_ - 2 : 0, 0.0),
	      swapped_(n_ > 1 ? n_ - 1 : 0, false) {
		for (Eigen::Index i = 0; i < n_; ++i) {
			d_[i] = diag[i] - shift;
		}
		for (Eigen::Index i = 0; i + 1 < n_; ++i) {
			dl_[i] = off[i];
			du_[i] = off[i];
		}
		for (Eigen::Index i = 0; i + 1 < n_; ++i) {
			if (std::fabs(d_[i]) >= std::fabs(dl_[i])) {
				if (d_[i] == 0.0) {
					d_[i] = tiny;
				}
				const double factor = dl_[i] / d_[i];
				dl_[i] = factor;
				d_[i + 1] -= factor * du_[i];
			} else {
				const double factor = d_[i] / dl_[i];
				d_[i] = dl_[i];
				dl_[i] = factor;
				const double upper = du_[i];
				du_[i] = d_[i + 1];
				d_[i + 1] = upper - factor * d_[i + 1];
				if (i + 2 < n_) {
					du2_[i] = du_[i + 1];
					du_[i + 1] = -factor * du_[i + 1];
				}
				swapped_[i] = true;
			}
		}
		if (d_[n_ - 1] == 0.0) {
			d_[n_ - 1] = tiny;
		}
	}

	void Solve(Eigen::VectorXd &b) const {
		for (Eigen::Index i = 0; i + 1 < n_; ++i) {
			if (swapped_[i]) {
				const double t = b[i];
				b[i] = b[i + 1];
				b[i + 1] = t - dl_[i] * b[i];
			} else {
				b[i + 1] -= dl_[i] * b[i];
			}
		}
		b[n_ - 1] /= d_[n_ - 1];
		if (n_ > 1) {
			b[n_ - 2] = (b[n_ - 2] - du_[n_ - 2] * b[n_ - 1]) / d_[n_ - 2];
		}
		for (Eigen::Index i = n_ - 3; i >= 0; --i) {
			b[i] = (b[i] - du_[i] * b[i + 1] - du2_[i] * b[i + 2]) / d_[i];
		}
	}

private:
	Eigen::Index n_;
	std::vector<double> d_, dl_, du_, du2_;
	std::vector<bool> swapped_;
};

// The eigenvectors of the tridiagonal (diag, off) for `values`, given in
// descending order: inverse iteration from a fixed pseudo-random start, each
// vector reorthogonalized against the earlier ones of its cluster (eigenvalues
// within 1e-3 ||T||_1), as LAPACK's dstein does.
Eigen::MatrixXd TridiagonalEigenvectors(const Eigen::VectorXd &diag, const Eigen::VectorXd &off,
                                        const std::vector<double> &values) {
	const Eigen::Index n = diag.size();
	const Eigen::Index k = static_cast<Eigen::Index>(values.size());
	double norm = 0.0; // ||T||_1
	for (Eigen::Index i = 0; i < n; ++i) {
		const double row =
		    std::fabs(diag[i]) + (i > 0 ? std::fabs(off[i - 1]) : 0.0) + (i + 1 < n ? std::fabs(off[i]) : 0.0);
		norm = std::max(norm, row);
	}
	if (norm == 0.0) {
		norm = 1.0;
	}
	const double eps = std::numeric_limits<double>::epsilon();
	const double cluster_gap = 1e-3 * norm;
	const double separation = 10.0 * eps * norm; // keep equal shifts apart

	Eigen::MatrixXd z(n, k);
	double previous_shift = 0.0;
	Eigen::Index cluster_start = 0;
	uint64_t state = 0x9E3779B97F4A7C15ULL;
	for (Eigen::Index j = 0; j < k; ++j) {
		double shift = values[j];
		if (j > 0) {
			if (values[j - 1] - values[j] > cluster_gap) {
				cluster_start = j;
			}
			if (previous_shift - shift < separation) {
				shift = previous_shift - separation;
			}
		}
		previous_shift = shift;
		const ShiftedTridiagonal factored(diag, off, shift, eps * norm);

		Eigen::VectorXd x(n);
		for (Eigen::Index i = 0; i < n; ++i) {
			state = state * 6364136223846793005ULL + 1442695040888963407ULL;
			x[i] = static_cast<double>(state >> 11) * (2.0 / 9007199254740992.0) - 1.0;
		}
		for (int iteration = 0; iteration < 5; ++iteration) {
			for (Eigen::Index c = cluster_start; c < j; ++c) {
				x -= z.col(c).dot(x) * z.col(c);
			}
			x /= x.cwiseAbs().maxCoeff();
			factored.Solve(x);
			x.normalize();
		}
		for (Eigen::Index c = cluster_start; c < j; ++c) {
			x -= z.col(c).dot(x) * z.col(c);
		}
		z.col(j) = x.normalized();
	}
	return z;
}

} // namespace

PcoaResult PcoaEigh(const std::vector<double> &distances, uint32_t n, uint32_t n_dims) {
	if (n_dims < 1 || n_dims + 1 > n) {
		throw std::invalid_argument("PcoaEigh: n_dims must be between 1 and n - 1 (n = " + std::to_string(n) +
		                            ", n_dims = " + std::to_string(n_dims) + ")");
	}
	if (distances.size() != static_cast<size_t>(n) * n) {
		throw std::invalid_argument("PcoaEigh: distances must hold n x n values");
	}
	// Gower centering: G = -1/2 (D^2 - row means - column means + grand mean)
	Eigen::MatrixXd g(n, n);
	Eigen::VectorXd row_mean = Eigen::VectorXd::Zero(n);
	for (uint32_t i = 0; i < n; ++i) {
		for (uint32_t j = 0; j < n; ++j) {
			const double d = distances[static_cast<size_t>(i) * n + j];
			g(i, j) = -0.5 * d * d;
			row_mean[i] += g(i, j);
		}
	}
	row_mean /= static_cast<double>(n);
	const double grand_mean = row_mean.mean();
	for (uint32_t j = 0; j < n; ++j) {
		for (uint32_t i = 0; i < n; ++i) {
			g(i, j) = g(i, j) - row_mean[i] - row_mean[j] + grand_mean;
		}
	}
	const double trace = g.trace();

	const Eigen::Tridiagonalization<Eigen::MatrixXd> tri(g);
	g.resize(0, 0);
	const Eigen::VectorXd diag = tri.diagonal();
	const Eigen::VectorXd off = tri.subDiagonal();
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver;
	solver.computeFromTridiagonal(diag, off, Eigen::EigenvaluesOnly);
	if (solver.info() != Eigen::Success) {
		throw std::runtime_error("PcoaEigh: the eigenvalues did not converge");
	}
	const Eigen::VectorXd &ascending = solver.eigenvalues();
	std::vector<double> top(n_dims);
	for (uint32_t a = 0; a < n_dims; ++a) {
		top[a] = ascending[n - 1 - a];
	}
	const Eigen::MatrixXd vectors = tri.matrixQ() * TridiagonalEigenvectors(diag, off, top);

	PcoaResult out;
	out.eigenvalues.resize(n_dims);
	out.proportion_explained.resize(n_dims);
	out.coordinates.assign(static_cast<size_t>(n) * n_dims, 0.0);
	for (uint32_t a = 0; a < n_dims; ++a) {
		// as scikit-bio: within 1e-8 of zero is zero (numpy.isclose's default
		// atol), and a negative eigenvalue's axis is all zeros
		double value = std::fabs(top[a]) <= 1e-8 ? 0.0 : top[a];
		if (value < 0.0) {
			value = 0.0;
		}
		out.eigenvalues[a] = value;
		out.proportion_explained[a] = value / trace;
		if (value == 0.0) {
			continue;
		}
		Eigen::Index largest = 0;
		vectors.col(a).cwiseAbs().maxCoeff(&largest);
		const double scale = (vectors(largest, a) < 0.0 ? -1.0 : 1.0) * std::sqrt(value);
		for (uint32_t s = 0; s < n; ++s) {
			out.coordinates[static_cast<size_t>(s) * n_dims + a] = scale * vectors(s, a);
		}
	}
	return out;
}

} // namespace ordination
} // namespace miint
