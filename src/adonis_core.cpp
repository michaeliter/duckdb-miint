#include "adonis_core.hpp"
#include "miint_parallel.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>

namespace miint {
namespace ordination {

namespace {

// A uniform draw from [0, range) that every platform makes the same way: the
// standard fixes mt19937_64's output, but not uniform_int_distribution's mapping.
uint32_t Draw(std::mt19937_64 &rng, uint32_t range) {
	const uint64_t limit = std::numeric_limits<uint64_t>::max() - std::numeric_limits<uint64_t>::max() % range;
	uint64_t x;
	do {
		x = rng();
	} while (x >= limit);
	return static_cast<uint32_t>(x % range);
}

// Fisher-Yates over `values`, in place.
void Shuffle(std::vector<uint32_t> &values, std::mt19937_64 &rng) {
	for (size_t i = values.size(); i > 1; --i) {
		std::swap(values[i - 1], values[Draw(rng, static_cast<uint32_t>(i))]);
	}
}

class Permuter {
public:
	Permuter(uint32_t n, const std::vector<uint32_t> &strata, PermutationScheme scheme, int64_t seed)
	    : n_(n), scheme_(scheme), rng_(seed >= 0 ? static_cast<uint64_t>(seed) : std::random_device {}()) {
		if (scheme == PermutationScheme::FREE) {
			return;
		}
		if (strata.size() != n) {
			throw std::invalid_argument("a restricted permutation needs a stratum for each of the " +
			                            std::to_string(n) + " samples (got " + std::to_string(strata.size()) + ")");
		}
		for (uint32_t i = 0; i < n; ++i) {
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
			Shuffle(perm, rng_);
			break;
		case PermutationScheme::WITHIN_STRATA:
			for (const auto &members : members_) {
				scratch_ = members;
				Shuffle(scratch_, rng_);
				for (size_t k = 0; k < members.size(); ++k) {
					perm[members[k]] = scratch_[k];
				}
			}
			break;
		case PermutationScheme::WHOLE_STRATA:
			for (const auto &strata : classes_) {
				scratch_ = strata;
				Shuffle(scratch_, rng_);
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

} // namespace

std::vector<std::vector<uint32_t>> AdonisPermutations(uint32_t n, const std::vector<uint32_t> &strata,
                                                      PermutationScheme scheme, uint32_t count, int64_t seed) {
	Permuter permuter(n, strata, scheme, seed);
	std::vector<std::vector<uint32_t>> out(count);
	for (auto &perm : out) {
		permuter.Next(perm);
	}
	return out;
}

AdonisResult Adonis(std::vector<double> distances, uint32_t n, const std::vector<AdonisTerm> &terms,
                    const std::vector<uint32_t> &strata, PermutationScheme scheme, uint32_t n_permutations,
                    int64_t seed, int threads) {
	if (n < 2) {
		throw std::invalid_argument("PERMANOVA needs at least 2 samples (got " + std::to_string(n) + ")");
	}
	if (distances.size() != static_cast<size_t>(n) * n) {
		throw std::invalid_argument("the distance matrix must hold n x n values");
	}
	Permuter permuter(n, strata, scheme, seed); // validates strata before the work

	// Gower centering, in place: G = -1/2 (D^2 - row means - column means + grand mean)
	Eigen::Map<Eigen::MatrixXd> g(distances.data(), n, n);
	g = g.array().square() * -0.5;
	const Eigen::VectorXd mean = g.rowwise().mean(); // symmetric: row means are column means
	const double grand = mean.mean();
	g.colwise() -= mean;
	g.rowwise() -= mean.transpose();
	g.array() += grand;
	AdonisResult result;
	result.ss_total = g.trace();

	// each term's basis, beyond the intercept and the terms before it
	const double sqrt_n = std::sqrt(static_cast<double>(n));
	Eigen::MatrixXd q(n, 0);
	std::vector<Eigen::Index> starts;
	for (const auto &term : terms) {
		if (term.codes.size() != n) {
			throw std::invalid_argument("term '" + term.name + "' has " + std::to_string(term.codes.size()) +
			                            " codes for " + std::to_string(n) + " samples");
		}
		Eigen::MatrixXd x = Eigen::MatrixXd::Zero(n, term.n_levels);
		for (uint32_t i = 0; i < n; ++i) {
			if (term.codes[i] >= term.n_levels) {
				throw std::invalid_argument("term '" + term.name + "' has a code outside [0, n_levels)");
			}
			x(i, term.codes[i]) = 1.0;
		}
		x.rowwise() -= x.colwise().mean();
		if (q.cols() > 0) {
			x -= q * (q.transpose() * x);
		}
		Eigen::BDCSVD<Eigen::MatrixXd> svd(x, Eigen::ComputeThinU);
		const auto &sv = svd.singularValues();
		Eigen::Index rank = 0;
		while (rank < sv.size() && sv[rank] > 1e-9 * sqrt_n) {
			++rank;
		}
		if (rank == 0) {
			continue;
		}
		AdonisTermResult row;
		row.name = term.name;
		row.df = static_cast<uint32_t>(rank);
		result.terms.push_back(row);
		starts.push_back(q.cols());
		q.conservativeResize(Eigen::NoChange, q.cols() + rank);
		q.rightCols(rank) = svd.matrixU().leftCols(rank);
	}
	const auto n_terms = result.terms.size();
	const Eigen::Index p = q.cols();
	result.df_residual = n - 1 - static_cast<uint32_t>(p);

	const auto f_stats = [&](const double *ss, double *f) {
		double explained = 0.0;
		for (size_t t = 0; t < n_terms; ++t) {
			explained += ss[t];
		}
		const double residual = result.ss_total - explained;
		for (size_t t = 0; t < n_terms; ++t) {
			f[t] = result.df_residual == 0 ? std::numeric_limits<double>::quiet_NaN()
			                               : (ss[t] / result.terms[t].df) / (residual / result.df_residual);
		}
		return residual;
	};
	// each term's sum of squares for the bases in qb's column blocks of p
	const auto sums_of_squares = [&](const Eigen::MatrixXd &qb, Eigen::Index first, Eigen::Index count,
	                                 std::vector<double> &out) {
		const Eigen::MatrixXd y = g * qb.middleCols(first * p, count * p);
		const Eigen::RowVectorXd per_column = qb.middleCols(first * p, count * p).cwiseProduct(y).colwise().sum();
		for (Eigen::Index b = 0; b < count; ++b) {
			for (size_t t = 0; t < n_terms; ++t) {
				const Eigen::Index end = t + 1 < n_terms ? starts[t + 1] : p;
				out[(first + b) * n_terms + t] = per_column.segment(b * p + starts[t], end - starts[t]).sum();
			}
		}
	};

	std::vector<double> observed_ss(n_terms), observed_f(n_terms);
	if (n_terms > 0) {
		sums_of_squares(q, 0, 1, observed_ss);
	}
	result.ss_residual = f_stats(observed_ss.data(), observed_f.data());
	for (size_t t = 0; t < n_terms; ++t) {
		auto &row = result.terms[t];
		row.sum_of_squares = observed_ss[t];
		row.r2 = result.ss_total != 0.0 ? observed_ss[t] / result.ss_total : std::numeric_limits<double>::quiet_NaN();
		row.f_stat = observed_f[t];
		row.p_value = std::numeric_limits<double>::quiet_NaN();
	}
	if (n_permutations == 0 || n_terms == 0 || result.df_residual == 0) {
		return result;
	}

	// Two ways to score a permutation. With few basis columns, permute the bases'
	// rows and take trace(Q' G Q) for many permutations in one matrix product
	// (2 n^2 p flops each). With many, take each term's hat matrix H = Q Q' once
	// and sum H_ij G(perm_i, perm_j) over the upper triangle (n^2 / 2 reads of G
	// each, however many columns): a subject term with a level per few samples
	// has p near n, where the product would cost hundreds of times more.
	const bool by_hat = p > 4 * static_cast<Eigen::Index>(n_terms) + 8;
	std::vector<double> hat; // per upper-triangle cell (row-major), each term's H_ij, off-diagonal doubled
	if (by_hat) {
		const size_t cells = static_cast<size_t>(n) * (n + 1) / 2;
		hat.resize(cells * n_terms);
		for (size_t t = 0; t < n_terms; ++t) {
			const Eigen::Index end = t + 1 < n_terms ? starts[t + 1] : p;
			const auto basis = q.middleCols(starts[t], end - starts[t]);
			const Eigen::MatrixXd h = basis * basis.transpose();
			size_t cell = 0;
			for (uint32_t i = 0; i < n; ++i) {
				hat[cell * n_terms + t] = h(i, i);
				++cell;
				for (uint32_t j = i + 1; j < n; ++j, ++cell) {
					hat[cell * n_terms + t] = 2.0 * h(i, j);
				}
			}
		}
	}
	const auto score_by_hat = [&](const std::vector<uint32_t> &perms, size_t first, size_t count,
	                              std::vector<double> &out) {
		std::vector<double> acc(n_terms);
		for (size_t b = first; b < first + count; ++b) {
			const uint32_t *perm = perms.data() + b * n;
			std::fill(acc.begin(), acc.end(), 0.0);
			const double *h = hat.data();
			for (uint32_t i = 0; i < n; ++i) {
				const double *row = g.data() + static_cast<size_t>(perm[i]) * n; // symmetric: column = row
				for (uint32_t j = i; j < n; ++j, h += n_terms) {
					const double value = row[perm[j]];
					for (size_t t = 0; t < n_terms; ++t) {
						acc[t] += h[t] * value;
					}
				}
			}
			std::copy(acc.begin(), acc.end(), out.begin() + b * n_terms);
		}
	};

	// Permutations in batches (bases of about 16 MB for the product), drawn in
	// order from the one generator, then scored across workers in units of a fixed
	// size: products of 256 columns, whatever the thread count, so Eigen blocks
	// them the same way and the scores are the same bits on any number of threads.
	WorkerPool pool(std::max(1, threads));
	const Eigen::Index unit = by_hat ? 1 : std::max<Eigen::Index>(1, 256 / p);
	const size_t batch =
	    by_hat ? std::min<size_t>(n_permutations, 64 * static_cast<size_t>(pool.Threads()))
	           : std::max<size_t>(1, std::min<size_t>(n_permutations, (size_t(2) << 20) / (static_cast<size_t>(n) *
	                                                                                       static_cast<size_t>(p))));
	Eigen::MatrixXd qb(n, by_hat ? 0 : static_cast<Eigen::Index>(batch) * p);
	std::vector<uint32_t> perms(by_hat ? batch * n : 0);
	std::vector<double> ss(batch * n_terms), f(n_terms);
	std::vector<uint64_t> hits(n_terms, 0);
	std::vector<uint32_t> perm;
	for (uint32_t done = 0; done < n_permutations;) {
		const auto count = static_cast<Eigen::Index>(std::min<size_t>(batch, n_permutations - done));
		for (Eigen::Index b = 0; b < count; ++b) {
			permuter.Next(perm);
			if (by_hat) {
				std::copy(perm.begin(), perm.end(), perms.begin() + b * n);
				continue;
			}
			for (Eigen::Index c = 0; c < p; ++c) {
				auto column = qb.col(b * p + c);
				for (uint32_t i = 0; i < n; ++i) {
					column[i] = q(perm[i], c);
				}
			}
		}
		const int64_t units = (count + unit - 1) / unit;
		ParallelFor(&pool, 0, units, [&](int64_t begin, int64_t end) {
			for (int64_t u = begin; u < end; ++u) {
				const Eigen::Index first = u * unit;
				const Eigen::Index size = std::min(unit, count - first);
				if (by_hat) {
					score_by_hat(perms, static_cast<size_t>(first), static_cast<size_t>(size), ss);
				} else {
					sums_of_squares(qb, first, size, ss);
				}
			}
		});
		for (Eigen::Index b = 0; b < count; ++b) {
			f_stats(ss.data() + b * n_terms, f.data());
			for (size_t t = 0; t < n_terms; ++t) {
				// a permutation that reproduces the data may differ from it in the last bits
				if (f[t] >= observed_f[t] - 1e-12 * std::fabs(observed_f[t])) {
					++hits[t];
				}
			}
		}
		done += static_cast<uint32_t>(count);
	}
	for (size_t t = 0; t < n_terms; ++t) {
		result.terms[t].p_value = static_cast<double>(hits[t] + 1) / (static_cast<double>(n_permutations) + 1.0);
	}
	return result;
}

} // namespace ordination
} // namespace miint
