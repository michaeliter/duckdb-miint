#include "mantel_core.hpp"

#include "miint_parallel.hpp"
#include "seeded_permutation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace miint {
namespace ordination {

namespace {

// The upper triangle, row by row.
std::vector<double> Condensed(const std::vector<double> &matrix, uint32_t n) {
	std::vector<double> out;
	out.reserve(static_cast<size_t>(n) * (n - 1) / 2);
	for (uint32_t i = 0; i + 1 < n; ++i) {
		for (uint32_t j = i + 1; j < n; ++j) {
			out.push_back(matrix[static_cast<size_t>(i) * n + j]);
		}
	}
	return out;
}

// Average ranks (ties share their mean rank), as scipy's rankdata.
void Rank(std::vector<double> &values) {
	std::vector<size_t> order(values.size());
	std::iota(order.begin(), order.end(), 0);
	std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return values[a] < values[b]; });
	std::vector<double> ranks(values.size());
	for (size_t start = 0; start < order.size();) {
		size_t end = start + 1;
		while (end < order.size() && values[order[end]] == values[order[start]]) {
			++end;
		}
		const double rank = 0.5 * static_cast<double>(start + end + 1); // mean of start+1 .. end
		for (size_t k = start; k < end; ++k) {
			ranks[order[k]] = rank;
		}
		start = end;
	}
	values = std::move(ranks);
}

// Centered and scaled to unit length, so a dot product is the correlation; false
// when the values are all equal.
bool Standardize(std::vector<double> &values) {
	const double mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
	double norm = 0.0;
	for (auto &v : values) {
		v -= mean;
		norm += v * v;
	}
	if (!(norm > 0.0)) {
		return false;
	}
	norm = std::sqrt(norm);
	for (auto &v : values) {
		v /= norm;
	}
	return true;
}

} // namespace

MantelResult Mantel(const std::vector<double> &x, const std::vector<double> &y, uint32_t n, MantelMethod method,
                    uint32_t n_permutations, Alternative alternative, int64_t seed, int threads) {
	if (n < 3) {
		throw std::invalid_argument("a Mantel test needs at least 3 samples (got " + std::to_string(n) + ")");
	}
	const size_t cells = static_cast<size_t>(n) * n;
	if (x.size() != cells || y.size() != cells) {
		throw std::invalid_argument("both distance matrices must hold n x n values");
	}
	auto xs = Condensed(x, n);
	auto ys = Condensed(y, n);
	if (method == MantelMethod::SPEARMAN) {
		Rank(xs);
		Rank(ys);
	}
	MantelResult result;
	const double nan = std::numeric_limits<double>::quiet_NaN();
	if (!Standardize(xs) || !Standardize(ys)) {
		result.statistic = nan;
		result.p_value = nan;
		return result;
	}
	// x's standardized values back in a full matrix, for permuted reads
	std::vector<double> xm(cells, 0.0);
	size_t k = 0;
	for (uint32_t i = 0; i + 1 < n; ++i) {
		for (uint32_t j = i + 1; j < n; ++j, ++k) {
			xm[static_cast<size_t>(i) * n + j] = xs[k];
			xm[static_cast<size_t>(j) * n + i] = xs[k];
		}
	}
	const auto correlation = [&](const uint32_t *perm) {
		double sum = 0.0;
		size_t cell = 0;
		for (uint32_t i = 0; i + 1 < n; ++i) {
			const double *row = xm.data() + static_cast<size_t>(perm[i]) * n;
			for (uint32_t j = i + 1; j < n; ++j, ++cell) {
				sum += row[perm[j]] * ys[cell];
			}
		}
		return sum;
	};
	std::vector<uint32_t> identity(n);
	std::iota(identity.begin(), identity.end(), 0u);
	result.statistic = correlation(identity.data());
	result.p_value = nan;
	if (n_permutations == 0) {
		return result;
	}

	const double r = result.statistic;
	const double slack = 1e-12 * std::fabs(r);
	const auto extreme = [&](double permuted) {
		switch (alternative) {
		case Alternative::GREATER:
			return permuted >= r - slack;
		case Alternative::LESS:
			return permuted <= r + slack;
		default:
			return std::fabs(permuted) >= std::fabs(r) - slack;
		}
	};
	SeededPermutation permuter(n, {}, PermutationScheme::FREE, seed);
	WorkerPool pool(std::max(1, threads));
	const size_t batch = std::min<size_t>(n_permutations, 64 * static_cast<size_t>(pool.Threads()));
	std::vector<uint32_t> perms(batch * n);
	std::vector<double> scores(batch);
	std::vector<uint32_t> perm;
	uint64_t hits = 0;
	for (uint32_t done = 0; done < n_permutations;) {
		const size_t count = std::min<size_t>(batch, n_permutations - done);
		for (size_t b = 0; b < count; ++b) {
			permuter.Next(perm);
			std::copy(perm.begin(), perm.end(), perms.begin() + b * n);
		}
		ParallelFor(&pool, 0, static_cast<int64_t>(count), [&](int64_t begin, int64_t end) {
			for (int64_t b = begin; b < end; ++b) {
				scores[b] = correlation(perms.data() + static_cast<size_t>(b) * n);
			}
		});
		for (size_t b = 0; b < count; ++b) {
			hits += extreme(scores[b]) ? 1 : 0;
		}
		done += static_cast<uint32_t>(count);
	}
	result.p_value = static_cast<double>(hits + 1) / (static_cast<double>(n_permutations) + 1.0);
	return result;
}

} // namespace ordination
} // namespace miint
