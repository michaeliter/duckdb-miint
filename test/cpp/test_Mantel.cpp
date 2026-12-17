#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mantel_core.hpp"

using Catch::Approx;
using miint::ordination::Alternative;
using miint::ordination::Mantel;
using miint::ordination::MantelMethod;

namespace {

const std::vector<double> kX = {0,  .3,  .5,  .7, .6, .4,  .3, 0,   .45, .65, .55, .5, .5, .45, 0,  .35, .5, .6,
                                .7, .65, .35, 0,  .3, .55, .6, .55, .5,  .3,  0,   .4, .4, .5,  .6, .55, .4, 0};
// ties, for the average ranks
const std::vector<double> kY = {0, 1, 2, 3, 3, 2, 1, 0, 2, 3, 2, 2, 2, 2, 0, 1, 2, 3,
                                3, 3, 1, 0, 1, 2, 3, 2, 2, 1, 0, 1, 2, 2, 3, 2, 1, 0};

} // namespace

// scikit-bio 0.7.4 mantel(kX, kY, method=..., permutations=0)
TEST_CASE("Mantel matches scikit-bio's statistic", "[mantel]") {
	const auto pearson = Mantel(kX, kY, 6, MantelMethod::PEARSON, 0, Alternative::TWO_SIDED, 1, 1);
	CHECK(pearson.statistic == Approx(0.9236236077106187).epsilon(1e-12));
	CHECK(std::isnan(pearson.p_value));
	const auto spearman = Mantel(kX, kY, 6, MantelMethod::SPEARMAN, 0, Alternative::TWO_SIDED, 1, 1);
	CHECK(spearman.statistic == Approx(0.9257414772001391).epsilon(1e-12));
}

TEST_CASE("Mantel's p-value is fixed by a seed, on any number of threads", "[mantel]") {
	const auto one = Mantel(kX, kY, 6, MantelMethod::PEARSON, 719, Alternative::TWO_SIDED, 3, 1);
	const auto four = Mantel(kX, kY, 6, MantelMethod::PEARSON, 719, Alternative::TWO_SIDED, 3, 4);
	CHECK(one.p_value == four.p_value);
	// 720 orderings of 6 samples: a perfectly ordered match is rare, never impossible
	CHECK(one.p_value > 0.0);
	CHECK(one.p_value < 0.2);
}

TEST_CASE("Mantel's alternatives count the right tail", "[mantel]") {
	const auto greater = Mantel(kX, kY, 6, MantelMethod::PEARSON, 499, Alternative::GREATER, 5, 1);
	const auto less = Mantel(kX, kY, 6, MantelMethod::PEARSON, 499, Alternative::LESS, 5, 1);
	CHECK(greater.p_value < 0.2);
	CHECK(less.p_value > 0.8);
	// the same permutations: every one is in at least one tail, the observed one in both
	CHECK(greater.p_value + less.p_value >= 1.0);
}

TEST_CASE("Mantel of a matrix with itself is 1, and of constant distances NaN", "[mantel]") {
	CHECK(Mantel(kX, kX, 6, MantelMethod::PEARSON, 0, Alternative::TWO_SIDED, 1, 1).statistic ==
	      Approx(1.0).epsilon(1e-14));
	std::vector<double> flat(36, 1.0);
	for (int i = 0; i < 6; ++i) {
		flat[i * 7] = 0.0;
	}
	const auto r = Mantel(kX, flat, 6, MantelMethod::PEARSON, 99, Alternative::TWO_SIDED, 1, 1);
	CHECK(std::isnan(r.statistic));
	CHECK(std::isnan(r.p_value));
}

TEST_CASE("Mantel rejects too few samples or a bad shape", "[mantel]") {
	const std::vector<double> two = {0, 1, 1, 0};
	REQUIRE_THROWS_AS(Mantel(two, two, 2, MantelMethod::PEARSON, 0, Alternative::TWO_SIDED, 1, 1),
	                  std::invalid_argument);
	REQUIRE_THROWS_AS(Mantel(kX, two, 6, MantelMethod::PEARSON, 0, Alternative::TWO_SIDED, 1, 1),
	                  std::invalid_argument);
}
