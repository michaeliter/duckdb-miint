#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

#include "adonis_core.hpp"

using Catch::Approx;
using miint::ordination::Adonis;
using miint::ordination::AdonisPermutations;
using miint::ordination::AdonisTerm;
using miint::ordination::PermutationScheme;

namespace {

const std::vector<double> kD6 = {0,  .3,  .5,  .7, .6, .4,  .3, 0,   .45, .65, .55, .5, .5, .45, 0,  .35, .5, .6,
                                 .7, .65, .35, 0,  .3, .55, .6, .55, .5,  .3,  0,   .4, .4, .5,  .6, .55, .4, 0};

AdonisTerm Term(const char *name, std::vector<uint32_t> codes) {
	uint32_t levels = 0;
	for (auto c : codes) {
		levels = std::max(levels, c + 1);
	}
	return {name, std::move(codes), levels};
}

// a 40-sample matrix: 10 subjects x 4 visits, points on a line with noise
std::vector<double> Line(uint32_t n) {
	std::vector<double> x(n);
	uint64_t state = 7;
	for (uint32_t i = 0; i < n; ++i) {
		state = state * 6364136223846793005ULL + 1442695040888963407ULL;
		x[i] = static_cast<double>(i / 4) + static_cast<double>(state >> 40) / 16777216.0;
	}
	std::vector<double> d(static_cast<size_t>(n) * n);
	for (uint32_t i = 0; i < n; ++i) {
		for (uint32_t j = 0; j < n; ++j) {
			d[static_cast<size_t>(i) * n + j] = std::fabs(x[i] - x[j]);
		}
	}
	return d;
}

} // namespace

// mib's numpy sequential_permanova (vegan adonis2 by="terms") on kD6
TEST_CASE("Adonis gives the sequential sums of squares", "[adonis]") {
	const auto r = Adonis(kD6, 6, {Term("a", {0, 0, 0, 1, 1, 1}), Term("c", {0, 0, 1, 1, 2, 2})}, {},
	                      PermutationScheme::FREE, 0, 1, 1);
	REQUIRE(r.terms.size() == 2);
	CHECK(r.terms[0].df == 1);
	CHECK(r.terms[1].df == 2);
	CHECK(r.df_residual == 2);
	CHECK(r.terms[0].sum_of_squares == Approx(0.27041666666666675).epsilon(1e-12));
	CHECK(r.terms[1].sum_of_squares == Approx(0.23999999999999994).epsilon(1e-12));
	CHECK(r.ss_residual == Approx(0.12499999999999989).epsilon(1e-12));
	CHECK(r.ss_total == Approx(0.6354166666666666).epsilon(1e-12));
	CHECK(r.terms[0].f_stat == Approx(4.3266666666666715).epsilon(1e-12));
	CHECK(r.terms[1].f_stat == Approx(1.9200000000000013).epsilon(1e-12));
	CHECK(r.terms[0].r2 == Approx(0.42557377049180345).epsilon(1e-12));
	CHECK(std::isnan(r.terms[0].p_value)); // no permutations
}

TEST_CASE("One term is the classic PERMANOVA", "[adonis]") {
	// scikit-bio / mib permanova(kD6, a): 2.963470319634704
	const auto r = Adonis(kD6, 6, {Term("a", {0, 0, 0, 1, 1, 1})}, {}, PermutationScheme::FREE, 99, 1, 1);
	CHECK(r.terms[0].f_stat == Approx(2.963470319634704).epsilon(1e-12));
	CHECK(r.terms[0].p_value > 0.0);
	CHECK(r.terms[0].p_value <= 1.0);
}

TEST_CASE("A term the earlier ones explain is left out", "[adonis]") {
	const auto r = Adonis(kD6, 6, {Term("c", {0, 0, 1, 1, 2, 2}), Term("pairs", {0, 0, 1, 1, 2, 2})}, {},
	                      PermutationScheme::FREE, 0, 1, 1);
	REQUIRE(r.terms.size() == 1);
	CHECK(r.terms[0].name == "c");
	CHECK(r.df_residual == 3);
}

TEST_CASE("Adonis gives the same bits on any number of threads", "[adonis]") {
	const uint32_t n = 40;
	std::vector<uint32_t> subject(n), visit(n);
	for (uint32_t i = 0; i < n; ++i) {
		subject[i] = i / 4;
		visit[i] = i % 4;
	}
	for (auto scheme : {PermutationScheme::FREE, PermutationScheme::WITHIN_STRATA}) {
		// subject has 9 columns, over the 4 n_terms + 8 cut: scored through hat matrices
		const std::vector<AdonisTerm> terms = {Term("subject", subject), Term("visit", visit)};
		const auto one = Adonis(Line(n), n, terms, subject, scheme, 499, 42, 1);
		const auto four = Adonis(Line(n), n, terms, subject, scheme, 499, 42, 4);
		// visit alone scores through the matrix product
		const auto product1 = Adonis(Line(n), n, {Term("visit", visit)}, subject, scheme, 499, 42, 1);
		const auto product4 = Adonis(Line(n), n, {Term("visit", visit)}, subject, scheme, 499, 42, 4);
		for (size_t t = 0; t < one.terms.size(); ++t) {
			CHECK(one.terms[t].f_stat == four.terms[t].f_stat);
			CHECK(one.terms[t].p_value == four.terms[t].p_value);
		}
		CHECK(product1.terms[0].p_value == product4.terms[0].p_value);
	}
}

TEST_CASE("A seed fixes the p-values", "[adonis]") {
	const auto a = Adonis(kD6, 6, {Term("a", {0, 0, 0, 1, 1, 1})}, {}, PermutationScheme::FREE, 199, 9, 1);
	const auto b = Adonis(kD6, 6, {Term("a", {0, 0, 0, 1, 1, 1})}, {}, PermutationScheme::FREE, 199, 9, 1);
	CHECK(a.terms[0].p_value == b.terms[0].p_value);
}

TEST_CASE("Strong separation gives the smallest p-value", "[adonis]") {
	const uint32_t n = 40;
	std::vector<uint32_t> half(n);
	for (uint32_t i = 0; i < n; ++i) {
		half[i] = i < n / 2 ? 0 : 1;
	}
	const auto r = Adonis(Line(n), n, {Term("half", half)}, {}, PermutationScheme::FREE, 999, 3, 2);
	CHECK(r.terms[0].p_value == Approx(1.0 / 1000.0));
}

TEST_CASE("Permutations respect their strata", "[adonis]") {
	const std::vector<uint32_t> strata = {0, 0, 1, 1, 1, 2, 2, 2, 3, 3};
	SECTION("free permutations are permutations") {
		for (const auto &perm : AdonisPermutations(10, strata, PermutationScheme::FREE, 50, 1)) {
			CHECK(std::set<uint32_t>(perm.begin(), perm.end()).size() == 10);
		}
	}
	SECTION("within: every sample stays in its stratum") {
		bool moved = false;
		for (const auto &perm : AdonisPermutations(10, strata, PermutationScheme::WITHIN_STRATA, 50, 1)) {
			CHECK(std::set<uint32_t>(perm.begin(), perm.end()).size() == 10);
			for (uint32_t i = 0; i < 10; ++i) {
				CHECK(strata[perm[i]] == strata[i]);
				moved = moved || perm[i] != i;
			}
		}
		CHECK(moved);
	}
	SECTION("whole: strata move as units, in order, to strata of their size") {
		bool moved = false;
		for (const auto &perm : AdonisPermutations(10, strata, PermutationScheme::WHOLE_STRATA, 50, 1)) {
			CHECK(std::set<uint32_t>(perm.begin(), perm.end()).size() == 10);
			for (uint32_t i = 0; i + 1 < 10; ++i) {
				if (strata[i] == strata[i + 1]) {
					CHECK(perm[i + 1] == perm[i] + 1); // a stratum's samples stay together, in order
				}
			}
			moved = moved || perm[0] != 0;
			// strata 1 and 2 have 3 samples, 0 and 3 have 2
			CHECK((strata[perm[2]] == 1 || strata[perm[2]] == 2));
			CHECK((strata[perm[0]] == 0 || strata[perm[0]] == 3));
		}
		CHECK(moved);
	}
	SECTION("a seed gives the same sequence") {
		CHECK(AdonisPermutations(10, strata, PermutationScheme::FREE, 5, 4) ==
		      AdonisPermutations(10, strata, PermutationScheme::FREE, 5, 4));
	}
}

TEST_CASE("Adonis rejects malformed input", "[adonis]") {
	REQUIRE_THROWS_AS(Adonis(kD6, 6, {Term("a", {0, 1})}, {}, PermutationScheme::FREE, 0, 1, 1), std::invalid_argument);
	REQUIRE_THROWS_AS(
	    Adonis(kD6, 6, {Term("a", {0, 0, 0, 1, 1, 1})}, {0, 1}, PermutationScheme::WITHIN_STRATA, 9, 1, 1),
	    std::invalid_argument);
	REQUIRE_THROWS_AS(Adonis({0.0}, 1, {}, {}, PermutationScheme::FREE, 0, 1, 1), std::invalid_argument);
}

TEST_CASE("An F that is not finite has no p-value", "[adonis]") {
	// all distances zero: every sum of squares is 0, F = 0/0
	const std::vector<double> zero(36, 0.0);
	const auto r = Adonis(zero, 6, {Term("a", {0, 0, 0, 1, 1, 1})}, {}, PermutationScheme::FREE, 99, 1, 1);
	CHECK(std::isnan(r.terms[0].f_stat));
	CHECK(std::isnan(r.terms[0].p_value));
}

TEST_CASE("A stratum code must be below the sample count", "[adonis]") {
	REQUIRE_THROWS_AS(AdonisPermutations(4, {0, 0, 1, 0xFFFFFFFFu}, PermutationScheme::WITHIN_STRATA, 1, 1),
	                  std::invalid_argument);
}
