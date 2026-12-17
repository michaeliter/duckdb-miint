#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "pcoa_eigh.hpp"

using Catch::Approx;
using miint::ordination::PcoaEigh;

namespace {

const std::vector<double> kD6 = {0,  .3,  .5,  .7, .6, .4,  .3, 0,   .45, .65, .55, .5, .5, .45, 0,  .35, .5, .6,
                                 .7, .65, .35, 0,  .3, .55, .6, .55, .5,  .3,  0,   .4, .4, .5,  .6, .55, .4, 0};

} // namespace

// scikit-bio 0.7.4: pcoa(DistanceMatrix(kD6), method="eigh", dimensions=3)
TEST_CASE("PcoaEigh matches scikit-bio's exact PCoA", "[pcoa_eigh]") {
	const auto r = PcoaEigh(kD6, 6, 3);
	const double eig[] = {0.3640072905404158, 0.20290569378088857, 0.06232346906407208};
	const double prop[] = {0.5728639326537691, 0.31932699349123445, 0.09808283655985113};
	const double coords[] = {-0.3295232369267209,  -0.0080999177299027, -0.08640705974917062, -0.25378794578068603,
	                         -0.1132079260932331,  0.16069153343779735, 0.09167713678490072,  -0.2833177478852622,
	                         -0.07463623317227709, 0.36247659125972914, -0.04122179351525465, -0.03737231844780765,
	                         0.21100038688751066,  0.15709845960596694, 0.12219816443689314,  -0.08184293222473371,
	                         0.2887489256176854,   -0.08447408650543528};
	for (int a = 0; a < 3; ++a) {
		CHECK(r.eigenvalues[a] == Approx(eig[a]).epsilon(1e-12));
		CHECK(r.proportion_explained[a] == Approx(prop[a]).epsilon(1e-12));
		// scikit-bio keeps LAPACK's sign; PcoaEigh fixes its own, so compare up to it
		const double sign = r.coordinates[a] * coords[a] < 0 ? -1.0 : 1.0;
		for (int s = 0; s < 6; ++s) {
			CHECK(sign * r.coordinates[s * 3 + a] == Approx(coords[s * 3 + a]).margin(1e-12));
		}
	}
}

TEST_CASE("PcoaEigh puts each axis's largest coordinate positive", "[pcoa_eigh]") {
	const auto r = PcoaEigh(kD6, 6, 3);
	for (int a = 0; a < 3; ++a) {
		double largest = 0.0;
		for (int s = 0; s < 6; ++s) {
			if (std::fabs(r.coordinates[s * 3 + a]) > std::fabs(largest)) {
				largest = r.coordinates[s * 3 + a];
			}
		}
		CHECK(largest > 0.0);
	}
}

TEST_CASE("PcoaEigh returns a negative eigenvalue's axis as zeros", "[pcoa_eigh]") {
	// four points where the triangle inequality fails: not Euclidean
	const std::vector<double> d = {0, 1, 1, 3, 1, 0, 1, 1, 1, 1, 0, 1, 3, 1, 1, 0};
	const auto r = PcoaEigh(d, 4, 3);
	CHECK(r.eigenvalues[0] > 0.0);
	CHECK(r.eigenvalues[2] == 0.0);
	for (int s = 0; s < 4; ++s) {
		CHECK(r.coordinates[s * 3 + 2] == 0.0);
	}
	// proportions are over the trace, negative eigenvalues included
	double total = 0.0;
	for (double p : r.proportion_explained) {
		total += p;
	}
	CHECK(total > 1.0);
}

TEST_CASE("PcoaEigh gives equal eigenvalues orthogonal axes", "[pcoa_eigh]") {
	// a regular simplex: every eigenvalue of the centered matrix is the same
	const uint32_t n = 6;
	std::vector<double> d(n * n, 1.0);
	for (uint32_t i = 0; i < n; ++i) {
		d[i * n + i] = 0.0;
	}
	const auto r = PcoaEigh(d, n, 4);
	for (uint32_t a = 0; a < 4; ++a) {
		CHECK(r.eigenvalues[a] == Approx(0.5).epsilon(1e-12));
		for (uint32_t b = a + 1; b < 4; ++b) {
			double dot = 0.0;
			for (uint32_t s = 0; s < n; ++s) {
				dot += r.coordinates[s * 4 + a] * r.coordinates[s * 4 + b];
			}
			CHECK(std::fabs(dot) < 1e-12);
		}
	}
}

TEST_CASE("PcoaEigh rejects a bad shape", "[pcoa_eigh]") {
	REQUIRE_THROWS_AS(PcoaEigh(kD6, 6, 0), std::invalid_argument);
	REQUIRE_THROWS_AS(PcoaEigh(kD6, 6, 6), std::invalid_argument);
	REQUIRE_THROWS_AS(PcoaEigh(kD6, 5, 2), std::invalid_argument);
}
