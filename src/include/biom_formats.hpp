#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "BIOMTable.hpp"

namespace miint {

//! What a would-be BIOM file holds, from its first bytes.
enum class BIOMContainer { HDF5, JSON, ZIP, OTHER };

//! HDF5's signature at byte 0, a zip's local-file signature, or a JSON object ('{' after an optional UTF-8
//! byte-order mark and whitespace). OTHER may still be HDF5 with a user block, whose signature is further in.
BIOMContainer SniffBIOMContainer(const std::string &head);

//! A BIOM 1.0 JSON table (biom-format's to_json; QIIME 2's BIOMV100Format), sparse or dense: rows are
//! features, columns samples, as in the HDF5 format. A leading UTF-8 byte-order mark is skipped. Throws
//! std::invalid_argument saying what is malformed.
BIOMTable ParseBIOMJson(const std::string &text);

//! One id's value of one metadata key, as text: a list category's items (taxonomy's ranks, say), or one item
//! for a single value. A list with no nonempty item, and a JSON null, are null, as biom-format reads them.
struct BIOMMetadataEntry {
	size_t position; //!< the id's position on its axis
	std::string key;
	bool is_null;
	std::vector<std::string> value;
};

//! An axis's metadata, by id position, then key
struct BIOMMetadata {
	std::vector<std::string> ids;
	std::vector<BIOMMetadataEntry> entries;
	//! Order the entries by position, then key
	void Sort() {
		std::stable_sort(entries.begin(), entries.end(), [](const BIOMMetadataEntry &a, const BIOMMetadataEntry &b) {
			return a.position != b.position ? a.position < b.position : a.key < b.key;
		});
	}
};

//! A real as metadata text: the fewest digits that read back as `value` (a double, or a float as numpy
//! prints a float32), with a ".0" on a whole number ("0.93", "1.0", "1e+20"), as DuckDB casts to VARCHAR
template <class Real>
std::string BIOMMetadataReal(Real value) {
	char text[32];
	for (int digits = 1; digits <= 17; ++digits) {
		std::snprintf(text, sizeof text, "%.*g", digits, static_cast<double>(value));
		if (static_cast<Real>(std::strtod(text, nullptr)) == value) {
			break;
		}
	}
	std::string out(text);
	if (out.find_first_of(".eEna") == std::string::npos) {
		out += ".0";
	}
	return out;
}

//! The per-id metadata of a BIOM 1.0 JSON table's rows (observation) or columns (sample). Throws
//! std::invalid_argument saying what is malformed.
BIOMMetadata ParseBIOMJsonMetadata(const std::string &text, bool observation);

} // namespace miint
