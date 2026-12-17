#pragma once

#include <cstddef>
#include <string>

#include "BIOMTable.hpp"

namespace miint {

//! What a would-be BIOM file holds, from its first bytes.
enum class BIOMContainer { HDF5, JSON, ZIP, OTHER };

//! HDF5's signature, a zip's local-file signature, or a JSON object ('{' after whitespace).
BIOMContainer SniffBIOMContainer(const std::string &head);

//! A BIOM 1.0 JSON table (biom-format's to_json; QIIME 2's BIOMV100Format), sparse or dense: rows are
//! features, columns samples, as in the HDF5 format. Throws std::invalid_argument saying what is malformed.
BIOMTable ParseBIOMJson(const std::string &text);

} // namespace miint
