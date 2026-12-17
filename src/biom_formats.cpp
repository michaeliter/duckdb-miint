#include "biom_formats.hpp"

#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "yyjson.hpp"

namespace miint {

namespace yj = duckdb_yyjson;

namespace {

constexpr const char *UTF8_BOM = "\xEF\xBB\xBF";

size_t SkipBOM(const std::string &text) {
	return text.compare(0, 3, UTF8_BOM) == 0 ? 3 : 0;
}

} // namespace

BIOMContainer SniffBIOMContainer(const std::string &head) {
	static const char hdf5_signature[] = "\x89HDF\r\n\x1a\n";
	if (head.size() >= 8 && std::memcmp(head.data(), hdf5_signature, 8) == 0) {
		return BIOMContainer::HDF5;
	}
	if (head.size() >= 4 && std::memcmp(head.data(), "PK\x03\x04", 4) == 0) {
		return BIOMContainer::ZIP;
	}
	for (size_t i = SkipBOM(head); i < head.size(); ++i) {
		const char c = head[i];
		if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
			continue;
		}
		return c == '{' ? BIOMContainer::JSON : BIOMContainer::OTHER;
	}
	return BIOMContainer::OTHER;
}

namespace {

std::invalid_argument Malformed(const std::string &what) {
	return std::invalid_argument("BIOM JSON " + what);
}

yj::yyjson_val *Member(yj::yyjson_val *root, const char *key) {
	yj::yyjson_val *value = yj::yyjson_obj_get(root, key);
	if (!value) {
		throw Malformed(std::string("has no \"") + key + "\"");
	}
	return value;
}

// The ids of "rows" or "columns": an array of objects, each with a string "id"
std::vector<std::string> Ids(yj::yyjson_val *root, const char *key) {
	yj::yyjson_val *entries = Member(root, key);
	if (!yj::yyjson_is_arr(entries)) {
		throw Malformed(std::string("\"") + key + "\" is not an array");
	}
	std::vector<std::string> ids;
	ids.reserve(yj::yyjson_arr_size(entries));
	yj::yyjson_arr_iter it = yj::yyjson_arr_iter_with(entries);
	while (yj::yyjson_val *entry = yj::yyjson_arr_iter_next(&it)) {
		yj::yyjson_val *id = yj::yyjson_is_obj(entry) ? yj::yyjson_obj_get(entry, "id") : nullptr;
		if (!yj::yyjson_is_str(id)) {
			throw Malformed(std::string("\"") + key + "\" entry " + std::to_string(ids.size()) +
			                " has no string \"id\"");
		}
		ids.emplace_back(yj::yyjson_get_str(id), yj::yyjson_get_len(id));
	}
	return ids;
}

size_t Index(yj::yyjson_val *value, size_t bound, const char *what) {
	if (!yj::yyjson_is_uint(value) && !(yj::yyjson_is_sint(value) && yj::yyjson_get_sint(value) >= 0)) {
		throw Malformed(std::string("has a ") + what + " index that is not a non-negative integer");
	}
	const uint64_t index = yj::yyjson_get_uint(value);
	if (index >= bound) {
		throw Malformed(std::string("has a ") + what + " index " + std::to_string(index) + " past its " +
		                std::to_string(bound) + " " + what + "s");
	}
	return static_cast<size_t>(index);
}

double Value(yj::yyjson_val *value) {
	if (!yj::yyjson_is_num(value)) {
		throw Malformed("has a value that is not a number");
	}
	return yj::yyjson_get_num(value);
}

} // namespace

BIOMTable ParseBIOMJson(const std::string &text) {
	std::unique_ptr<yj::yyjson_doc, decltype(&yj::yyjson_doc_free)> doc(
	    yj::yyjson_read(text.data() + SkipBOM(text), text.size() - SkipBOM(text), 0), &yj::yyjson_doc_free);
	if (!doc) {
		throw Malformed("is not valid JSON");
	}
	yj::yyjson_val *root = yj::yyjson_doc_get_root(doc.get());
	if (!yj::yyjson_is_obj(root)) {
		throw Malformed("is not an object");
	}
	std::vector<std::string> features = Ids(root, "rows");
	std::vector<std::string> samples = Ids(root, "columns");
	yj::yyjson_val *type = Member(root, "matrix_type");
	yj::yyjson_val *data = Member(root, "data");
	if (!yj::yyjson_is_arr(data)) {
		throw Malformed("\"data\" is not an array");
	}

	std::vector<size_t> feature_index, sample_index;
	std::vector<double> values;
	yj::yyjson_arr_iter rows = yj::yyjson_arr_iter_with(data);
	if (yj::yyjson_equals_str(type, "sparse")) {
		// [[row, column, value], ...]
		while (yj::yyjson_val *cell = yj::yyjson_arr_iter_next(&rows)) {
			if (!yj::yyjson_is_arr(cell) || yj::yyjson_arr_size(cell) != 3) {
				throw Malformed("sparse \"data\" has an entry that is not [row, column, value]");
			}
			feature_index.push_back(Index(yj::yyjson_arr_get(cell, 0), features.size(), "row"));
			sample_index.push_back(Index(yj::yyjson_arr_get(cell, 1), samples.size(), "column"));
			values.push_back(Value(yj::yyjson_arr_get(cell, 2)));
		}
	} else if (yj::yyjson_equals_str(type, "dense")) {
		// one array of values per row
		if (yj::yyjson_arr_size(data) != features.size()) {
			throw Malformed("dense \"data\" has " + std::to_string(yj::yyjson_arr_size(data)) + " rows for " +
			                std::to_string(features.size()) + " \"rows\"");
		}
		size_t r = 0;
		while (yj::yyjson_val *row = yj::yyjson_arr_iter_next(&rows)) {
			if (!yj::yyjson_is_arr(row) || yj::yyjson_arr_size(row) != samples.size()) {
				throw Malformed("dense \"data\" row " + std::to_string(r) + " does not hold one value per column");
			}
			size_t c = 0;
			yj::yyjson_arr_iter cells = yj::yyjson_arr_iter_with(row);
			while (yj::yyjson_val *cell = yj::yyjson_arr_iter_next(&cells)) {
				const double v = Value(cell);
				if (v != 0.0) {
					feature_index.push_back(r);
					sample_index.push_back(c);
					values.push_back(v);
				}
				++c;
			}
			++r;
		}
	} else {
		throw Malformed("\"matrix_type\" is neither \"sparse\" nor \"dense\"");
	}
	// sorts by sample then feature, sums duplicates and drops zeros, as for HDF5
	return BIOMTable(feature_index, sample_index, values, std::move(features), std::move(samples));
}

namespace {

// A JSON scalar as metadata text; false for an object, an array or a null
bool ScalarText(yj::yyjson_val *value, std::string &out) {
	if (yj::yyjson_is_str(value)) {
		out.assign(yj::yyjson_get_str(value), yj::yyjson_get_len(value));
	} else if (yj::yyjson_is_bool(value)) {
		out = yj::yyjson_get_bool(value) ? "true" : "false";
	} else if (yj::yyjson_is_uint(value)) {
		out = std::to_string(yj::yyjson_get_uint(value));
	} else if (yj::yyjson_is_sint(value)) {
		out = std::to_string(yj::yyjson_get_sint(value));
	} else if (yj::yyjson_is_real(value)) {
		out = BIOMMetadataReal<double>(yj::yyjson_get_real(value));
	} else {
		return false;
	}
	return true;
}

// A JSON value written out, for an object (or an array inside a list)
std::string JsonText(yj::yyjson_val *value) {
	size_t length = 0;
	std::unique_ptr<char, decltype(&free)> text(yj::yyjson_val_write(value, 0, &length), &free);
	return text ? std::string(text.get(), length) : std::string();
}

} // namespace

BIOMMetadata ParseBIOMJsonMetadata(const std::string &text, bool observation) {
	std::unique_ptr<yj::yyjson_doc, decltype(&yj::yyjson_doc_free)> doc(
	    yj::yyjson_read(text.data() + SkipBOM(text), text.size() - SkipBOM(text), 0), &yj::yyjson_doc_free);
	if (!doc) {
		throw Malformed("is not valid JSON");
	}
	yj::yyjson_val *root = yj::yyjson_doc_get_root(doc.get());
	if (!yj::yyjson_is_obj(root)) {
		throw Malformed("is not an object");
	}
	const char *axis = observation ? "rows" : "columns";
	BIOMMetadata out;
	out.ids = Ids(root, axis);
	yj::yyjson_arr_iter entries = yj::yyjson_arr_iter_with(Member(root, axis));
	size_t position = 0;
	for (yj::yyjson_val *entry; (entry = yj::yyjson_arr_iter_next(&entries)); ++position) {
		yj::yyjson_val *metadata = yj::yyjson_obj_get(entry, "metadata");
		if (!metadata || yj::yyjson_is_null(metadata)) {
			continue;
		}
		if (!yj::yyjson_is_obj(metadata)) {
			throw Malformed(std::string("\"") + axis + "\" entry " + std::to_string(position) +
			                " has \"metadata\" that is not an object");
		}
		yj::yyjson_obj_iter keys = yj::yyjson_obj_iter_with(metadata);
		while (yj::yyjson_val *key = yj::yyjson_obj_iter_next(&keys)) {
			yj::yyjson_val *value = yj::yyjson_obj_iter_get_val(key);
			BIOMMetadataEntry e {position, std::string(yj::yyjson_get_str(key), yj::yyjson_get_len(key)), false, {}};
			std::string item;
			if (yj::yyjson_is_arr(value)) {
				yj::yyjson_arr_iter items = yj::yyjson_arr_iter_with(value);
				while (yj::yyjson_val *v = yj::yyjson_arr_iter_next(&items)) {
					if (ScalarText(v, item)) {
						if (!item.empty()) {
							e.value.push_back(item);
						}
					} else if (!yj::yyjson_is_null(v)) {
						e.value.push_back(JsonText(v));
					}
				}
				e.is_null = e.value.empty();
			} else if (ScalarText(value, item)) {
				e.value.push_back(item);
			} else if (yj::yyjson_is_null(value)) {
				e.is_null = true;
			} else {
				e.value.push_back(JsonText(value));
			}
			out.entries.push_back(std::move(e));
		}
	}
	out.Sort();
	return out;
}

} // namespace miint
