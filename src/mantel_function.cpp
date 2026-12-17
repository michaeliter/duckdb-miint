// mantel(x, y, ...) — the Mantel test of two condensed distance relations, as
// scikit-bio's mantel(strict=True): both must cover the same samples. The test
// itself is miint::ordination::Mantel; this reads the relations and aligns them.
#include "mantel_table_function.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "catalog_utils.hpp"
#include "mantel_core.hpp"
#include "miint_named_parameter.hpp"
#include "unifrac_function_common.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"

namespace duckdb {
namespace {

using unifrac_internal::ReadDistanceTable;
using unifrac_internal::ResolveThreadsParameter;

struct MantelData : public TableFunctionData {
	double statistic = 0.0;
	double p_value = 0.0;
	int32_t n = 0;
};

struct MantelGlobalState : public GlobalTableFunctionState {
	bool done = false;
};

unique_ptr<FunctionData> MantelBind(ClientContext &context, TableFunctionBindInput &input,
                                    vector<LogicalType> &return_types, vector<Identifier> &names) {
	using miint::ordination::Alternative;
	using miint::ordination::MantelMethod;
	const std::string x_name = input.inputs[0].GetValue<string>();
	const std::string y_name = input.inputs[1].GetValue<string>();
	RejectCTERelationName(input, x_name);
	RejectCTERelationName(input, y_name);
	if (x_name.empty() || y_name.empty()) {
		throw BinderException("mantel: both distance relations must be named");
	}
	std::string method = "pearson";
	std::string alternative = "two-sided";
	int32_t n_permutations = 999;
	int32_t seed = -1;
	int32_t threads = 0;
	for (const auto &kv : input.named_parameters) {
		const auto key = StringUtil::Lower(kv.first.GetIdentifierName());
		if (kv.second.IsNull()) {
			throw BinderException("mantel: %s must not be NULL", key);
		}
		if (key == "method") {
			method = StringUtil::Lower(kv.second.GetValue<string>());
		} else if (key == "alternative") {
			alternative = StringUtil::Lower(kv.second.GetValue<string>());
		} else if (key == "n_permutations") {
			n_permutations = kv.second.GetValue<int32_t>();
		} else if (key == "seed") {
			seed = kv.second.GetValue<int32_t>();
		} else if (key == "threads") {
			threads = kv.second.GetValue<int32_t>();
		}
	}
	MantelMethod which;
	if (method == "pearson") {
		which = MantelMethod::PEARSON;
	} else if (method == "spearman") {
		which = MantelMethod::SPEARMAN;
	} else {
		throw BinderException("mantel: method must be 'pearson' or 'spearman' (got '%s')", method);
	}
	Alternative tail;
	if (alternative == "two-sided") {
		tail = Alternative::TWO_SIDED;
	} else if (alternative == "greater") {
		tail = Alternative::GREATER;
	} else if (alternative == "less") {
		tail = Alternative::LESS;
	} else {
		throw BinderException("mantel: alternative must be 'two-sided', 'greater' or 'less' (got '%s')", alternative);
	}
	if (n_permutations < 0) {
		throw BinderException("mantel: n_permutations must be >= 0 (got %d)", n_permutations);
	}
	const int n_threads = ResolveThreadsParameter(context, threads, "mantel");

	// x, y and y realigned to x's order are held at once: 24 bytes a cell (each
	// read's guard sees only the budget, not the other matrix, so both count all)
	auto x = ReadDistanceTable(context, x_name, "mantel", /*fp64=*/true, 25.0);
	auto y = ReadDistanceTable(context, y_name, "mantel", /*fp64=*/true, 25.0);
	// strict: the same samples on both sides, y reordered to x's order
	if (x.n_samples != y.n_samples) {
		throw InvalidInputException("mantel: '%s' has %u samples and '%s' has %u; both must cover the same samples",
		                            x_name, x.n_samples, y_name, y.n_samples);
	}
	const uint32_t n = x.n_samples;
	std::unordered_map<std::string, uint32_t> y_index;
	for (uint32_t i = 0; i < n; ++i) {
		y_index.emplace(y.sample_ids[i], i);
	}
	std::vector<uint32_t> to_y(n);
	for (uint32_t i = 0; i < n; ++i) {
		auto it = y_index.find(x.sample_ids[i]);
		if (it == y_index.end()) {
			throw InvalidInputException("mantel: sample '%s' is in '%s' but not in '%s'; both must cover the same "
			                            "samples",
			                            x.sample_ids[i], x_name, y_name);
		}
		to_y[i] = it->second;
	}
	std::vector<double> y_aligned(static_cast<size_t>(n) * n);
	for (uint32_t i = 0; i < n; ++i) {
		for (uint32_t j = 0; j < n; ++j) {
			y_aligned[static_cast<size_t>(i) * n + j] = y.matrix64[static_cast<size_t>(to_y[i]) * n + to_y[j]];
		}
	}
	y.matrix64.clear();
	y.matrix64.shrink_to_fit();

	auto data = make_uniq<MantelData>();
	try {
		const auto result = miint::ordination::Mantel(x.matrix64, y_aligned, n, which,
		                                              static_cast<uint32_t>(n_permutations), tail, seed, n_threads);
		data->statistic = result.statistic;
		data->p_value = result.p_value;
	} catch (const std::invalid_argument &e) {
		throw InvalidInputException("mantel: %s", e.what());
	}
	data->n = static_cast<int32_t>(n);

	names.emplace_back("statistic");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("p_value");
	return_types.emplace_back(LogicalType::DOUBLE);
	names.emplace_back("n");
	return_types.emplace_back(LogicalType::INTEGER);
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> MantelInitGlobal(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<MantelGlobalState>();
}

void MantelExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<MantelGlobalState>();
	if (state.done) {
		output.SetChildCardinality(0);
		return;
	}
	const auto &data = input.bind_data->Cast<MantelData>();
	const double values[] = {data.statistic, data.p_value};
	for (idx_t c = 0; c < 2; ++c) {
		if (std::isnan(values[c])) {
			FlatVector::SetNull(output.data[c], 0, true);
		} else {
			FlatVector::GetDataMutable<double>(output.data[c])[0] = values[c];
		}
	}
	FlatVector::GetDataMutable<int32_t>(output.data[2])[0] = data.n;
	state.done = true;
	output.SetChildCardinality(1);
}

} // namespace

void RegisterMantel(ExtensionLoader &loader) {
	TableFunction fn("mantel", {LogicalType::VARCHAR, LogicalType::VARCHAR}, MantelExecute, MantelBind,
	                 MantelInitGlobal);
	AddNamedParameter(fn, "method", LogicalType::VARCHAR);
	AddNamedParameter(fn, "alternative", LogicalType::VARCHAR);
	AddNamedParameter(fn, "n_permutations", LogicalType::INTEGER);
	AddNamedParameter(fn, "seed", LogicalType::INTEGER);
	AddNamedParameter(fn, "threads", LogicalType::INTEGER);
	loader.RegisterFunction(fn);
}

} // namespace duckdb
