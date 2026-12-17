#include "unifrac_table_functions.hpp"
#include "catalog_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "id_column_utils.hpp"
#include "miint_parallel.hpp"
#include "rarefy_core.hpp"
#include "unifrac_function_common.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/vector_size.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "miint_named_parameter.hpp"

namespace duckdb {
namespace {

using unifrac_internal::ReadFeatureTable;
using unifrac_internal::ResolveSampleIdOutputType;
using unifrac_internal::ResolveThreadsParameter;

// One nonzero cell of the rarefied table(s)
struct RarefiedCell {
	int32_t iteration;
	uint32_t sample;
	uint32_t feature;
	double count;
};

struct RarefyData : public TableFunctionData {
	std::vector<std::string> sample_ids;  // canonical text, sorted
	std::vector<std::string> feature_ids; // canonical text, sorted
	std::vector<RarefiedCell> cells;      // by iteration, then sample, then feature
	bool emit_iteration = false;
	LogicalType sample_id_type = LogicalType::VARCHAR;
	LogicalType feature_id_type = LogicalType::VARCHAR;
};

struct RarefyGlobalState : public GlobalTableFunctionState {
	size_t cursor = 0;
	idx_t MaxThreads() const override {
		return 1;
	}
};

// Distinct ids, sorted, and each row's position among them
std::vector<std::string> Dictionary(const std::vector<miint::unifrac::CooRow> &rows, bool samples,
                                    std::vector<uint32_t> &codes) {
	std::unordered_map<std::string_view, uint32_t> seen;
	std::vector<std::string_view> distinct;
	codes.resize(rows.size());
	for (size_t i = 0; i < rows.size(); ++i) {
		const std::string_view id = samples ? rows[i].sample_id : rows[i].feature_id;
		auto it = seen.emplace(id, static_cast<uint32_t>(distinct.size())).first;
		if (it->second == distinct.size()) {
			distinct.push_back(id);
		}
		codes[i] = it->second;
	}
	std::vector<uint32_t> order(distinct.size());
	for (uint32_t i = 0; i < order.size(); ++i) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return distinct[a] < distinct[b]; });
	std::vector<uint32_t> rank(distinct.size());
	std::vector<std::string> sorted(distinct.size());
	for (uint32_t r = 0; r < order.size(); ++r) {
		rank[order[r]] = r;
		sorted[r] = std::string(distinct[order[r]]);
	}
	for (auto &code : codes) {
		code = rank[code];
	}
	return sorted;
}

unique_ptr<FunctionData> RarefyBind(ClientContext &context, TableFunctionBindInput &input,
                                    vector<LogicalType> &return_types, vector<Identifier> &names) {
	const std::string table_name = input.inputs[0].GetValue<string>();
	RejectCTERelationName(input, table_name);
	if (table_name.empty()) {
		throw BinderException("rarefy_feature_table: feature-table name must not be empty");
	}

	// INTEGER-typed named params match the project convention (int32_t).
	// `depth` is deliberately required and has no default: there is no defensible
	// universal per-sample depth, and silently picking one would change every
	// downstream diversity result.
	bool has_depth = false;
	int32_t depth = 0;
	bool with_replacement = false;
	int32_t seed = -1;
	int32_t threads = 0; // 0 = follow DuckDB's TaskScheduler::NumberOfThreads()
	bool has_iterations = false;
	int32_t n_iterations = 1;
	for (const auto &kv : input.named_parameters) {
		const auto key = StringUtil::Lower(kv.first.GetIdentifierName());
		if (kv.second.IsNull()) {
			throw BinderException("rarefy_feature_table: %s cannot be NULL", key);
		}
		if (key == "depth") {
			depth = kv.second.GetValue<int32_t>();
			has_depth = true;
		} else if (key == "with_replacement") {
			with_replacement = kv.second.GetValue<bool>();
		} else if (key == "seed") {
			seed = kv.second.GetValue<int32_t>();
		} else if (key == "threads") {
			threads = kv.second.GetValue<int32_t>();
		} else if (key == "n_iterations") {
			n_iterations = kv.second.GetValue<int32_t>();
			has_iterations = true;
		}
	}
	if (!has_depth) {
		throw BinderException("rarefy_feature_table: depth is required (there is no default per-sample depth); "
		                      "pass depth := N");
	}
	if (depth < 1) {
		throw BinderException("rarefy_feature_table: depth must be >= 1 (got %d)", depth);
	}
	if (n_iterations < 1) {
		throw BinderException("rarefy_feature_table: n_iterations must be >= 1 (got %d)", n_iterations);
	}
	const int n_threads = ResolveThreadsParameter(context, threads, "rarefy_feature_table");

	LogicalType sample_id_col_type = LogicalType::VARCHAR;
	LogicalType feature_id_col_type = LogicalType::VARCHAR;
	auto coo_rows =
	    ReadFeatureTable(context, table_name, "rarefy_feature_table", &sample_id_col_type, &feature_id_col_type);
	if (coo_rows.empty()) {
		throw InvalidInputException("rarefy_feature_table: feature-table '%s' is empty after dropping NULL/zero rows",
		                            table_name);
	}

	auto data = make_uniq<RarefyData>();
	data->sample_id_type = ResolveSampleIdOutputType(sample_id_col_type);
	data->feature_id_type = ResolveSampleIdOutputType(feature_id_col_type);
	data->emit_iteration = has_iterations;

	// Counts are whole: a fractional value is truncated, as biom-format and libssu do
	std::vector<uint32_t> sample_of, feature_of;
	data->sample_ids = Dictionary(coo_rows, true, sample_of);
	data->feature_ids = Dictionary(coo_rows, false, feature_of);
	std::vector<int64_t> count_of(coo_rows.size());
	for (size_t i = 0; i < coo_rows.size(); ++i) {
		const double v = coo_rows[i].count;
		if (!(v >= 0.0) || !(v < 9.0e18)) {
			throw InvalidInputException("rarefy_feature_table: feature-table '%s' cell (sample '%s', feature '%s') "
			                            "is %s; counts must be finite and non-negative",
			                            table_name, coo_rows[i].sample_id, coo_rows[i].feature_id, std::to_string(v));
		}
		count_of[i] = static_cast<int64_t>(v);
	}
	const size_t n_samples = data->sample_ids.size();
	coo_rows.clear();
	coo_rows.shrink_to_fit();

	// Each sample's cells, contiguous and ordered by feature, duplicates summed and zeros dropped
	std::vector<size_t> start(n_samples + 1, 0);
	for (auto s : sample_of) {
		++start[s + 1];
	}
	for (size_t s = 0; s < n_samples; ++s) {
		start[s + 1] += start[s];
	}
	std::vector<std::pair<uint32_t, int64_t>> by_sample(sample_of.size());
	{
		std::vector<size_t> fill(start.begin(), start.end() - 1);
		for (size_t i = 0; i < sample_of.size(); ++i) {
			by_sample[fill[sample_of[i]]++] = {feature_of[i], count_of[i]};
		}
	}
	std::vector<uint32_t> features;
	std::vector<int64_t> counts;
	std::vector<size_t> sample_start {0};
	std::vector<uint32_t> kept_samples;
	features.reserve(by_sample.size());
	counts.reserve(by_sample.size());
	for (size_t s = 0; s < n_samples; ++s) {
		std::sort(by_sample.begin() + start[s], by_sample.begin() + start[s + 1]);
		const size_t begin = features.size();
		int64_t total = 0;
		for (size_t i = start[s]; i < start[s + 1]; ++i) {
			const auto &cell = by_sample[i];
			total += cell.second;
			if (features.size() > begin && features.back() == cell.first) {
				counts.back() += cell.second;
			} else {
				features.push_back(cell.first);
				counts.push_back(cell.second);
			}
		}
		// samples shallower than depth are dropped, never padded
		if (total < depth) {
			features.resize(begin);
			counts.resize(begin);
			continue;
		}
		kept_samples.push_back(static_cast<uint32_t>(s));
		sample_start.push_back(features.size());
	}
	if (kept_samples.empty()) {
		// Fail loudly: an empty result would read as a successful analysis of nothing.
		throw InvalidInputException("rarefy_feature_table: no sample in '%s' has at least depth := %d total "
		                            "counts, so every sample was dropped",
		                            table_name, depth);
	}

	// The draws. Each sample draws all its iterations, in order, from a generator seeded from the call's seed
	// and its id alone, so the result is the same at any thread count and a sample's draws do not depend on
	// the other samples.
	const uint64_t base_seed = seed >= 0 ? static_cast<uint64_t>(seed) : std::random_device {}();
	const size_t n_iter = static_cast<size_t>(n_iterations);
	std::vector<int64_t> drawn(features.size() * n_iter);
	{
		std::unique_ptr<miint::WorkerPool> pool;
		if (n_threads > 1 && kept_samples.size() > 1) {
			pool = std::make_unique<miint::WorkerPool>(n_threads);
		}
		miint::ParallelFor(pool.get(), 0, static_cast<int64_t>(kept_samples.size()), [&](int64_t lo, int64_t hi) {
			for (int64_t k = lo; k < hi; ++k) {
				const size_t begin = sample_start[k], len = sample_start[k + 1] - begin;
				int64_t total = 0;
				for (size_t j = begin; j < begin + len; ++j) {
					total += counts[j];
				}
				auto rng = miint::rarefy::SampleStream(base_seed, data->sample_ids[kept_samples[k]]);
				for (size_t it = 0; it < n_iter; ++it) {
					int64_t *out = drawn.data() + begin * n_iter + it * len;
					if (with_replacement) {
						miint::rarefy::WithReplacement(rng, counts.data() + begin, len, total, depth, out);
					} else {
						miint::rarefy::WithoutReplacement(rng, counts.data() + begin, len, total, depth, out);
					}
				}
			}
		});
	}

	for (size_t it = 0; it < n_iter; ++it) {
		for (size_t k = 0; k < kept_samples.size(); ++k) {
			const size_t begin = sample_start[k], len = sample_start[k + 1] - begin;
			const int64_t *out = drawn.data() + begin * n_iter + it * len;
			for (size_t j = 0; j < len; ++j) {
				if (out[j] != 0) {
					data->cells.push_back(
					    {static_cast<int32_t>(it), kept_samples[k], features[begin + j], static_cast<double>(out[j])});
				}
			}
		}
	}

	if (data->emit_iteration) {
		names.emplace_back("iteration");
		return_types.emplace_back(LogicalType::INTEGER);
	}
	names.emplace_back("sample_id");
	return_types.emplace_back(data->sample_id_type);
	names.emplace_back("feature_id");
	return_types.emplace_back(data->feature_id_type);
	names.emplace_back("value");
	return_types.emplace_back(LogicalType::DOUBLE);

	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> RarefyInitGlobal(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<RarefyGlobalState>();
}

void RarefyExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &data = input.bind_data->Cast<RarefyData>();
	auto &gstate = input.global_state->Cast<RarefyGlobalState>();
	const idx_t total = data.cells.size();
	if (gstate.cursor >= total) {
		output.SetChildCardinality(0);
		return;
	}
	const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, total - gstate.cursor);

	idx_t col = 0;
	int32_t *iteration_data = nullptr;
	if (data.emit_iteration) {
		iteration_data = FlatVector::GetDataMutable<int32_t>(output.data[col++]);
	}
	auto &sample_id_vec = output.data[col++];
	auto &feature_id_vec = output.data[col++];
	auto value_data = FlatVector::GetDataMutable<double>(output.data[col]);

	for (idx_t i = 0; i < n; ++i) {
		const auto &cell = data.cells[gstate.cursor + i];
		if (iteration_data) {
			iteration_data[i] = cell.iteration;
		}
		// EmitIdCell mirrors the id type; its ""/"*"→NULL sentinel branch is
		// unreachable here (ReadFeatureTable drops NULL sample/feature ids).
		if (i > 0 && data.cells[gstate.cursor + i - 1].sample == cell.sample) {
			RepeatIdCell(sample_id_vec, i, i - 1, data.sample_id_type);
		} else {
			EmitIdCell(sample_id_vec, i, data.sample_ids[cell.sample], data.sample_id_type);
		}
		EmitIdCell(feature_id_vec, i, data.feature_ids[cell.feature], data.feature_id_type);
		value_data[i] = cell.count;
	}
	gstate.cursor += n;
	output.SetChildCardinality(n);
}

} // namespace

void RegisterRarefyFeatureTable(ExtensionLoader &loader) {
	TableFunction fn("rarefy_feature_table", {LogicalType::VARCHAR}, RarefyExecute, RarefyBind, RarefyInitGlobal);
	AddNamedParameter(fn, "depth", LogicalType::INTEGER);
	AddNamedParameter(fn, "with_replacement", LogicalType::BOOLEAN);
	AddNamedParameter(fn, "seed", LogicalType::INTEGER);
	AddNamedParameter(fn, "threads", LogicalType::INTEGER);
	AddNamedParameter(fn, "n_iterations", LogicalType::INTEGER);
	loader.RegisterFunction(fn);
}

} // namespace duckdb
