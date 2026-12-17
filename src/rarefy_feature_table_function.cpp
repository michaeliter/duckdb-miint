#include "unifrac_table_functions.hpp"
#include "catalog_utils.hpp"

#include <algorithm>
#include <limits>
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

using unifrac_internal::ReadCodedFeatureTable;
using unifrac_internal::ResolveSampleIdOutputType;
using unifrac_internal::ResolveThreadsParameter;

// Most reads a sample may hold. HRUA*'s acceptance test compares differences of log-factorials of the
// sample's total, which lose a part in 1e-16 of their magnitude: at 1e12 reads the comparison is still good
// to about 3e-3 of a unit, past which the draw would drift from hypergeometric without a sign. Read counts
// are many orders below it; a table above it holds something other than counts.
constexpr int64_t MAX_SAMPLE_TOTAL = 1000000000000LL;

// Samples drawn per batch in Execute: enough for every thread to have several, few enough that a batch's
// cells stay small
constexpr size_t CELLS_PER_BATCH = size_t {1} << 20;

struct RarefyData : public TableFunctionData {
	std::vector<std::string> sample_ids;  // canonical text, sorted
	std::vector<std::string> feature_ids; // canonical text, sorted
	// The samples that reach depth (as indices into sample_ids, ascending), their cells contiguous:
	// kept sample k holds features[sample_start[k] .. sample_start[k + 1]) with those counts
	std::vector<uint32_t> kept_samples;
	std::vector<size_t> sample_start;
	std::vector<uint32_t> features;
	std::vector<int64_t> counts;
	std::vector<int64_t> totals; // per kept sample
	int32_t depth = 0;
	bool with_replacement = false;
	size_t n_iterations = 1;
	bool emit_iteration = false;
	bool include_index = false;
	uint64_t base_seed = 0;
	int n_threads = 1;
	LogicalType sample_id_type = LogicalType::VARCHAR;
	LogicalType feature_id_type = LogicalType::VARCHAR;
};

// The output columns, in the bind's order
enum class RarefyColumn : uint8_t { ITERATION, SAMPLE_ID, FEATURE_ID, VALUE, SAMPLE_INDEX, FEATURE_INDEX, NONE };

std::vector<RarefyColumn> BoundColumns(const RarefyData &data) {
	std::vector<RarefyColumn> columns;
	if (data.emit_iteration) {
		columns.push_back(RarefyColumn::ITERATION);
	}
	columns.insert(columns.end(), {RarefyColumn::SAMPLE_ID, RarefyColumn::FEATURE_ID, RarefyColumn::VALUE});
	if (data.include_index) {
		columns.insert(columns.end(), {RarefyColumn::SAMPLE_INDEX, RarefyColumn::FEATURE_INDEX});
	}
	return columns;
}

// One nonzero cell of the rarefied table(s)
struct RarefiedCell {
	int32_t iteration;
	uint32_t sample;
	uint32_t feature;
	double count;
};

// Draws a batch of samples at a time, so the memory held is a batch's cells whatever n_iterations is.
// A sample draws its iterations in order from a generator seeded from the call's seed and its id alone, so
// neither the batching nor the thread count changes a draw.
struct RarefyGlobalState : public GlobalTableFunctionState {
	std::unique_ptr<miint::WorkerPool> pool;
	size_t next_sample = 0;           // first kept sample not yet drawn
	std::vector<RarefiedCell> batch;  // drawn, by sample, then iteration, then feature
	size_t cursor = 0;                // into batch
	std::vector<RarefyColumn> output; // what each output column holds (projection pushdown)
	idx_t MaxThreads() const override {
		return 1;
	}
};

// Sorts `ids` and recodes `codes` to match
void SortIds(std::vector<std::string> &ids, std::vector<uint32_t> &codes) {
	std::vector<uint32_t> order(ids.size());
	for (uint32_t i = 0; i < order.size(); ++i) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ids[a] < ids[b]; });
	std::vector<uint32_t> rank(ids.size());
	std::vector<std::string> sorted(ids.size());
	for (uint32_t r = 0; r < order.size(); ++r) {
		rank[order[r]] = r;
		sorted[r] = std::move(ids[order[r]]);
	}
	for (auto &code : codes) {
		code = rank[code];
	}
	ids = std::move(sorted);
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
	bool include_index = false;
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
		} else if (key == "include_index") {
			include_index = kv.second.GetValue<bool>();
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
	auto table =
	    ReadCodedFeatureTable(context, table_name, "rarefy_feature_table", &sample_id_col_type, &feature_id_col_type);
	if (table.value.empty()) {
		throw InvalidInputException("rarefy_feature_table: feature-table '%s' is empty after dropping NULL/zero rows",
		                            table_name);
	}

	auto data = make_uniq<RarefyData>();
	data->sample_id_type = ResolveSampleIdOutputType(sample_id_col_type);
	data->feature_id_type = ResolveSampleIdOutputType(feature_id_col_type);
	data->emit_iteration = has_iterations;
	data->include_index = include_index;

	auto &sample_of = table.sample;
	auto &feature_of = table.feature;
	SortIds(table.sample_ids, sample_of);
	SortIds(table.feature_ids, feature_of);
	for (size_t i = 0; i < table.value.size(); ++i) {
		const double v = table.value[i];
		if (!(v >= 0.0) || std::isinf(v)) {
			throw InvalidInputException("rarefy_feature_table: feature-table '%s' cell (sample '%s', feature '%s') "
			                            "is %s; counts must be finite and non-negative",
			                            table_name, table.sample_ids[sample_of[i]], table.feature_ids[feature_of[i]],
			                            std::to_string(v));
		}
	}
	if (include_index && std::max(table.sample_ids.size(), table.feature_ids.size()) >
	                         static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
		throw InvalidInputException("rarefy_feature_table: include_index numbers ids as INTEGER, and '%s' has more "
		                            "than %d distinct sample or feature ids",
		                            table_name, std::numeric_limits<int32_t>::max());
	}
	data->sample_ids = std::move(table.sample_ids);
	data->feature_ids = std::move(table.feature_ids);
	const size_t n_samples = data->sample_ids.size();

	// Each sample's cells, contiguous and ordered by feature
	std::vector<size_t> start(n_samples + 1, 0);
	for (auto s : sample_of) {
		++start[s + 1];
	}
	for (size_t s = 0; s < n_samples; ++s) {
		start[s + 1] += start[s];
	}
	std::vector<std::pair<uint32_t, double>> by_sample(sample_of.size());
	{
		std::vector<size_t> fill(start.begin(), start.end() - 1);
		for (size_t i = 0; i < sample_of.size(); ++i) {
			by_sample[fill[sample_of[i]]++] = {feature_of[i], table.value[i]};
		}
		table = unifrac_internal::CodedFeatureTable(); // the cells are in by_sample now
	}
	// Duplicate (sample, feature) rows are summed, then the sum truncated to whole reads (as biom-format and
	// libssu do), and zeros dropped
	auto &features = data->features;
	auto &counts = data->counts;
	data->sample_start.push_back(0);
	features.reserve(by_sample.size());
	counts.reserve(by_sample.size());
	for (size_t s = 0; s < n_samples; ++s) {
		std::sort(by_sample.begin() + start[s], by_sample.begin() + start[s + 1]);
		const size_t begin = features.size();
		double sample_sum = 0.0;
		int64_t total = 0;
		for (size_t i = start[s]; i < start[s + 1];) {
			const uint32_t feature = by_sample[i].first;
			double cell = 0.0;
			for (; i < start[s + 1] && by_sample[i].first == feature; ++i) {
				cell += by_sample[i].second;
			}
			sample_sum += cell;
			if (!(sample_sum <= static_cast<double>(MAX_SAMPLE_TOTAL))) {
				throw InvalidInputException("rarefy_feature_table: sample '%s' in '%s' totals more than %lld; "
				                            "rarefaction draws reads, and no sample holds that many",
				                            data->sample_ids[s], table_name, static_cast<long long>(MAX_SAMPLE_TOTAL));
			}
			const auto whole = static_cast<int64_t>(cell);
			if (whole > 0) {
				features.push_back(feature);
				counts.push_back(whole);
				total += whole;
			}
		}
		// samples shallower than depth are dropped, never padded
		if (total < depth) {
			features.resize(begin);
			counts.resize(begin);
			continue;
		}
		data->kept_samples.push_back(static_cast<uint32_t>(s));
		data->sample_start.push_back(features.size());
		data->totals.push_back(total);
	}
	if (data->kept_samples.empty()) {
		// Fail loudly: an empty result would read as a successful analysis of nothing.
		throw InvalidInputException("rarefy_feature_table: no sample in '%s' has at least depth := %d total "
		                            "counts, so every sample was dropped",
		                            table_name, depth);
	}
	features.shrink_to_fit();
	counts.shrink_to_fit();

	data->depth = depth;
	data->with_replacement = with_replacement;
	data->n_iterations = static_cast<size_t>(n_iterations);
	data->base_seed = seed >= 0 ? static_cast<uint64_t>(seed) : std::random_device {}();
	data->n_threads = n_threads;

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
	if (data->include_index) {
		names.emplace_back("sample_index");
		return_types.emplace_back(LogicalType::INTEGER);
		names.emplace_back("feature_index");
		return_types.emplace_back(LogicalType::INTEGER);
	}

	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> RarefyInitGlobal(ClientContext &, TableFunctionInitInput &input) {
	auto &data = input.bind_data->Cast<RarefyData>();
	auto gstate = make_uniq<RarefyGlobalState>();
	// only the columns the query reads are filled (count(*) asks for the first, as there are no virtual columns)
	const auto bound = BoundColumns(data);
	for (const auto &index : input.column_indexes) {
		const auto id = index.GetPrimaryIndex();
		gstate->output.push_back(id < bound.size() ? bound[id] : RarefyColumn::NONE);
	}
	if (data.n_threads > 1 && data.kept_samples.size() > 1) {
		gstate->pool = std::make_unique<miint::WorkerPool>(data.n_threads);
	}
	return std::move(gstate);
}

// Draws kept samples [lo, hi) into `batch`, ordered by sample, then iteration, then feature
void DrawBatch(const RarefyData &data, miint::WorkerPool *pool, size_t lo, size_t hi,
               std::vector<RarefiedCell> &batch) {
	const size_t n_iter = data.n_iterations;
	// every cell of every iteration, zeros included; samples write disjoint blocks
	const size_t first = data.sample_start[lo];
	std::vector<int64_t> drawn((data.sample_start[hi] - first) * n_iter);
	miint::ParallelFor(pool, static_cast<int64_t>(lo), static_cast<int64_t>(hi), [&](int64_t from, int64_t to) {
		for (int64_t k = from; k < to; ++k) {
			const size_t begin = data.sample_start[k], len = data.sample_start[k + 1] - begin;
			const int64_t *counts = data.counts.data() + begin;
			auto rng = miint::rarefy::SampleStream(data.base_seed, data.sample_ids[data.kept_samples[k]]);
			for (size_t it = 0; it < n_iter; ++it) {
				int64_t *out = drawn.data() + (begin - first) * n_iter + it * len;
				if (data.with_replacement) {
					miint::rarefy::WithReplacement(rng, counts, len, data.totals[k], data.depth, out);
				} else {
					miint::rarefy::WithoutReplacement(rng, counts, len, data.totals[k], data.depth, out);
				}
			}
		}
	});
	batch.clear();
	for (size_t k = lo; k < hi; ++k) {
		const size_t begin = data.sample_start[k], len = data.sample_start[k + 1] - begin;
		for (size_t it = 0; it < n_iter; ++it) {
			const int64_t *out = drawn.data() + (begin - first) * n_iter + it * len;
			for (size_t j = 0; j < len; ++j) {
				if (out[j] != 0) {
					batch.push_back({static_cast<int32_t>(it), data.kept_samples[k], data.features[begin + j],
					                 static_cast<double>(out[j])});
				}
			}
		}
	}
}

void RarefyExecute(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
	auto &data = input.bind_data->Cast<RarefyData>();
	auto &gstate = input.global_state->Cast<RarefyGlobalState>();
	if (gstate.cursor >= gstate.batch.size()) {
		const size_t n_kept = data.kept_samples.size();
		if (gstate.next_sample >= n_kept) {
			output.SetChildCardinality(0);
			return;
		}
		// whole samples, at least one, up to about CELLS_PER_BATCH cells over all iterations
		size_t hi = gstate.next_sample + 1;
		while (hi < n_kept && (data.sample_start[hi + 1] - data.sample_start[gstate.next_sample]) * data.n_iterations <=
		                          CELLS_PER_BATCH) {
			++hi;
		}
		DrawBatch(data, gstate.pool.get(), gstate.next_sample, hi, gstate.batch);
		gstate.next_sample = hi;
		gstate.cursor = 0;
		if (gstate.batch.empty()) {
			// cannot happen (every kept sample draws depth >= 1 reads), but never end the scan early
			return RarefyExecute(context, input, output);
		}
	}
	const idx_t n = std::min<idx_t>(STANDARD_VECTOR_SIZE, gstate.batch.size() - gstate.cursor);
	const RarefiedCell *cells = gstate.batch.data() + gstate.cursor;

	for (idx_t col = 0; col < gstate.output.size(); ++col) {
		auto &vec = output.data[col];
		switch (gstate.output[col]) {
		case RarefyColumn::ITERATION: {
			auto out = FlatVector::GetDataMutable<int32_t>(vec);
			for (idx_t i = 0; i < n; ++i) {
				out[i] = cells[i].iteration;
			}
			break;
		}
		case RarefyColumn::SAMPLE_ID:
			// EmitIdCell mirrors the id type; its ""/"*"→NULL sentinel branch is
			// unreachable here (ReadFeatureTable drops NULL sample/feature ids).
			for (idx_t i = 0; i < n; ++i) {
				if (i > 0 && cells[i - 1].sample == cells[i].sample) {
					RepeatIdCell(vec, i, i - 1, data.sample_id_type);
				} else {
					EmitIdCell(vec, i, data.sample_ids[cells[i].sample], data.sample_id_type);
				}
			}
			break;
		case RarefyColumn::FEATURE_ID:
			for (idx_t i = 0; i < n; ++i) {
				EmitIdCell(vec, i, data.feature_ids[cells[i].feature], data.feature_id_type);
			}
			break;
		case RarefyColumn::VALUE: {
			auto out = FlatVector::GetDataMutable<double>(vec);
			for (idx_t i = 0; i < n; ++i) {
				out[i] = cells[i].count;
			}
			break;
		}
		case RarefyColumn::SAMPLE_INDEX: {
			auto out = FlatVector::GetDataMutable<int32_t>(vec);
			for (idx_t i = 0; i < n; ++i) {
				out[i] = static_cast<int32_t>(cells[i].sample);
			}
			break;
		}
		case RarefyColumn::FEATURE_INDEX: {
			auto out = FlatVector::GetDataMutable<int32_t>(vec);
			for (idx_t i = 0; i < n; ++i) {
				out[i] = static_cast<int32_t>(cells[i].feature);
			}
			break;
		}
		case RarefyColumn::NONE:
			break;
		}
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
	AddNamedParameter(fn, "include_index", LogicalType::BOOLEAN);
	fn.projection_pushdown = true;
	loader.RegisterFunction(fn);
}

} // namespace duckdb
