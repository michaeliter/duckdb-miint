#include "read_biom.hpp"
#include "BIOMReader.hpp"
#include "biom_formats.hpp"
#include "zip_utils.hpp"
#include "remote_file_helper.hpp"
#include "table_function_common.hpp"
#include <tuple>
#include "duckdb.h"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "duckdb/common/string_util.hpp"
#include "duckdb/common/types.hpp"
#include "duckdb/common/vector_size.hpp"
#include "duckdb/common/vector/constant_vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/common/vector/string_vector.hpp"
#include "miint_named_parameter.hpp"

#include <algorithm>
#include <fstream>

namespace duckdb {

namespace {

std::string ReadLocalFile(const char *fn, const std::string &path, const std::string &local_path,
                          std::streamsize limit = -1) {
	std::ifstream in(local_path, std::ios::binary);
	if (!in) {
		throw IOException("%s: cannot open '%s'", fn, path);
	}
	if (limit < 0) {
		in.seekg(0, std::ios::end);
		limit = in.tellg();
		in.seekg(0, std::ios::beg);
	}
	std::string bytes(static_cast<size_t>(std::max<std::streamsize>(limit, 0)), '\0');
	in.read(&bytes[0], static_cast<std::streamsize>(bytes.size()));
	bytes.resize(static_cast<size_t>(in.gcount()));
	return bytes;
}

// The HDF5 BIOM in a file or in memory; the recorder holds the HDF5 mutex, and a reader's destructor closes
// HDF5 handles, so the reading happens inside the recorder's scope
template <class Read>
auto ReadHdf5(const char *fn, const std::string &path, Read read) -> decltype(read()) {
	miint::Hdf5FailureRecorder hdf5_failure;
	try {
		return read();
	} catch (const std::bad_alloc &) {
		throw;
	} catch (const IOException &) {
		throw;
	} catch (const std::exception &e) {
		throw IOException("%s: cannot read '%s': %s", fn, path, hdf5_failure.Explain(e.what()));
	}
}

template <class Parse>
auto ReadJson(const char *fn, const std::string &path, Parse parse) -> decltype(parse()) {
	try {
		return parse();
	} catch (const std::invalid_argument &e) {
		throw IOException("%s: cannot read '%s': %s", fn, path, e.what());
	}
}

// What `fn` reads from the BIOM table in `local_path` (named `path` in errors): `from_file(local_path)` for a
// BIOM 2.x HDF5 file, `from_image(bytes)` for one held in a QIIME 2 artifact (<uuid>/data/feature-table.biom,
// HDF5 BIOMV210 or JSON BIOMV100), and `from_json(text)` for BIOM 1.0 JSON, in a file or an artifact
template <class FromFile, class FromImage, class FromJson>
auto ReadAnyBIOM(const char *fn, const std::string &path, const std::string &local_path, FromFile from_file,
                 FromImage from_image, FromJson from_json) -> decltype(from_file(local_path)) {
	// 64 bytes: room for a byte-order mark and whitespace before a JSON table's '{'
	switch (miint::SniffBIOMContainer(ReadLocalFile(fn, path, local_path, 64))) {
	case miint::BIOMContainer::JSON: {
		const std::string text = ReadLocalFile(fn, path, local_path);
		return ReadJson(fn, path, [&]() { return from_json(text); });
	}
	case miint::BIOMContainer::ZIP: {
		std::string member;
		try {
			member = miint::ExtractFromZip(ReadLocalFile(fn, path, local_path), "/data/feature-table.biom");
		} catch (const miint::ZipMemberNotFound &) {
			throw IOException("%s: '%s' is a zip archive without a data/feature-table.biom", fn, path);
		} catch (const std::bad_alloc &) {
			throw;
		} catch (const std::exception &e) {
			// a damaged archive: truncated, a bad checksum, a member size past what can be held
			throw IOException("%s: cannot read '%s': %s", fn, path, e.what());
		}
		const auto not_biom = [&]() {
			return IOException("%s: '%s' holds a data/feature-table.biom that is not BIOM", fn, path);
		};
		switch (miint::SniffBIOMContainer(member.substr(0, 64))) {
		case miint::BIOMContainer::HDF5:
			return ReadHdf5(fn, path, [&]() {
				try {
					return from_image(member);
				} catch (const std::invalid_argument &) {
					throw not_biom();
				}
			});
		case miint::BIOMContainer::JSON:
			return ReadJson(fn, path, [&]() { return from_json(member); });
		default:
			throw not_biom();
		}
	}
	default:
		// HDF5, or a file HDF5 decides about: its signature may follow a user block
		return ReadHdf5(fn, path, [&]() {
			if (!miint::BIOMReader::IsBIOM(local_path)) {
				throw IOException("File is not a BIOM file: " + path);
			}
			return from_file(local_path);
		});
	}
}

} // namespace

miint::BIOMTable ReadBIOMTableFunction::ReadBIOMFile(const std::string &path, const std::string &local_path) {
	return ReadAnyBIOM(
	    "read_biom", path, local_path, [](const std::string &file) { return miint::BIOMReader(file).read(); },
	    [](const std::string &bytes) { return miint::BIOMReader::ReadImage(bytes); },
	    [](const std::string &text) { return miint::ParseBIOMJson(text); });
}

unique_ptr<FunctionData> ReadBIOMTableFunction::Bind(ClientContext &context, TableFunctionBindInput &input,
                                                     vector<LogicalType> &return_types, vector<Identifier> &names) {
	FileSystem &fs = FileSystem::GetFileSystem(context);

	std::vector<std::string> biom_paths;

	if (input.inputs[0].IsNull()) {
		throw InvalidInputException("read_biom: first argument cannot be NULL");
	}
	// Handle VARCHAR (single path, potentially a glob) or VARCHAR[] (array of literal paths)
	if (input.inputs[0].type().id() == LogicalTypeId::VARCHAR) {
		// Single string - could be a glob pattern
		biom_paths = ExpandGlobPattern(fs, context, input.inputs[0].ToString());
	} else if (input.inputs[0].type().id() == LogicalTypeId::LIST) {
		biom_paths = ExpandPathList(fs, input.inputs[0], "read_biom");
	} else {
		throw InvalidInputException("read_biom: first argument must be VARCHAR or VARCHAR[]");
	}

	// A local file must exist; what is in it is checked when it is read (LocalState::GetNextFile)
	for (const auto &path : biom_paths) {
		if (!miint::RemoteFileHelper::IsRemotePath(path) && !fs.FileExists(path)) {
			throw IOException("File not found: " + path);
		}
	}

	bool include_filepath = ParseIncludeFilepathParameter(input.named_parameters);
	bool include_index = false;
	for (const auto &kv : input.named_parameters) {
		if (StringUtil::Lower(kv.first.GetIdentifierName()) == "include_index") {
			if (kv.second.IsNull()) {
				throw BinderException("read_biom: include_index cannot be NULL");
			}
			include_index = kv.second.GetValue<bool>();
		}
	}

	auto data = duckdb::make_uniq<Data>(biom_paths, include_filepath, include_index);

	for (auto &name : data->names) {
		names.emplace_back(name);
	}
	for (auto &type : data->types) {
		return_types.emplace_back(type);
	}
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> ReadBIOMTableFunction::InitGlobal(ClientContext &context,
                                                                       TableFunctionInitInput &input) {
	auto &data = input.bind_data->Cast<Data>();
	auto &fs = FileSystem::GetFileSystem(context);

	// Resolve remote paths to local temp files
	auto resolved = miint::RemoteFileHelper::ResolveAllToLocal(fs, context, data.biom_paths);

	auto gstate = duckdb::make_uniq<GlobalState>(data.biom_paths, std::move(resolved));
	for (const auto &index : input.column_indexes) {
		gstate->column_ids.push_back(index.GetPrimaryIndex());
	}
	return std::move(gstate);
}

unique_ptr<LocalTableFunctionState> ReadBIOMTableFunction::InitLocal(ExecutionContext &context,
                                                                     TableFunctionInitInput &input,
                                                                     GlobalTableFunctionState *global_state) {
	auto local_state = make_uniq<LocalState>();
	auto &gstate = global_state->Cast<GlobalState>();

	// Each thread grabs its first file
	local_state->GetNextFile(gstate);

	return local_state;
}

void ReadBIOMTableFunction::SetResultVector(Vector &result_vector, const miint::BIOMTableField &field,
                                            const miint::BIOMTable &record, size_t current_row, size_t n_rows) {
	switch (field) {
	case miint::BIOMTableField::SAMPLE_ID:
	case miint::BIOMTableField::FEATURE_ID:
		SetResultVectorString(result_vector, field, record, current_row, n_rows);
		break;
	case miint::BIOMTableField::VALUE:
		SetResultVectorDouble(result_vector, field, record, current_row, n_rows);
		break;
	default:
		throw NotImplementedException("field not supported");
	}
}

void ReadBIOMTableFunction::SetResultVectorString(Vector &result_vector, const miint::BIOMTableField &field,
                                                  const miint::BIOMTable &record, size_t current_row, size_t n_rows) {
	auto result_data = FlatVector::GetDataMutable<string_t>(result_vector);

	const auto &indices =
	    (field == miint::BIOMTableField::SAMPLE_ID) ? record.COOSampleIndices() : record.COOFeatureIndices();
	const auto &ordered_ids = (field == miint::BIOMTableField::SAMPLE_ID) ? record.SampleIDs() : record.FeatureIDs();

	for (size_t i = 0; i < n_rows; i++) {
		auto index = indices[current_row + i];
		result_data[i] = StringVector::AddString(result_vector, ordered_ids[index]);
	}
}

void ReadBIOMTableFunction::SetResultVectorDouble(Vector &result_vector, const miint::BIOMTableField &field,
                                                  const miint::BIOMTable &record, size_t current_row, size_t n_rows) {
	auto result_data = FlatVector::GetDataMutable<double>(result_vector);
	auto &data = record.COOValues();

	for (size_t i = 0; i < n_rows; i++) {
		result_data[i] = data[current_row + i];
	}
}

void ReadBIOMTableFunction::SetResultVectorIndex(Vector &result_vector, const std::vector<size_t> &indices,
                                                 size_t current_row, size_t n_rows) {
	auto result_data = FlatVector::GetDataMutable<int32_t>(result_vector);
	for (size_t i = 0; i < n_rows; i++) {
		result_data[i] = static_cast<int32_t>(indices[current_row + i]);
	}
}

void ReadBIOMTableFunction::SetResultVectorFilepath(Vector &result_vector, const std::string &filepath,
                                                    size_t num_records) {
	result_vector.SetVectorType(VectorType::CONSTANT_VECTOR);
	auto result_data = ConstantVector::GetData<string_t>(result_vector);
	*result_data = StringVector::AddString(result_vector, filepath);
}

void ReadBIOMTableFunction::Execute(ClientContext &context, TableFunctionInput &data_p, DataChunk &output) {
	auto &bind_data = data_p.bind_data->Cast<Data>();
	auto &global_state = data_p.global_state->Cast<GlobalState>();
	auto &local_state = data_p.local_state->Cast<LocalState>();

	// Check if we need to load the next file
	while (local_state.current_row >= local_state.total_rows) {
		// Current file is exhausted, try to get next file
		bool got_file = local_state.GetNextFile(global_state);
		if (!got_file) {
			// No more files to process
			output.SetChildCardinality(0);
			return;
		}
		// GetNextFile resets current_row to 0 and loads new table
	}

	// Calculate how many rows we can emit in this chunk
	size_t n_rows =
	    std::min(local_state.current_row + STANDARD_VECTOR_SIZE, local_state.total_rows) - local_state.current_row;

	// Bound columns: the fields, then sample_index and feature_index, then filepath. Only the columns the query
	// reads are filled (count(*) asks for the first, as there are no virtual columns).
	const idx_t n_fields = bind_data.fields.size();
	const idx_t index_end = n_fields + (bind_data.include_index ? 2 : 0);
	const auto &table = local_state.table;
	for (idx_t c = 0; c < global_state.column_ids.size(); c++) {
		const idx_t id = global_state.column_ids[c];
		auto &result_vector = output.data[c];
		if (id < n_fields) {
			SetResultVector(result_vector, bind_data.fields[id], table, local_state.current_row, n_rows);
		} else if (id < index_end) {
			const auto &indices = id == n_fields ? table.COOSampleIndices() : table.COOFeatureIndices();
			SetResultVectorIndex(result_vector, indices, local_state.current_row, n_rows);
		} else if (bind_data.include_filepath && id == index_end) {
			SetResultVectorFilepath(result_vector, local_state.path, n_rows);
		}
	}

	output.SetChildCardinality(n_rows);
	local_state.current_row += n_rows;
}

TableFunction ReadBIOMTableFunction::GetFunction() {
	auto tf = TableFunction("read_biom", {LogicalType::ANY}, Execute, Bind, InitGlobal);
	tf.projection_pushdown = true;
	AddNamedParameter(tf, "include_filepath", LogicalType::BOOLEAN);
	AddNamedParameter(tf, "include_index", LogicalType::BOOLEAN);
	tf.init_local = InitLocal;
	return tf;
}

namespace {

// read_biom_ids(path): every id of one BIOM table in its file's order, both axes, empty ones included --
// what read_biom's include_index positions refer to
struct BIOMIdsData : public TableFunctionData {
	std::string path;
};

struct BIOMIdsState : public GlobalTableFunctionState {
	std::vector<std::string> sample_ids;
	std::vector<std::string> feature_ids;
	size_t cursor = 0; // over samples, then features
};

unique_ptr<FunctionData> BIOMIdsBind(ClientContext &context, TableFunctionBindInput &input,
                                     vector<LogicalType> &return_types, vector<Identifier> &names) {
	if (input.inputs[0].IsNull()) {
		throw InvalidInputException("read_biom_ids: path cannot be NULL");
	}
	auto data = make_uniq<BIOMIdsData>();
	data->path = input.inputs[0].ToString();
	auto &fs = FileSystem::GetFileSystem(context);
	if (!miint::RemoteFileHelper::IsRemotePath(data->path) && !fs.FileExists(data->path)) {
		throw IOException("File not found: " + data->path);
	}
	names.emplace_back("axis");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("position");
	return_types.emplace_back(LogicalType::INTEGER);
	names.emplace_back("id");
	return_types.emplace_back(LogicalType::VARCHAR);
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> BIOMIdsInit(ClientContext &context, TableFunctionInitInput &input) {
	auto &data = input.bind_data->Cast<BIOMIdsData>();
	auto &fs = FileSystem::GetFileSystem(context);
	auto resolved = miint::RemoteFileHelper::ResolveAllToLocal(fs, context, {data.path});
	using Ids = std::pair<std::vector<std::string>, std::vector<std::string>>;
	const auto ids_of = [](const miint::BIOMTable &table) { return Ids(table.SampleIDs(), table.FeatureIDs()); };
	auto state = make_uniq<BIOMIdsState>();
	std::tie(state->sample_ids, state->feature_ids) = ReadAnyBIOM(
	    "read_biom_ids", data.path, resolved.Files()[0].local_path,
	    // HDF5: the id datasets alone, not the matrix
	    [](const std::string &file) { return miint::BIOMReader(file).ReadIds(); },
	    [&](const std::string &bytes) { return ids_of(miint::BIOMReader::ReadImage(bytes)); },
	    [&](const std::string &text) { return ids_of(miint::ParseBIOMJson(text)); });
	return std::move(state);
}

void BIOMIdsExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<BIOMIdsState>();
	const size_t n_samples = state.sample_ids.size();
	const size_t total = n_samples + state.feature_ids.size();
	const size_t n = std::min<size_t>(STANDARD_VECTOR_SIZE, total - state.cursor);
	auto axis = FlatVector::GetDataMutable<string_t>(output.data[0]);
	auto position = FlatVector::GetDataMutable<int32_t>(output.data[1]);
	auto id = FlatVector::GetDataMutable<string_t>(output.data[2]);
	for (size_t i = 0; i < n; ++i) {
		const size_t k = state.cursor + i;
		const bool sample = k < n_samples;
		axis[i] = string_t(sample ? "sample" : "observation");
		position[i] = static_cast<int32_t>(sample ? k : k - n_samples);
		id[i] =
		    StringVector::AddString(output.data[2], sample ? state.sample_ids[k] : state.feature_ids[k - n_samples]);
	}
	state.cursor += n;
	output.SetChildCardinality(n);
}

// read_biom_metadata(path, axis := 'observation'): an axis's per-id metadata, a row per id and key
struct BIOMMetadataData : public TableFunctionData {
	std::string path;
	bool observation = true;
};

struct BIOMMetadataState : public GlobalTableFunctionState {
	miint::BIOMMetadata metadata;
	size_t cursor = 0;
};

unique_ptr<FunctionData> BIOMMetadataBind(ClientContext &context, TableFunctionBindInput &input,
                                          vector<LogicalType> &return_types, vector<Identifier> &names) {
	if (input.inputs[0].IsNull()) {
		throw InvalidInputException("read_biom_metadata: path cannot be NULL");
	}
	auto data = make_uniq<BIOMMetadataData>();
	data->path = input.inputs[0].ToString();
	for (const auto &kv : input.named_parameters) {
		if (StringUtil::Lower(kv.first.GetIdentifierName()) != "axis") {
			continue;
		}
		const std::string axis = kv.second.IsNull() ? "" : StringUtil::Lower(kv.second.ToString());
		if (axis != "observation" && axis != "sample") {
			throw BinderException("read_biom_metadata: axis must be 'observation' or 'sample', not %s",
			                      kv.second.IsNull() ? "NULL" : "'" + kv.second.ToString() + "'");
		}
		data->observation = axis == "observation";
	}
	auto &fs = FileSystem::GetFileSystem(context);
	if (!miint::RemoteFileHelper::IsRemotePath(data->path) && !fs.FileExists(data->path)) {
		throw IOException("File not found: " + data->path);
	}
	names.emplace_back("position");
	return_types.emplace_back(LogicalType::INTEGER);
	names.emplace_back("id");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("key");
	return_types.emplace_back(LogicalType::VARCHAR);
	names.emplace_back("value");
	return_types.emplace_back(LogicalType::LIST(LogicalType::VARCHAR));
	return std::move(data);
}

unique_ptr<GlobalTableFunctionState> BIOMMetadataInit(ClientContext &context, TableFunctionInitInput &input) {
	auto &data = input.bind_data->Cast<BIOMMetadataData>();
	auto &fs = FileSystem::GetFileSystem(context);
	auto resolved = miint::RemoteFileHelper::ResolveAllToLocal(fs, context, {data.path});
	const bool observation = data.observation;
	auto state = make_uniq<BIOMMetadataState>();
	state->metadata = ReadAnyBIOM(
	    "read_biom_metadata", data.path, resolved.Files()[0].local_path,
	    [&](const std::string &file) { return miint::BIOMReader(file).ReadMetadata(observation); },
	    [&](const std::string &bytes) { return miint::BIOMReader::ReadImageMetadata(bytes, observation); },
	    [&](const std::string &text) { return miint::ParseBIOMJsonMetadata(text, observation); });
	return std::move(state);
}

void BIOMMetadataExecute(ClientContext &, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<BIOMMetadataState>();
	const auto &entries = state.metadata.entries;
	const size_t n = std::min<size_t>(STANDARD_VECTOR_SIZE, entries.size() - state.cursor);
	for (size_t i = 0; i < n; ++i) {
		const auto &e = entries[state.cursor + i];
		output.SetValue(0, i, Value::INTEGER(static_cast<int32_t>(e.position)));
		output.SetValue(1, i, Value(state.metadata.ids[e.position]));
		output.SetValue(2, i, Value(e.key));
		if (e.is_null) {
			output.SetValue(3, i, Value(LogicalType::LIST(LogicalType::VARCHAR)));
		} else {
			vector<Value> items;
			items.reserve(e.value.size());
			for (const auto &item : e.value) {
				items.emplace_back(item);
			}
			output.SetValue(3, i, Value::LIST(LogicalType::VARCHAR, std::move(items)));
		}
	}
	state.cursor += n;
	output.SetChildCardinality(n);
}

} // namespace

void ReadBIOMTableFunction::Register(ExtensionLoader &loader) {
	loader.RegisterFunction(GetFunction());
	loader.RegisterFunction(
	    TableFunction("read_biom_ids", {LogicalType::VARCHAR}, BIOMIdsExecute, BIOMIdsBind, BIOMIdsInit));
	TableFunction metadata("read_biom_metadata", {LogicalType::VARCHAR}, BIOMMetadataExecute, BIOMMetadataBind,
	                       BIOMMetadataInit);
	AddNamedParameter(metadata, "axis", LogicalType::VARCHAR);
	loader.RegisterFunction(metadata);
}
}; // namespace duckdb
