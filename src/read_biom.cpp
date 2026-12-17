#include "read_biom.hpp"
#include "BIOMReader.hpp"
#include "biom_formats.hpp"
#include "zip_utils.hpp"
#include "remote_file_helper.hpp"
#include "table_function_common.hpp"
#include "duckdb.h"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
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

std::string ReadLocalFile(const std::string &path, const std::string &local_path, std::streamsize limit = -1) {
	std::ifstream in(local_path, std::ios::binary);
	if (!in) {
		throw IOException("read_biom: cannot open '%s'", path);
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
miint::BIOMTable ReadHdf5(const std::string &path, Read read) {
	miint::Hdf5FailureRecorder hdf5_failure;
	try {
		return read();
	} catch (const std::bad_alloc &) {
		throw;
	} catch (const IOException &) {
		throw;
	} catch (const std::exception &e) {
		throw IOException("read_biom: cannot read '%s': %s", path, hdf5_failure.Explain(e.what()));
	}
}

miint::BIOMTable ParseJson(const std::string &path, const std::string &text) {
	try {
		return miint::ParseBIOMJson(text);
	} catch (const std::invalid_argument &e) {
		throw IOException("read_biom: cannot read '%s': %s", path, e.what());
	}
}

// A QIIME 2 artifact: <uuid>/data/feature-table.biom, HDF5 (BIOMV210) or JSON (BIOMV100)
miint::BIOMTable ReadQza(const std::string &path, const std::string &local_path) {
	std::string member;
	try {
		member = miint::ExtractFromZip(ReadLocalFile(path, local_path), "/data/feature-table.biom");
	} catch (const miint::ZipMemberNotFound &) {
		throw IOException("read_biom: '%s' is a zip archive without a data/feature-table.biom", path);
	} catch (const std::bad_alloc &) {
		throw;
	} catch (const std::exception &e) {
		// a damaged archive: truncated, a bad checksum, a member size past what can be held
		throw IOException("read_biom: cannot read '%s': %s", path, e.what());
	}
	const auto not_biom = [&]() {
		return IOException("read_biom: '%s' holds a data/feature-table.biom that is not BIOM", path);
	};
	switch (miint::SniffBIOMContainer(member.substr(0, 64))) {
	case miint::BIOMContainer::HDF5:
		return ReadHdf5(path, [&]() {
			try {
				return miint::BIOMReader::ReadImage(member);
			} catch (const std::invalid_argument &) {
				throw not_biom();
			}
		});
	case miint::BIOMContainer::JSON:
		return ParseJson(path, member);
	default:
		throw not_biom();
	}
}

} // namespace

miint::BIOMTable ReadBIOMTableFunction::ReadBIOMFile(const std::string &path, const std::string &local_path) {
	// 64 bytes: room for a byte-order mark and whitespace before a JSON table's '{'
	switch (miint::SniffBIOMContainer(ReadLocalFile(path, local_path, 64))) {
	case miint::BIOMContainer::JSON:
		return ParseJson(path, ReadLocalFile(path, local_path));
	case miint::BIOMContainer::ZIP:
		return ReadQza(path, local_path);
	default:
		// HDF5, or a file HDF5 decides about: its signature may follow a user block
		return ReadHdf5(path, [&]() {
			if (!miint::BIOMReader::IsBIOM(local_path)) {
				throw IOException("File is not a BIOM file: " + path);
			}
			return miint::BIOMReader(local_path).read();
		});
	}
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

	auto data = duckdb::make_uniq<Data>(biom_paths, include_filepath);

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

	return duckdb::make_uniq<GlobalState>(data.biom_paths, std::move(resolved));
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

	for (size_t i = 0; i < bind_data.fields.size(); i++) {
		auto &result_vector = output.data[i];
		auto &field = bind_data.fields[i];
		SetResultVector(result_vector, field, local_state.table, local_state.current_row, n_rows);
	}

	if (bind_data.include_filepath) {
		auto &result_vector = output.data[bind_data.fields.size()];
		SetResultVectorFilepath(result_vector, local_state.path, n_rows);
	}

	output.SetChildCardinality(n_rows);
	local_state.current_row += n_rows;
}

TableFunction ReadBIOMTableFunction::GetFunction() {
	auto tf = TableFunction("read_biom", {LogicalType::ANY}, Execute, Bind, InitGlobal);
	AddNamedParameter(tf, "include_filepath", LogicalType::BOOLEAN);
	tf.init_local = InitLocal;
	return tf;
}

void ReadBIOMTableFunction::Register(ExtensionLoader &loader) {
	loader.RegisterFunction(GetFunction());
}
}; // namespace duckdb
