#include "BIOMReader.hpp"

#include <cctype>
#include <sys/stat.h>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace miint {

// Storage for the process-wide HDF5 mutex declared in BIOMReader.hpp.
// See the header for the contract and rationale.
std::mutex g_hdf5_mutex;

static herr_t KeepInnermostHdf5Error(unsigned n, const H5E_error2_t *err, void *desc) {
	if (n == 0) {
		*static_cast<const char **>(desc) = err->desc;
	}
	return 0;
}

// The innermost entry of an HDF5 error stack, cut to the OS error when the entry quotes one (a failed open's
// "error message = '...'"); empty for an empty stack
static std::string Hdf5ErrorCause(hid_t error_stack) {
	const char *innermost = nullptr;
	H5Ewalk2(error_stack, H5E_WALK_UPWARD, KeepInnermostHdf5Error, &innermost);
	if (!innermost) {
		return {};
	}
	std::string cause = innermost;
	static const std::string os_error_tag = "error message = '";
	const auto tag = cause.find(os_error_tag);
	if (tag != std::string::npos) {
		const auto start = tag + os_error_tag.size();
		const auto end = cause.find('\'', start);
		if (end != std::string::npos) {
			cause = cause.substr(start, end - start);
		}
	}
	return cause;
}

Hdf5FailureRecorder::Hdf5FailureRecorder() : hdf5_guard(g_hdf5_mutex) {
	H5Eget_auto2(H5E_DEFAULT, &saved_func, &saved_data);
	H5Eset_auto2(H5E_DEFAULT, Record, this);
}

Hdf5FailureRecorder::~Hdf5FailureRecorder() {
	H5Eset_auto2(H5E_DEFAULT, saved_func, saved_data);
}

// HDF5 calls this as a failing call returns, with that call's error stack. HDF5 is C, so no exception may
// leave it: a cause that cannot be kept is left empty.
herr_t Hdf5FailureRecorder::Record(hid_t error_stack, void *recorder) {
	auto &self = *static_cast<Hdf5FailureRecorder *>(recorder);
	if (!self.failed) {
		self.failed = true;
		try {
			self.cause = Hdf5ErrorCause(error_stack);
		} catch (...) { // NOLINT: must not unwind through HDF5
			self.cause.clear();
		}
	}
	return 0;
}

BIOMReader::BIOMReader(const std::string &path) {
	// Check if file exists and get size
	struct stat st;
	if (stat(path.c_str(), &st) != 0) {
		const int stat_errno = errno;
		throw std::runtime_error(std::string("cannot stat the file: ") + std::strerror(stat_errno));
	}

	// Check if file is actually HDF5
	const htri_t is_hdf5 = H5Fis_hdf5(path.c_str());
	if (is_hdf5 < 0) {
		throw std::runtime_error("H5Fis_hdf5 failed");
	}
	if (is_hdf5 == 0) {
		throw std::runtime_error("not an HDF5 file");
	}

	// Open file with C API
	const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file_id < 0) {
		throw std::runtime_error("H5Fopen failed");
	}
	OpenDatasets(file_id);
}

BIOMReader::BIOMReader(hid_t file_id) {
	OpenDatasets(file_id);
}

void BIOMReader::OpenDatasets(hid_t file_id) {
	hid_t ds_indices_id = -1, ds_indptr_id = -1, ds_data_id = -1;
	hid_t ds_samp_ids_id = -1, ds_obs_ids_id = -1;

	try {
		ds_indices_id = H5Dopen2(file_id, SAMPLE_INDICES, H5P_DEFAULT);
		if (ds_indices_id < 0) {
			throw std::runtime_error("Failed to open dataset " + std::string(SAMPLE_INDICES));
		}

		ds_indptr_id = H5Dopen2(file_id, SAMPLE_INDPTR, H5P_DEFAULT);
		if (ds_indptr_id < 0) {
			throw std::runtime_error("Failed to open " + std::string(SAMPLE_INDPTR));
		}

		ds_data_id = H5Dopen2(file_id, SAMPLE_DATA, H5P_DEFAULT);
		if (ds_data_id < 0) {
			throw std::runtime_error("Failed to open " + std::string(SAMPLE_DATA));
		}

		ds_samp_ids_id = H5Dopen2(file_id, SAMPLE_IDS, H5P_DEFAULT);
		if (ds_samp_ids_id < 0) {
			throw std::runtime_error("Failed to open " + std::string(SAMPLE_IDS));
		}

		ds_obs_ids_id = H5Dopen2(file_id, OBS_IDS, H5P_DEFAULT);
		if (ds_obs_ids_id < 0) {
			throw std::runtime_error("Failed to open " + std::string(OBS_IDS));
		}

		// Store the C handles directly
		file_handle = file_id;
		ds_indices = ds_indices_id;
		ds_indptr = ds_indptr_id;
		ds_data = ds_data_id;
		ds_samp_ids = ds_samp_ids_id;
		ds_obs_ids = ds_obs_ids_id;

	} catch (const std::exception &e) {
		// Clean up any open handles
		if (ds_obs_ids_id >= 0) {
			H5Dclose(ds_obs_ids_id);
		}
		if (ds_samp_ids_id >= 0) {
			H5Dclose(ds_samp_ids_id);
		}
		if (ds_data_id >= 0) {
			H5Dclose(ds_data_id);
		}
		if (ds_indptr_id >= 0) {
			H5Dclose(ds_indptr_id);
		}
		if (ds_indices_id >= 0) {
			H5Dclose(ds_indices_id);
		}
		if (file_id >= 0) {
			H5Fclose(file_id);
		}
		throw;
	}
}

BIOMReader::~BIOMReader() {
	// Explicitly close datasets and file to ensure locks are released
	// Check if each handle is valid before attempting to close
	if (ds_indices >= 0) {
		H5Dclose(ds_indices);
	}
	if (ds_indptr >= 0) {
		H5Dclose(ds_indptr);
	}
	if (ds_data >= 0) {
		H5Dclose(ds_data);
	}
	if (ds_samp_ids >= 0) {
		H5Dclose(ds_samp_ids);
	}
	if (ds_obs_ids >= 0) {
		H5Dclose(ds_obs_ids);
	}
	if (file_handle >= 0) {
		H5Fclose(file_handle);
	}
}

BIOMTable BIOMReader::read() const {
	return BIOMTable(ds_indices, ds_indptr, ds_data, ds_obs_ids, ds_samp_ids);
}

std::pair<std::vector<std::string>, std::vector<std::string>> BIOMReader::ReadIds() const {
	return {BIOMTable::load_dataset_1D_str(ds_samp_ids), BIOMTable::load_dataset_1D_str(ds_obs_ids)};
}

// Whether an open HDF5 file's root carries BIOM's format-version, two integers, the first 2. Throws
// std::runtime_error naming the HDF5 call that failed. Looking the attribute up by name, rather than walking
// the root's attributes, leaves no other failure for a Hdf5FailureRecorder to mistake for the cause of a
// later one.
static bool HasBIOMFormatVersion(hid_t file_id) {
	const char *target = "format-version";
	bool valid = false;
	const char *failed_call = nullptr;
	htri_t has_version = H5Aexists_by_name(file_id, "/", target, H5P_DEFAULT);
	if (has_version < 0) {
		failed_call = "H5Aexists_by_name failed";
	} else if (has_version > 0) {
		hid_t attr_id = H5Aopen_by_name(file_id, "/", target, H5P_DEFAULT, H5P_DEFAULT);
		if (attr_id < 0) {
			failed_call = "H5Aopen_by_name failed";
		} else {
			hid_t space_id = H5Aget_space(attr_id);
			if (space_id < 0) {
				failed_call = "H5Aget_space failed";
			} else {
				hssize_t n_values = H5Sget_simple_extent_npoints(space_id);
				H5Sclose(space_id);
				// Read only an attribute of exactly two values: H5Aread writes all of them into `values`
				int values[2];
				valid = n_values == 2 && H5Aread(attr_id, H5T_NATIVE_INT, values) >= 0 && values[0] == 2;
			}
			H5Aclose(attr_id);
		}
	}
	if (failed_call) {
		throw std::runtime_error(failed_call);
	}
	return valid;
}

bool BIOMReader::IsBIOM(const std::string &path) {
	struct stat st;
	if (stat(path.c_str(), &st) != 0) {
		return false;
	}

	// A file HDF5 cannot open is an error, not a file that is not BIOM, so its reason reaches the user
	const htri_t is_hdf5 = H5Fis_hdf5(path.c_str());
	if (is_hdf5 < 0) {
		throw std::runtime_error("H5Fis_hdf5 failed");
	}
	if (is_hdf5 == 0) {
		return false;
	}

	const hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
	if (file_id < 0) {
		throw std::runtime_error("H5Fopen failed");
	}
	bool valid = false;
	try {
		valid = HasBIOMFormatVersion(file_id);
	} catch (...) {
		H5Fclose(file_id);
		throw;
	}
	H5Fclose(file_id);
	return valid;
}

hid_t BIOMReader::OpenImage(const std::string &bytes) {
	// The core driver serves the file from memory; H5Pset_file_image copies `bytes` into it
	const hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
	if (fapl < 0) {
		throw std::runtime_error("H5Pcreate failed");
	}
	if (H5Pset_fapl_core(fapl, 1 << 16, false) < 0 ||
	    H5Pset_file_image(fapl, const_cast<char *>(bytes.data()), bytes.size()) < 0) {
		H5Pclose(fapl);
		throw std::runtime_error("H5Pset_file_image failed");
	}
	const hid_t file_id = H5Fopen("biom-image", H5F_ACC_RDONLY, fapl);
	H5Pclose(fapl);
	if (file_id < 0) {
		throw std::runtime_error("H5Fopen failed");
	}
	bool valid = false;
	try {
		valid = HasBIOMFormatVersion(file_id);
	} catch (...) {
		H5Fclose(file_id);
		throw;
	}
	if (!valid) {
		H5Fclose(file_id);
		throw std::invalid_argument("an HDF5 file without BIOM's format-version");
	}
	return file_id;
}

BIOMTable BIOMReader::ReadImage(const std::string &bytes) {
	const BIOMReader reader(OpenImage(bytes)); // takes the file
	return reader.read();
}

BIOMMetadata BIOMReader::ReadImageMetadata(const std::string &bytes, bool observation) {
	const BIOMReader reader(OpenImage(bytes)); // takes the file
	return reader.ReadMetadata(observation);
}

namespace {

// Closes an HDF5 handle when it goes out of scope
struct Hdf5Handle {
	hid_t id;
	herr_t (*close)(hid_t);
	~Hdf5Handle() {
		if (id >= 0) {
			close(id);
		}
	}
};

// Every cell of one metadata dataset as text, row-major
std::vector<std::string> MetadataCells(hid_t ds, size_t count, const std::string &name) {
	const Hdf5Handle type {H5Dget_type(ds), H5Tclose};
	const Hdf5Handle space {H5Dget_space(ds), H5Sclose};
	if (type.id < 0 || space.id < 0) {
		throw std::runtime_error("cannot read the type of metadata '" + name + "'");
	}
	std::vector<std::string> cells(count);
	const auto failed = [&]() { return std::runtime_error("cannot read metadata '" + name + "'"); };
	switch (H5Tget_class(type.id)) {
	case H5T_STRING:
		if (H5Tis_variable_str(type.id) > 0) {
			std::vector<char *> text(count, nullptr);
			if (H5Dread(ds, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, text.data()) < 0) {
				throw failed();
			}
			for (size_t i = 0; i < count; ++i) {
				cells[i] = text[i] ? text[i] : "";
			}
			H5Dvlen_reclaim(type.id, space.id, H5P_DEFAULT, text.data());
		} else {
			const size_t size = H5Tget_size(type.id);
			std::vector<char> text(count * size);
			if (size == 0 || H5Dread(ds, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, text.data()) < 0) {
				throw failed();
			}
			for (size_t i = 0; i < count; ++i) {
				const char *cell = text.data() + i * size;
				cells[i].assign(cell, std::find(cell, cell + size, '\0'));
			}
		}
		break;
	case H5T_INTEGER:
		if (H5Tget_sign(type.id) == H5T_SGN_NONE) {
			std::vector<uint64_t> values(count);
			if (H5Dread(ds, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
				throw failed();
			}
			std::transform(values.begin(), values.end(), cells.begin(), [](uint64_t v) { return std::to_string(v); });
		} else {
			std::vector<int64_t> values(count);
			if (H5Dread(ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
				throw failed();
			}
			std::transform(values.begin(), values.end(), cells.begin(), [](int64_t v) { return std::to_string(v); });
		}
		break;
	case H5T_FLOAT:
		// a float32 as numpy prints it, not as the double it widens to
		if (H5Tget_size(type.id) <= sizeof(float)) {
			std::vector<float> values(count);
			if (H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
				throw failed();
			}
			std::transform(values.begin(), values.end(), cells.begin(), BIOMMetadataReal<float>);
		} else {
			std::vector<double> values(count);
			if (H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
				throw failed();
			}
			std::transform(values.begin(), values.end(), cells.begin(), BIOMMetadataReal<double>);
		}
		break;
	case H5T_ENUM: {
		// a member's name, lowercased: h5py writes a numpy bool as an enum of FALSE and TRUE, so a bool
		// reads "false" or "true", as in JSON
		const size_t size = H5Tget_size(type.id);
		std::vector<unsigned char> values(count * size);
		if (size == 0 || H5Dread(ds, type.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) < 0) {
			throw failed();
		}
		char member[256];
		for (size_t i = 0; i < count; ++i) {
			if (H5Tenum_nameof(type.id, values.data() + i * size, member, sizeof member) < 0) {
				throw failed();
			}
			cells[i] = member;
			std::transform(cells[i].begin(), cells[i].end(), cells[i].begin(),
			               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
		}
		break;
	}
	default:
		throw std::runtime_error("metadata '" + name + "' is neither text, numbers nor an enumeration");
	}
	return cells;
}

} // namespace

BIOMMetadata BIOMReader::ReadMetadata(bool observation) const {
	BIOMMetadata out;
	out.ids = BIOMTable::load_dataset_1D_str(observation ? ds_obs_ids : ds_samp_ids);
	const char *axis = observation ? "/observation" : "/sample";
	const std::string group_path = std::string(axis) + "/metadata";
	if (H5Lexists(file_handle, axis, H5P_DEFAULT) <= 0 ||
	    H5Lexists(file_handle, group_path.c_str(), H5P_DEFAULT) <= 0) {
		return out;
	}
	const Hdf5Handle group {H5Gopen2(file_handle, group_path.c_str(), H5P_DEFAULT), H5Gclose};
	H5G_info_t info;
	if (group.id < 0 || H5Gget_info(group.id, &info) < 0) {
		throw std::runtime_error("cannot open " + group_path);
	}
	const size_t n_ids = out.ids.size();
	for (hsize_t k = 0; k < info.nlinks; ++k) {
		const ssize_t length =
		    H5Lget_name_by_idx(group.id, ".", H5_INDEX_NAME, H5_ITER_INC, k, nullptr, 0, H5P_DEFAULT);
		if (length < 0) {
			throw std::runtime_error("cannot list " + group_path);
		}
		std::string name(static_cast<size_t>(length), '\0');
		H5Lget_name_by_idx(group.id, ".", H5_INDEX_NAME, H5_ITER_INC, k, &name[0], name.size() + 1, H5P_DEFAULT);
		const Hdf5Handle ds {H5Dopen2(group.id, name.c_str(), H5P_DEFAULT), H5Dclose};
		const Hdf5Handle space {ds.id < 0 ? -1 : H5Dget_space(ds.id), H5Sclose};
		if (space.id < 0) {
			throw std::runtime_error("cannot open metadata '" + name + "'");
		}
		const int rank = H5Sget_simple_extent_ndims(space.id);
		hsize_t dims[2] = {0, 1};
		if (rank < 1 || rank > 2 || H5Sget_simple_extent_dims(space.id, dims, nullptr) < 0 || dims[0] != n_ids) {
			throw std::runtime_error("metadata '" + name + "' is not one value or one row per id");
		}
		const size_t width = rank == 2 ? dims[1] : 1;
		const std::vector<std::string> cells = MetadataCells(ds.id, n_ids * width, name);
		std::string key = name;
		for (size_t at; (at = key.find("@@SLASH@@")) != std::string::npos;) {
			key.replace(at, 9, "/");
		}
		for (size_t i = 0; i < n_ids; ++i) {
			BIOMMetadataEntry e {i, key, false, {}};
			if (rank == 1) {
				e.value.push_back(cells[i]);
			} else {
				// a list category's row, padded with empty strings
				for (size_t j = 0; j < width; ++j) {
					if (!cells[i * width + j].empty()) {
						e.value.push_back(cells[i * width + j]);
					}
				}
				e.is_null = e.value.empty();
			}
			out.entries.push_back(std::move(e));
		}
	}
	out.Sort();
	return out;
}
} // namespace miint
