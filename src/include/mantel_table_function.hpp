#pragma once

#include "duckdb/main/extension/extension_loader.hpp"

namespace duckdb {

// mantel(x, y, ...): the Mantel test of two condensed distance relations. Needs
// no UniFrac, so it is registered unconditionally.
void RegisterMantel(ExtensionLoader &loader);

} // namespace duckdb
