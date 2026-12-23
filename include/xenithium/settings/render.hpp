// Changed by khr0za.
// Xenithium · what is generated from the catalog: the server's --help, the snapshot that records every default, range
// and visibility in review (tests/data/settings_catalog.json).
#pragma once

#include <span>
#include <string>

namespace xenithium::settings {

// blueshift-server --help: per group, each flag with its value, default and the first sentence of its description;
// `all` adds the hidden settings' flags.
[[nodiscard]] std::string help_text(bool all);

struct Profile;

// One JSON line per setting (key, flag, kind, default, bounds, needs, delivery, hidden, former keys ...) in catalog
// order, then per arch profile the keys it reads: a changed default, a newly hidden setting or a key an arch starts or
// stops reading is a one-line diff of the snapshot file.
[[nodiscard]] std::string snapshot_json(std::span<const Profile> profiles);

}  // namespace xenithium::settings
