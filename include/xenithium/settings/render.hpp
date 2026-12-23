// Changed by khr0za.
// Xenithium · what is generated from the catalog: the server's --help, the snapshot that records every default, range
// and visibility in review (tests/data/settings_catalog.json), the settings' part of the KV store's layout.
#pragma once

#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "xenithium/settings/catalog.hpp"

namespace xenithium::settings {

// blueshift-server --help: per group, each flag with its value, default and the first sentence of its description;
// `all` adds the hidden settings' flags.
[[nodiscard]] std::string help_text(bool all);

struct Profile;

// One JSON line per setting (key, flag, kind, default, bounds, needs, delivery, hidden, former keys ...) in catalog
// order, then per arch profile the keys it reads: a changed default, a newly hidden setting or a key an arch starts or
// stops reading is a one-line diff of the snapshot file.
[[nodiscard]] std::string snapshot_json(std::span<const Profile> profiles);

// The settings whose default differs from the one in `old_snapshot` (an earlier snapshot_json) although a stored cache
// depends on them and core::kKvStoreVersion is still the same: a server at the new default would read the caches of the old
// one (store_layout has no line for a default). `blueshift-settings snapshot --write` refuses until the version is raised.
[[nodiscard]] std::vector<std::string> stored_default_changes(std::string_view old_snapshot);

// The settings' part of the KV store's layout (core::BatchConfig::kv_store_layout, docs/kv-store.md): one "KEY=value"
// line per setting that is not at its default, in catalog order. A stored cache is only read by a server with the same text.
// The rule: a setting is IN unless it is sure that it cannot change a stored KV or state byte. Out are the keys of
// kNoStoredBytes (render.cpp), as long as the catalog marks them Output::same, and what the server does not read
// (Delivery::front_end). So a setting is in until somebody puts it on that list. A setting at its default has no line (a
// path to a file always has one): an engine with a new setting keeps the caches of the engine before it. A new setting's
// default must therefore do what the engine did before; if it does not, or if a default changes, raise
// core::kKvStoreVersion. A value under a secret's name is there as its hash.
// `values`: values_of(options). `content_id`: what identifies the content behind a path setting's value (the checkpoint,
// a drafter, an adapter) in place of the path, so a moved folder keeps its cache and a changed one does not.
[[nodiscard]] std::string store_layout(const Values &values, const std::function<std::string(const std::string &path)> &content_id);

}  // namespace xenithium::settings
