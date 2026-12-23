// Changed by khr0za.
// Xenithium · the tables of docs/server-env.md, generated from the catalog and the rules. The prose around them is
// hand-written; each table sits between two marker lines and `blueshift-settings docs --check` holds it to this.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace xenithium::settings {

struct Profile;
struct Setting;

// The tables, by the name their markers carry.
enum class DocsTable : uint8_t {
  settings,  // every flag setting and the front ends' own: key, default, flag, description
  switches,  // the environment switches the server reads itself
  trained_select,  // the trained page selection's switches
  diagnostics,  // the diagnostic switches
  refusals,  // the combinations the server refuses: rule, settings, archs, stage, condition, message
};

// The setting's description as one docs table cell (paragraphs joined by <br>, list items as bullets; `|` not yet
// escaped): its own docs text when it has one, else the brief.
[[nodiscard]] std::string docs_cell(const Setting &s);

// One table: its header, a row per entry in catalog order, and a line naming the hidden settings among them.
[[nodiscard]] std::string docs_table(DocsTable t, std::span<const Profile> profiles);

// `text` (docs/server-env.md) with every marked table replaced by the generator's; nullopt with `error` set when a
// marker is missing or unclosed.
[[nodiscard]] std::optional<std::string> docs_update(std::string_view text, std::span<const Profile> profiles, std::string &error);

}  // namespace xenithium::settings
