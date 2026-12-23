// Changed by khr0za.
// Xenithium · which file of a model folder holds its configuration.
#pragma once

#include <filesystem>
#include <string>

namespace xenithium::util {

// config.json (Hugging Face), or params.json in a folder that has only Mistral's own files.
inline std::string model_config_file(const std::string &dir) {
  const std::filesystem::path d(dir);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(d / "config.json", ec) && std::filesystem::is_regular_file(d / "params.json", ec)) return (d / "params.json").string();
  return (d / "config.json").string();
}

}  // namespace xenithium::util
