// Header-only planning for a GLM-DSA bake. The source GGUF files must outlive the plan.
#pragma once

#include "xenithium/model/gguf.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::bake::glm_dsa {

struct Planned {
  const model::GgufModel *src;
  const model::GgufTensor *t;
  bool f32;
  uint64_t bytes;
};

struct Plan {
  json::Value config;
  std::string xiq;
  std::vector<Planned> trunk;
};

Plan plan_gguf(const model::GgufModel &g, const model::GgufModel &dense, const std::string &layers);
std::string make_tokenizer(const model::GgufModel &g);
std::string trunk_header(const std::vector<const Planned *> &file);

}  // namespace xenithium::bake::glm_dsa
