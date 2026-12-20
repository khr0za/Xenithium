// Optional CPU reference. The graph uses llama.cpp's operators with the input
// and output shapes from models/glm-dsa.cpp and llama-graph.cpp (115deee8).
#pragma once

#include <cstring>
#include <stdexcept>

#include <ggml-cpu.h>
#include <ggml.h>

namespace glm_dsa_test {

struct Graph {
  ggml_context *ctx;

  Graph() {
    ggml_cpu_init();
    ctx = ggml_init({32u << 20, nullptr, false});
    if (!ctx) throw std::runtime_error("ggml_init failed");
  }
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;
  ~Graph() { ggml_free(ctx); }

  ggml_tensor *input(const float *data, int n, int rows = 1, int planes = 1) const {
    auto *t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, rows, planes);
    std::memcpy(t->data, data, ggml_nbytes(t));
    return t;
  }

  void run(ggml_tensor *output) const {
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS)
      throw std::runtime_error("ggml CPU graph failed");
  }
};

}  // namespace glm_dsa_test
