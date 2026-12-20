#include "../src/arch/deepseek4/serve_batch.hpp"

namespace d = xenithium::arch::deepseek4;
namespace serve = xenithium::serve;

namespace {

void require(bool ok) {
  if (!ok) throw std::runtime_error("deepseek4 serving contract");
}

struct Fake {
  int vocab = 128;
  int slots() const { return 16; }
  int capacity() const { return 65536; }
  const Fake &config() const { return *this; }
  std::array<int, 16> state{};
  int largest = 0;
  std::vector<int32_t> out;

  void begin_sequence(int slot) { state.at(slot) = 0; }
  void step_slots(const int *ids, const int32_t *tokens, int n) {
    out.clear();
    largest = std::max(largest, n);
    for (int r = 0; r < n; ++r) {
      auto &v = state.at(ids[r]);
      v = (v + tokens[r]) % vocab;
      out.push_back(v);
    }
  }
  void step(const int32_t *, int, int) { throw std::runtime_error("single slot decode"); }
  void prompt(const int32_t *tokens, int n, bool all, const std::function<void(int, int)> &each, int slot) {
    for (int i = 0; i < n; i += d::kPromptRows) {
      const int rows = std::min(n - i, d::kPromptRows);
      out.clear();
      for (int j = 0; j < rows; ++j) {
        state[slot] = (state[slot] + tokens[i + j]) % vocab;
        if (all || i + j == n - 1) out.push_back(state[slot]);
      }
      if (all) each(i, rows);
    }
  }
  std::vector<int32_t> tokens(int n) const { return {out.begin(), out.begin() + n}; }
  void logits(int n, std::vector<float> &y) const {
    y.assign(n * vocab, 0);
    for (int i = 0; i < n; ++i) y[i * vocab + out[i] % vocab] = 1;
  }
};

}  // namespace

int main() {
  serve::Options o;
  o.slots = 16;
  require(d::batch_settings(o).slots == 16);
  o.slots = 17;
  try {
    d::batch_settings(o);
    return 1;
  } catch (const serve::OptionError &) {
  }
  Fake f;
  d::BatchAdapter<Fake> m(f, 512);
  require(m.max_rows() == 16 && m.seg_rows_max() == 1 && m.capacity() == 65536);
  std::vector<int32_t> prompt(131, 1);
  int seen = 0;
  m.begin(15);
  m.prefill_rows(15, prompt.data(), 131, -1, [&](int i, int n, const float *v) {
    require(i == seen);
    for (int j = 0; j < n; ++j) require(v[j * f.vocab + (i + j + 1) % f.vocab] == 1);
    seen += n;
  });
  std::vector<float> logits;
  m.prefill_logits(logits);
  require(seen == 131 && m.prefill_pick() == 3 && logits.size() == 128 && logits[3] == 1);
  m.begin(4);
  m.prefill(4, prompt.data(), 12, -1);
  require(m.prefill_pick() == 12);
  const int32_t x[] = {2, 3, 5};
  int32_t y[3];
  m.step({4, 15, 0}, x);
  m.picks(3, y);
  require(y[0] == 14 && y[1] == 6 && y[2] == 5);
  m.begin(15);
  m.step({15, 4}, x);
  m.logits(2, logits);
  require(logits.size() == 256 && logits[2] == 1 && logits[128 + 17] == 1);

  namespace core = xenithium::core;
  core::BatchEngine engine(m, {});
  core::WarmRequest request;
  request.prompt = {3, 2, 1};
  request.params.temperature = 0;
  request.params.ignore_eos = true;
  request.params.max_tokens = 40;
  std::vector<core::WarmRequest> wave(16, request);
  engine.warm_up({wave, {request}});
  require(f.largest == 16 && m.kv_free_tokens() == m.kv_pool_tokens());
}
