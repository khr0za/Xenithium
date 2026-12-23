// Changed by khr0za.
// Xenithium · qwen38 int8-v4 V centring (ModelOptions::kv_v_mean): the QSA layers' V means from a calibration prompt.
//
// The int4 V codes of int8-v4 cover each 32-dim block's spread; a kv head's V rows share a large common offset (a fixed
// mean row), which takes up that grid. kernels::QsaWeights::v_mean moves it out: the writer stores v - mean, every
// attention finish adds the mean back (the softmax weights sum to 1). The means are a property of the model, not of a
// request: taken once from a fixed prompt before any request runs, the same for every slot and snapshot.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "model_internal.hpp"
#include "xenithium/util/sha256.hpp"

namespace xenithium::arch::qwen38 {

namespace k = xenithium::kernels;

namespace {

// The graph switches of a calibration: off while it runs, as before afterwards (an exception too).
class GraphsOff {
 public:
  GraphsOff(Model &m, bool step_graphs, bool prompt_graphs) : m_(m), step_(step_graphs), prompt_(prompt_graphs) {
    m_.set_graphs(false);
    m_.set_prefill_graphs(false);
  }
  ~GraphsOff() {
    m_.set_graphs(step_);
    m_.set_prefill_graphs(prompt_);
  }
  GraphsOff(const GraphsOff &) = delete;
  GraphsOff &operator=(const GraphsOff &) = delete;

 private:
  Model &m_;
  bool step_, prompt_;
};

}  // namespace

float *Model::v_calib_sum(int c, int layer) const {
  if (!v_calibrating_) return nullptr;
  const Card &K = *cards_[static_cast<size_t>(c)];
  const size_t row = static_cast<size_t>(qsa_ord_[static_cast<size_t>(layer)]) * static_cast<size_t>(qs_.shape_of(c).hkv());
  return K.v_sum + row * k::kQsaDim;
}

int Model::calibrate_v_means(std::span<const int32_t> tokens) {
  if (!opt_.kv_v_mean) throw std::logic_error("qwen38 model: calibrate_v_means needs ModelOptions::kv_v_mean (the int8-v4 V centring)");
  if (v_means_set_) throw std::logic_error("qwen38 model: the V means are set once (calibrate_v_means ran)");
  if (tokens.empty() || static_cast<int64_t>(tokens.size()) > cap_)
    throw std::invalid_argument("qwen38 model: calibrate_v_means takes 1.." + std::to_string(cap_) + " tokens (got " + std::to_string(tokens.size()) + ")");
  // the step graphs and the prompt-call graphs (the drafter's pass graphs hold no target layer)
  if (const int recorded = graphs_recorded() + pf_graphs_recorded(); recorded > 0)
    throw std::logic_error("qwen38 model: calibrate_v_means before any graph is recorded (" + std::to_string(recorded) + " are: they keep the uncentred kernels)");
  const size_t sum_bytes = qs_.layers.size() * static_cast<size_t>(qs_.shape_of(0).hkv()) * k::kQsaDim * sizeof(float);
  for (int c = 0; c < nc_; ++c) fab_.compute(c).memset(cards_[static_cast<size_t>(c)]->v_sum, 0, sum_bytes).wait();
  const int keep_slot = slot_;
  {
    const GraphsOff off(*this, opt_.graphs, opt_.prefill_graphs);
    use_slot(0);
    begin_sequence();
    v_calibrating_ = true;
    try {
      prefill(tokens.data(), static_cast<int>(tokens.size()));
      for (int c = 0; c < nc_; ++c) fab_.compute(c).wait_and_throw();
    } catch (...) {
      v_calibrating_ = false;
      throw;
    }
    v_calibrating_ = false;
    begin_sequence();  // slot 0 empty again: its pages back to the pool
  }
  use_slot(keep_slot);
  const int rows = static_cast<int>(tokens.size());
  set_v_means(rows);
  return rows;
}

void Model::set_v_means(int rows) {
  const size_t layers = qs_.layers.size();
  // the sums of every card: a kv head's means come from the lowest card that holds it (the pair of the heads' split
  // holds the same bits that way, whatever their sums)
  std::vector<std::vector<float>> sums(static_cast<size_t>(nc_));
  for (int c = 0; c < nc_; ++c) {
    const size_t n = layers * static_cast<size_t>(qs_.shape_of(c).hkv()) * k::kQsaDim;
    sums[static_cast<size_t>(c)].resize(n);
    fab_.compute(c).memcpy(sums[static_cast<size_t>(c)].data(), cards_[static_cast<size_t>(c)]->v_sum, n * sizeof(float)).wait();
  }
  auto sum_of = [&](int kv_head, size_t layer, int d) {
    for (int c = 0; c < nc_; ++c) {
      const k::QsaShape s = qs_.shape_of(c);
      if (kv_head >= s.kv0() && kv_head < s.kv0() + s.hkv())
        return sums[static_cast<size_t>(c)][(layer * static_cast<size_t>(s.hkv()) + static_cast<size_t>(kv_head - s.kv0())) * k::kQsaDim +
                                            static_cast<size_t>(d)];
    }
    throw std::logic_error("qwen38 model: no card holds kv head " + std::to_string(kv_head));
  };
  util::Sha256 id;
  for (int c = 0; c < nc_; ++c) {
    const k::QsaShape s = qs_.shape_of(c);
    const int hkv = s.hkv();
    std::vector<float> mean(layers * static_cast<size_t>(hkv) * k::kQsaDim);
    for (size_t li = 0; li < layers; ++li)
      for (int kh = 0; kh < hkv; ++kh)
        for (int d = 0; d < k::kQsaDim; ++d)
          mean[(li * static_cast<size_t>(hkv) + static_cast<size_t>(kh)) * k::kQsaDim + static_cast<size_t>(d)] =
              static_cast<float>(static_cast<double>(sum_of(s.kv0() + kh, li, d)) / rows);
    id.update({reinterpret_cast<const char *>(mean.data()), mean.size() * sizeof(float)});
    Card &K = *cards_[static_cast<size_t>(c)];
    fab_.compute(c).memcpy(K.v_mean, mean.data(), mean.size() * sizeof(float)).wait();
    for (size_t li = 0; li < layers; ++li)
      qs_.w[static_cast<size_t>(c)][static_cast<size_t>(qs_.layers[li])].v_mean = K.v_mean + li * static_cast<size_t>(hkv) * k::kQsaDim;
  }
  v_mean_id_ = util::hex(id.finish());
  v_means_set_ = true;
}

}  // namespace xenithium::arch::qwen38
