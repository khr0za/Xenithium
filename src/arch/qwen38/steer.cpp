#include "steer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace xenithium::arch::qwen38 {

namespace k = kernels;
using sycl::half;

namespace {

constexpr float kHalfMax = 65504.f;      // the largest finite fp16
constexpr size_t kMinUpload = 64;         // the smallest allocation, so an empty table still has an address
constexpr double kBytesPerMiB = 1048576.0;

std::vector<half> halves(const std::vector<float> &v, const std::string &name) {
  std::vector<half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    if (std::fabs(v[i]) > kHalfMax) throw std::runtime_error("qwen38 steering: tensor " + name + " holds values past fp16");
    h[i] = v[i];
  }
  return h;
}

model::Ocast load_for(const std::string &path, const Config &cfg, const k::HcShape &shape, int cards, int step_rows) {
  model::Ocast o = model::Ocast::load(path);
  auto bad = [&](const std::string &why) { throw std::invalid_argument("qwen38 steering: " + path + ": " + why); };
  if (cards != 1) bad("steering runs on one card (TP1)");
  if (step_rows > Model::Steer::kRows) bad("steering takes steps of up to " + std::to_string(Model::Steer::kRows) + " rows");
  if (o.streams != shape.streams || o.hidden != shape.hidden)
    bad("made for " + std::to_string(o.streams) + " streams of hidden " + std::to_string(o.hidden) + ", this model has " + std::to_string(shape.streams) + " of " +
        std::to_string(shape.hidden));
  if (!k::hc_steer_supported(shape)) bad("no steering kernels for this hidden size");
  if (o.last_layer() >= cfg.layers - 1) bad("it acts after layer " + std::to_string(o.last_layer()) + "; this model has layers 0.." + std::to_string(cfg.layers - 1) + " and steers before the last");
  return o;
}

}  // namespace

template <class T>
T *Model::Steer::upload(const std::vector<T> &v) {
  const size_t bytes = std::max<size_t>(v.size() * sizeof(T), kMinUpload);
  T *p = static_cast<T *>(fab.alloc(0, bytes));
  mem_.push_back(p);
  card_bytes += bytes;
  if (!v.empty()) fab.compute(0).memcpy(p, v.data(), v.size() * sizeof(T)).wait();
  return p;
}

Model::Steer::Steer(Fabric &f, const std::string &path, const Config &cfg, const k::HcShape &sh, int cards, int slots, int step_rows)
    : fab(f), shape(sh), o(load_for(path, cfg, sh, cards, step_rows)), track(o, slots, k::kMaxRows) {
  const auto S = static_cast<size_t>(o.streams), W = static_cast<size_t>(o.width()), L = static_cast<size_t>(cfg.layers), X = static_cast<size_t>(o.experts),
             G = o.gates.size();
  acts.assign(L, 0), layer.resize(L), read_mask.assign(L, 0);
  const auto *xr = o.find("exp.rho"), *xs = o.find("exp.stream_scale"), *gr = o.find("gate.rho"), *gs = o.find("gate.stream_scale");
  // a per-expert table, or one per layer of the range (or of the model)
  auto expert_value = [&](const model::OcastTensor *t, int l, size_t i) {
    if (!t) return 1.f;
    const size_t layers = t->data.size() / (X * S), at = layers == 1 ? 0 : layers == static_cast<size_t>(o.last - o.first + 1) ? static_cast<size_t>(l - o.first) : static_cast<size_t>(l);
    return t->data[at * X * S + i];
  };
  for (int l = 0; l < cfg.layers; ++l) {
    const auto li = static_cast<size_t>(l);
    const std::string n = std::to_string(l);
    k::SteerLayer &y = layer[li];
    if (o.expert_layer(l)) {
      std::vector<k::SteerEntry> e(X * S);
      const auto *b = o.find("lowrank.b." + n), *u = o.find("lowrank.u." + n), *v = o.find("lowrank.v." + n), *d = o.find("direction." + n);
      const auto R = static_cast<size_t>(o.rank);
      for (size_t x = 0; x < X; ++x)
        for (size_t s = 0; s < S; ++s) {
          const k::SteerMove m = o.expert_move(static_cast<int>(x), l);
          k::SteerEntry &w = e[x * S + s];
          w.mode = static_cast<int32_t>(m.mode), w.is_cos = m.is_cos, w.active = m.active, w.target = m.target;
          w.rho = expert_value(xr, l, x * S + s), w.scale = expert_value(xs, l, x * S + s);
          if (!(w.rho > 0)) w.rho = 1.f;
          if (m.mode == k::SteerMode::low_rank)
            for (size_t r = 0; r < R; ++r) w.b[r] = b->data[(x * S + s) * R + r];
        }
      y.experts = o.experts, y.rank = o.rank, y.exp = upload(e);
      if (std::ranges::any_of(o.expert_mode, [](k::SteerMode m) { return m != k::SteerMode::low_rank; })) y.dir = upload(halves(d->data, "direction." + n));
      if (std::ranges::any_of(o.expert_mode, [](k::SteerMode m) { return m == k::SteerMode::low_rank; }))
        y.u = upload(halves(u->data, "lowrank.u." + n)), y.v = upload(halves(v->data, "lowrank.v." + n));
    }
    std::vector<k::SteerEntry> ge(G * S);
    std::vector<float> gd(G * W, 0.f);
    bool any = false;
    for (size_t g = 0; g < G; ++g) {
      if (o.gates[g].layer == l) read_mask[li] |= 1u << g;
      if (!o.gate_steers(static_cast<int>(g), l)) continue;
      any = true;
      std::ranges::copy(o.find("tgate.dir.g" + std::to_string(g) + "." + n)->data, gd.begin() + static_cast<std::ptrdiff_t>(g * W));
      for (size_t s = 0; s < S; ++s) {
        k::SteerEntry &w = ge[g * S + s];
        w.mode = static_cast<int32_t>(o.gates[g].move.mode), w.is_cos = o.gates[g].move.is_cos, w.active = 1, w.target = o.gates[g].move.target;
        w.rho = gr && gr->data[g * S + s] > 0 ? gr->data[g * S + s] : 1.f, w.scale = gs ? gs->data[g * S + s] : 1.f;
      }
    }
    if (any) y.gates = static_cast<int>(G), y.gate = upload(ge), y.gate_dir = upload(halves(gd, "tgate.dir." + n));
    acts[li] = o.steers(l) || read_mask[li] != 0;
  }
  if (G > 0) {
    const auto *mu = o.find("tgate.mu"), *mp = o.find("tgate.c_mp");
    std::vector<float> c = (mp ? mp : o.find("tgate.c"))->data;
    const auto P = static_cast<size_t>(o.protos), H = static_cast<size_t>(o.hidden);
    std::vector<float> ok(G * P * S, 1.f);
    if (o.stream_mean)  // each stream's prototype at unit length: the kernel's dot is then the cosine
      for (size_t i = 0; i < ok.size(); ++i) {
        double ss = 0;
        for (size_t j = 0; j < H; ++j) ss += static_cast<double>(c[i * H + j]) * c[i * H + j];
        ok[i] = ss > 1e-12 ? 1.f : 0.f;
        for (size_t j = 0; j < H; ++j) c[i * H + j] = ss > 1e-12 ? static_cast<float>(c[i * H + j] / std::sqrt(ss)) : 0.f;
      }
    std::vector<k::SteerGateCfg> cfgs;
    for (const auto &g : o.gates) cfgs.push_back(g.cfg);
    gates = {.gates = static_cast<int>(G), .protos = o.protos, .mask = 0, .stream_mean = o.stream_mean, .mu_per_gate = mu->data.size() != W && G > 1,
             .mu = upload(mu->data), .c = upload(c), .c_ok = upload(ok), .cfg = upload(cfgs)};
  }
  const size_t cells = static_cast<size_t>(kRows) * k::kSteerMaxGates;
  dev = upload(std::vector<Records>(1));
  alpha = upload(std::vector<float>(cells, 0.f));
  out = upload(std::vector<k::SteerGateOut>(cells));
  pin = static_cast<Records *>(fab.alloc_host(sizeof(Records)));
  *pin = Records{};
  out_pin = static_cast<k::SteerGateOut *>(fab.alloc_host(cells * sizeof(k::SteerGateOut)));
  std::fill_n(out_pin, cells, k::SteerGateOut{});
  route_pin = static_cast<uint16_t *>(fab.alloc_host(W * 2));
  std::fill_n(route_pin, W, uint16_t{0});
  for (void *p : {static_cast<void *>(pin), static_cast<void *>(out_pin), static_cast<void *>(route_pin)}) mem_.push_back(p);
}

Model::Steer::~Steer() {
  for (void *p : mem_) fab.release(p);
}

void Model::Steer::submit_records(sycl::queue &q) { q.memcpy(dev, pin, sizeof(Records)); }
void Model::Steer::submit_readback(sycl::queue &q) {
  if (!o.gates.empty()) q.memcpy(out_pin, out, static_cast<size_t>(kRows) * k::kSteerMaxGates * sizeof(k::SteerGateOut));
}
void Model::Steer::submit_route_row(sycl::queue &q, const bf16 *res, int row) {
  const auto W = static_cast<size_t>(o.width());
  q.memcpy(route_pin, res + static_cast<size_t>(row) * W, W * 2);
}

sycl::event Model::Steer::submit(sycl::queue &q, int l, int rows, k::HcState &st, const bf16 *block) {
  const auto li = static_cast<size_t>(l);
  k::SteerCombine c;
  if (block) c = {block, st.lora[st.lcur], st.lora_ld, shape.lowrank};
  sycl::event e;
  if (read_mask[li] != 0) {
    k::SteerGates g = gates;
    g.mask = read_mask[li];
    k::hc_steer_score(q, shape, rows, st.residual(), c, g, out);
    c = {};
    e = k::hc_steer_control(q, rows, g, dev->row, out, alpha);
  }
  if (o.steers(l)) e = k::hc_steer(q, shape, rows, st.residual(), c, layer[li], dev->row, alpha);
  return e;
}

// ---- the model's side ------------------------------------------------------------------------------------------------

const model::Ocast *Model::steering() const { return steer_ ? &steer_->o : nullptr; }
double Model::steering_mib() const { return steer_ ? static_cast<double>(steer_->card_bytes) / kBytesPerMiB : 0.0; }
void Model::steer_begin(int slot, uint64_t id, const model::SteerRequest &r, std::span<const int32_t> replied) {
  if (steer_) steer_->track.begin(slot, id, r, replied);
}
void Model::steer_end(int slot, bool keep) {
  if (steer_) steer_->track.end(slot, keep);
}

void Model::steer_plan(const std::vector<SeqRows> &segs) {
  int r0 = 0;
  for (const auto &g : segs) {
    steer_->track.plan(g.slot, g.tokens, g.rows, g.parent, r0, steer_->pin->row + r0);
    for (int r = 0; r < g.rows; ++r) {
      const auto b = steer_->track.bias(g.slot, r);
      steer_->pin->bias[r0 + r] = {b.token, b.add};
    }
    r0 += g.rows;
  }
}

void Model::steer_commit(const std::vector<int> &n, const std::vector<const int *> *paths) {
  for (size_t i = 0; i < n.size(); ++i) steer_->track.commit(run_slots_[i], steer_->out_pin, n[i], paths ? (*paths)[i] : nullptr);
}

}  // namespace xenithium::arch::qwen38
