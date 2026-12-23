// blueshift-probe muse-logits: the logits of teacher-forced chunks as fp32, for scripts/muse_kld.py score (docs/muse-glimmer-kld.md).
// blueshift-probe muse-logits --model DIR --tokens SET.tok --out FILE.f32 [--dense-bytes 1|2] [--kv-bytes 1|2] [--rows 0|1..16]
//                             [--drafter DIR] [--pf-chunk N] [--pf-wire fp32|bf16] [--graphs 0|1] [--tp 1|2]
// SET.tok: int32 chunks, then per chunk int32 length + ids. Each chunk starts from an empty cache. Out: positions length / 2 ..
// length - 2 of every chunk, [rows][vocab], after the logit cap, no header. --rows 0 (default) = the prefill path, N = decode
// steps of N rows (past 8 the engine needs --drafter, a 16-row block drafter, its drafts are not used). The values are
// Model::logits' (rounded to bf16).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "probe.hpp"
#include "xenithium/arch/qwen35/model.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace q35 = xenithium::arch::qwen35;

int cmd_muse_logits(int argc, char **argv) {
  std::string dir, tokens, out;
  q35::ModelOptions mo;
  int rows = 0, tp = 2;
  bool graphs = true;
  mo.kv = xenithium::kernels::QsaKv::bf16;
  for (int i = 0; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") dir = v;
    else if (a == "--tokens") tokens = v;
    else if (a == "--out") out = v;
    else if (a == "--dense-bytes") mo.dense_bytes = std::stoi(v);
    else if (a == "--kv-bytes") mo.kv = std::stoi(v) == 2 ? xenithium::kernels::QsaKv::bf16 : xenithium::kernels::QsaKv::i8;
    else if (a == "--rows") rows = std::stoi(v);
    else if (a == "--drafter") mo.dflash_dir = v;
    else if (a == "--pf-chunk") mo.prefill_chunk = std::stoi(v);
    else if (a == "--pf-wire") mo.prefill_wire_bf16 = v == "bf16";  // the server's default; fp32 here
    else if (a == "--graphs") graphs = v != "0";
    else if (a == "--tp") tp = std::stoi(v);
    else throw std::invalid_argument("muse-logits: unknown option " + a);
  }
  if (dir.empty() || tokens.empty() || out.empty() || rows < 0 || rows > 16 || tp < 1 || tp > 2)
    throw std::invalid_argument("muse-logits: --model DIR --tokens SET.tok --out FILE.f32 [--dense-bytes 1|2] [--kv-bytes 1|2] [--rows 0|1..16] [--drafter DIR] [--pf-chunk N] [--pf-wire fp32|bf16] [--graphs 0|1] [--tp 1|2]");
  if (rows > 8 && mo.dflash_dir.empty()) throw std::invalid_argument("muse-logits: --rows past 8 needs --drafter DIR");
  std::ifstream f(tokens, std::ios::binary);
  auto word = [&] {
    int32_t x = 0;
    if (!f.read(reinterpret_cast<char *>(&x), 4)) throw std::runtime_error("muse-logits: " + tokens + " is short");
    return x;
  };
  std::vector<std::vector<int32_t>> chunks(static_cast<size_t>(word()));
  size_t longest = 0;
  for (auto &c : chunks) {
    c.resize(static_cast<size_t>(word()));
    for (int32_t &id : c) id = word();
    longest = std::max(longest, c.size());
  }
  mo.context = static_cast<int64_t>((longest + 32 + 63) / 64 * 64);
  mo.slots = 1, mo.mtp = false, mo.prefill_attn_p_lo = true, mo.prefill_w4_a8 = false;
  if (rows > 4) mo.rows8 = true;
  if (rows > 8) mo.seg_rows = 16;
  mo.dflash_dense_bytes = mo.dense_bytes;

  const auto l0 = xenithium::l0::Loader::open();
  std::vector<size_t> cards;
  for (int c = 0; c < tp; ++c) cards.push_back(static_cast<size_t>(c));
  xenithium::Fabric fab(l0, cards, false);
  mo.loader = &l0;
  q35::Model m(fab, dir, mo);
  q35::StepOptions so = m.step_options();
  so.graphs = graphs;
  m.set_step_options(so);
  if (rows > m.seg_rows_max()) throw std::invalid_argument("muse-logits: --rows is past the rows of one sequence in a step");

  std::ofstream o(out, std::ios::binary);
  std::vector<float> lg;
  const auto V = static_cast<size_t>(m.config().vocab);
  int64_t written = 0;
  for (const auto &ids : chunks) {
    const auto n = static_cast<int64_t>(ids.size());
    auto keep = [&](int64_t p0, int r) {
      if (p0 + r <= n / 2 || p0 >= n - 1) return;
      m.logits(r, lg);
      for (int j = 0; j < r; ++j)
        if (p0 + j >= n / 2 && p0 + j < n - 1) o.write(reinterpret_cast<const char *>(lg.data() + static_cast<size_t>(j) * V), static_cast<std::streamsize>(V * 4)), ++written;
    };
    m.reset();
    if (rows == 0) m.prefill(ids.data(), static_cast<int>(n), keep);
    else
      for (int64_t p = 0; p < n;) {
        const int r = static_cast<int>(std::min<int64_t>(rows, n - p));
        m.step(ids.data() + p, r);
        keep(p, r);
        m.accept(r);
        p += r;
      }
  }
  o.flush();
  const uint32_t wire = m.wire_errors();
  std::printf("muse-logits: %zu chunks, %lld rows of %zu -> %s, %s weights, wire errors %u\n", chunks.size(), static_cast<long long>(written), V, out.c_str(),
              mo.dense_bytes == 2 ? "BF16" : "int8 g32", wire);
  return o && wire == 0 ? 0 : 1;
}
