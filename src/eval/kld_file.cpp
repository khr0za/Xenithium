// The KL-divergence base reader and the Basalt row score (xenithium/eval/kld_file.hpp).
// Parts derived from Basalt (https://github.com/jesdga95/basalt), MIT License, Copyright (c) 2026 Jesús Gulfo.
// The row score follows llama-perplexity (llama.cpp), MIT License, Copyright (c) 2023-2026 The ggml authors.
#include "xenithium/eval/kld_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace xenithium::eval {
namespace {

constexpr uint64_t kHeader = 20;  // magic, n_ctx, vocab, chunks

}  // namespace

KldFile::KldFile(KldFile &&o) noexcept { *this = std::move(o); }

KldFile &KldFile::operator=(KldFile &&o) noexcept {
  if (this == &o) return *this;
  close();
  path_ = std::move(o.path_);
  map_ = std::exchange(o.map_, nullptr);
  size_ = std::exchange(o.size_, 0);
  row_stride_ = o.row_stride_;
  n_ctx_ = o.n_ctx_, vocab_ = o.vocab_, chunks_ = o.chunks_;
  return *this;
}

KldFile::~KldFile() { close(); }

void KldFile::close() noexcept {
  if (map_) ::munmap(const_cast<uint8_t *>(map_), size_);
  map_ = nullptr;
  size_ = 0;
}

KldFile KldFile::open(const std::string &path) {
  KldFile f;
  f.path_ = path;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error(path + ": cannot open (" + std::strerror(errno) + ")");
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kHeader)) {
    ::close(fd);
    throw std::runtime_error(path + ": not a KL-divergence base (shorter than its header)");
  }
  void *m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (m == MAP_FAILED) throw std::runtime_error(path + ": mmap failed (" + std::strerror(err) + ")");
  f.map_ = static_cast<const uint8_t *>(m);
  f.size_ = static_cast<uint64_t>(st.st_size);

  if (std::memcmp(f.map_, "_logits_", 8) != 0) throw std::runtime_error(path + ": not a KL-divergence base (magic is not _logits_)");
  uint32_t n_ctx = 0;
  int32_t nv[2] = {0, 0};
  std::memcpy(&n_ctx, f.map_ + 8, 4);
  std::memcpy(nv, f.map_ + 12, 8);
  if (n_ctx < 4 || n_ctx > (1u << 24) || nv[0] <= 0 || nv[1] <= 0)
    throw std::runtime_error(path + ": a KL-divergence base with n_ctx " + std::to_string(n_ctx) + ", vocabulary " + std::to_string(nv[0]) +
                             ", " + std::to_string(nv[1]) + " chunks");
  f.n_ctx_ = static_cast<int>(n_ctx), f.vocab_ = nv[0], f.chunks_ = nv[1];
  // a row: two fp32 (4 u16), then the codes padded to an even count of u16
  f.row_stride_ = 2 * (2 * ((static_cast<uint64_t>(f.vocab_) + 1) / 2) + 4);
  const uint64_t want = kHeader + static_cast<uint64_t>(f.chunks_) * n_ctx * 4 +
                        static_cast<uint64_t>(f.chunks_) * static_cast<uint64_t>(f.rows_per_chunk()) * f.row_stride_;
  if (f.size_ != want)
    throw std::runtime_error(path + ": " + std::to_string(f.size_) + " bytes, its header (n_ctx " + std::to_string(n_ctx) + ", vocabulary " +
                             std::to_string(f.vocab_) + ", " + std::to_string(f.chunks_) + " chunks) gives " + std::to_string(want) +
                             " (truncated, or another layout)");
  return f;
}

std::span<const int32_t> KldFile::tokens(int chunk) const {
  if (chunk < 0 || chunk >= chunks_) throw std::runtime_error(path_ + ": no chunk " + std::to_string(chunk));
  // offset 20 + chunk x n_ctx x 4: a multiple of 4, and the map is page-aligned
  const uint8_t *p = map_ + kHeader + static_cast<uint64_t>(chunk) * static_cast<uint64_t>(n_ctx_) * 4;
  return {reinterpret_cast<const int32_t *>(p), static_cast<size_t>(n_ctx_)};
}

KldFile::Row KldFile::row(int chunk, int r) const {
  if (chunk < 0 || chunk >= chunks_ || r < 0 || r >= rows_per_chunk())
    throw std::runtime_error(path_ + ": no row " + std::to_string(r) + " of chunk " + std::to_string(chunk));
  const uint64_t rows_at = kHeader + static_cast<uint64_t>(chunks_) * static_cast<uint64_t>(n_ctx_) * 4;
  const uint8_t *p = map_ + rows_at + (static_cast<uint64_t>(chunk) * static_cast<uint64_t>(rows_per_chunk()) + static_cast<uint64_t>(r)) * row_stride_;
  Row out;
  std::memcpy(&out.scale, p, 4);
  std::memcpy(&out.min_logprob, p + 4, 4);
  out.codes = reinterpret_cast<const uint16_t *>(p + 8);  // an even offset: every term above is
  return out;
}

// The reference's arithmetic, type for type (Basalt ppl_gate.hpp row(), itself llama-perplexity's KL-divergence pass):
// fp32 log-probs and differences, fp32 exp, the sums in double.
KldRowScore kld_score_row(const KldFile::Row &row, const float *lg, int vocab, int32_t true_id) {
  if (true_id < 0 || true_id >= vocab) throw std::runtime_error("kld_score_row: the target id " + std::to_string(true_id) + " is outside the vocabulary");
  const uint16_t *b = row.codes;
  const float scale = row.scale, min_lp = row.min_logprob;
  int top = 0;
  for (int i = 1; i < vocab; ++i)
    if (lg[i] > lg[top]) top = i;
  const float maxv = lg[top];
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) sum += std::exp(lg[i] - maxv);
  const float lse = maxv + static_cast<float>(std::log(sum));
  KldRowScore s;
  s.nll_cand = lse - lg[true_id];
  s.nll_ref = -(scale * b[true_id] + min_lp);
  int top_b = 0;
  float lb_max = 0.0f;
  double kld = 0.0;
  for (int i = 0; i < vocab; ++i) {
    const float lb = scale * b[i] + min_lp;
    if (i == 0 || lb > lb_max) {
      lb_max = lb;
      top_b = i;
    }
    if (lb > -16.0f) kld += std::exp(lb) * (lb - lg[i] + lse);
  }
  s.kld = kld;
  s.dlogp_top = std::fabs(static_cast<double>(lg[top_b] - lse) - static_cast<double>(lb_max));
  s.top_ref = top_b;
  s.top_cand = top;
  return s;
}

KldSummary kld_summarize(std::span<const KldRowScore> rows) {
  KldSummary q;
  q.rows = rows.size();
  const size_t n = rows.size();
  if (n == 0) return q;
  std::vector<double> kld;
  kld.reserve(n);
  double nll = 0, nll_ref = 0, mean = 0, dlogp = 0;
  size_t same = 0;
  for (const KldRowScore &r : rows) {
    kld.push_back(r.kld);
    nll += r.nll_cand, nll_ref += r.nll_ref, mean += r.kld, dlogp += r.dlogp_top;
    same += r.top_cand == r.top_ref;
  }
  std::sort(kld.begin(), kld.end());
  const auto pct = [&](double p) { return kld[std::min(n - 1, static_cast<size_t>(std::llround(p * static_cast<double>(n - 1))))]; };
  const double dn = static_cast<double>(n);
  q.mean = mean / dn;
  q.median = pct(0.5);
  q.p99 = pct(0.99);
  q.max = kld.back();
  q.top1_pct = 100.0 * static_cast<double>(same) / dn;
  q.ppl = std::exp(nll / dn);
  q.ref_ppl = std::exp(nll_ref / dn);
  q.dlogp_top = dlogp / dn;
  return q;
}

}  // namespace xenithium::eval
