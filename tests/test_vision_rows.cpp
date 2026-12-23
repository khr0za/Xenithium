// Xenithium · a model's image rows as files, for `scripts/vision_ref.py embeds` (the engine's rows against Transformers').
// Loads the image tower alone: test-vision-rows MODEL_DIR OUT_DIR IMAGE... Skipped without arguments.
// Each image is encoded three times: at once, in parts of 5 ms, and after the others had the tower. The rows must be the
// same bits each time and on every card. Prints the times of the encodes.
// New in khr0za's fork.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/common/vision.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/util/image.hpp"

int main(int argc, char **argv) {
  if (argc < 4) {
    std::printf("[SKIP] vision-rows: MODEL_DIR OUT_DIR IMAGE...\n");
    return 0;
  }
  namespace x = xenithium;
  using Clock = std::chrono::steady_clock;
  x::serve::Options o;
  o.model_dir = argv[1];
  o.vision = 1;
  if (const char *cap = std::getenv("XEN_VISION_MAX_PIXELS")) o.vision_max_pixels = std::atoll(cap);
  const auto cfg = x::model::ModelConfig::load(o.model_dir);
  const x::l0::Loader loader = x::l0::Loader::open();
  x::Fabric fab(loader, std::vector<size_t>{0, 1}, false);
  x::serve::VisionPlan plan = x::serve::vision_plan(o, cfg, 2);
  plan.rows = plan.max_patches / (plan.vc.merge * plan.vc.merge);  // one large image: each encode takes the rows of the last
  constexpr int64_t kVocab = 1 << 20;
  const auto store = x::serve::load_vision(fab, o, plan, kVocab);
  const size_t row_bytes = static_cast<size_t>(store->config().out_hidden) * 2;
  int failures = 0;
  std::vector<std::shared_ptr<x::arch::VisionStore::Lease>> leases;
  std::vector<std::vector<char>> first;
  const auto rows_on = [&](int card, const std::vector<int32_t> &mapped) {
    std::vector<char> out(mapped.size() * row_bytes);
    const char *pool = static_cast<const char *>(store->pool(card));
    fab.compute(static_cast<size_t>(card)).memcpy(out.data(), pool + static_cast<size_t>(mapped[0] - kVocab) * row_bytes, out.size()).wait();
    return out;
  };
  for (int round = 0; round < 3; ++round)
    for (int i = 3; i < argc; ++i) {
      const size_t at = static_cast<size_t>(i - 3);
      if (round == 0) {
        std::ifstream f(argv[i], std::ios::binary);
        std::stringstream s;
        s << f.rdbuf();
        const std::string bytes = s.str();
        x::util::Image im;
        std::vector<x::util::Image> scaled(1);
        std::string err;
        if (!x::util::decode_image(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), im, err) ||
            !store->tower().resize(im, store->max_pixels, scaled[0], err)) {
          std::printf("[FAIL] %s: %s\n", argv[i], err.c_str());
          return 1;
        }
        std::printf("  %s: %dx%d -> %dx%d\n", argv[i], im.w, im.h, scaled[0].w, scaled[0].h);
        leases.push_back(store->add(std::move(scaled), err));
      }
      std::vector<int32_t> ids(static_cast<size_t>(leases[at]->tokens)), mapped(ids.size());
      std::iota(ids.begin(), ids.end(), static_cast<int32_t>(leases[at]->base));
      const int n = static_cast<int>(ids.size());
      const auto t0 = Clock::now();
      if (round == 1 && store->encode_ahead(ids.data(), n))
        while (!store->encode_advance(5)) {
        }
      store->prepare(ids.data(), n, mapped.data());
      fab.compute(0).wait();
      const std::vector<char> rows = rows_on(0, mapped);
      std::printf("  round %d %s: %d tokens in %.1f ms\n", round, argv[i], n, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      if (rows != rows_on(1, mapped)) ++failures, std::printf("[FAIL] the cards hold different rows\n");
      if (round == 0) {
        first.push_back(rows);
        std::filesystem::create_directories(argv[2]);
        std::ofstream(std::filesystem::path(argv[2]) / (std::filesystem::path(argv[i]).stem().string() + ".bf16"), std::ios::binary)
            .write(rows.data(), static_cast<std::streamsize>(rows.size()));
      } else if (rows != first[at]) {
        ++failures;
        std::printf("[FAIL] round %d gives other rows\n", round);
      }
    }
  const auto encoded = store->stats().encoded;
  std::printf("%s: vision-rows, %llu encodes of %zu images\n", failures ? "FAIL" : "PASS", static_cast<unsigned long long>(encoded), leases.size());
  return failures ? 1 : 0;
}
