// Resolve the Flash-0731 fixture through the launcher's real catalog, without opening a device.
#include <cstdio>
#include <string>

#include "../src/arch/deepseek4/serve_batch.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/settings/check.hpp"
#include "xenithium/settings/resolve.hpp"

namespace st = xenithium::settings;

int main() {
  for (const std::string graphs : {"0", "1"}) {
    const auto r = st::resolve({.root = ".",
                                .environment = {{"XEN_MODEL_ENV", ""}},
                                .args = {"--model", "tests/data/deepseek4", "--tp", "8", "--slots", "16", "--context", "65536",
                                         "--kv", "bf16", "--graphs", graphs, "--prefill-chunk", "512", "--hot-rank", ""},
                                .profile_of = xenithium::model::arch_settings_of});
    const auto &o = r.options;
    const auto s = xenithium::arch::deepseek4::batch_settings(o);
    if (!r.report.ok() || r.profile.arch != "deepseek4" || o.tp != 8 || s.slots != 16 || s.step_rows != 16 ||
        o.context != 65536 || o.graphs != (graphs == "1") || o.prefill_chunk != 512 || o.kv != "bf16")
      return 1;
    const std::vector<std::string> keys = {"XEN_Q38_TP", "XEN_SLOTS", "XEN_CONTEXT", "XEN_KV", "XEN_GRAPHS", "XEN_PREFILL_CHUNK", "XEN_HOT_RANK"};
    const auto report = st::check({.values = r.values, .profile = r.profile, .root = ".", .command_line = keys});
    for (const auto &f : report.findings) {
      if (f.severity == st::Severity::error) {
        std::fprintf(stderr, "%s\n", f.message.c_str());
        return 1;
      }
    }
    const auto cmd = st::command_line(r, st::kServerProgram);
    if (cmd.find("--tp 8") == std::string::npos || cmd.find("--slots 16") == std::string::npos || cmd.find("--graphs " + graphs) == std::string::npos) return 1;
    std::printf("Flash-0731 TP8, slots=%d, context=%lld, graphs=%d\n", o.slots, static_cast<long long>(o.context), o.graphs);
  }
}
