// LoRA adapter gate (host): the PEFT directory reader (model::Adapter: config refusals, tensor names, shapes, the
// values as bf16) and the qwen35 runtime's placement of its targets (arch::qwen35::lora_plan) on one and two cards.
// No device: everything a bad adapter can get wrong before a load is refused here, by name.
#include <algorithm>

#include "lora_fixture.hpp"
#include "xenithium/arch/qwen35/lora_plan.hpp"
#include "xenithium/kernels/rows.hpp"
#include "xenithium/model/adapter.hpp"

using namespace lora_fixture;
namespace model = xenithium::model;
namespace q35 = xenithium::arch::qwen35;

namespace {
// The placement on `cards` cards with the MLP's columns split evenly, as a load places an adapter.
q35::LoraPlan plan_even(const q35::Config &cfg, const model::Adapter &adapter, int cards) { return q35::lora_plan(cfg, adapter, even_mlp_columns(cfg, cards)); }
}  // namespace

int main() {
  try {
    const Geom g;
    const q35::Config cfg = g.config();
    const fs::path base = tmpdir("adapter");
    int dir = 0;
    auto next = [&] { return base / std::to_string(dir++); };
    const std::string q = kPeft + "0.self_attn.q_proj";
    const std::vector<Tensor> q_pair = {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {32, 16}, {}}};

    // ---- adapter_config.json: what is not a plain LoRA is refused, naming the key ------------------------------------
    {
      struct Bad {
        const char *what, *config, *names;
      };
      for (const Bad &b : {Bad{"no peft_type", R"({"r":16,"lora_alpha":32})", "peft_type"},
                           Bad{"peft_type not LORA", R"({"peft_type":"ADALORA","r":16,"lora_alpha":32})", "peft_type"},
                           Bad{"no r", R"({"peft_type":"LORA","lora_alpha":32})", " r "},
                           Bad{"r = 0", R"({"peft_type":"LORA","r":0,"lora_alpha":32})", " r "},
                           Bad{"no lora_alpha", R"({"peft_type":"LORA","r":16})", "lora_alpha"},
                           Bad{"use_dora", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_dora":true})", "use_dora"},
                           Bad{"use_rslora", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"use_rslora":true})", "use_rslora"},
                           Bad{"bias", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"bias":"all"})", "bias"},
                           Bad{"modules_to_save", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"modules_to_save":["lm_head"]})", "modules_to_save"},
                           Bad{"rank_pattern", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"rank_pattern":{"q_proj":8}})", "rank_pattern"},
                           Bad{"alpha_pattern", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"alpha_pattern":{"q_proj":8}})", "alpha_pattern"},
                           Bad{"fan_in_fan_out", R"({"peft_type":"LORA","r":16,"lora_alpha":32,"fan_in_fan_out":true})", "fan_in_fan_out"},
                           Bad{"not JSON", R"({"peft_type":)", "adapter_config.json"}}) {
        const fs::path d = next();
        write_dir(d, b.config, q_pair);
        std::string msg;
        const bool t = throws([&] { model::Adapter::open(d.string(), kLayers); }, &msg);
        expect(t && msg.find(b.names) != std::string::npos, std::string("config: ") + b.what + " is refused by name (" + msg + ")");
      }
      const fs::path d = next();  // the keys a plain adapter writes, all off
      write_dir(d, config_json(16, 32, R"("alpha_pattern":{},"fan_in_fan_out":false,"lora_bias":false,"layer_replication":null)"), q_pair);
      expect(!throws([&] { model::Adapter::open(d.string(), kLayers); }), "config: the off values of every checked key are accepted");
      expect(throws([&] { model::Adapter::open((base / "absent").string(), kLayers); }), "config: a directory without adapter_config.json throws");
    }

    // ---- tensors: every one is a lora_A / lora_B of a decoder layer's module, F32, with the config's rank ------------
    {
      struct Bad {
        const char *what;
        std::vector<Tensor> tensors;
      };
      for (const Bad &b : {Bad{"A of rank r + 1", {{q + ".lora_A.weight", {17, 64}, {}}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"B of rank r + 1", {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {32, 17}, {}}}},
                           Bad{"A without B", {{q + ".lora_A.weight", {16, 64}, {}}}},
                           Bad{"B without A", {{q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"a tensor outside the decoder layers",
                               {q_pair[0], q_pair[1], {"base_model.model.model.language_model.embed_tokens.lora_embedding_A", {16, 64}, {}}}},
                           Bad{"a tensor that is no lora_A / lora_B", {q_pair[0], q_pair[1], {kPeft + "0.self_attn.q_proj.lora_magnitude_vector", {32, 1}, {}}}},
                           Bad{"an F16 matrix", {{q + ".lora_A.weight", {16, 64}, {}, "F16"}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"no tensors", {}}}) {
        const fs::path d = next();
        write_dir(d, config_json(16, 32), b.tensors);
        std::string msg;
        const bool t = throws([&] { model::Adapter::open(d.string(), kLayers); }, &msg);
        expect(t, std::string("tensors: ") + b.what + " throws (" + msg + ")");
      }
    }

    // ---- the whole adapter: identity, targets, values ----------------------------------------------------------------
    const int rank = 12, alpha = 24;  // rank 12: padded to 16 on the cards
    const fs::path whole = next();
    write_adapter(whole, g, rank, alpha, false);
    const model::Adapter ad = model::Adapter::open(whole.string(), kLayers);
    expect(ad.rank() == rank && ad.scale() == 2.0f && ad.base_model() == "test-base", "adapter: rank, scale = lora_alpha / r, base model");
    expect(ad.name() == whole.filename().string(), "adapter: named after its directory");
    expect(ad.targets().size() == 14, "adapter: 7 targets on the attention layer + 4 on the GDN layer's mixer + 3 on its MLP");
    {
      bool sorted = true, shapes = true;
      for (size_t i = 0; i < ad.targets().size(); ++i) {
        const model::LoraTarget &t = ad.targets()[i];
        if (i && std::pair(ad.targets()[i - 1].layer, ad.targets()[i - 1].module) >= std::pair(t.layer, t.module)) sorted = false;
        shapes = shapes && t.a && t.b && t.a->dim(0) == rank && t.b->dim(1) == rank;
      }
      expect(sorted && shapes, "adapter: targets by layer then module, each with its A [r][in] and B [out][r]");
      const Mod gate = all_mods(g)[4];
      const auto it = std::find_if(ad.targets().begin(), ad.targets().end(), [](const model::LoraTarget &t) { return t.layer == 1 && t.module == "mlp.gate_proj"; });
      expect(it != ad.targets().end() && ad.read_bf16(*it->b) == bf16_of(full_b(gate, 1, rank, false)), "adapter: a B matrix reads back as its F32 values rounded to bf16");
    }

    // ---- the qwen35 placement, one and two cards ---------------------------------------------------------------------
    for (const int C : {1, 2}) {
      const q35::LoraPlan plan = plan_even(cfg, ad, C);
      const std::string on = " (" + std::to_string(C) + " card" + (C > 1 ? "s)" : ")");
      // 7 + 3 on the attention layer and the MLPs, in_proj_qkv as its three sections, out_proj, in_proj_a / in_proj_b
      expect(plan.cards == C && plan.rank == rank && plan.rank16 == 16 && plan.scale == 2.0f && plan.at.size() == 16, "plan: rank padded to 16, every target placed" + on);
      bool ok = true, ordered = true, gdn_ok = true;
      size_t bytes = 0;
      int sections = 0, merged = 0, n_max = 0;
      for (size_t i = 0; i < plan.at.size(); ++i) {
        const q35::LoraPlacement &p = plan.at[i];
        if (i && std::pair(plan.at[i - 1].layer, plan.at[i - 1].slot) >= std::pair(p.layer, p.slot)) ordered = false;
        const bool rows = p.slot != q35::LoraSlot::o && p.slot != q35::LoraSlot::down && p.slot != q35::LoraSlot::gdn_out;
        // the target row a slot's delta starts in: q | k | v, gate | up and the GDN's q | k | v | z are one row per card
        const int off = p.slot == q35::LoraSlot::k       ? g.q_n() / C
                        : p.slot == q35::LoraSlot::v     ? (g.q_n() + g.k_n()) / C
                        : p.slot == q35::LoraSlot::up    ? g.inter / C
                        : p.slot == q35::LoraSlot::gdn_k ? g.lin_k() / C
                        : p.slot == q35::LoraSlot::gdn_v ? 2 * g.lin_k() / C
                                                         : 0;
        ok = ok && p.by_rows == rows && p.k == (rows ? p.in : p.in / C) && p.n == (rows ? p.out / C : p.out) && p.out_off == off && p.a && p.b;
        const bool gdn = p.slot >= q35::LoraSlot::gdn_q, is_merged = p.slot == q35::LoraSlot::gdn_a || p.slot == q35::LoraSlot::gdn_b;
        // in_proj_qkv's sections: B's rows of the section (q from 0, k from the key width, v from two), one A / B pair
        const int row0 = p.slot == q35::LoraSlot::gdn_k ? g.lin_k() : p.slot == q35::LoraSlot::gdn_v ? 2 * g.lin_k() : 0;
        const int out = p.slot == q35::LoraSlot::gdn_q || p.slot == q35::LoraSlot::gdn_k ? g.lin_k()
                        : p.slot == q35::LoraSlot::gdn_v                                 ? g.lin_v()
                        : p.slot == q35::LoraSlot::gdn_out                               ? g.hidden
                                                                                         : g.lin_v_heads;
        ok = ok && p.b_row0 == row0 && p.merged == is_merged;
        if (gdn) gdn_ok = gdn_ok && p.layer == 1 && p.out == out && p.in == (p.slot == q35::LoraSlot::gdn_out ? g.lin_v() : g.hidden);
        sections += p.slot == q35::LoraSlot::gdn_q || p.slot == q35::LoraSlot::gdn_k || p.slot == q35::LoraSlot::gdn_v;
        merged += is_merged;
        if (!is_merged) n_max = std::max(n_max, p.n);
        // a merged slot books the copy of the card's base rows, the others their packed A and B
        bytes += is_merged ? static_cast<size_t>(p.n) * p.k * 2 : (16ull * static_cast<size_t>(p.k) + static_cast<size_t>(p.n) * 16ull) * 2;
      }
      expect(ok, "plan: row-split slots keep A whole and B's rows / C at the section offset, column-split slots A's columns / C and B whole" + on);
      expect(gdn_ok && sections == 3 && merged == 2,
             "plan: the GDN layer's in_proj_qkv as three sections (B from their first rows), out_proj by columns, in_proj_a / in_proj_b merged" + on);
      expect(ordered, "plan: by layer, then slot" + on);
      expect(plan.targets() == ad.targets().size(), "plan: the adapted matrices count in_proj_qkv once" + on);
      expect(plan.weight_bytes() == bytes, "plan: the packed bytes and the merged copies per card" + on);
      expect(plan.n_max() == n_max, "plan: the widest delta is an applied one's" + on);
      const size_t rows = static_cast<size_t>(std::max(xenithium::kernels::kStepRows64, 100));
      expect(plan.scratch_bytes(100) == rows * 16 * 6 + rows * static_cast<size_t>(plan.n_max()) * 4 && q35::LoraPlan::scratch_rows(4) == xenithium::kernels::kStepRows64,
             "plan: the scratch holds a prompt chunk's rows and never under a decode step's largest shape" + on);
    }
    {  // an adapter of merged slots only: no applied delta, the copies' bytes
      const std::string a = kPeft + "1.linear_attn.in_proj_a";
      const fs::path d = next();
      write_dir(d, config_json(16, 32), {{a + ".lora_A.weight", {16, 64}, {}}, {a + ".lora_B.weight", {g.lin_v_heads, 16}, {}}});
      const model::Adapter only_a = model::Adapter::open(d.string(), kLayers);
      const q35::LoraPlan plan = plan_even(cfg, only_a, 2);
      expect(plan.at.size() == 1 && plan.at[0].merged && plan.at[0].n == g.lin_v_heads / 2 && plan.n_max() == 0 &&
                 plan.weight_bytes() == static_cast<size_t>(g.lin_v_heads / 2) * g.hidden * 2,
             "plan: an in_proj_a target alone books its copy of the card's rows and no delta width");
    }

    // ---- what the runtime cannot place is refused, naming the tensor -------------------------------------------------
    {
      struct Bad {
        const char *what, *names;
        std::vector<Tensor> tensors;
      };
      const std::string gdn_q = kPeft + "1.self_attn.q_proj", far = kPeft + "99.mlp.gate_proj", lin = kPeft + "1.linear_attn.in_proj_z";
      const std::string attn_qkv = kPeft + "0.linear_attn.in_proj_qkv", qkv = kPeft + "1.linear_attn.in_proj_qkv", out = kPeft + "1.linear_attn.out_proj",
                        ab = kPeft + "1.linear_attn.in_proj_b";
      for (const Bad &b : {Bad{"an attention module on a GDN layer", "not a full-attention layer", {{gdn_q + ".lora_A.weight", {16, 64}, {}}, {gdn_q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"a layer past the model", "past the model", {{far + ".lora_A.weight", {16, 64}, {}}, {far + ".lora_B.weight", {64, 16}, {}}}},
                           Bad{"a module without an adapter path", "linear_attn.in_proj_z", {{lin + ".lora_A.weight", {16, 64}, {}}, {lin + ".lora_B.weight", {64, 16}, {}}}},
                           Bad{"a GDN module on a full-attention layer", "not a Gated DeltaNet layer",
                               {{attn_qkv + ".lora_A.weight", {16, 64}, {}}, {attn_qkv + ".lora_B.weight", {128, 16}, {}}}},
                           Bad{"in_proj_qkv's B with one section's rows", "output rows", {{qkv + ".lora_A.weight", {16, 64}, {}}, {qkv + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"out_proj's A with the wrong input width", "input columns", {{out + ".lora_A.weight", {16, 48}, {}}, {out + ".lora_B.weight", {64, 16}, {}}}},
                           Bad{"in_proj_b's B with a row per key head", "output rows", {{ab + ".lora_A.weight", {16, 64}, {}}, {ab + ".lora_B.weight", {2, 16}, {}}}},
                           Bad{"A with the wrong input width", "input columns", {{q + ".lora_A.weight", {16, 48}, {}}, {q + ".lora_B.weight", {32, 16}, {}}}},
                           Bad{"B with the wrong output width", "output rows", {{q + ".lora_A.weight", {16, 64}, {}}, {q + ".lora_B.weight", {48, 16}, {}}}}}) {
        const fs::path d = next();
        write_dir(d, config_json(16, 32), b.tensors);
        const model::Adapter bad = model::Adapter::open(d.string(), kLayers);
        std::string msg;
        const bool t = throws([&] { plan_even(cfg, bad, 2); }, &msg);
        expect(t && msg.find(b.names) != std::string::npos, std::string("plan: ") + b.what + " is refused by name (" + msg + ")");
      }
      Geom odd = g;  // a section that does not split over two cards in 16-column tiles
      odd.inter = 48;
      const fs::path d = next();
      write_adapter(d, odd, 16, 32, true);
      const model::Adapter a48 = model::Adapter::open(d.string(), kLayers);
      expect(!throws([&] { plan_even(odd.config(), a48, 1); }) && throws([&] { plan_even(odd.config(), a48, 2); }),
             "plan: a slice that is not whole 16-column tiles on two cards is refused, one card places it");
      Geom narrow = g;  // the GDN's q / k sections 16 wide: 8 columns per card on two
      narrow.lin_k_dim = 8;
      const fs::path dn = next();
      write_adapter(dn, narrow, 16, 32, true);
      const model::Adapter a8 = model::Adapter::open(dn.string(), kLayers);
      std::string msg;
      expect(!throws([&] { plan_even(narrow.config(), a8, 1); }) && throws([&] { plan_even(narrow.config(), a8, 2); }, &msg) &&
                 msg.find("in_proj_qkv") != std::string::npos,
             "plan: an in_proj_qkv section that is not whole 16-column tiles on two cards is refused by name, one card places it (" + msg + ")");
      Geom three = g;  // 3 value heads: in_proj_a's rows do not split over two cards
      three.lin_v_heads = 3;
      const std::string a = kPeft + "1.linear_attn.in_proj_a";
      const fs::path dv = next();
      write_dir(dv, config_json(16, 32), {{a + ".lora_A.weight", {16, 64}, {}}, {a + ".lora_B.weight", {3, 16}, {}}});
      const model::Adapter a3 = model::Adapter::open(dv.string(), kLayers);
      expect(!throws([&] { plan_even(three.config(), a3, 1); }) && throws([&] { plan_even(three.config(), a3, 2); }, &msg) &&
                 msg.find("value heads") != std::string::npos,
             "plan: a merged matrix whose value heads do not split over two cards is refused, one card places it (" + msg + ")");
    }
    {  // the MLP's columns per card: gate, up and down are cut by the table; unlike cards are refused by name
      const q35::LoraPlan two = plan_even(cfg, ad, 2);
      bool starts = true;
      for (const q35::LoraPlacement &p : two.at) {
        const bool mlp = p.slot == q35::LoraSlot::gate || p.slot == q35::LoraSlot::up || p.slot == q35::LoraSlot::down;
        starts = starts && two.slice_start(p, 0) == 0 && two.slice_start(p, 1) == (mlp ? g.inter / 2 : p.by_rows ? p.n : p.k);
      }
      expect(starts, "plan: a card's slice starts at its first MLP column (gate, up, down) or at card x its slice");
      const xenithium::util::CardSpans unlike{.of = {{{0, 48}, {48, 16}}}, .cards = 2};
      std::string why;
      expect(throws([&] { q35::lora_plan(cfg, ad, unlike); }, &why) && why.find("48:16") != std::string::npos && why.find("mlp.") != std::string::npos,
             "plan: MLP columns that differ between the cards are refused, naming the columns and the module (" + why + ")");
    }

    fs::remove_all(base);
  } catch (const std::exception &e) {
    std::printf("[FAIL] exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s: %d passed, %d failed\n", g_fail ? "FAILED" : "OK", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
