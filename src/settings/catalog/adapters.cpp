// Xenithium · the catalog's "Adapters" settings: LoRA adapters, activation steering.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kLoraAdapterNames[] = {{"", "off"}};

constexpr Choice kSteeringNames[] = {{"", "off"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_LORA_ADAPTER", .flag = "--lora", .label = "LoRA adapter", .group = Group::adapters, .kind = Kind::path, .bounds = {.empty_ok = true},
     .names = kLoraAdapterNames, .bind = bind<&serve::Options::lora>(), .value_hint = "DIR", .needs = {Capability::adapters}, .output = Output::numerics,
     .path = PathRole::directory,
     .brief = "A PEFT LoRA adapter (a folder with `adapter_model.safetensors` + `adapter_config.json`) added to the served model at load: its low-rank "
         "deltas run beside the checkpoint's own matrices, on every request.\n"
         "\n"
         "`empty`  no adapter: nothing is read or booked for it, the server runs exactly as without the setting\n"
         "\n"
         "- qwen35 (the dense 27B) and llama. flint and qwen38 refuse it.\n"
         "- Plain LoRA on the attention layers' q / k / v / o, the Gated DeltaNet layers' in_proj_qkv / out_proj / in_proj_a / in_proj_b "
         "and the MLP's gate / up / down. Anything else in the adapter (DoRA, rsLoRA, trained "
         "biases or embeddings, a rank or scale per module, another module) is refused at start, by name.\n"
         "- One adapter per server. Serving the base model again takes a restart without it.\n"
         "- The adapter must be trained on the checkpoint's own base model; the load line names the base it was trained on.\n"
         "\n"
         "Gives: a fine-tune of the served model without re-quantising it.\n"
         "Takes (the 27B, a rank-32 adapter on all seven projections): - decode speed: about an eighth slower. - prompt reading speed: about a "
         "quarter slower on one card, a third on two. - VRAM per card: about 0.7 GiB on one card, 0.3 GiB on two.\n"
         "KV context: the adapter's VRAM comes out of the auto KV pool.\n"
         "Output: changes (the adapted model's replies). The drafters stay the base model's: every reply is still exactly the adapted model's, "
         "fewer guesses may land."},
    {.key = "XEN_STEERING", .flag = "--steering", .label = "Activation steering", .group = Group::adapters, .kind = Kind::path, .bounds = {.empty_ok = true},
     .names = kSteeringNames, .bind = bind<&serve::Options::steering>(), .value_hint = "FILE", .needs = {Capability::arch_listed},
     .unsupported = Unsupported::refused, .output = Output::numerics, .path = PathRole::file,
     .brief = "An OpenCAST activation-steering bundle (`.ocast`) for the served model: while a reply is written, directions from the bundle nudge the model's "
         "internal state after some layers, chosen by the kind of prompt (code, maths, ...) and by whether the model is thinking or answering; the weights "
         "stay as they are.\n"
         "\n"
         "`empty`  no steering: nothing is read or booked for it, the server runs exactly as without the setting\n"
         "\n"
         "- qwen38 on one card (`XEN_Q38_TP=1`).\n"
         "- The bundle must be made for the served checkpoint (its layers and sizes are checked, its fit is not): measure it on your own requests.\n"
         "- The prompt is read as without steering. Every request is steered unless it sends `\"steering\": false`; `\"steering\": \"NAME\"` picks one of "
         "the bundle's profiles, else the request's tools and `reasoning_effort` pick it.\n"
         "- With `XEN_PREFIX_LIVE=1` the next turn does not continue after a steered reply (its rows were written steered): it is read again from the "
         "prefix cache's last snapshot, or from the start.\n"
         "- A bundle with a think exit also ends a thinking block that runs in circles or spends the tokens kept for the answer.\n"
         "\n"
         "Gives: what the bundle was made for (fewer loops and shorter thinking, for instance).\n"
         "Takes: - decode speed: up to three small launches per steered layer and two copies per step (on one B70 with the public v6.2 "
         "bundle, a decode step up to 4 % longer). - VRAM: the directions in fp16, about half the file (9.5 MiB for 17.2 MB).\n"
         "KV context: the bundle's VRAM comes out of the auto KV pool.\n"
         "Output: changes for steered requests; a request with `\"steering\": false` writes what it would without the setting."},
};

}  // namespace

std::span<const Setting> adapters() { return kEntries; }

}  // namespace xenithium::settings::entries
