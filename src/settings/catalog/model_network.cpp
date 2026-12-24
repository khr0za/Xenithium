// Changed by khr0za.
// Xenithium · the catalog's "Model & network" settings: what is served and where clients reach it.
// One entry per setting: the field it fills, its bounds and its description (the help panel and the docs row of
// docs/server-env.md); the default is the field's initialiser.
#include "entries.hpp"

namespace xenithium::settings::entries {

namespace {

constexpr Choice kChatTemplateChoices[] = {{"auto", "auto (checkpoint template)"}, {"builtin", "built-in renderer"},
    {"jinja", "checkpoint template only"}};
constexpr Choice kHostChoices[] = {{"0.0.0.0", "0.0.0.0 (LAN)"}, {"127.0.0.1", "127.0.0.1 (this host)"}};
constexpr Choice kVisionMaxPixelsChoices[] = {{"262144"}, {"1048576"}, {"4194304"}};
constexpr Choice kVisionImagesChoices[] = {{"4"}, {"16"}, {"64"}};
constexpr Choice kMediaDomainsNames[] = {{"", "any host"}};
constexpr Choice kVisionFfmpegNames[] = {{"", "off (no video)"}};
constexpr Choice kVideoMaxPixelsChoices[] = {{"6291456"}, {"25165824"}, {"50331648"}};
constexpr Choice kVideoFpsChoices[] = {{"1"}, {"2"}, {"4"}};
constexpr Choice kMediaTimeoutChoices[] = {{"5"}, {"30"}, {"120"}};

constexpr Setting kEntries[] = {
    {.key = "XEN_MODEL", .flag = "--model", .label = "Model", .group = Group::model_network, .kind = Kind::path,
     .bind = bind<&serve::Options::model_dir>(), .value_hint = "DIR", .moves_memory = true, .stub_reads = true, .file = FileScope::model,
     .path = PathRole::checkpoint, .default_text = "$HOME/models/qwen38-w4a16",
     .brief = "The checkpoint folder to serve: weights, `tokenizer.json`, `generation_config.json`.\n"
         "\n"
         "Its architecture (qwen38, qwen35, llama, flint) decides which settings apply. The others are hidden.\n"
         "\n"
         "Tip: press `m` to pick a checkpoint."},
    {.key = "XEN_MODELS_DIR", .label = "Models folder", .group = Group::model_network, .kind = Kind::path, .bounds = {.empty_ok = true},
     .delivery = Delivery::front_end, .stub_reads = true, .file = FileScope::model, .path = PathRole::directory,
     .brief = "The folder the launcher scans for checkpoints: the `m` list and the drafter lists.\n"
         "\n"
         "`empty`  the project's `models/` folder\n"
         "\n"
         "Note: only the launcher reads it. The server never does.",
     .docs = "The folder the launcher scans for checkpoints: the `m` list and the drafter lists.<br><br>`empty`  the project's `models/` "
        "folder<br><br>Note: only the launcher reads it, and the server never does. `scripts/download-model.sh` downloads there too when it is "
        "exported in the environment (`MODELS_DIR` wins over it)."},
    {.key = "XEN_SERVED_NAME", .flag = "--served-model-name", .label = "Served model name", .group = Group::model_network, .kind = Kind::text,
     .bind = bind<&serve::Options::served_name>(), .value_hint = "S", .stub_reads = true, .file = FileScope::model,
     .brief = "The model name clients send and see: `/v1/models` and the \"model\" field of a request.\n"
         "\n"
         "`empty`  the checkpoint's folder name\n"
         "\n"
         "Note: a request that names another model gets HTTP 404. A server with the default name also answers to `xenithium`, its old one."},
    {.key = "XEN_CHAT_TEMPLATE", .flag = "--chat-template", .label = "Chat template", .group = Group::model_network, .kind = Kind::text,
     .bounds = {.choices = kChatTemplateChoices, .empty_ok = true}, .bind = bind<&serve::Options::chat_template>(),
     .value_hint = "auto|builtin|jinja|FILE", .stub_reads = true, .file = FileScope::model,
     .brief = "How chat messages are turned into the prompt.\n"
         "\n"
         "`auto`  the checkpoint's own template; the built-in renderer if it has none\n"
         "`builtin`  the engine's renderer\n"
         "`jinja`  the checkpoint's template, or refuse to start without one\n"
         "`a path`  that `.jinja` file\n"
         "\n"
         "Note: the shipped models give the same prompts either way."},
    {.key = "XEN_HOST", .flag = "--host", .label = "Listen address", .group = Group::model_network, .kind = Kind::text,
     .bounds = {.choices = kHostChoices}, .bind = bind<&serve::Options::host>(), .value_hint = "H", .stub_reads = true, .file = FileScope::model,
     .brief = "Who can reach the API.\n"
         "\n"
         "`0.0.0.0`  any machine on your network\n"
         "`127.0.0.1`  this computer only"},
    {.key = "XEN_PORT", .flag = "--port", .label = "Port", .group = Group::model_network, .kind = Kind::integer, .bounds = {.lo = 1, .hi = 65535},
     .bind = bind<&serve::Options::port>(), .value_hint = "P", .stub_reads = true, .file = FileScope::model,
     .brief = "Port of the OpenAI-compatible API: `http://HOST:PORT/v1`."},
    {.key = "XEN_VISION", .flag = "--vision", .label = "Image input", .group = Group::model_network, .kind = Kind::toggle,
     .bind = bind<&serve::Options::vision>(), .value_hint = "0|1", .needs = {Capability::vision}, .unsupported = Unsupported::refused,
     .moves_memory = true, .file = FileScope::model,
     .brief = "qwen38, the 27B, Muse Glimmer 1.5 and nemochonk: lets requests include images. PNG / JPEG as `data:` URLs, or http(s) links the server downloads, in `image_url` or "
         "`input_image` parts.\n"
         "\n"
         "`on`  load the model's image encoder\n"
         "`off`  text only: image parts are refused\n"
         "\n"
         "Gives: + image input (video on qwen38 and the 27B).\n"
         "Takes: - VRAM per card at the default image size: 0.4 GiB on Qwen4-35B-A3B, 0.5 GiB on the 27B, 0.9 GiB on Muse, 1.1 GiB on nemochonk. qwen38 takes it from the "
         "hot experts, the others from the auto KV pool. - Host RAM: the encoder's weights (0.9 GiB, Muse 3.7 GiB), which come to the cards block by "
         "block, and up to 4 GiB of pictures of past requests."},
    {.key = "XEN_VISION_MAX_PIXELS", .flag = "--vision-max-pixels", .label = "Image size cap", .group = Group::model_network, .kind = Kind::integer,
     .bounds = {.lo = 65536, .hi = 16777216, .choices = kVisionMaxPixelsChoices}, .bind = bind<&serve::Options::vision_max_pixels>(), .unit = "pixels",
     .value_hint = "N", .needs = {Capability::vision}, .moves_memory = true, .file = FileScope::model,
     .brief = "Larger images are scaled down to at most this many pixels before encoding.\n"
         "\n"
         "`1048576`  ~1,024 prompt tokens per image (Muse ~1,337); reads fine print\n"
         "\n"
         "Gives (larger): + detail the model can read in an image.\n"
         "Takes (larger): - prompt tokens and time to first token per image, - VRAM for the image encoder's buffers and the "
         "image rows (on the 27B and Muse from the auto KV pool)."},
    {.key = "XEN_VISION_IMAGES", .flag = "--vision-images", .label = "Images kept encoded", .group = Group::model_network, .kind = Kind::integer,
     .bounds = {.lo = 1, .hi = 256, .choices = kVisionImagesChoices}, .bind = bind<&serve::Options::vision_images>(), .value_hint = "N",
     .needs = {Capability::vision}, .moves_memory = true, .file = FileScope::model,
     .brief = "How many images of the largest size stay encoded on the cards at once. A repeated image is not encoded again. A chat may hold more: "
         "its older images are in the prefix cache, and one that a prompt call needs again is encoded again.\n"
         "\n"
         "Gives (more): + time to first token when images repeat across requests.\n"
         "Takes (more): - VRAM: each takes ~5 MiB (qwen38) or ~10 MiB (27B) per card at the default size."},
    {.key = "XEN_MEDIA_URLS", .flag = "--media-urls", .label = "Images by http(s) link", .group = Group::model_network, .kind = Kind::toggle,
     .bind = bind<&serve::Options::media_urls>(), .value_hint = "0|1", .needs = {Capability::vision}, .file = FileScope::model,
     .brief = "With image input on: requests may link images by `http://` or `https://` URL, and the server downloads them.\n"
         "\n"
         "`on`  links allowed\n"
         "`off`  only `data:` URLs (the image inside the request)\n"
         "\n"
         "Needs: https goes through the system's OpenSSL 3. Without it https links are off."},
    {.key = "XEN_MEDIA_DOMAINS", .flag = "--media-domains", .label = "Image link hosts", .group = Group::model_network, .kind = Kind::text,
     .bounds = {.empty_ok = true}, .names = kMediaDomainsNames, .bind = bind<&serve::Options::media_domains>(), .value_hint = "LIST",
     .needs = {Capability::vision}, .file = FileScope::model,
     .brief = "Host names the server may download images from, comma-separated: `upload.wikimedia.org,example.com`. Checked on every redirect too. "
         "A listed host may be on this machine or the private network (`192.168.0.5`, `camera.lan`).\n"
         "\n"
         "`empty`  any host on the public internet: addresses of this machine, the private network, link-local and multicast are refused\n"
         "\n"
         "Careful: with any host, anyone who can reach the server can make it fetch any public URL."},
    {.key = "XEN_VISION_FFMPEG", .flag = "--vision-ffmpeg", .label = "Video decoder (ffmpeg)", .group = Group::model_network, .kind = Kind::path,
     .bounds = {.empty_ok = true}, .names = kVisionFfmpegNames, .bind = bind<&serve::Options::vision_ffmpeg>(), .value_hint = "PATH",
     .needs = {Capability::vision}, .file = FileScope::model, .path = PathRole::program,
     .brief = "With image input on: requests may also include videos (`video_url` parts: mp4, webm, mov, ... as `data:` or http(s) URLs). This ffmpeg "
         "program decodes them.\n"
         "\n"
         "`ffmpeg`  the one on PATH, else the first of /usr/bin, /usr/local/bin, /opt/ffmpeg/bin, /snap/bin, ~/bin, ~/.local/bin, "
         "~/.hermes/tools/*/bin\n"
         "`empty`  videos are refused; so is a program that is not found (the log says why)\n"
         "\n"
         "Needs: `ffprobe` beside it or on PATH.\n"
         "Note: a video is read only from mp4 / mov, webm / mkv, avi, MPEG-TS / PS, flv and ogg files with common codecs. ffmpeg "
         "gets only PATH and LD_LIBRARY_PATH of the server's environment, at most 4 GiB of data and 600 s of CPU per run, and no "
         "network where `unshare --map-root-user --net` runs (else the start log says so). A request's images and videos get five "
         "minutes together; past that the next one is refused (400)."},
    {.key = "XEN_VIDEO_MAX_PIXELS", .flag = "--video-max-pixels", .label = "Video pixel budget", .group = Group::model_network, .kind = Kind::integer,
     .bounds = {.lo = 65536, .hi = 268435456, .choices = kVideoMaxPixelsChoices}, .bind = bind<&serve::Options::video_max_pixels>(), .unit = "pixels",
     .value_hint = "N", .needs = {Capability::vision}, .file = FileScope::model,
     .brief = "Pixel budget of one video over all its sampled frames. Longer videos get smaller frames.\n"
         "\n"
         "`25165824`  the model's default: at most ~12,300 prompt tokens per video\n"
         "\n"
         "Note: each frame also stays under the image size cap."},
    {.key = "XEN_VIDEO_FPS", .flag = "--video-fps", .label = "Video frames per second", .group = Group::model_network, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 30, .choices = kVideoFpsChoices, .lo_open = true}, .bind = bind<&serve::Options::video_fps>(), .unit = "fps",
     .value_hint = "F", .needs = {Capability::vision}, .file = FileScope::model,
     .brief = "Frames taken per second of video: at least 4 and at most 768 per video. Two frames become one picture of tokens.\n"
         "\n"
         "`2`  the model's default\n"
         "\n"
         "Tip: lower = fewer tokens and a faster first token."},
    {.key = "XEN_MEDIA_TIMEOUT", .flag = "--media-timeout", .label = "Image download timeout", .group = Group::model_network, .kind = Kind::real,
     .bounds = {.lo = 0, .hi = 600, .choices = kMediaTimeoutChoices, .lo_open = true}, .bind = bind<&serve::Options::media_timeout_s>(), .unit = "s",
     .value_hint = "S", .needs = {Capability::vision}, .file = FileScope::model,
     .brief = "Seconds all of a request's downloads may take together: connect, redirects and bodies. A slower link gets HTTP 400.\n"
         "\n"
         "Note: a request's downloads also share one size cap of 256 MiB."},
};

}  // namespace

std::span<const Setting> model_network() { return kEntries; }

}  // namespace xenithium::settings::entries
