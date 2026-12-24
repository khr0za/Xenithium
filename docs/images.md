<!-- Changed by khr0za. -->
# Images

`XEN_VISION=1` (`--vision 1`) lets requests hold images. This page has the rules for a client, what images cost, and how
exact they are. Settings: `docs/server-env.md` (`XEN_VISION*`, `XEN_MEDIA_*`).

## What a request can hold

- **Parts:** `{"type": "image_url", "image_url": {"url": ...}}` in the content of a `user` or a `tool` message. A
  `system` message with an image gets HTTP 400.
- **Files:** PNG and JPEG, as a `data:` URL or an http(s) link.
- **Size:** an image over `XEN_VISION_MAX_PIXELS` (1,048,576) is scaled down, with its shape kept. An 8000 x 6000 PNG
  works. A broken file gets HTTP 400 with the cause, and the server goes on.
- **Number:** no limit but the context. A chat may hold more images than stay encoded (`XEN_VISION_IMAGES`): the
  prefix cache holds the older ones.
- **Body:** 256 MiB with images on, 16 MiB with images off.

| Model | Tokens for 1280 x 800 | Tokens for an image at the limit |
|---|---|---|
| Qwen4-35B-A3B, Qwen3.8-27B | 1,000 | about 1,024 |
| Muse-Glimmer-1.5-30B | 1,260 | about 1,337 |

## Clicks: x and y are 0 to 1000, not pixels

Qwen4-35B-A3B, Qwen3.8-27B and Muse-Glimmer-1.5-30B all answer a click with numbers from 0 to 1000, relative to the width
and the height of the image. As pixels they hit 2 of 20 targets. The words "pixels of the screenshot" in the tool do not
change it.

- The client converts: `pixel_x = x / 1000 * width`, `pixel_y = y / 1000 * height`, with the size of its own screenshot.
  A scaling before or in the server does not change the numbers.
- Say it beside each image: "Coordinates are not pixels: x and y are each a number from 0 to 1000, relative to the width
  and the height of the picture."
- One argument `coordinate`, an array `[x, y]`, is the form that the Qwen models write by themselves. With two arguments
  `x` and `y`, Qwen4 wrote both numbers into `x` in 15 of 80 answers.
- Keep the system text short, and let it fit the task. On 98 marked targets Qwen4 hit 97 with 800 characters of system
  text, and 87 with 8,000 characters of rules for an agent. A system text that asks for another task than the user cost 10 more.
- Let the tool ask for the control's name before the coordinate (`name` required, and first in the schema). Name the corners in
  the rule: "[0, 0] is the top left corner of the picture, [1000, 1000] the bottom right corner". Together: 6 more hits of 98.
- A larger picture or a better JPEG quality (75 or 92) gave no clear gain. The standard error of these counts is about 4.
- Use `temperature: 0`. The same request then gives the same click again, so say in the tool's answer where a wrong click went.
- What stays wrong is mostly one of the two scales mixed in (x from 0 to 1000, y in pixels). Transformers with the original
  weights makes such errors too.

### A separate call that only finds the point

An agent with long rules can keep them: it names the control, and a second small call finds the point. On the 98 targets Qwen4
hit 98 this way, in 0.31 s for each call, and it said "not shown" for 96 of 98 controls that were not in the picture. The call
has no history and no tools, `temperature: 0`, thinking off, and:

- system: `You find controls on screenshots. Coordinates are [x, y], not pixels: [0, 0] is the top left corner of the picture,
  [1000, 1000] the bottom right corner, [500, 500] the middle.`
- user, first this text, then the one picture: `Find the control for this step: <description>. First look if the picture shows
  this control. Answer only with JSON: {"shown": true or false, "point_2d": [x, y] or null, "label": "the text on the control"}.`

The question about `shown` has to come first. Without it Qwen4 made up a point for 97 of 98 controls that were not there.

`tools/vision_check/coords.py` measures this for any model (`--locate`: the separate call). `tools/vision_check/loop.py` plays a page of 40 steps with a new
screenshot in each step, and `--cases` checks single requests.

## How an image is encoded

One image runs on one card, two images on two cards at the same time. (Split over two cards, the copies between the
cards cost more than the second card saves.) The encoder's blocks stay in host RAM and come to the card one by one, so that
the VRAM stays with the KV pool.

An image has a name: the SHA-256 of its pixels after scaling, with their size. The prefix cache and the KV store on disk
use it, so a chat with images continues after a restart, and the same picture below another size limit is another
image.

## How exact it is

The weights are BF16. What an encoder adds up stays in fp32: in BF16, Qwen4's image rows were 3% off, and that alone moved
its answers by 0.007 to 0.041 nats per token. `tools/vision_check/vision_ref.py` compares the engine with the model's own
Transformers code on the CPU: the image rows, and the KLD of the tokens that the engine writes.

**Qwen4-35B-A3B needs `XEN_DENSE_SCALES=group32` for pictures.** With the default (one int8 scale for each row of the trunk) it
gave a wrong click with 99% certainty where Transformers and the finer form are right. Measured on two B70 cards at 150 W, BF16
KV, one run:

| Form of Qwen4 | KLD on 5 pictures | Text KLD | tok/s at 1 / 4 / 8 streams | 16K prompt, tok/s |
|---|---|---|---|---|
| int8 trunk with a scale for each row, FP8 experts | 0.054 | 0.0174 | 283 / 644 / 736 | 8,539 |
| int8 trunk and int8 experts with a scale for each 32 weights | 0.029 | 0.0129 | 275 / 598 / 693 | 7,732 |

The picture KLD is over 240 fixed tokens, against the original weights in fp32. Its standard error is 0.014 in the first row and
0.005 in the second. The original weights in BF16 arithmetic have 0.037 on the tokens of an earlier test.

**Qwen3.8-27B and Muse-Glimmer-1.5-30B** have a KLD of 0.0028 and 0.0023 on the same 5 pictures (240 tokens that the engine
wrote), with int8 weights and a scale for each 32. In the separate call
Qwen3.8 hit 96 of 98 targets and Muse 82 of 98.
