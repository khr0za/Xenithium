# Muse-Glimmer-1.5: KL divergence check

This check measures KLD(P_ref || P_test) in nats per token, over all 202,048 ids.

- Reference: Muse-Glimmer-1.5-30B-Uncensored, BF16.
- Test: the W8 g32 weights of the same model, run by the engine.
- Pass: the mean is below **0.02** on each text set (code, math, wiki). One set above the limit fails the check.

## Results, 2026-12-23

Two Arc Pro B70 at 150 W, W8 g32 weights, BF16 KV, BF16 card sums, `blueshift-probe`. The setting is `XEN_W8_PF_A8`: the
activations of prompt calls. Speed: one 16,384-token prompt, median of 3. KLD: the highest mean of the sets.

| Model | `off` (BF16) | `group` (INT8, the default) | `row` |
|---|---|---|---|
| Muse-Glimmer-1.5-30B, tok/s | 1,970 | 2,363 | not used |
| Muse-Glimmer-1.5-30B, KLD | 0.0008 (fp32 card sums) | 0.0024 | fails |
| Qwen3.8-27B, tok/s | 1,937 | 2,291 | not used |
| Qwen3.8-27B, KLD of the server's tokens | 0.0013 | 0.0044 | not measured |

With INT8, one Qwen3.8 token of the prose texts has a KLD of 2.29. With BF16 the highest is 0.43.

The README gives 0.0008 for Muse with the default `group`. That is a different test: it uses the tokens that the server
writes after short chat requests. The Muse row above uses the tokens of long prompts.

## The rule

Both sides use the logits after the model's cap: `20 x tanh(raw x 0.19611613513818404 / 20)`. Then a softmax over the
full vocabulary, in fp64. `scripts/muse_kld.py score` refuses a file whose values go outside +-20. For a dump of the
head's raw output, add `--uncapped test` (or `ref`, or `ref,test`), and the script applies the cap.

Each chunk has 512 ids and starts with `<|begin_of_text|>`. The script scores positions 256 to 510, so 20 chunks give
5,100 rows per set.

Do not use the `kld` of `kld_score_row` (src/eval/kld_file.cpp) for the verdict. It skips ids with a reference
log-prob below -16.

## Before you start

- [ ] `python3 scripts/muse_kld.py selftest` prints `selftest ok`.
- [ ] Python with torch, transformers, tokenizers and SymPy. Set `PY` to it below.
- [ ] Disk: a set takes 2.1 GB as `.kld` and 4.1 GB as `.f32`. Do not use `/tmp` if it is a RAM disk.
- [ ] RAM for the Hugging Face run: the checkpoint is 56 GiB. A memory limit of 65 GB leaves almost no room.
      With less RAM, use the engine's BF16 run as the reference.
- [ ] `blueshift-probe` is built. Its command `muse-logits` writes the engine's logits, `[chunks][255][202048]` in fp32. The
      command passed a syntax check only: **it has not run on a card.** The engine rounds each logit to BF16.
- [ ] The kernel tests pass on a card, in this order: `xenithium-test-w8g32`, `xenithium-test-gqa-muse`, then the older
      `xenithium-test-gqa`, `xenithium-test-gqa128`, `xenithium-test-gqa-flint` and `xenithium-test-dflash`. The build log shows no spill.
- [ ] Two free cards on one socket. Select them with `ZE_AFFINITY_MASK`, for example `0,1`.

## 1. Make the token sets

Run in the repo, with `PY`, `REF` and `OUT` set to your own paths. `wiki.test.raw` is the test file of WikiText-2 (raw):

```bash
PY=python3
REF=~/models/Muse-Glimmer-1.5-30B-Uncensored
OUT=~/muse-kld && mkdir -p $OUT

cp wiki.test.raw $OUT/wiki.txt
cat src/text/tokenizer.cpp src/text/jinja.cpp > $OUT/code.txt
$PY - > $OUT/math.txt <<'PYEOF'
import ast, glob, os, sympy
d = os.path.dirname(sympy.__file__)
for p in ("functions/**/*.py", "integrals/*.py", "ntheory/*.py", "series/*.py"):
    for f in sorted(glob.glob(f"{d}/{p}", recursive=True)):
        if "/tests/" in f or "/benchmarks/" in f: continue
        for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and len(s := ast.get_docstring(n) or "") > 400: print(s + "\n")
PYEOF

for s in code math wiki; do $PY scripts/muse_kld.py tokens --model $REF --text $OUT/$s.txt --chunks 20 --out $OUT/$s.tok; done
$PY scripts/muse_kld.py tokens --model $REF --text $OUT/wiki.txt --chunks 1 --ctx 4096 --out $OUT/long.tok
```

The math set is the docstrings of SymPy. The results above used an older state of the two code files. `long` is one chunk of 4,096 ids: the sliding
window is 2,048, so the 512-id chunks never reach it.

## 2. Make the reference

```bash
for s in code math wiki long; do $PY scripts/muse_kld.py hf --model $REF --tokens $OUT/$s.tok --out $OUT/$s.hf.kld; done
```

The model runs in BF16 on the CPU. The head and the cap run in fp32 and fp64.

## 3. Engine BF16 against Hugging Face BF16

Do this step first. It separates an engine error from the loss of W8. Run the probe where the cards are, and copy the
`.f32` files to `$OUT` if that is a different computer:

```bash
for s in code math wiki long; do
  blueshift-probe muse-logits --model $REF --tokens $OUT/$s.tok --out $OUT/$s.bf16.f32 --dense-bytes 2 --kv-bytes 2
done
for s in code math wiki long; do
  $PY scripts/muse_kld.py score --tokens $OUT/$s.tok --ref $OUT/$s.hf.kld --test $OUT/$s.bf16.f32 --max-kld 0.002
done
```

- [ ] All four pass. The limit 0.002 is a choice, one tenth of the final limit: both sides round to BF16, so the result
      is not zero. If a set fails, stop and find the engine error. When only `long` fails, look at the sliding window.
- [ ] The decode path agrees with the prefill path, on one chunk. `DRAFT` is the folder of Muse-Glimmer-1.5-30B-NVFP4-assistant.
      The engine takes 16 rows of one sequence only with a 16-row drafter loaded:

```bash
$PY scripts/muse_kld.py tokens --model $REF --text $OUT/code.txt --chunks 1 --out $OUT/code1.tok
for r in 0 1 4 16; do
  blueshift-probe muse-logits --model $REF --tokens $OUT/code1.tok --out $OUT/code1.r$r.f32 --dense-bytes 2 --kv-bytes 2 --rows $r --drafter $DRAFT
done
for r in 1 4 16; do
  $PY scripts/muse_kld.py score --tokens $OUT/code1.tok --ref $OUT/code1.r0.f32 --test $OUT/code1.r$r.f32 --max-kld 0.002
done
```

## 4. W8 g32 against the reference

```bash
for s in code math wiki long; do
  blueshift-probe muse-logits --model $REF --tokens $OUT/$s.tok --out $OUT/$s.w8.f32 --dense-bytes 1 --kv-bytes 2
done
for s in code math wiki long; do
  $PY scripts/muse_kld.py score --tokens $OUT/$s.tok --ref $OUT/$s.hf.kld --test $OUT/$s.w8.f32
done
```

- [ ] `code`, `math` and `wiki` pass at 0.02.
- [ ] `long` passes at 0.02.
- [ ] For the int8 KV, repeat with `--kv-bytes 1` and report it apart. It is a second change.

If step 2 is not possible, use `$OUT/$s.bf16.f32` as `--ref`. Then the result does not show an error that both engine
runs share, and the report must say so.

## 5. Report

| Set | Rows | KLD mean | KLD p99 | Top-1 same | Perplexity ref / test | Engine BF16 vs HF |
|---|---|---|---|---|---|---|
| code | 5,100 | | | | | |
| math | 5,100 | | | | | |
| wiki | 5,100 | | | | | |
| long | 2,047 | | | | | |

Delete `$OUT` after the report.
