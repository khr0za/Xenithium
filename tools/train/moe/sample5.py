"""tok/s of one card's 5-layer share of Qwen4-35B-A3B, in the two forms that the 8 cards hold.

40 layers = 30 linear + 10 full, so six cards hold 4 linear + 1 full and two cards hold
3 linear + 2 full. The slowest card sets the speed of the pipeline. This drives the speed
harness (measure.py, owned by the ft.py session) without a change to it: it only gives it a
config with the layer types of the wanted form, and its own folder for the results.

    CARD_BDF=0000:83:00.0 python sample5.py --measure <folder of measure.py> [--rounds 2]
"""
import argparse
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = {"4 linear + 1 full": slice(0, 5), "3 linear + 2 full": slice(3, 8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--secs", type=float, default=6)
    a = ap.parse_args()
    sys.path.insert(0, a.measure)
    import measure  # imports no torch at the top, so its sampler process can fork first

    measure.HERE = HERE
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    source = json.load(open(measure.CFG["35b"]))
    kinds = list(source["text_config"]["layer_types"])
    for _ in range(a.rounds):
        for name, part in FORMS.items():
            source["text_config"]["layer_types"] = kinds[part]
            path = os.path.join(HERE, "logs", "sample5-config.json")
            with open(path, "w") as f:
                json.dump(source, f)
            measure.CFG["35b"] = path
            full = sum("full" in k or k == "attention" for k in kinds[part])
            print(json.dumps({"form": name, "layer_types": kinds[part], "full_layers": full}), flush=True)
            measure.cmd_layers(types.SimpleNamespace(
                cmd="layers", model="35b", layers=5, batch=[1], ckpt=[1], seq=4096, experts="bmm",
                gdn="stack", sigma=0.8, ple=False, parts=False, secs=a.secs))


if __name__ == "__main__":
    main()
