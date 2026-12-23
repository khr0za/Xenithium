#!/usr/bin/env python3
# Extract GLM-5.3-Flash IQ expert bytes and gguf-py reference values for the moe-iq tests (tests/test_moe_iq_host.cpp).
# Reads the GGUF shards with plain seek + read (no mmap, no GGUFReader). Reads only the headers and the bytes of the
# chosen experts. It stops when MemAvailable < 30 GiB and when a run would read more than 2 GB.
# The expert types come from the file (UD-IQ2_XXS: iq2_xxs / iq2_s gate and up, iq3_xxs / iq4_xs down. UD-IQ4_XS:
# iq3_s / iq4_xs gate and up, iq4_xs / q6_K down).
#
# Two stages, because the computer with the GGUF can be without numpy:
#   python3 -I extract_iq.py raw --gguf DIR --out DIR [--layers 3,11,12,44] [--experts 0,200]
#       Python only. Writes the .xiq files and L{LL}.norm (blk.L.ffn_norm.weight, 4096 fp32).
#   python3 -I extract_iq.py ref --out DIR --llama SRC
#       numpy + SRC/gguf-py. Reads DIR's .xiq and .norm files, writes the .ref files, the .x files and index.json.
#
# Output (DIR):
#   L{LL}_e{EEE}.xiq   header 128 B + raw GGUF bytes of one expert: gate [2048 rows][16 blocks] | up (same) | down
#                      [4096 rows][8 blocks]. Header = 14 little-endian u32 then 9 u64 (see HDR below).
#   L{LL}_e{EEE}.ref   fp32 gguf-py values, in this order: gate rows 0-63, gate rows 1024-1087, up rows 0-63
#                      (each row 4096), down rows 0-63, down rows 4000-4095 (each row 2048).
#   L{LL}.x            fp32 x [32][4096]: z ~ N(0, 1) (seed 1234, the same z for all layers) times blk.L.ffn_norm.weight
#                      (a normalised hidden state has RMS 1 before the norm weight). SWAP POINT: replace with the
#                      golden FFN-norm output of layer L ([rows][4096] fp32) when golden data exists.
#   index.json         the same facts for humans and Python.
import argparse
import json
import os
import struct
import sys

HIDDEN, INTER, EXPERTS, ROWS_X = 4096, 2048, 288, 32
# GGML type -> (IqType value of moe_iq.hpp, block bytes, name)
IQ = {16: (1, 66, "IQ2_XXS"), 22: (3, 82, "IQ2_S"), 18: (4, 98, "IQ3_XXS"), 21: (5, 110, "IQ3_S"), 23: (6, 136, "IQ4_XS"),
      14: (9, 210, "Q6_K")}
F32 = 0
GATE_REF_ROWS = list(range(0, 64)) + list(range(1024, 1088))
UP_REF_ROWS = list(range(0, 64))
DOWN_REF_ROWS = list(range(0, 64)) + list(range(4000, 4096))

MAGIC = 0x45514958  # "XIQE"
# u32 [14]: magic, version, layer, expert, gu_ggml, dn_ggml, gu_iq, dn_iq, gu_bs, dn_bs, hidden, inter, header_bytes, 0
# u64 [9] at byte 56: gate_bytes, up_bytes, down_bytes, gate_off, up_off, down_off (payload offsets in this file),
#      gguf_gate, gguf_up, gguf_down (absolute file offset of this expert in its shard)
HDR_BYTES = 128


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb", buffering=1 << 20)
        self.nread = 0

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        self.nread += n
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def tell(self):
        return self.f.tell()


SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_value(r, t, keep):
    if t in SCALAR:
        b = r.read(SCALAR[t])
        return struct.unpack(FMT[t], b)[0]
    if t == 8:
        return r.string()
    if t == 9:
        et, n = r.u32(), r.u64()
        if et in SCALAR:
            r.read(SCALAR[et] * n)  # skipped (arrays are not needed)
            return None
        for _ in range(n):
            read_value(r, et, False)
        return None
    raise ValueError("unknown GGUF value type %d" % t)


def parse(path):
    r = Reader(path)
    if r.read(4) != b"GGUF":
        sys.exit("%s: not GGUF" % path)
    ver = r.u32()
    if ver != 3:
        sys.exit("%s: GGUF version %d, want 3" % (path, ver))
    nt, nkv = r.u64(), r.u64()
    kv = {}
    for _ in range(nkv):
        k = r.string()
        t = r.u32()
        v = read_value(r, t, True)
        if v is not None:
            kv[k] = v
    tensors = {}
    for _ in range(nt):
        name = r.string()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32()
        off = r.u64()
        tensors[name] = (dims, typ, off)
    align = int(kv.get("general.alignment", 32))
    pos = r.tell()
    data = (pos + align - 1) // align * align
    hdr_read = r.nread
    r.f.close()
    return kv, tensors, align, data, hdr_read


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    return 0.0


MAX_READ = 2 << 30  # at most 2 GB of tensor data for each run


def read_at(path, off, n, stats):
    if stats["bytes"] + n > MAX_READ:
        sys.exit("read cap: %d + %d bytes > %d" % (stats["bytes"], n, MAX_READ))
    with open(path, "rb", buffering=0) as f:
        f.seek(off)
        b = f.read(n)
    if len(b) != n:
        sys.exit("short read in %s at %d" % (path, off))
    stats["bytes"] += n
    return b


def raw(a):
    layers = [int(v) for v in a.layers.split(",")]
    experts = [int(v) for v in a.experts.split(",")]
    shards = sorted(os.path.join(a.gguf, n) for n in os.listdir(a.gguf) if n.endswith(".gguf"))
    if not shards:
        sys.exit("%s: no .gguf file" % a.gguf)
    ma = mem_available_gib()
    if ma < 30.0:  # GGUF reads only with MemAvailable >= 30 GiB
        sys.exit("MemAvailable %.1f GiB < 30 GiB: stop" % ma)
    print("MemAvailable %.1f GiB" % ma)
    os.makedirs(a.out, exist_ok=True)
    stats = {"bytes": 0}

    where = {}  # tensor name -> (shard path, absolute data offset, dims, type)
    for p in shards:
        kv, tensors, align, data, hdr_read = parse(p)
        stats["bytes"] += hdr_read
        print("%s: %d tensors, alignment %d, data start %d, header bytes read %d"
              % (os.path.basename(p), len(tensors), align, data, hdr_read))
        for name, (dims, typ, off) in tensors.items():
            if off % align:
                print("tensor %s: offset %d is not a multiple of %d" % (name, off, align))
            where[name] = (p, data + off, dims, typ)

    for L in layers:
        info = {}
        for s in ("gate", "up", "down"):
            n = "blk.%d.ffn_%s_exps.weight" % (L, s)
            if n not in where:
                sys.exit("tensor %s not found" % n)
            p, off, dims, typ = where[n]
            if typ not in IQ:
                sys.exit("%s: GGML type %d has no expert kernel" % (n, typ))
            wd = [HIDDEN, INTER, EXPERTS] if s != "down" else [INTER, HIDDEN, EXPERTS]
            if dims != wd:
                sys.exit("%s: dims %s, want %s" % (n, dims, wd))
            info[s] = (p, off, typ)
            print("%s: %s, %s, shard %s, data offset %d (mod 64 = %d, mod 4096 = %d)"
                  % (n, IQ[typ][2], dims, os.path.basename(p), off, off % 64, off % 4096))
        gu_t, dn_t = info["gate"][2], info["down"][2]
        if info["up"][2] != gu_t:
            sys.exit("layer %d: gate and up have different types" % L)
        nn = "blk.%d.ffn_norm.weight" % L
        if nn not in where or where[nn][3] != F32 or where[nn][2] != [HIDDEN]:
            sys.exit("%s not found or not F32 [4096]: %s" % (nn, where.get(nn, None) and where[nn][2:]))
        with open(os.path.join(a.out, "L%02d.norm" % L), "wb") as f:
            f.write(read_at(where[nn][0], where[nn][1], HIDDEN * 4, stats))

        gu_iq, gu_bs, _ = IQ[gu_t]
        dn_iq, dn_bs, _ = IQ[dn_t]
        gu_e = INTER * (HIDDEN // 256) * gu_bs  # one expert's gate (or up) bytes
        dn_e = HIDDEN * (INTER // 256) * dn_bs
        for e in experts:
            g_off = info["gate"][1] + e * gu_e
            u_off = info["up"][1] + e * gu_e
            d_off = info["down"][1] + e * dn_e
            hdr = struct.pack("<14I", MAGIC, 1, L, e, gu_t, dn_t, gu_iq, dn_iq, gu_bs, dn_bs, HIDDEN, INTER, HDR_BYTES, 0)
            hdr += struct.pack("<9Q", gu_e, gu_e, dn_e, HDR_BYTES, HDR_BYTES + gu_e, HDR_BYTES + 2 * gu_e,
                               g_off, u_off, d_off)
            assert len(hdr) == HDR_BYTES
            stem = "L%02d_e%03d" % (L, e)
            with open(os.path.join(a.out, stem + ".xiq"), "wb") as f:
                f.write(hdr)
                f.write(read_at(info["gate"][0], g_off, gu_e, stats))
                f.write(read_at(info["up"][0], u_off, gu_e, stats))
                f.write(read_at(info["down"][0], d_off, dn_e, stats))
            print("%s: %s %s, gate/up %d B, down %d B (%s, %s, %s)" % (stem, IQ[gu_t][2], IQ[dn_t][2], gu_e, dn_e,
                  os.path.basename(info["gate"][0]), os.path.basename(info["up"][0]), os.path.basename(info["down"][0])))
    print("total bytes read from the GGUF: %d (%.1f MB)" % (stats["bytes"], stats["bytes"] / 1e6))


def ref(a):
    import numpy as np
    sys.path.insert(0, a.llama + "/gguf-py")
    from gguf.constants import GGMLQuantizationType as QT
    from gguf.quants import dequantize

    index = {"hidden": HIDDEN, "inter": INTER, "rows_x": ROWS_X, "header_bytes": HDR_BYTES,
             "gate_ref_rows": [0, 64, 1024, 1088], "up_ref_rows": [0, 64], "down_ref_rows": [0, 64, 4000, 4096],
             "x_note": "z ~ N(0,1) seed 1234 times blk.L.ffn_norm.weight; swap in golden FFN-norm output later",
             "experts": [], "layers": {}}
    z = np.random.default_rng(1234).standard_normal((ROWS_X, HIDDEN)).astype(np.float32)
    for name in sorted(os.listdir(a.out)):
        if name.endswith(".norm"):
            L = int(name[1:3])
            w = np.fromfile(os.path.join(a.out, name), dtype=np.float32)
            assert w.shape == (HIDDEN,)
            xf = "L%02d.x" % L
            (z * w[None, :]).astype(np.float32).tofile(os.path.join(a.out, xf))
            index["layers"][str(L)] = {"x": xf, "x_rows": ROWS_X, "x_source": "z * blk.%d.ffn_norm.weight" % L}
            print("%s: rms %.4f, min %.4f, max %.4f" % (name, float(np.sqrt(np.mean(w.astype(np.float64) ** 2))),
                                                         float(w.min()), float(w.max())))
    for name in sorted(os.listdir(a.out)):
        if not name.endswith(".xiq"):
            continue
        stem = name[:-4]
        with open(os.path.join(a.out, name), "rb") as f:
            blob = f.read()
        h = struct.unpack("<14I", blob[:56])
        q = struct.unpack("<9Q", blob[56:128])
        assert h[0] == MAGIC and h[10] == HIDDEN and h[11] == INTER and h[12] == HDR_BYTES
        L, e, gu_t, dn_t, gu_bs, dn_bs = h[2], h[3], h[4], h[5], h[8], h[9]
        gu_e, dn_e = q[0], q[2]
        gr = HIDDEN // 256 * gu_bs
        dr = INTER // 256 * dn_bs
        g8 = np.frombuffer(blob, dtype=np.uint8, count=gu_e, offset=q[3]).reshape(INTER, gr)
        u8 = np.frombuffer(blob, dtype=np.uint8, count=gu_e, offset=q[4]).reshape(INTER, gr)
        d8 = np.frombuffer(blob, dtype=np.uint8, count=dn_e, offset=q[5]).reshape(HIDDEN, dr)
        parts = [dequantize(g8[GATE_REF_ROWS].copy(), QT(gu_t)), dequantize(u8[UP_REF_ROWS].copy(), QT(gu_t)),
                 dequantize(d8[DOWN_REF_ROWS].copy(), QT(dn_t))]
        assert parts[0].shape == (128, HIDDEN) and parts[1].shape == (64, HIDDEN) and parts[2].shape == (160, INTER)
        for v in parts:
            assert v.dtype == np.float32 and np.all(np.isfinite(v))
        with open(os.path.join(a.out, stem + ".ref"), "wb") as f:
            for v in parts:
                f.write(np.ascontiguousarray(v).tobytes())
        index["experts"].append({"layer": L, "expert": e, "file": stem + ".xiq", "ref": stem + ".ref",
                                 "gu": QT(gu_t).name, "dn": QT(dn_t).name, "gu_block_bytes": gu_bs,
                                 "dn_block_bytes": dn_bs, "gate_bytes": gu_e, "down_bytes": dn_e,
                                 "gguf_offsets": {"gate": q[6], "up": q[7], "down": q[8]}})
        print("%s: %s %s; |gate ref| max %.4g, |down ref| max %.4g"
              % (stem, QT(gu_t).name, QT(dn_t).name, float(np.abs(parts[0]).max()), float(np.abs(parts[2]).max())))
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["raw", "ref"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gguf", help="raw: the directory with the GGUF shards")
    ap.add_argument("--llama", help="ref: a llama.cpp source tree (gguf-py)")
    ap.add_argument("--layers", default="3,11,12,44")
    ap.add_argument("--experts", default="0,200")
    a = ap.parse_args()
    if a.stage == "raw":
        if not a.gguf:
            sys.exit("raw: --gguf DIR is necessary")
        raw(a)
    else:
        if not a.llama:
            sys.exit("ref: --llama SRC is necessary")
        ref(a)


if __name__ == "__main__":
    main()
