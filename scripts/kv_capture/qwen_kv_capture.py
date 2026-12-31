"""Capture real pre-RoPE attention rows for the ShardKV gauge ladder (Bench 1011).

Writes one little-endian file, read by
crates/katgpt-kv/tests/bench_1011_shard_gauge_ladder.rs:

  magic "SGAUGE01"
  u32 x 8: n_cells, head_dim, d_model, n_seqs, q_heads_per_kv, 0, 0, 0
  f32 rope_theta
  u32 x n_seqs: sequence lengths (sequence 0 calibrates, the rest are held out)
  per cell (one KV head of one layer):
    u32 layer, u32 kv_head
    f32 [head_dim, head_dim]  Gram of W_O over every query head sharing the KV head
    f32 [head_dim, head_dim]  Gram of W_O of the first of those query heads
    per sequence: f32 [len, head_dim] keys, values, queries (that first head)

Keys and queries are taken BEFORE RoPE and re-ordered from the rotate-half
layout (i, i + d/2) to the adjacent-pair layout (2i, 2i + 1) that `RopeFreqs`
uses, so the reader applies the rotation itself.

  uv run --with torch --with transformers --with numpy \
    scripts/kv_capture/qwen_kv_capture.py --model DIR --out FILE \
    --calib a.txt --held-out prose=b.txt code=c.rs other=d.txt
"""
import argparse
import struct

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_ids(tok, path, n):
    with open(path, encoding="utf-8") as f:
        ids = tok(f.read())["input_ids"][:n]
    if len(ids) < n:
        raise SystemExit("%s: only %d tokens, need %d" % (path, len(ids), n))
    return ids


def adjacent_pairs(x):
    d = x.shape[-1]
    out = np.empty_like(x)
    out[..., 0::2] = x[..., : d // 2]
    out[..., 1::2] = x[..., d // 2 :]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--held-out", nargs="+", required=True, help="name=path")
    ap.add_argument("--layers", default="1,7,14,21,27")
    ap.add_argument("--calib-tokens", type=int, default=2048)
    ap.add_argument("--held-tokens", type=int, default=1024)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    per_kv = cfg.num_attention_heads // n_kv
    d = cfg.hidden_size // cfg.num_attention_heads
    theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
    layers = [int(x) for x in a.layers.split(",")]
    seqs = [read_ids(tok, a.calib, a.calib_tokens)]
    for item in a.held_out:
        seqs.append(read_ids(tok, item.split("=", 1)[1], a.held_tokens))

    rows = {}

    def grab(layer, name):
        def hook(_m, _i, out):
            rows.setdefault((layer, name), []).append(out[0].float().numpy().copy())

        return hook

    for li in layers:
        att = model.model.layers[li].self_attn
        for name in ("q_proj", "k_proj", "v_proj"):
            getattr(att, name).register_forward_hook(grab(li, name))
    with torch.no_grad():
        for ids in seqs:
            model.model(torch.tensor([ids]))

    with open(a.out, "wb") as f:
        f.write(b"SGAUGE01")
        f.write(struct.pack("<8I", len(layers) * n_kv, d, cfg.hidden_size, len(seqs), per_kv, 0, 0, 0))
        f.write(struct.pack("<f", float(theta)))
        f.write(struct.pack("<%dI" % len(seqs), *[len(s) for s in seqs]))
        for li in layers:
            wo = model.model.layers[li].self_attn.o_proj.weight.detach().double().numpy()
            for kv in range(n_kv):
                f.write(struct.pack("<2I", li, kv))
                heads = [wo[:, (kv * per_kv + h) * d : (kv * per_kv + h + 1) * d] for h in range(per_kv)]
                f.write(sum(w.T @ w for w in heads).astype("<f4").tobytes())
                f.write((heads[0].T @ heads[0]).astype("<f4").tobytes())
                q0 = kv * per_kv
                for s in range(len(seqs)):
                    k = rows[(li, "k_proj")][s][:, kv * d : (kv + 1) * d]
                    v = rows[(li, "v_proj")][s][:, kv * d : (kv + 1) * d]
                    q = rows[(li, "q_proj")][s][:, q0 * d : (q0 + 1) * d]
                    f.write(adjacent_pairs(k).astype("<f4").tobytes())
                    f.write(v.astype("<f4").tobytes())
                    f.write(adjacent_pairs(q).astype("<f4").tobytes())
                    if s == 0:
                        mu = k.mean(0)
                        print("layer %2d kv %d carrier energy: keys %.3f values %.3f" % (
                            li, kv, (mu ** 2).sum() / (k ** 2).sum(1).mean(),
                            (v.mean(0) ** 2).sum() / (v ** 2).sum(1).mean()))


if __name__ == "__main__":
    main()
