"""Deployed-path half of Bench 1011: run a model with its KV cache compressed.

Every key and value projection of every layer goes through the real ShardKV
codec (crates/katgpt-kv/examples/shard_gauge_filter.rs) before attention reads
it. Reported per text family against the uncompressed model:

  retention  share of the next-token predictions the base model gets RIGHT that
             the compressed model still gets right
  agree      share of positions with the same top-1 token
  kl         mean KL(base || compressed), nats
  ppl        perplexity, base -> compressed

  uv run --with torch --with transformers --with numpy \
    scripts/kv_capture/deployed_retention.py --model DIR --filter BIN \
    --calib a.txt --held-out prose=b.txt code=c.rs cjk=d.txt \
    --arms shipped:3:4 fitted:3:4 mean:3:4
"""
import argparse
import struct
import subprocess

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_kv_capture import adjacent_pairs, read_ids


def rotate_half_layout(x):
    return np.concatenate([x[..., 0::2], x[..., 1::2]], axis=-1)


class Filter:
    def __init__(self, binary, arm, header, theta, calib):
        self.p = subprocess.Popen(
            [binary] + arm.split(":"), stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.p.stdin.write(struct.pack("<4I", *header) + struct.pack("<f", theta))
        for k, v in calib:
            self.p.stdin.write(k.astype("<f4").tobytes())
            self.p.stdin.write(v.astype("<f4").tobytes())
        self.p.stdin.flush()

    def __call__(self, cell, lane, x):
        self.p.stdin.write(struct.pack("<3I", cell, lane, len(x)) + x.astype("<f4").tobytes())
        self.p.stdin.flush()
        raw = self.p.stdout.read(x.size * 4)
        if len(raw) != x.size * 4:
            raise SystemExit("filter died")
        return np.frombuffer(raw, "<f4").reshape(x.shape)

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--filter", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--held-out", nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--calib-tokens", type=int, default=2048)
    ap.add_argument("--held-tokens", type=int, default=1024)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    cfg = model.config
    n_kv = cfg.num_key_value_heads
    d = cfg.hidden_size // cfg.num_attention_heads
    theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]
    layers = [m.self_attn for m in model.model.layers]
    held = [(s.split("=", 1)[0], read_ids(tok, s.split("=", 1)[1], a.held_tokens)) for s in a.held_out]

    mode = {"rows": {}, "filter": None}

    def hook(layer, lane):
        def run(_m, _i, out):
            x = out[0].numpy()
            if mode["filter"] is None:
                mode["rows"][(layer, lane)] = x.copy()
                return None
            y = np.empty_like(x)
            for h in range(n_kv):
                part = x[:, h * d : (h + 1) * d]
                cell = layer * n_kv + h
                if lane == 0:
                    got = rotate_half_layout(mode["filter"](cell, 0, adjacent_pairs(part)))
                else:
                    got = mode["filter"](cell, 1, part)
                y[:, h * d : (h + 1) * d] = got
            return torch.from_numpy(y)[None]

        return run

    for i, att in enumerate(layers):
        att.k_proj.register_forward_hook(hook(i, 0))
        att.v_proj.register_forward_hook(hook(i, 1))

    def logp(ids):
        with torch.no_grad():
            return torch.log_softmax(model(torch.tensor([ids])).logits[0, :-1], dim=-1)

    logp(read_ids(tok, a.calib, a.calib_tokens))
    calib = []
    for i in range(len(layers)):
        for h in range(n_kv):
            s = slice(h * d, (h + 1) * d)
            calib.append((adjacent_pairs(mode["rows"][(i, 0)][:, s]), mode["rows"][(i, 1)][:, s]))
    base = {name: logp(ids) for name, ids in held}

    print("| arm (kind:key bits:value group) | family | retention | agree | kl | ppl |")
    print("|---|---|---|---|---|---|")
    header = (len(calib), d, a.calib_tokens, a.held_tokens)
    for arm in a.arms:
        mode["filter"] = Filter(a.filter, arm, header, float(theta), calib)
        for name, ids in held:
            p, q, y = base[name], logp(ids), torch.tensor(ids[1:])
            right = p.argmax(-1) == y
            keep = (q.argmax(-1) == y)[right].float().mean().item()
            agree = (q.argmax(-1) == p.argmax(-1)).float().mean().item()
            kl = (p.exp() * (p - q)).sum(-1).mean().item()
            ppl = [torch.exp(-z.gather(1, y[:, None]).mean()).item() for z in (p, q)]
            print("| %s | %s | %.3f | %.3f | %.3f | %.2f -> %.2f |" % (arm, name, keep, agree, kl, ppl[0], ppl[1]), flush=True)
        mode["filter"].close()


if __name__ == "__main__":
    main()
