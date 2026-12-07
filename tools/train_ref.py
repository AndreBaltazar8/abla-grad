# The PyTorch reference for `abla-grad train` (training stage 1): a small Llama-style model, f32 on the CPU.
#   python3 train_ref.py init OUT.bin --dim D --layers L --heads H --ffn F [--seed S]   writes the initial weights
#   python3 train_ref.py train INIT.bin DATA.txt --steps N --batch B --seq T [--lr ...]  prints "step i loss x"
#   python3 train_ref.py hf CHECKPOINT_DIR TOKENS.u32 --steps N ...   the same from a Hugging Face Llama/Qwen3 checkpoint
#   python3 train_ref.py tokenize TOKENIZER.json TEXT OUT.u32         token ids as little-endian u32 (--tokens data)
# Run inside tools/train-oracle.nix. The weight file and the batch order are the contract with src/train/llama_train.ab:
#   header: b"ABTR", u32 version 3, u32 vocab, dim, layers, heads, kv_heads, head_dim, ffn, flags (1: q/k RMSNorm per
#   head as Qwen3, 2: output tied to wte), f32 rope base, f32 norm eps, u32 experts, top_k; then f32 tensors: wte [V,D];
#   per layer attn_norm [D], wq [H*hd,D], wk, wv [KV*hd,D], wo [D,H*hd], (q_norm, k_norm [hd]), mlp_norm [D], then
#   w1, w3 [F,D], w2 [D,F], or with experts router [E,D], w1, w3 [E,F,D], w2 [E,D,F]; final_norm [D], (wout [V,D]
#   unless tied). An MoE layer routes each token to the top_k of softmax(router x), weights renormalized to sum 1. Tokens are the data file's bytes (vocab 256); batch b of step s starts at byte
#   ((s * B + b) * T) % (len - T - 1), inputs T bytes from there and targets the next T.
import argparse
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"ABTR"


HEADER = "<9I2f2I"
HEADER_BYTES = 4 + struct.calcsize(HEADER)


def names(cfg):
    out = ["wte"]
    for l in range(cfg["layers"]):
        out += [f"{l}.attn_norm", f"{l}.wq", f"{l}.wk", f"{l}.wv", f"{l}.wo"]
        if cfg["flags"] & 1:
            out += [f"{l}.q_norm", f"{l}.k_norm"]
        out += [f"{l}.mlp_norm"] + ([f"{l}.router"] if cfg.get("experts", 0) else []) + [f"{l}.w1", f"{l}.w3", f"{l}.w2"]
    return out + ["final_norm"] + ([] if cfg["flags"] & 2 else ["wout"])


def shapes(cfg):
    V, D, L, H, KV, hd, Fd = cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["ffn"]
    s = {"wte": (V, D), "final_norm": (D,), "wout": (V, D)}
    for l in range(L):
        s.update({f"{l}.attn_norm": (D,), f"{l}.wq": (H * hd, D), f"{l}.wk": (KV * hd, D), f"{l}.wv": (KV * hd, D),
                  f"{l}.wo": (D, H * hd), f"{l}.q_norm": (hd,), f"{l}.k_norm": (hd,),
                  f"{l}.mlp_norm": (D,), f"{l}.w1": (Fd, D), f"{l}.w3": (Fd, D), f"{l}.w2": (D, Fd)})
        E = cfg.get("experts", 0)
        if E:
            s.update({f"{l}.router": (E, D), f"{l}.w1": (E, Fd, D), f"{l}.w3": (E, Fd, D), f"{l}.w2": (E, D, Fd)})
    return s


def write(path, cfg, params):
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack(HEADER, 3, cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["kv_heads"],
                                    cfg["head_dim"], cfg["ffn"], cfg["flags"], cfg["base"], cfg["eps"], cfg.get("experts", 0),
                                    cfg.get("top_k", 0)))
        for n in names(cfg):
            f.write(params[n].detach().contiguous().numpy().astype("<f4").tobytes())


def read(path):
    data = open(path, "rb").read()
    assert data[:4] == MAGIC
    version, V, D, L, H, KV, hd, Fd, flags, base, eps, E, K = struct.unpack(HEADER, data[4:HEADER_BYTES])
    assert version == 3
    cfg = dict(vocab=V, dim=D, layers=L, heads=H, kv_heads=KV, head_dim=hd, ffn=Fd, flags=flags, base=base, eps=eps, experts=E, top_k=K)
    at, params = HEADER_BYTES, {}
    for n in names(cfg):
        shape = shapes(cfg)[n]
        count = int(np.prod(shape))
        params[n] = torch.from_numpy(np.frombuffer(data, "<f4", count, at).copy()).reshape(shape).requires_grad_(True)
        at += 4 * count
    assert at == len(data)
    return cfg, params


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, base):  # x [B, H, T, hd], rotate-half (NeoX) pairs (i, i + hd/2)
    T, hd = x.shape[2], x.shape[3]
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def moe(h, p, l, k):
    probs = (h @ p[f"{l}.router"].T).softmax(-1)
    top_w, top_i = probs.topk(k, dim=-1)
    top_w = top_w / top_w.sum(-1, keepdim=True)
    out = torch.zeros_like(h)
    for e in range(p[f"{l}.router"].shape[0]):
        rows, slot = (top_i == e).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        xe = h[rows]
        ye = (F.silu(xe @ p[f"{l}.w1"][e].T) * (xe @ p[f"{l}.w3"][e].T)) @ p[f"{l}.w2"][e].T
        out = out.index_add(0, rows, ye * top_w[rows, slot][:, None])
    return out


def forward(cfg, p, idx, targets):
    B, T = idx.shape
    D, H, KV, hd, L = cfg["dim"], cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["layers"]
    x = p["wte"][idx]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    for l in range(L):
        h = rmsnorm(x, p[f"{l}.attn_norm"], cfg["eps"])
        q = (h @ p[f"{l}.wq"].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ p[f"{l}.wk"].T).view(B, T, KV, hd).transpose(1, 2)
        v = (h @ p[f"{l}.wv"].T).view(B, T, KV, hd).transpose(1, 2)
        if cfg["flags"] & 1:
            q, k = rmsnorm(q, p[f"{l}.q_norm"], cfg["eps"]), rmsnorm(k, p[f"{l}.k_norm"], cfg["eps"])
        q, k = rope(q, cfg["base"]), rope(k, cfg["base"])
        k, v = k.repeat_interleave(H // KV, dim=1), v.repeat_interleave(H // KV, dim=1)
        s = (q @ k.transpose(-1, -2)) * (1.0 / hd**0.5)
        a = s.masked_fill(mask, float("-inf")).softmax(-1) @ v
        x = x + a.transpose(1, 2).reshape(B, T, H * hd) @ p[f"{l}.wo"].T
        h = rmsnorm(x, p[f"{l}.mlp_norm"], cfg["eps"])
        if cfg.get("experts", 0):
            x = x + moe(h.reshape(B * T, D), p, l, cfg["top_k"]).view(B, T, D)
        else:
            x = x + (F.silu(h @ p[f"{l}.w1"].T) * (h @ p[f"{l}.w3"].T)) @ p[f"{l}.w2"].T
    logits = rmsnorm(x, p["final_norm"], cfg["eps"]) @ p["wte" if cfg["flags"] & 2 else "wout"].T
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))


def load_hf(path):
    import json
    import os
    from safetensors.torch import load_file
    c = json.load(open(os.path.join(path, "config.json")))
    heads = c["num_attention_heads"]
    cfg = dict(vocab=c["vocab_size"], dim=c["hidden_size"], layers=c["num_hidden_layers"], heads=heads,
               kv_heads=c.get("num_key_value_heads", heads), head_dim=c.get("head_dim") or c["hidden_size"] // heads,
               ffn=c["intermediate_size"], flags=(1 if c["model_type"] == "qwen3" else 0) | (2 if c.get("tie_word_embeddings") else 0),
               base=float(c.get("rope_theta", 10000.0)), eps=float(c["rms_norm_eps"]))
    index = os.path.join(path, "model.safetensors.index.json")
    shards = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
    raw = {}
    for shard in shards:
        raw.update(load_file(os.path.join(path, shard)))
    hf = {"wte": "model.embed_tokens.weight", "final_norm": "model.norm.weight", "wout": "lm_head.weight"}
    for l in range(cfg["layers"]):
        a = f"model.layers.{l}."
        hf.update({f"{l}.attn_norm": a + "input_layernorm.weight", f"{l}.wq": a + "self_attn.q_proj.weight",
                   f"{l}.wk": a + "self_attn.k_proj.weight", f"{l}.wv": a + "self_attn.v_proj.weight",
                   f"{l}.wo": a + "self_attn.o_proj.weight", f"{l}.q_norm": a + "self_attn.q_norm.weight",
                   f"{l}.k_norm": a + "self_attn.k_norm.weight", f"{l}.mlp_norm": a + "post_attention_layernorm.weight",
                   f"{l}.w1": a + "mlp.gate_proj.weight", f"{l}.w3": a + "mlp.up_proj.weight", f"{l}.w2": a + "mlp.down_proj.weight"})
    params = {n: raw[hf[n]].float().clone().requires_grad_(True) for n in names(cfg)}
    return cfg, params


def batch(data, step, B, T):
    span = len(data) - T - 1
    xs, ys = [], []
    for b in range(B):
        off = ((step * B + b) * T) % span
        xs.append(data[off : off + T])
        ys.append(data[off + 1 : off + T + 1])
    return torch.tensor(np.array(xs), dtype=torch.long), torch.tensor(np.array(ys), dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["init", "train", "hf", "tokenize"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=384)
    ap.add_argument("--kv-heads", type=int, default=0, help="0: as many as --heads")
    ap.add_argument("--head-dim", type=int, default=0, help="0: dim / heads")
    ap.add_argument("--flags", type=int, default=0, help="1: q/k norm, 2: tied output")
    ap.add_argument("--experts", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.mode == "init":
        cfg = dict(vocab=256, dim=a.dim, layers=a.layers, heads=a.heads, kv_heads=a.kv_heads or a.heads,
                   head_dim=a.head_dim or a.dim // a.heads, ffn=a.ffn, flags=a.flags, base=10000.0, eps=1e-5,
                   experts=a.experts, top_k=a.top_k)
        params = {}
        for n, shape in shapes(cfg).items():
            params[n] = torch.ones(shape) if len(shape) == 1 else torch.randn(shape) * 0.02
        write(a.paths[0], cfg, params)
        return
    if a.mode == "tokenize":
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(a.paths[0]).encode(open(a.paths[1], encoding="utf-8").read()).ids
        np.array(ids, dtype="<u4").tofile(a.paths[2])
        print(f"{len(ids)} tokens")
        return
    if a.mode == "hf":
        cfg, params = load_hf(a.paths[0])
        data = np.fromfile(a.paths[1], dtype="<u4").astype(np.int64)
    else:
        cfg, params = read(a.paths[0])
        data = np.frombuffer(open(a.paths[1], "rb").read(), dtype=np.uint8)
    order = [params[n] for n in names(cfg)]
    opt = torch.optim.AdamW(order, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.wd, foreach=False)
    for step in range(a.steps):
        x, y = batch(data, step, a.batch, a.seq)
        opt.zero_grad(set_to_none=False)
        loss = forward(cfg, params, x, y)
        loss.backward()
        opt.step()
        print(f"step {step} loss {loss.item():.7f}", flush=True)


if __name__ == "__main__":
    main()
