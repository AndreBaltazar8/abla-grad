# The PyTorch reference for `abla-grad train` (training stage 1): a small Llama-style model, f32 on the CPU.
#   python3 train_ref.py init OUT.bin --dim D --layers L --heads H --ffn F [--seed S]   writes the initial weights
#   python3 train_ref.py train INIT.bin DATA.txt --steps N --batch B --seq T [--lr ...]  prints "step i loss x"
# Run inside tools/train-oracle.nix. The weight file and the batch order are the contract with src/train/llama_train.ab:
#   header: b"ABTR", u32 version 1, u32 vocab, dim, layers, heads, ffn, f32 rope base, f32 norm eps;
#   then f32 tensors: wte [V,D]; per layer attn_norm [D], wq, wk, wv, wo [D,D], mlp_norm [D], w1, w3 [F,D], w2 [D,F];
#   final_norm [D], wout [V,D]. Tokens are the data file's bytes (vocab 256); batch b of step s starts at byte
#   ((s * B + b) * T) % (len - T - 1), inputs T bytes from there and targets the next T.
import argparse
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"ABTR"


def names(layers):
    out = ["wte"]
    for l in range(layers):
        out += [f"{l}.attn_norm", f"{l}.wq", f"{l}.wk", f"{l}.wv", f"{l}.wo", f"{l}.mlp_norm", f"{l}.w1", f"{l}.w3", f"{l}.w2"]
    return out + ["final_norm", "wout"]


def shapes(cfg):
    V, D, L, H, Fd = cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["ffn"]
    s = {"wte": (V, D), "final_norm": (D,), "wout": (V, D)}
    for l in range(L):
        s.update({f"{l}.attn_norm": (D,), f"{l}.wq": (D, D), f"{l}.wk": (D, D), f"{l}.wv": (D, D), f"{l}.wo": (D, D),
                  f"{l}.mlp_norm": (D,), f"{l}.w1": (Fd, D), f"{l}.w3": (Fd, D), f"{l}.w2": (D, Fd)})
    return s


def write(path, cfg, params):
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<6I2f", 1, cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"], cfg["ffn"], cfg["base"], cfg["eps"]))
        for n in names(cfg["layers"]):
            f.write(params[n].detach().contiguous().numpy().astype("<f4").tobytes())


def read(path):
    data = open(path, "rb").read()
    assert data[:4] == MAGIC
    version, V, D, L, H, Fd, base, eps = struct.unpack("<6I2f", data[4:36])
    cfg = dict(vocab=V, dim=D, layers=L, heads=H, ffn=Fd, base=base, eps=eps)
    at, params = 36, {}
    for n in names(L):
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


def forward(cfg, p, idx, targets):
    B, T = idx.shape
    D, H, L = cfg["dim"], cfg["heads"], cfg["layers"]
    hd = D // H
    x = p["wte"][idx]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    for l in range(L):
        h = rmsnorm(x, p[f"{l}.attn_norm"], cfg["eps"])
        q = (h @ p[f"{l}.wq"].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ p[f"{l}.wk"].T).view(B, T, H, hd).transpose(1, 2)
        v = (h @ p[f"{l}.wv"].T).view(B, T, H, hd).transpose(1, 2)
        q, k = rope(q, cfg["base"]), rope(k, cfg["base"])
        s = (q @ k.transpose(-1, -2)) * (1.0 / hd**0.5)
        a = s.masked_fill(mask, float("-inf")).softmax(-1) @ v
        x = x + a.transpose(1, 2).reshape(B, T, D) @ p[f"{l}.wo"].T
        h = rmsnorm(x, p[f"{l}.mlp_norm"], cfg["eps"])
        x = x + (F.silu(h @ p[f"{l}.w1"].T) * (h @ p[f"{l}.w3"].T)) @ p[f"{l}.w2"].T
    logits = rmsnorm(x, p["final_norm"], cfg["eps"]) @ p["wout"].T
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))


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
    ap.add_argument("mode", choices=["init", "train"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.mode == "init":
        cfg = dict(vocab=256, dim=a.dim, layers=a.layers, heads=a.heads, ffn=a.ffn, base=10000.0, eps=1e-5)
        params = {}
        for n, shape in shapes(cfg).items():
            params[n] = torch.ones(shape) if len(shape) == 1 else torch.randn(shape) * 0.02
        write(a.paths[0], cfg, params)
        return
    cfg, params = read(a.paths[0])
    data = np.frombuffer(open(a.paths[1], "rb").read(), dtype=np.uint8)
    order = [params[n] for n in names(cfg["layers"])]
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
