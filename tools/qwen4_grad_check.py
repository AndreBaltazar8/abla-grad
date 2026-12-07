# Compares the gradients `abla-grad train` writes on its first step (ABLA_GRAD_TRAIN_DUMP=DIR) with transformers'
# Qwen4ExpForCausalLM at the same weights and batch, tensor by tensor:
#   ABLA_GRAD_TRAIN_DUMP=DIR abla-grad train --init CKPT --tokens TOKENS.u32 --steps 1 --batch B --seq T ...
#   python3 qwen4_grad_check.py CKPT TOKENS.u32 DIR --batch B --seq T [--recurrent]
import argparse
import glob
import os
import re

import numpy as np
import torch
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("tokens")
    ap.add_argument("dump")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--recurrent", action="store_true")
    a = ap.parse_args()
    if a.recurrent:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
        modeling.torch_chunk_gated_delta_rule = modeling.torch_recurrent_gated_delta_rule
    model = Qwen4ExpForCausalLM.from_pretrained(a.ckpt, torch_dtype=torch.float32)
    vocab = model.config.vocab_size
    data = np.fromfile(a.tokens, dtype="<u4").astype(np.int64) % vocab
    T = a.seq
    rows = [data[(b * T) % (len(data) - T - 1):][: T + 1] for b in range(a.batch)]
    x = torch.tensor(np.array([r[:-1] for r in rows]))
    y = torch.tensor(np.array([r[1:] for r in rows]))
    logits = model(input_ids=x, use_cache=False).logits
    torch.nn.functional.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)).backward()
    params = dict(model.named_parameters())
    # abla's gradient buffers: each file covers [its offset, + size)
    regions = []
    for f in glob.glob(os.path.join(a.dump, "grad-*.bin")):
        regions.append((int(re.search(r"grad-(\d+)\.bin", f).group(1)), np.fromfile(f, dtype="<f4")))
    regions.sort(key=lambda r: r[0])

    def ours(offset, count):
        for start, values in regions:
            if start <= offset and offset + count * 4 <= start + values.size * 4:
                i = (offset - start) // 4
                return values[i : i + count]
        raise KeyError(offset)

    def theirs(name):
        if name in params:
            return params[name].grad
        m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name)
        if m:
            e = int(m.group(2))
            if m.group(3) == "down_proj":
                return params[m.group(1) + ".down_proj"].grad[e]
            gu = params[m.group(1) + ".gate_up_proj"].grad[e]
            half = gu.shape[0] // 2
            return gu[:half] if m.group(3) == "gate_proj" else gu[half:]
        m = re.match(r"(.*\.ngram_embedding)\.shard_(\d+)\.weight", name)
        if m:
            return ("shard", m.group(1), int(m.group(2)))
        raise KeyError(name)

    worst = 0.0
    shard_rows = {}
    for line in open(os.path.join(a.dump, "slots.txt")):
        name, offset, count = line.split()
        offset, count = int(offset), int(count)
        mine = ours(offset, count)
        ref = theirs(name)
        if isinstance(ref, tuple):
            # the table's shards follow each other in the order abla lists them
            key = ref[1]
            table = params[key + ".weight"].grad
            start = shard_rows.get(key, 0)
            rows_n = count // table.shape[1]
            shard_rows[key] = start + rows_n
            ref = table[start : start + rows_n]
        ref = ref.detach().reshape(-1).numpy()
        scale = max(np.abs(ref).max(), 1e-12)
        err = np.abs(ref - mine).max() / scale
        worst = max(worst, err)
        if err > 1e-3:
            print(f"{name}: max |diff| / max |grad| = {err:.2e} (grad scale {scale:.2e})")
    print(f"checked {sum(1 for _ in open(os.path.join(a.dump, 'slots.txt')))} tensors; worst relative error {worst:.2e}")


if __name__ == "__main__":
    main()
