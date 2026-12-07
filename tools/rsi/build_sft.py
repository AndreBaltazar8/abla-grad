# Writes fine-tuning examples for `abla-grad train --sft` (format: src/train/sft.ab): each example a row of LEN tokens,
# padded with the EOS id, its mask 1 on the tokens to learn (the completion and its end token).
#   python3 build_sft.py chat CHECKPOINT_DIR EXAMPLES.jsonl OUT.absf --len 2048
#       EXAMPLES.jsonl: {"messages": [...chat turns before the answer...], "completion": "the answer"} a line; the
#       prompt is the checkpoint's chat template with the generation prompt, the completion follows it
#   python3 build_sft.py synthetic TOKENS.u32 OUT.absf --len 65 --count 64 --vocab V   (for tests: random masks)
import argparse
import json
import random
import struct

import numpy as np


def write(path, rows, masks, length):
    with open(path, "wb") as f:
        f.write(b"ABSF" + struct.pack("<3I", 1, length, len(rows)))
        f.write(np.array(rows, dtype="<u4").tobytes())
        f.write(np.array(masks, dtype=np.uint8).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["chat", "synthetic"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--template-kwargs", default="{}", help='chat template options, e.g. {"enable_thinking": false}')
    a = ap.parse_args()
    random.seed(a.seed)
    rows, masks = [], []
    if a.mode == "synthetic":
        data = np.fromfile(a.paths[0], dtype="<u4").astype(np.int64)
        if a.vocab:
            data = data % a.vocab
        for i in range(a.count):
            at = random.randrange(0, len(data) - a.len)
            used = random.randrange(a.len // 2, a.len + 1)
            prompt = random.randrange(1, used - 1)
            row = list(data[at : at + used]) + [1] * (a.len - used)
            rows.append(row)
            masks.append([0] * prompt + [1] * (used - prompt) + [0] * (a.len - used))
        write(a.paths[1], rows, masks, a.len)
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.paths[0])
    eos = tok.eos_token_id
    skipped = 0
    for line in open(a.paths[1]):
        ex = json.loads(line)
        prompt = tok.apply_chat_template(ex["messages"], add_generation_prompt=True, tokenize=True, **json.loads(a.template_kwargs))
        if hasattr(prompt, "keys"):
            prompt = prompt["input_ids"]
        completion = tok.encode(ex["completion"], add_special_tokens=False) + [eos]
        if len(prompt) + len(completion) > a.len:
            skipped += 1
            continue
        used = len(prompt) + len(completion)
        rows.append(list(prompt) + completion + [eos] * (a.len - used))
        masks.append([0] * len(prompt) + [1] * len(completion) + [0] * (a.len - used))
    random.shuffle(order := list(range(len(rows))))
    rows, masks = [rows[i] for i in order], [masks[i] for i in order]
    write(a.paths[2], rows, masks, a.len)
    print(f"{len(rows)} examples of {a.len} tokens, {skipped} too long")


if __name__ == "__main__":
    main()
