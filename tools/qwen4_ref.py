# The PyTorch reference for training Qwen4 (GGUF arch qwen4exp) with `abla-grad train`: Hugging Face transformers'
# Qwen4ExpForCausalLM (a Python with transformers >= 5.17 and torch; CPU), f32.
#   python3 qwen4_ref.py toy OUT_DIR [--layers L ...]     a random toy checkpoint using every block type (DeltaNet, QSA
#                                                        attention, MoE with a shared expert, PLE, hyper-connections)
#   python3 qwen4_ref.py train CKPT_DIR TOKENS.u32 --steps N --batch B --seq T [--lr X] [--wd X]   prints "step i loss x"
# Tokens are little-endian u32 ids (taken modulo the vocabulary); batch b of step s starts at token
# ((s * B + b) * T) % (count - T - 1), as tools/train_ref.py's batches. AdamW: betas (0.9, 0.95), eps 1e-8.
import argparse
import os

import numpy as np
import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM


def toy_config(a):
    types = [("qwen_sparse_attention" if (i + 1) % a.attn_every == 0 else "linear_attention") for i in range(a.layers)]
    return Qwen4ExpTextConfig(
        vocab_size=a.vocab, hidden_size=a.dim, num_hidden_layers=a.layers, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25,
                                      "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=48, num_experts_per_tok=a.top_k,
        num_experts=a.experts, layer_types=types, hc_count=4, hc_lowrank=16, ple_layer_ids=[a.ple_layer] if a.ple_layer else [], ple_embed_dim=32,
        ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8, indexer_n_heads=a.idx_heads, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=a.budget, indexer_compress_ratio=4, eos_token_id=1, bos_token_id=1, tie_word_embeddings=False,
        max_position_embeddings=4096, rms_norm_eps=1e-6)


def batch(data, step, B, T):
    span = len(data) - T - 1
    rows = [data[((step * B + b) * T) % span:][: T + 1] for b in range(B)]
    x = torch.tensor(np.array([r[:-1] for r in rows]), dtype=torch.long)
    y = torch.tensor(np.array([r[1:] for r in rows]), dtype=torch.long)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["toy", "train"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sft", default="", help="fine-tuning examples (tools/rsi/build_sft.py) in place of TOKENS")
    ap.add_argument("--recurrent", action="store_true", help="the DeltaNet recurrence token by token, as abla-grad runs it, "
                    "instead of transformers' chunked form (equal math, other rounding)")
    ap.add_argument("--idx-heads", type=int, default=2, help="the QSA indexer's query heads (few heads give exact zero-score ties, "
                    "whose topk order torch leaves unspecified)")
    ap.add_argument("--budget", type=int, default=256, help="the QSA indexer's token budget (top budget / 4 blocks)")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--attn-every", type=int, default=4, help="every n-th layer is QSA attention, the rest Gated DeltaNet")
    ap.add_argument("--ple-layer", type=int, default=2, help="the 1-based layer with the PLE n-gram embedding; 0: none")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.mode == "toy":
        model = Qwen4ExpForCausalLM(toy_config(a)).float()
        # every parameter random (HF zero-initializes the norm offsets and the router, which would tie the routing)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("A_log") or name.endswith("dt_bias"):
                    continue
                if name.endswith("linear_attn.norm.weight"):
                    p.copy_(1.0 + 0.1 * torch.randn_like(p))
                elif "conv1d" in name:
                    p.copy_(0.3 * torch.randn_like(p))
                elif p.ndim == 1 or "norm" in name:
                    p.copy_(0.1 * torch.randn_like(p))
                else:
                    p.copy_(torch.randn_like(p) / max(p.shape[-1], 1) ** 0.5)
        model.save_pretrained(a.paths[0], safe_serialization=True)
        print("parameters", sum(p.numel() for p in model.parameters()))
        return
    if a.recurrent:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
        modeling.torch_chunk_gated_delta_rule = modeling.torch_recurrent_gated_delta_rule
    model = Qwen4ExpForCausalLM.from_pretrained(a.paths[0], torch_dtype=torch.float32)
    model.train()
    vocab = model.config.vocab_size
    data = (np.fromfile(a.paths[1], dtype="<u4").astype(np.int64) % vocab) if not a.sft else None
    if a.sft:
        raw = open(a.sft, "rb").read()
        _, length, count = np.frombuffer(raw[4:16], dtype="<u4")
        toks = np.frombuffer(raw, "<u4", count * length, 16).reshape(count, length).astype(np.int64)
        mask = np.frombuffer(raw, np.uint8, count * length, 16 + 4 * count * length).reshape(count, length)
    params = [p for p in model.parameters()]
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=a.wd, foreach=False)
    for step in range(a.steps):
        if a.sft:
            rows = [(step * a.batch + b) % count for b in range(a.batch)]
            x = torch.tensor(toks[rows, :-1])
            y = torch.tensor(np.where(mask[rows, 1:] != 0, toks[rows, 1:], -100))
        else:
            x, y = batch(data, step, a.batch, a.seq)
        opt.zero_grad(set_to_none=False)
        logits = model(input_ids=x, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab).float(), y.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        print(f"step {step} loss {loss.item():.7f}", flush=True)


if __name__ == "__main__":
    main()
