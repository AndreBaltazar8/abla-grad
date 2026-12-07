# Rounds of expert iteration: sample answers to the training tasks, keep the ones the sandboxed tests pass, fine-tune
# on them with `abla-grad train --sft`, evaluate the result on the held-out tasks and promote it only if it does better.
# Every round appends its numbers to WORK/rounds.jsonl (pass rates, answer lengths, how many were verified, whether it
# was promoted) so behavior can be followed across rounds.
#   python3 round.py --checkpoint CKPT --tasks TASKS.jsonl --work DIR [--rounds 1] [--samples 4] [--temperature 0.8]
#       [--backend hf|openai --url URL --serve-cmd 'restart the endpoint on {checkpoint}'] [--train-args '...']
import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import tasks as taskstore  # noqa: E402
import verify  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def sampler_for(a, checkpoint):
    import sample
    if a.backend == "hf":
        return sample.HfSampler(checkpoint, json.loads(a.template_kwargs), a.max_new_tokens)
    if a.serve_cmd:
        subprocess.run(a.serve_cmd.format(checkpoint=checkpoint), shell=True, check=True)
    return sample.OpenAiSampler(a.url, max_new_tokens=a.max_new_tokens)


def save_answers(path, tasks, answers, results):
    with open(path, "w") as f:
        for t, ans, res in zip(tasks, answers, results):
            for x, (ok, out) in zip(ans, res):
                f.write(json.dumps({"task": t["id"], "passed": ok, "answer": x, "check": out[-500:]}) + "\n")


def evaluate(sampler, tasks, path):
    answers = sampler.sample([t["prompt"] for t in tasks], n=1, temperature=0.0)
    results = [[verify.check(t, ans[0])] for t, ans in zip(tasks, answers)]
    save_answers(path, tasks, answers, results)
    passed = [r[0][0] for r in results]
    lengths = [len(ans[0]) for ans in answers]
    return sum(passed) / max(len(tasks), 1), sum(lengths) / max(len(lengths), 1)


def run_round(a, r, checkpoint, heldout_score, log):
    work = os.path.join(a.work, f"round-{r}")
    os.makedirs(work, exist_ok=True)
    train = taskstore.load(a.tasks, "train")
    heldout = taskstore.load(a.tasks, "heldout")
    t0 = time.time()
    sampler = sampler_for(a, checkpoint)
    if heldout_score is None:
        heldout_score, _ = evaluate(sampler, heldout, os.path.join(work, "heldout-before.jsonl"))
        log({"round": r, "event": "baseline", "checkpoint": checkpoint, "heldout_pass1": heldout_score})
    answers = sampler.sample([t["prompt"] for t in train], n=a.samples, temperature=a.temperature)
    sampler.close()
    verified, solved, total, lengths = [], 0, 0, []
    results = [[verify.check(t, x) for x in ans] for t, ans in zip(train, answers)]
    save_answers(os.path.join(work, "samples.jsonl"), train, answers, results)
    for t, ans, res in zip(train, answers, results):
        good = []
        for x, (ok, _) in zip(ans, res):
            total += 1
            lengths.append(len(x))
            if ok:
                good.append(x)
        if good:
            solved += 1
            # the shortest few distinct passing answers
            for x in sorted(set(good), key=len)[: a.per_task]:
                verified.append({"messages": [{"role": "user", "content": t["prompt"]}], "completion": x})
    sample_time = time.time() - t0
    stats = {"round": r, "train_tasks": len(train), "train_pass_at_k": solved / max(len(train), 1), "samples": total,
             "verified": len(verified), "mean_answer_chars": sum(lengths) / max(len(lengths), 1), "sample_seconds": round(sample_time)}
    if not verified:
        log({**stats, "event": "nothing verified", "promoted": False})
        return checkpoint, heldout_score
    data = os.path.join(work, "verified.jsonl")
    with open(data, "w") as f:
        for v in verified:
            f.write(json.dumps(v) + "\n")
    absf = os.path.join(work, "verified.absf")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "build_sft.py"), "chat", checkpoint, data, absf,
                    "--len", str(a.length)] + (["--template-kwargs", a.template_kwargs] if a.template_kwargs != "{}" else []), check=True)
    steps = max(1, math.ceil(len(verified) * a.epochs / a.batch))
    candidate = os.path.join(work, "checkpoint")
    cmd = [os.path.join(ROOT, "build", "abla-grad"), "train", "--init", checkpoint, "--sft", absf, "--steps", str(steps), "--batch",
           str(a.batch), "--lr", str(a.lr), "--wd", "0", "--save", candidate] + shlex.split(a.train_args)
    if a.gpu_lock:
        cmd = [os.path.join(ROOT, "tools", "gpu-lock.sh"), "-t", str(a.gpu_lock), "--"] + cmd
    t1 = time.time()
    with open(os.path.join(work, "train.log"), "w") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
    train_time = time.time() - t1
    sampler = sampler_for(a, candidate)
    score, answer_chars = evaluate(sampler, heldout, os.path.join(work, "heldout-after.jsonl"))
    sampler.close()
    promoted = score >= heldout_score + a.margin
    log({**stats, "event": "trained", "steps": steps, "train_seconds": round(train_time), "heldout_before": heldout_score,
         "heldout_after": score, "heldout_answer_chars": answer_chars, "promoted": promoted, "candidate": candidate})
    return (candidate, score) if promoted else (checkpoint, heldout_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--length", type=int, default=512, help="fine-tuning rows, in tokens")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--margin", type=float, default=0.0, help="the held-out gain a candidate needs to be promoted")
    ap.add_argument("--train-args", default="--precision bf16 --moments bf16 --recompute 1")
    ap.add_argument("--gpu-lock", type=int, default=0, help="run training under tools/gpu-lock.sh with this hold (seconds)")
    ap.add_argument("--backend", choices=["hf", "openai"], default="hf")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--serve-cmd", default="")
    ap.add_argument("--template-kwargs", default="{}", help='chat template options, e.g. {"enable_thinking": false}')
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    path = os.path.join(a.work, "rounds.jsonl")

    def log(entry):
        entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)

    checkpoint, score = a.checkpoint, None
    for r in range(a.rounds):
        checkpoint, score = run_round(a, r, checkpoint, score, log)
    print(f"final checkpoint {checkpoint}, held-out pass@1 {score:.3f}")


if __name__ == "__main__":
    main()
