# The kernels loop: a model behind an OpenAI-compatible endpoint (abla-grad serve) proposes a faster kernel.cu for a
# tools/klab task, the task's check.sh verifies and times it against the frozen reference, and the next proposal
# starts from the best passing kernel with the recent attempts' results in its prompt.
#   python3 evolve.py WORKDIR --task-file tools/klab/hgemm/task.txt [--url http://127.0.0.1:18390] [--minutes 60]
# WORKDIR is a work directory made by the task's make.sh. Every attempt is kept in WORKDIR/attempts/NNN/ and logged
# to WORKDIR/attempts.jsonl with its prompt and response, so passing and improving attempts become training data
# for the model that wrote them.
import argparse
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request


def chat(url, model, messages, max_tokens, temperature, effort):
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        choice = json.load(r)["choices"][0]
    message = choice["message"]
    return message.get("content") or "", message.get("reasoning_content") or "", choice.get("finish_reason") or ""


def extract_kernel(text):
    blocks = re.findall(r"```[a-zA-Z+]*\n(.*?)```", text, re.S)
    blocks = [b for b in blocks if "launch_candidate" in b]
    return blocks[-1] if blocks else None


def extract_idea(text):
    m = re.search(r"^\s*IDEA:\s*(.+)$", text, re.M)
    return (m.group(1).strip() if m else "unlabelled attempt")[:120]


def summarize(output):
    """The per-shape lines and the result of a check.sh run, compact."""
    keep = [line for line in output.splitlines()
            if re.search(r"\bok\b|FAIL|RESULT|error:|step matmul|NEW BEST", line)]
    return "\n".join(keep[-45:])


def build_prompt(task, best_kernel, best_report, history):
    recent = "\n".join(f"- {h['idea']}: {h['result']}" for h in history[-8:]) or "- none yet"
    older = [h for h in history[:-8] if not h["result"].startswith("PASS")]
    if older:
        recent = "Earlier failed ideas:\n" + "\n".join(f"- {h['idea']}" for h in older) + "\n\nLatest:\n" + recent
    return f"""{task}

## The current best kernel.cu
```cuda
{best_kernel}```

## Its check.sh report (per shape: dimensions, op(A)/op(B) transposes, correctness, its time vs the reference,
TFLOPS, speedup)
```
{best_report}
```

## Recent attempts (newest last)
{recent}

Propose ONE focused change that should make the weighted total faster, guided by the report (which shapes are slow,
and why). Do not repeat an attempt that already failed. Reply with a first line `IDEA: <one sentence>`, then the
complete new kernel.cu in a single ```cuda block (the whole file, including launch_candidate)."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:18390")
    ap.add_argument("--model", default="default")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--attempts", type=int, default=1000)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 is greedy (abla-grad serve then drafts with the MTP head); the prompt changes every attempt anyway")
    ap.add_argument("--repairs", type=int, default=2, help="turns to fix a build failure, crash or wrong result")
    ap.add_argument("--effort", default="low", help="reasoning_effort: how long the model thinks before answering")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    task = open(a.task_file).read().strip()
    log = open(os.path.join(work, "attempts.jsonl"), "a")
    history = []

    def check(label, rebase=False):
        env = dict(os.environ, KLAB_REBASE="1") if rebase else None
        r = subprocess.run(["./check.sh", label], cwd=work, capture_output=True, text=True, env=env)
        return r.stdout + r.stderr

    if not os.path.exists(os.path.join(work, "best.cu")):
        report = check("baseline")
    else:
        shutil.copy(os.path.join(work, "best.cu"), os.path.join(work, "kernel.cu"))
        report = check("best again", rebase=True)
    best_report = summarize(report)
    deadline = time.time() + a.minutes * 60
    n = len([d for d in os.listdir(os.path.join(work, "attempts"))]) if os.path.isdir(os.path.join(work, "attempts")) else 0
    while time.time() < deadline and n < a.attempts:
        n += 1
        best_kernel = open(os.path.join(work, "best.cu")).read()
        best = float(open(os.path.join(work, "best.speedup")).read())
        prompt = build_prompt(task, best_kernel, best_report, history)
        messages = [{"role": "user", "content": prompt}]
        start = time.time()
        folder = os.path.join(work, "attempts", f"{n:03d}")
        os.makedirs(folder, exist_ok=True)
        failed_request = False
        # one proposal, then up to --repairs turns in which the model sees what check.sh said and fixes its file
        for turn in range(a.repairs + 1):
            try:
                content, reasoning, finish = chat(a.url, a.model, messages, a.max_tokens, a.temperature, a.effort)
            except Exception as e:  # the server went away or timed out: log it and stop
                print(f"attempt {n}: request failed: {e}", flush=True)
                failed_request = True
                break
            messages.append({"role": "assistant", "content": content})
            if turn == 0:
                idea = extract_idea(content)
            kernel = extract_kernel(content)
            open(os.path.join(folder, f"response{turn}.md"), "w").write(content)
            output = ""
            if kernel is None:
                result = "NO KERNEL in the reply (needs one ```cuda block with launch_candidate)"
                if finish == "length":
                    result = "NO KERNEL: the reply hit the token limit before the kernel was complete (think less, write the file sooner)"
                    break
            else:
                open(os.path.join(folder, f"kernel{turn}.cu"), "w").write(kernel)
                shutil.copy(os.path.join(folder, f"kernel{turn}.cu"), os.path.join(work, "kernel.cu"))
                output = check(f"{n:03d}{'.' + str(turn) if turn else ''} {idea}")
                open(os.path.join(folder, f"check{turn}.txt"), "w").write(output)
                m = re.search(r"^RESULT: (.*)$", output, re.M)
                result = m.group(1) if m else "CRASH"
                if result.startswith("BUILD FAILED"):
                    errors = [line for line in output.splitlines() if "error" in line][:3]
                    result = "BUILD FAILED: " + " | ".join(e.strip()[:160] for e in errors)
                elif result.startswith("FAIL"):
                    fails = [line for line in output.splitlines() if " FAIL " in line or "CUDA error" in line][:1]
                    result = "FAIL: " + (fails[0].strip() if fails else result)
            if result.startswith("PASS") or turn == a.repairs:
                break
            detail = "\n".join(output.splitlines()[-40:]) if output else result
            messages.append({"role": "user", "content": f"check.sh reports:\n```\n{detail}\n```\nFix this attempt (same idea). "
                             "Reply with the complete corrected kernel.cu in a single ```cuda block."})
        if failed_request:
            break
        seconds = time.time() - start
        if turn > 0:
            result = f"{result} (after {turn} repair{'s' if turn > 1 else ''})"
        speedup = None
        m = re.search(r"speedup ([0-9.]+)x", result)
        if m:
            speedup = float(m.group(1))
        improved = speedup is not None and speedup > best
        if improved:
            best_report = summarize(output)
        history.append({"idea": idea, "result": result[:300]})
        log.write(json.dumps({"attempt": n, "idea": idea, "result": result, "speedup": speedup, "best_before": best,
                              "improved": improved, "seconds": round(seconds), "reply_chars": len(content),
                              "reasoning_chars": len(reasoning), "turns": turn + 1, "messages": messages}) + "\n")
        log.flush()
        print(f"attempt {n} ({seconds:.0f} s): {idea} -> {result[:160]}{'  NEW BEST' if improved else ''}", flush=True)
    print(f"best speedup {open(os.path.join(work, 'best.speedup')).read().strip()}x after {n} attempts")


if __name__ == "__main__":
    main()
