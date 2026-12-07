# The RSI task store: JSONL, a task a line: {"id", "prompt", "tests"} (tests: Python that asserts on the answer's
# function). split(id) puts a fixed fifth of the tasks in "heldout" (never trained on) and the rest in "train".
#   python3 tasks.py generate OUT.jsonl --count 400 [--seed S]   procedurally generated function-writing tasks
import argparse
import hashlib
import json
import random


def split(task_id, heldout=0.2):
    h = int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "heldout" if h < heldout else "train"


def load(path, which=None):
    tasks = [json.loads(line) for line in open(path) if line.strip()]
    return [t for t in tasks if which is None or split(t["id"]) == which]


# ---- generated tasks: a family is (description, signature, reference, random input maker)

def _families(r):
    k = r.randint(2, 9)
    t = r.randint(-5, 20)
    m = r.choice([7, 11, 13, 97, 1000])
    shift = r.randint(1, 25)
    return [
        (f"returns the sum of the elements of the list `xs` that are divisible by {k}", "f(xs)",
         lambda xs: sum(x for x in xs if x % k == 0), lambda: [r.randint(-50, 50) for _ in range(r.randint(0, 12))]),
        (f"returns how many elements of the list `xs` are greater than {t}", "f(xs)",
         lambda xs: sum(1 for x in xs if x > t), lambda: [r.randint(-30, 40) for _ in range(r.randint(0, 12))]),
        ("returns the string `s` with the order of its space-separated words reversed (words joined by one space)", "f(s)",
         lambda s: " ".join(s.split()[::-1]), lambda: " ".join(r.choice(["ab", "cat", "x", "dog", "zebra", "q"]) for _ in range(r.randint(1, 6)))),
        (f"shifts every lowercase letter of `s` forward by {shift} in the alphabet (wrapping z to a) and leaves other characters", "f(s)",
         lambda s: "".join(chr((ord(c) - 97 + shift) % 26 + 97) if "a" <= c <= "z" else c for c in s),
         lambda: "".join(r.choice("abcxyz Hi!") for _ in range(r.randint(0, 15)))),
        (f"rotates the list `xs` to the right by {k} positions (an empty list stays empty)", "f(xs)",
         lambda xs: xs[-(k % len(xs)):] + xs[: -(k % len(xs))] if xs and k % len(xs) else list(xs),
         lambda: [r.randint(0, 9) for _ in range(r.randint(0, 8))]),
        ("returns the list `xs` without repeated elements, keeping each element's first occurrence in order", "f(xs)",
         lambda xs: list(dict.fromkeys(xs)), lambda: [r.randint(0, 5) for _ in range(r.randint(0, 12))]),
        ("returns the running maximum of the list `xs` (element i is the largest of xs[0..i])", "f(xs)",
         lambda xs: [max(xs[: i + 1]) for i in range(len(xs))], lambda: [r.randint(-9, 9) for _ in range(r.randint(0, 10))]),
        (f"returns the sum of the digits of the non-negative integer `n` written in base {k}", "f(n)",
         lambda n: (lambda f: f(f, n))(lambda f, n: 0 if n == 0 else n % k + f(f, n // k)), lambda: r.randint(0, 10**6)),
        ("returns how many prime numbers are smaller than or equal to `n`", "f(n)",
         lambda n: sum(1 for p in range(2, n + 1) if all(p % d for d in range(2, int(p ** 0.5) + 1))), lambda: r.randint(0, 300)),
        ("returns the number of steps the Collatz map (n/2 if even, 3n+1 if odd) takes to reach 1 from the positive integer `n`", "f(n)",
         lambda n: (lambda f: f(f, n, 0))(lambda f, n, c: c if n == 1 else f(f, n // 2 if n % 2 == 0 else 3 * n + 1, c + 1)),
         lambda: r.randint(1, 500)),
        (f"returns the n-th Fibonacci number modulo {m} (F(0) = 0, F(1) = 1) for the non-negative integer `n`", "f(n)",
         lambda n: (lambda a: a[0])(__import__("functools").reduce(lambda ab, _: (ab[1], (ab[0] + ab[1]) % m), range(n), (0, 1))),
         lambda: r.randint(0, 200)),
    ]


def generate(count, seed):
    r = random.Random(seed)
    out = []
    names = ["solve", "compute", "transform", "answer", "calc"]
    for i in range(count):
        fams = _families(r)
        desc, sig, ref, make = fams[r.randrange(len(fams))]
        name = r.choice(names) + f"_{i}"
        call = sig.replace("f(", f"{name}(")
        tests = []
        for _ in range(6):
            arg = make()
            tests.append(f"assert {name}({arg!r}) == {ref(arg)!r}")
        prompt = (f"Write a Python function `{call}` that {desc}.\n"
                  "Answer with the function in one ```python code block.")
        out.append({"id": f"gen-{seed}-{i}", "prompt": prompt, "tests": "\n".join(tests)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["generate"])
    ap.add_argument("out")
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    tasks = generate(a.count, a.seed)
    with open(a.out, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    held = sum(1 for t in tasks if split(t["id"]) == "heldout")
    print(f"{len(tasks)} tasks, {held} held out")
