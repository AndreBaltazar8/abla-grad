# Checks a model's answer to a task: its code blocks that define something (all of them, in order: an answer may split
# helpers across blocks; "example usage" blocks are left out), or its last block, or the whole answer, followed by the
# task's tests, run in the sandbox. Answers without a function definition fail without running.
import re

import sandbox

BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract(answer):
    # a thinking model's reasoning is not the answer
    answer = answer.split("</think>")[-1]
    blocks = BLOCK.findall(answer)
    defining = [b for b in blocks if "def " in b]
    if defining:
        return "\n\n".join(defining)
    return blocks[-1] if blocks else answer


def check(task, answer, seconds=10):
    code = extract(answer)
    if "def " not in code:
        return False, "no function"
    return sandbox.run(code + "\n\n" + task["tests"] + "\n", seconds=seconds)
