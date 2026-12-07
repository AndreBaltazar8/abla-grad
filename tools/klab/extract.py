# Copies one section of an abla-grad CUDA kernel string (src/kernels/*.ab) into a standalone .cu file for tools/klab.
#   python3 extract.py SOURCE.ab START_MARKER END_MARKER OUT.cu [--prefix ref_]
# The section runs from the line containing START_MARKER up to (not including) the line containing END_MARKER. With
# --prefix, every train_/TRAIN_ name is renamed (ref_train_hgemm, REF_TRAIN_...), so the frozen reference and the
# candidate link into one benchmark.
import re
import sys


def main():
    args = sys.argv[1:]
    prefix = ""
    if "--prefix" in args:
        at = args.index("--prefix")
        prefix = args[at + 1]
        del args[at:at + 2]
    source, start, end, out = args
    lines = open(source).read().split("\n")
    first = next(i for i, line in enumerate(lines) if start in line)
    last = next(i for i in range(first + 1, len(lines)) if end in lines[i])
    text = "\n".join(lines[first:last]).rstrip() + "\n"
    if "${" in text:
        sys.exit("extract: the section interpolates Abla values (${...}); not standalone")
    if prefix:
        text = re.sub(r"\btrain_", prefix + "train_", text)
        text = re.sub(r"\bTRAIN_", prefix.upper() + "TRAIN_", text)
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
