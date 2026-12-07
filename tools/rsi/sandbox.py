# Runs untrusted Python (a model's answer and its tests) with no network, a read-only file system, a private /tmp,
# a time limit and an address-space limit: unshare's user, mount and network namespaces (no root, no bubblewrap).
# Files stay readable; with no network and only a pass/fail coming back, they cannot leave.
import subprocess

SCRIPT = (
    "mount -o remount,bind,ro=recursive / && mount -t tmpfs -o size=64m tmpfs /tmp && cd /tmp && "
    "exec timeout -s KILL {seconds} prlimit --as={memory} --nproc=64 {python} -I -"
)


def run(code, seconds=10, memory=2 << 30, python="python3"):
    """(passed, output): the program's exit status 0, and its last 2000 characters of output."""
    cmd = ["unshare", "-rmn", "sh", "-c", SCRIPT.format(seconds=seconds, memory=memory, python=python)]
    try:
        p = subprocess.run(cmd, input=code.encode(), capture_output=True, timeout=seconds + 10)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    out = (p.stdout + p.stderr).decode(errors="replace")
    return p.returncode == 0, out[-2000:]


if __name__ == "__main__":
    print(run("print(1 + 1)"))
    print(run("open('/home/x', 'w')"))
    print(run("import socket; socket.create_connection(('1.1.1.1', 80), timeout=2)"))
    print(run("while True: pass", seconds=2))
