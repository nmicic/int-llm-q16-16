#!/usr/bin/env python3
"""Interrupt tools/verify_remote.sh during the remote build and require a clean stop.

usage: tools/verify_remote_interrupt.py [--config FILE] [--target TARGET] [--wait SECONDS]
                                        [--delay SECONDS]

Opt-in (make verify-remote-interrupt). It runs on the second machine of
remote.local.sh, under the same rules as make verify-remote: the work is done by
tools/verify_remote.sh, which copies the tree into a new work directory under
REMOTE_TMP and builds there only while it holds the host's shared lock (flock on
REMOTE_LOCK, one job at a time). The job is small: the copy and the start of
'make all'. Nothing is written under results/.

Steps:
  1. 'tools/verify_remote.sh --check-host' must report nothing of the tool on the
     host (exit 0); otherwise nothing is started (exit 2), so that what is found
     afterwards belongs to this run.
  2. Start 'tools/verify_remote.sh TARGET' (default state-oracle-verify), with its
     output in build/verify-remote-interrupt.out and .err. A stale
     build/verify-remote.log is removed first: the tool writes the remote run's
     output there, and this script watches it.
  3. When the log shows the build compiling src/microgpt_int.c, wait --delay
     seconds (default 0.5) and send SIGINT to the tool, as Ctrl-C would. At that
     moment every line of the log after the platform and compiler lines must be
     part of a compile command (it names src/microgpt_int.c or ends in a
     backslash), so the signal landed during 'make all', before TARGET. If the
     build has not started after --wait seconds (default 900; the shared lock
     may be busy), the tool is interrupted anyway and the test fails.
  4. Require: exit status 130; 'verify_remote: interrupted (SIGINT)' on stderr;
     'stopping the run on the host' (the remote run was still going and was
     stopped) and 'REMOTE_CLEANUP=PASS nothing left of the work directory' on
     stdout.
  5. Run 'tools/verify_remote.sh --check-host' again and require HOST_WORK_DIRS=0
     and HOST_PROCESSES=0 (exit 0).

Prints one CHECK line per requirement and VERIFY_REMOTE_INTERRUPT=PASS or FAIL.
Exit status: 0 pass, 1 fail, 2 not started (bad arguments, or the host was not
clean before the run).

What a failure can leave. On the host: the work directory
REMOTE_TMP/int-llm-q16-16.verify.<16 hex digits> with some of the copied files,
and, if the remote run did not stop, its processes. The tool then prints
REMOTE_CLEANUP=FAIL and the leftover files, relative to the work directory, and
the second check-host prints the counts. Remove them by hand, files first and
then the empty folders, never with rm -r on a variable path, and rerun
'make check-host'. Here: build/verify-remote.log and
build/verify-remote-interrupt.out and .err (build/ is ignored by git). ssh and
rsync errors in those files and on the terminal can name the host, as for
make verify-remote.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

TOOL = "tools/verify_remote.sh"
LOG = Path("build/verify-remote.log")
OUT = Path("build/verify-remote-interrupt.out")
ERR = Path("build/verify-remote-interrupt.err")
BUILD_MARK = "src/microgpt_int.c"
TARGET_RE = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]*$")


def check_host(config: list[str]) -> tuple[int, str]:
    result = subprocess.run(
        ["sh", TOOL, *config, "--check-host"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return result.returncode, result.stdout + result.stderr


def counts(text: str) -> dict[str, str]:
    return dict(re.findall(r"^(HOST_[A-Z_]+)=(\S+)$", text, re.MULTILINE))


def read_log() -> str:
    try:
        return LOG.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def only_build_lines(log: str) -> bool:
    """True when the log, after the platform and compiler lines, holds compile commands only."""
    lines = [line for line in log.splitlines()
             if line.strip() and not line.startswith(("platform: ", "compiler: "))]
    return bool(lines) and all(BUILD_MARK in line or line.endswith("\\") for line in lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="settings file (default remote.local.sh)")
    parser.add_argument("--target", default="state-oracle-verify",
                        help="the make target the interrupted run would have run")
    parser.add_argument("--wait", type=float, default=900.0,
                        help="seconds to wait for the remote build to start")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="seconds between the build's first line and SIGINT")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep stdout and stderr in order in a log
    if not TARGET_RE.match(args.target):
        parser.error("--target: letters, digits and . _ - only")
    if args.wait <= 0 or not 0 <= args.delay <= 10:
        parser.error("--wait must be positive and --delay in [0,10]")
    config = ["--config", str(Path(args.config).resolve())] if args.config else []
    os.chdir(Path(__file__).resolve().parents[1])

    status, text = check_host(config)
    print(text, end="")
    if status != 0:
        print("verify_remote_interrupt: the host is not clean before the run "
              f"(check-host status {status}); nothing was started", file=sys.stderr)
        return 2

    Path("build").mkdir(exist_ok=True)
    LOG.unlink(missing_ok=True)
    checks: list[tuple[str, bool, str]] = []
    with OUT.open("w") as out, ERR.open("w") as err:
        started = time.monotonic()
        tool = subprocess.Popen(["sh", TOOL, *config, args.target],
                                stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        try:
            seen = None
            while tool.poll() is None and time.monotonic() - started < args.wait:
                if BUILD_MARK in read_log():
                    seen = time.monotonic()
                    break
                time.sleep(0.05)
            if seen is not None:
                time.sleep(args.delay)
            ended_early = tool.poll() is not None
            log_at_signal = read_log()
            if not ended_early:
                tool.send_signal(signal.SIGINT)
                signalled = time.monotonic()
            try:
                tool.wait(timeout=300)
            except subprocess.TimeoutExpired:
                tool.send_signal(signal.SIGTERM)
                tool.wait(timeout=120)
                checks.append(("tool exited within 300 s of SIGINT", False, "sent SIGTERM"))
        except KeyboardInterrupt:
            # Ctrl-C reached the tool too (same process group); let its cleanup finish.
            tool.wait(timeout=300)
            print(Path(OUT).read_text(), end="")
            return 130
    stdout, stderr = OUT.read_text(), ERR.read_text()
    print(stdout, end="")
    print(stderr, end="", file=sys.stderr)

    if ended_early:
        checks.append(("SIGINT sent during the build", False,
                       f"the tool ended first (status {tool.returncode})"))
    elif seen is None:
        checks.append(("SIGINT sent during the build", False,
                       f"the build did not start within {args.wait:g} s; interrupted anyway"))
    else:
        during = only_build_lines(log_at_signal)
        checks.append(("SIGINT sent during the build", during,
                       f"{signalled - started:.2f} s after the start, "
                       f"{signalled - seen:.2f} s after the build's first line"
                       + ("" if during else "; but the log had gone past the build")))
    checks.append(("exit status 130", tool.returncode == 130, f"status {tool.returncode}"))
    checks.append(("stderr: interrupted (SIGINT)",
                   "verify_remote: interrupted (SIGINT)" in stderr, ""))
    checks.append(("stdout: stopping the run on the host",
                   "stopping the run on the host" in stdout, ""))
    checks.append(("stdout: REMOTE_CLEANUP=PASS",
                   "REMOTE_CLEANUP=PASS nothing left of the work directory" in stdout, ""))

    status, text = check_host(config)
    print(text, end="")
    found = counts(text)
    checks.append(("check-host: no work directory and no process",
                   status == 0 and found.get("HOST_WORK_DIRS") == "0"
                   and found.get("HOST_PROCESSES") == "0",
                   f"status {status}, HOST_WORK_DIRS={found.get('HOST_WORK_DIRS', '?')}, "
                   f"HOST_PROCESSES={found.get('HOST_PROCESSES', '?')}"))

    for name, ok, detail in checks:
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))
    passed = all(ok for _, ok, _ in checks)
    print(f"VERIFY_REMOTE_INTERRUPT={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
