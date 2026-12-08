"""tools/verify_remote.sh and tools/verify_remote_interrupt.py against a stand-in host.

Each test copies the tool into a throwaway git tree with a small Makefile, and
points it at a settings file whose ssh command is a stand-in: it runs the
remote command line with /bin/sh here, in a new session as sshd would, with a
stand-in flock that takes no lock. A stand-in rsync copies the listed files.
REMOTE_TMP is a temporary directory, so "nothing left on the host" means that
directory is empty afterwards. Nothing here touches the network or the
working tree.
"""

import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "verify_remote.sh"
INTERRUPT = ROOT / "tools" / "verify_remote_interrupt.py"

MAKEFILE = """\
all:
\t@echo built
pass:
\t@echo MINI=PASS
fail:
\t@echo MINI=FAIL; exit 1
stray:
\t@touch stray.txt
slow:
\t@echo $$$$ > "$$SLOW_PID"; touch build/slow.started; exec sleep 60
"""

# For tools/verify_remote_interrupt.py: 'make all' prints a compile line naming
# src/microgpt_int.c, as the real build does, then runs until it is stopped.
BUILDING = MAKEFILE.replace(
    "all:\n\t@echo built\n",
    "all:\n\t@echo 'cc -o gpt_train_baseline src/microgpt_int.c'; "
    'echo $$$$ > "$$SLOW_PID"; exec sleep 60\n',
) + """after:
\t@echo 'python3 tools/some_target.py'; echo $$$$ > "$$SLOW_PID"; exec sleep 60
"""

# ssh HOST COMMAND...: join the words as ssh does and run them with sh in a new
# session. Counts its calls in FAKE_SSH_CALLS.
FAKE_SSH = """\
#!/bin/sh
echo call >> "$FAKE_SSH_CALLS"
shift
PATH=$FAKE_BIN:$PATH
export PATH
exec "$FAKE_PYTHON" -c 'import os, sys; os.setsid(); os.execv("/bin/sh", ["sh", "-c", " ".join(sys.argv[1:])])' "$@"
"""

# rsync -a --inplace --files-from=LIST -e SSH ./ HOST:DIR/
FAKE_RSYNC = """\
#!/bin/sh
list=
for arg in "$@"; do
  case $arg in --files-from=*) list=${arg#--files-from=} ;; esac
  last=$arg
done
dest=${last#*:}
while IFS= read -r file; do
  mkdir -p "$dest/$(dirname "$file")"
  cp -p "$file" "$dest/$file"
done < "$list"
"""

FAKE_FLOCK = """\
#!/bin/sh
exit 0
"""


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="ascii")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class StandInHost:
    def __init__(self, base: Path, ssh: str | None = None, lock_exists: bool = True,
                 makefile: str = MAKEFILE):
        self.base = base
        self.tree = base / "tree"
        self.bin = base / "bin"
        self.tmp = base / "host-tmp"
        self.lock = base / "host-lock"
        self.calls = base / "ssh-calls"
        for directory in (self.tree / "tools", self.bin, self.tmp):
            directory.mkdir(parents=True)
        shutil.copy(TOOL, self.tree / "tools" / "verify_remote.sh")
        shutil.copy(INTERRUPT, self.tree / "tools" / "verify_remote_interrupt.py")
        (self.tree / "Makefile").write_text(makefile, encoding="ascii")
        subprocess.run(["git", "init", "-q"], cwd=self.tree, check=True)
        write_executable(self.bin / "ssh", FAKE_SSH)
        write_executable(self.bin / "rsync", FAKE_RSYNC)
        write_executable(self.bin / "flock", FAKE_FLOCK)
        if lock_exists:
            self.lock.write_text("", encoding="ascii")
        self.settings = base / "settings.sh"
        self.settings.write_text(
            f'REMOTE_RSYNC_SSH="{ssh or self.bin / "ssh"}"\n'
            'REMOTE_HOST="builder@host.example"\n'
            f'REMOTE_LOCK="{self.lock}"\n'
            f'REMOTE_TMP="{self.tmp}"\n',
            encoding="ascii",
        )

    def env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            PATH=f"{self.bin}:{env['PATH']}",
            FAKE_BIN=str(self.bin),
            FAKE_SSH_CALLS=str(self.calls),
            FAKE_PYTHON=shutil.which("python3") or "/usr/bin/python3",
            SLOW_PID=str(self.base / "slow.pid"),
        )
        return env

    def start(self, *args: str) -> subprocess.Popen:
        return subprocess.Popen(
            ["sh", "tools/verify_remote.sh", "--config", str(self.settings), *args],
            cwd=self.tree,
            env=self.env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def run(self, *args: str) -> subprocess.CompletedProcess:
        process = self.start(*args)
        stdout, stderr = process.communicate(timeout=120)
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)

    def interrupt(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "tools/verify_remote_interrupt.py", "--config", str(self.settings), *args],
            cwd=self.tree,
            env=self.env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    def ssh_calls(self) -> int:
        return len(self.calls.read_text().splitlines()) if self.calls.exists() else 0

    def left_on_host(self) -> list[str]:
        return sorted(str(path.relative_to(self.tmp)) for path in self.tmp.rglob("*"))


class VerifyRemoteTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.base = Path(self.directory.name).resolve()

    def tearDown(self):
        self.directory.cleanup()

    def test_a_passing_run_cleans_up_and_writes_the_record(self):
        host = StandInHost(self.base)
        record = self.base / "record.txt"
        result = host.run("--record", str(record), "pass")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("REMOTE_TARGETS=PASS pass", result.stdout)
        self.assertIn("REMOTE_CLEANUP=PASS nothing left of the work directory", result.stdout)
        self.assertEqual(host.left_on_host(), [])
        lines = record.read_text().splitlines()
        self.assertTrue(lines[0].startswith("platform: "), lines)
        self.assertTrue(lines[1].startswith("compiler: "), lines)
        self.assertEqual(
            lines[2:],
            [
                "MINI=PASS",
                "REMOTE_TARGETS=PASS pass",
                "REMOTE_CLEANUP=PASS nothing left of the work directory",
            ],
        )
        self.assertNotIn(str(host.tmp), record.read_text())
        self.assertNotIn("host.example", record.read_text())

    def test_leftovers_win_over_a_failing_target(self):
        host = StandInHost(self.base)
        result = host.run("fail", "stray")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("TARGET_FAILED=fail", result.stdout)
        self.assertIn("REMOTE_TARGETS=FAIL", result.stdout)
        self.assertIn("REMOTE_CLEANUP=FAIL left on the host", result.stdout)
        self.assertIn("./stray.txt", result.stdout)
        self.assertEqual(len(host.left_on_host()), 2)  # the work directory and stray.txt

    def test_a_missing_lock_is_refused_and_never_created(self):
        host = StandInHost(self.base, lock_exists=False)
        result = host.run("pass")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("REMOTE_LOCK does not exist on the host; nothing was made", result.stdout)
        self.assertFalse(host.lock.exists())
        self.assertEqual(host.left_on_host(), [])
        self.assertEqual(host.ssh_calls(), 1)  # the refused mkdir; no copy, run or cleanup

    def test_an_interrupt_stops_the_run_and_removes_the_work_directory(self):
        host = StandInHost(self.base)
        process = host.start("slow")
        deadline = time.monotonic() + 60
        while not list(host.tmp.glob("*/build/slow.started")):
            self.assertIsNone(process.poll(), "the run ended before it was interrupted")
            self.assertLess(time.monotonic(), deadline, "the slow target never started")
            time.sleep(0.2)
        interrupted = time.monotonic()
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=120)
        # TERM stopped it; the KILL fallback would have taken 30 s more.
        self.assertLess(time.monotonic() - interrupted, 20)
        self.assertEqual(process.returncode, 130, stdout + stderr)
        self.assertIn("interrupted (SIGINT)", stderr)
        self.assertIn("stopping the run on the host", stdout)
        self.assertIn("REMOTE_CLEANUP=PASS nothing left of the work directory", stdout)
        self.assertEqual(host.left_on_host(), [])
        # The slow target's process was stopped, not left to run on.
        pid = int((self.base / "slow.pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_check_host_counts_work_directories_and_changes_nothing(self):
        host = StandInHost(self.base)
        result = host.run("--check-host")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for line in ("HOST_WORK_DIRS=0", "HOST_LOCK=exists", "HOST_PROCESSES=0"):
            self.assertIn(line, result.stdout)
        left = ["int-llm-q16-16.verify.0123456789abcdef", "unrelated"]
        for name in left:
            (host.tmp / name).mkdir()
        host.lock.unlink()
        # A process left over from a run: its command line names the work directory, and it
        # works inside it (counted too where /proc can be read).
        work = host.tmp / left[0]
        holder = subprocess.Popen(
            ["sh", "-c", "sleep 60; true", str(work)],
            cwd=work,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            result = host.run("--check-host")
        finally:
            os.killpg(holder.pid, signal.SIGKILL)  # the shell and its sleep
            holder.wait()
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        for line in ("HOST_WORK_DIRS=1", "HOST_LOCK=missing"):
            self.assertIn(line, result.stdout)
        processes = re.search(r"^HOST_PROCESSES=([0-9]+)$", result.stdout, re.MULTILINE)
        self.assertIsNotNone(processes, result.stdout)
        self.assertGreaterEqual(int(processes.group(1)), 1)
        self.assertEqual(host.left_on_host(), left)  # nothing removed
        self.assertFalse(host.lock.exists())  # and no lock made
        self.assertEqual(host.ssh_calls(), 2)  # one call each, no copy and no run

    def test_bad_settings_and_arguments_are_refused_before_any_ssh_call(self):
        cases = [
            ("ssh -o 'ProxyCommand=x'", "may contain only letters, digits, single spaces"),
            ("ssh -i ~/*.key", "may contain only letters, digits, single spaces"),
            ("ssh  -p 22", "words separated by single spaces"),
            ("ssh\t-p 22", "may contain only letters, digits, single spaces"),
        ]
        for ssh, message in cases:
            with self.subTest(ssh=ssh):
                base = self.base / f"case{len(list(self.base.iterdir()))}"
                host = StandInHost(base, ssh=ssh)
                result = host.run("pass")
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
                self.assertEqual(host.ssh_calls(), 0)
        host = StandInHost(self.base / "args")
        for args, message in (
            ((), "name at least one make target"),
            (("--bogus", "pass"), "unknown option"),
            (("pass;rm",), "bad target"),
            (("-n",), "unknown option"),
            (("--record",), "--record needs a file"),
            (("--check-host", "pass"), "--check-host takes no make targets"),
        ):
            with self.subTest(args=args):
                result = host.run(*args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
        text = host.settings.read_text()
        for old, new, message in (
            ('REMOTE_HOST="builder@host.example"', 'REMOTE_HOST="-oX"', "may not start with -"),
            (f'REMOTE_LOCK="{host.lock}"', 'REMOTE_LOCK="lock"', "REMOTE_LOCK must be an absolute path"),
            (f'REMOTE_TMP="{host.tmp}"', 'REMOTE_TMP="/"', "REMOTE_TMP is empty"),
        ):
            with self.subTest(setting=new):
                host.settings.write_text(text.replace(old, new))
                result = host.run("pass")
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
        self.assertEqual(host.ssh_calls(), 0)


class InterruptDriverTests(unittest.TestCase):
    """tools/verify_remote_interrupt.py, the opt-in interruption test of the remote run."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.base = Path(self.directory.name).resolve()

    def tearDown(self):
        self.directory.cleanup()

    def assert_stopped(self, host: StandInHost):
        pid = int((self.base / "slow.pid").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_an_interrupt_during_the_build_passes(self):
        host = StandInHost(self.base, makefile=BUILDING)
        result = host.interrupt("--target", "pass")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("VERIFY_REMOTE_INTERRUPT=PASS", result.stdout)
        self.assertEqual(result.stdout.count("CHECK PASS"), 6, result.stdout)
        self.assertNotIn("CHECK FAIL", result.stdout)
        self.assertEqual(host.left_on_host(), [])
        self.assert_stopped(host)
        self.assertEqual(host.ssh_calls(), 5)  # check-host, mkdir, run, cleanup, check-host

    def test_an_interrupt_after_the_build_fails(self):
        # The build is quick and the target is running when the signal comes.
        quick = BUILDING.replace(
            "'cc -o gpt_train_baseline src/microgpt_int.c'; echo $$$$ > \"$$SLOW_PID\"; exec sleep 60",
            "'cc -o gpt_train_baseline src/microgpt_int.c'",
        )
        host = StandInHost(self.base, makefile=quick)
        result = host.interrupt("--target", "after", "--delay", "2")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("CHECK FAIL SIGINT sent during the build", result.stdout)
        self.assertIn("the log had gone past the build", result.stdout)
        self.assertIn("VERIFY_REMOTE_INTERRUPT=FAIL", result.stdout)
        self.assertEqual(host.left_on_host(), [])
        self.assert_stopped(host)

    def test_a_run_that_ends_before_the_build_fails(self):
        host = StandInHost(self.base, makefile=MAKEFILE.replace("@echo built", "@exit 1"))
        result = host.interrupt("--target", "pass")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("the tool ended first", result.stdout)
        self.assertIn("CHECK FAIL exit status 130", result.stdout)
        self.assertIn("VERIFY_REMOTE_INTERRUPT=FAIL", result.stdout)
        self.assertEqual(host.left_on_host(), [])

    def test_nothing_starts_unless_the_host_is_clean(self):
        host = StandInHost(self.base, makefile=BUILDING)
        left = "int-llm-q16-16.verify.0123456789abcdef"
        (host.tmp / left).mkdir()
        result = host.interrupt("--target", "pass")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("nothing was started", result.stderr)
        self.assertEqual(host.ssh_calls(), 1)  # the check only
        self.assertEqual(host.left_on_host(), [left])


if __name__ == "__main__":
    unittest.main()
