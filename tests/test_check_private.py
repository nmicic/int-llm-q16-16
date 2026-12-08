"""tools/check_private.sh on a throwaway git tree with invented settings.

The settings' ssh command is a stand-in that answers -G as ssh does, from fixed values, so
nothing reads the real ssh configuration or touches the network.
"""

import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "check_private.sh"

# ssh [OPTIONS] -G DESTINATION: print the resolved configuration, as ssh -G does.
FAKE_SSH = """\
#!/bin/sh
echo "user builder"
echo "hostname 198.51.100.7"
echo "port 2222"
echo "proxyjump none"
"""

VALUES = {
    "host": "cpu-host.example",
    "user": "builder",
    "address": "198.51.100.7",
    "lock": "/var/lock/shared-jobs.lock",
    "tmp": "/scratch/jobs",
}


class CheckPrivateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name).resolve()
        self.tree = base / "tree"
        (self.tree / "tools").mkdir(parents=True)
        shutil.copy(TOOL, self.tree / "tools" / "check_private.sh")
        subprocess.run(["git", "init", "-q"], cwd=self.tree, check=True)
        (self.tree / ".gitignore").write_text("remote.local.sh\n", encoding="ascii")
        ssh = base / "ssh"
        ssh.write_text(FAKE_SSH, encoding="ascii")
        ssh.chmod(ssh.stat().st_mode | stat.S_IXUSR)
        (self.tree / "remote.local.sh").write_text(
            f'REMOTE_RSYNC_SSH="{ssh} -o BatchMode=yes"\n'
            f'REMOTE_HOST="{VALUES["user"]}@{VALUES["host"]}"\n'
            f'REMOTE_LOCK="{VALUES["lock"]}"\n'
            f'REMOTE_TMP="{VALUES["tmp"]}"\n',
            encoding="ascii",
        )

    def tearDown(self):
        self.directory.cleanup()

    def run_tool(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["sh", "tools/check_private.sh"], cwd=self.tree, capture_output=True, text=True, timeout=60
        )

    def test_a_clean_tree_passes_and_the_ignored_settings_are_not_searched(self):
        (self.tree / "notes.txt").write_text("nothing about the host here\n", encoding="ascii")
        result = self.run_tool()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for label in VALUES:
            self.assertIn(f"{label}: 0 files, 0 lines", result.stdout)
        self.assertIn("files searched: 3", result.stdout)  # .gitignore, notes.txt, the tool
        self.assertIn("CHECK_PRIVATE=PASS", result.stdout)

    def test_each_value_is_found_in_tracked_and_untracked_files_and_never_printed(self):
        (self.tree / "tracked.md").write_text(
            f"ssh {VALUES['user']}@{VALUES['address']}\nlock {VALUES['lock']}\n", encoding="ascii"
        )
        subprocess.run(["git", "add", "tracked.md"], cwd=self.tree, check=True)
        (self.tree / "untracked.txt").write_text(
            f"{VALUES['host']}\n{VALUES['tmp']}/x\n{VALUES['tmp']}/y\n", encoding="ascii"
        )
        result = self.run_tool()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        for line in (
            "host: 1 files, 1 lines",
            "user: 1 files, 1 lines",
            "address: 1 files, 1 lines",
            "lock: 1 files, 1 lines",
            "tmp: 1 files, 2 lines",
            "CHECK_PRIVATE=FAIL",
        ):
            self.assertIn(line, result.stdout)
        for value in VALUES.values():
            self.assertNotIn(value, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
