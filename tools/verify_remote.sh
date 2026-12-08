#!/bin/sh
# Rerun verify targets and tests of this working tree on a second machine, then remove the copy.
#
# usage: tools/verify_remote.sh [--config FILE] [--record FILE] TARGET [TARGET ...]
#        tools/verify_remote.sh [--config FILE] --check-host
#   e.g. tools/verify_remote.sh state-oracle-verify state-oracle-config-d-verify test
#   --config FILE  the settings (default remote.local.sh at the top of the working tree)
#   --record FILE  when the targets ran, write the verdict lines to FILE (see "The record")
#   --check-host   read-only, no lock and no copy: print how many work directories of this tool
#                  are under REMOTE_TMP on the host (HOST_WORK_DIRS), whether REMOTE_LOCK exists
#                  (HOST_LOCK) and how many processes there name such a directory or, where
#                  /proc can be read, work inside one (HOST_PROCESSES); exit 0 when both
#                  counts are 0, 3 otherwise
#
# Settings. remote.local.sh is untracked (.gitignore); remote.example.sh documents its variables:
#   REMOTE_RSYNC_SSH  the ssh command, e.g. "ssh -p 2222"; rsync uses it as its -e
#   REMOTE_HOST       user@host
#   REMOTE_LOCK       the host's shared lock file, absolute; it must exist on the host
#   REMOTE_TMP        optional, default /tmp: where the work directory is made, absolute
# REMOTE_HOST, REMOTE_LOCK and REMOTE_TMP go into remote command lines, so they may contain only
# letters, digits and @ . _ / : -. REMOTE_RSYNC_SSH is split into words at single spaces, the
# same way everywhere: the local shell splits it for each ssh call (globbing is off), and rsync
# splits it for -e. It may contain only letters, digits, single spaces and @ . _ / : = , + -,
# so nothing can be quoted and the two splits agree. Options that need quotes belong in
# ~/.ssh/config.
#
# What can show host details. The tool's own output names only the work directory (its name,
# not its path), the host's system and compiler, and the verdicts. ssh and rsync print their
# own errors, which can name the host (e.g. "connect to host ... port ..."): to the terminal,
# and for the remote run into build/verify-remote.log. build/ and *.log are ignored by git, and
# the record holds only the lines listed under "The record", so none of this reaches a tracked
# file unless someone copies it there.
#
# Steps:
#   1. list the files to copy: the files git lists as tracked, or untracked and not ignored, that
#      exist in the working tree, plus input.txt when present. Untracked files that are not
#      ignored are copied too (the tool is meant for an uncommitted branch), so look at git
#      status for stray private files first; their count is printed. .git, the two binaries,
#      build/, __pycache__ and remote.local.sh stay behind. The list goes to
#      build/verify-remote.files and is copied too.
#   2. make the work directory REMOTE_TMP/int-llm-q16-16.verify.<16 hex digits>. The name is
#      drawn here and checked against that pattern before the host sees it; the host's mkdir
#      fails if it exists, and nothing is made when REMOTE_LOCK does not exist there. Then copy
#      the files into it with rsync --inplace --files-from, which leaves no temporary files.
#   3. there, under the host's lock: print the system and the compiler, run make all, then make
#      TARGET for each argument in turn, one process at a time (MAKEFLAGS unset). The lock file
#      is opened read-only and locked with flock -w 7200 on that descriptor, so a missing lock
#      file is refused, never created. A failing target does not stop the others. The whole
#      output goes to build/verify-remote.log; the verdict lines are printed: the targets' PASS
#      and FAIL lines, unittest's 'Ran N tests', 'OK' and 'FAILED', and make's errors.
#   4. remove the work directory: the copied files, the two binaries and the files in build/,
#      then the folders, empty, with rmdir (never rm -r). Whatever is left is listed, relative
#      to the work directory. A trap runs this step once the work directory may exist: after
#      the targets, after a refusal or a failed copy, and on SIGINT, SIGTERM or SIGHUP. If the
#      run on the host is still going (an interruption), it is stopped first: the run records
#      its process group in the work directory when it starts, and the cleanup sends that group
#      TERM, then KILL after 30 s, if one of its processes is working in the work directory
#      (read from /proc; on a host without /proc, if the group is alive).
#
# The record (--record): the host's 'platform:' and 'compiler:' lines, the verdict lines of
# step 3 with unittest's time dropped ('Ran N tests'), REMOTE_TARGETS and REMOTE_CLEANUP. No host
# name, path, work directory or date, so a rerun on the same machine writes the same bytes. It
# is written after the cleanup, and only when the targets ran.
#
# Exit status, one per run:
#   0    every target passed and nothing is left on the host
#   1    the build, a target, the lock command or the connection failed during step 3
#   2    a missing or invalid setting or argument, no lock file on the host, the work
#        directory could not be made, or the copy failed
#   75   the lock stayed busy for 7200 s; nothing was built
#   130, 143, 129  interrupted by SIGINT, SIGTERM or SIGHUP
#   3    something is left on the host (listed), or the cleanup could not run. 3 wins over every
#        status above; the REMOTE_TARGETS line printed before it still says what the targets did.
set -eu
set -f
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
refuse() { echo "verify_remote: $*" >&2; exit 2; }

config=./remote.local.sh
record=
check_host=0
while [ $# -gt 0 ]; do
  case $1 in
    --config) [ $# -ge 2 ] || refuse "--config needs a file"; config=$2; shift 2 ;;
    --record) [ $# -ge 2 ] || refuse "--record needs a file"; record=$2; shift 2 ;;
    --check-host) check_host=1; shift ;;
    --) shift; break ;;
    -*) refuse "unknown option '$1'" ;;
    *) break ;;
  esac
done
[ -f "$config" ] || refuse "$config is missing (copy remote.example.sh to remote.local.sh and fill it in)"
case $config in /*|./*) ;; *) config=./$config ;; esac
# shellcheck source=remote.example.sh disable=SC1091
. "$config"
REMOTE_TMP=${REMOTE_TMP:-/tmp}
REMOTE_TMP=${REMOTE_TMP%/}
for name in REMOTE_RSYNC_SSH REMOTE_HOST REMOTE_LOCK REMOTE_TMP; do
  eval "value=\${$name:-}"
  [ -n "$value" ] || refuse "$config: $name is empty or not set (see remote.example.sh)"
  if [ "$name" = REMOTE_RSYNC_SSH ]; then
    case $value in
      *[!A-Za-z0-9\ @._/:=,+-]*) refuse "$config: $name may contain only letters, digits, single spaces and @ . _ / : = , + -" ;;
      ' '*|*' '|*'  '*) refuse "$config: $name must be words separated by single spaces" ;;
    esac
  else
    case $value in *[!A-Za-z0-9@._/:-]*) refuse "$config: $name may contain only letters, digits and @ . _ / : -" ;; esac
  fi
done
case $REMOTE_HOST in -*) refuse "$config: REMOTE_HOST may not start with -" ;; esac
case $REMOTE_LOCK in /*) ;; *) refuse "$config: REMOTE_LOCK must be an absolute path" ;; esac
case $REMOTE_TMP in /*) ;; *) refuse "$config: REMOTE_TMP must be an absolute path" ;; esac
if [ "$check_host" = 1 ]; then
  [ $# -eq 0 ] && [ -z "$record" ] || refuse "--check-host takes no make targets and no --record"
  check_status=0
  # shellcheck disable=SC2086
  $REMOTE_RSYNC_SSH "$REMOTE_HOST" sh -s -- "$REMOTE_TMP" "$REMOTE_LOCK" <<'EOF' || check_status=$?
exec 2>&1
n=0
for dir in "$1"/int-llm-q16-16.verify.*; do [ -e "$dir" ] && n=$((n + 1)); done
echo "HOST_WORK_DIRS=$n"
if [ -f "$2" ]; then echo "HOST_LOCK=exists"; else echo "HOST_LOCK=missing"; fi
# Processes whose command line names a work directory under REMOTE_TMP (awk takes the prefix
# from its environment, so it does not count itself) ...
p=$(ps -e -o args= | P="$1/int-llm-q16-16.verify." awk 'index($0, ENVIRON["P"]) { n++ } END { print n + 0 }')
# ... and, where /proc can be read, processes working inside one.
if [ -d /proc/self ]; then
  prefix=$(cd "$1" && pwd -P)/int-llm-q16-16.verify.
  for proc in /proc/[0-9]*; do
    cwd=$(readlink "$proc/cwd" 2>/dev/null) || continue
    case $cwd in "$prefix"*) p=$((p + 1)) ;; esac
  done
fi
echo "HOST_PROCESSES=$p"
[ "$n" = 0 ] && [ "$p" = 0 ] || exit 3
EOF
  exit "$check_status"
fi
[ $# -gt 0 ] || refuse "name at least one make target, e.g. state-oracle-verify test"
for target in "$@"; do
  case $target in -*|*[!A-Za-z0-9._-]*) refuse "bad target '$target': letters, digits and . _ - only" ;; esac
done

# 1. The files to copy.
mkdir -p build
list=build/verify-remote.files
log=build/verify-remote.log
cleanup_out=build/verify-remote.cleanup
{
  git ls-files -co --exclude-standard | while IFS= read -r file; do
    [ -f "$file" ] && printf '%s\n' "$file"
  done
  [ -f input.txt ] && echo input.txt
  echo "$list"
} > "$list"
[ -f input.txt ] || echo "verify_remote: no input.txt here; the host's make will try to fetch it" >&2
untracked=$(git ls-files -o --exclude-standard | wc -l | tr -d ' ')
echo "copying $(wc -l < "$list" | tr -d ' ') files ($untracked of them untracked, not ignored)"

# 2. The work directory's name, drawn here and checked before the host sees it.
suffix=$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')
case $suffix in *[!0-9a-f]*) refuse "bad work directory name" ;; esac
[ ${#suffix} -eq 16 ] || refuse "bad work directory name"
label=int-llm-q16-16.verify.$suffix
work=$REMOTE_TMP/$label

# Every ssh call splits REMOTE_RSYNC_SSH the same way: unquoted, globbing off, default IFS.
# shellcheck disable=SC2329  # called from on_exit
cleanup() {
  # 4. Stop this run's job if it is still going, remove what the run made, then the folders;
  # list whatever is left.
  # shellcheck disable=SC2086
  $REMOTE_RSYNC_SSH "$REMOTE_HOST" sh -s -- "$work" <<'EOF'
exec 2>&1
work=$1
if [ ! -e "$work" ]; then echo "REMOTE_CLEANUP=PASS no work directory was made"; exit 0; fi
cd "$work" || { echo "REMOTE_CLEANUP=FAIL cannot enter the work directory"; exit 3; }
real=$(pwd -P)
run=build/verify-remote.run
# The run claims build/verify-remote.run with mkdir when it starts. If the cleanup claims it
# first, the run never started and now never will; otherwise wait for its process group id.
if [ -d build ] && mkdir "$run" 2>/dev/null; then
  :
elif [ -d "$run" ]; then
  n=0
  while [ ! -s "$run/pgid" ] && [ ! -e "$run/done" ] && [ $n -lt 20 ]; do sleep 1; n=$((n + 1)); done
  if [ ! -e "$run/done" ] && [ -s "$run/pgid" ]; then
    pgid=$(cat "$run/pgid")
    case $pgid in ''|*[!0-9]*|0|1) echo "REMOTE_CLEANUP=FAIL bad process group id"; exit 3 ;; esac
    # Stop the group only if one of its processes works in this work directory. Without
    # /proc (not Linux) the working directories cannot be read; the group id is then trusted,
    # as it cannot be reused while any process of the group is alive.
    ours=0
    if [ -d "/proc/$$" ]; then
      for pid in $(ps -e -o pid=,pgid= | awk -v g="$pgid" '$2 == g { print $1 }'); do
        cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) || continue
        case $cwd in "$real"|"$real"/*) ours=1 ;; esac
      done
    elif kill -s 0 -- "-$pgid" 2>/dev/null; then
      ours=1
    fi
    if [ "$ours" = 1 ]; then
      echo "stopping the run on the host"
      kill -s TERM -- "-$pgid" 2>/dev/null
      n=0
      while kill -s 0 -- "-$pgid" 2>/dev/null && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
      kill -s KILL -- "-$pgid" 2>/dev/null
      n=0
      while kill -s 0 -- "-$pgid" 2>/dev/null && [ $n -lt 10 ]; do sleep 1; n=$((n + 1)); done
      if kill -s 0 -- "-$pgid" 2>/dev/null; then
        echo "REMOTE_CLEANUP=FAIL the run on the host did not stop; nothing was removed"
        exit 3
      fi
    fi
  fi
fi
if [ -f build/verify-remote.files ]; then
  while IFS= read -r file; do
    case $file in ''|/*|..|../*|*/../*|*/..) continue ;; esac
    rm -f -- "./$file"
  done < build/verify-remote.files
fi
rm -f -- ./gpt_train_baseline ./gpt_train_state "./$run/pgid" "./$run/done"
for file in build/* build/.[!.]*; do
  if [ -f "$file" ]; then rm -f -- "./$file"; fi
done
find . -depth -mindepth 1 -type d -exec rmdir {} \; 2>/dev/null
cd / && rmdir "$work" 2>/dev/null
if [ -e "$work" ]; then
  echo "REMOTE_CLEANUP=FAIL left on the host, relative to the work directory:"
  (cd "$work" && find . -mindepth 1 | sort)
  exit 3
fi
echo "REMOTE_CLEANUP=PASS nothing left of the work directory"
EOF
}

# One exit path for everything below: stop a running copy or run, clean up, settle the
# status, write the record. The trap is set before the work directory can exist.
made=0    # 1 once the work directory may exist on the host
ran=0     # 1 once the targets ran and their verdict is known
runner=   # pid of a background rsync or ssh
targets_line=
# shellcheck disable=SC2329  # called by the EXIT trap
on_exit() {
  rc=$?
  set +e
  trap '' INT TERM HUP
  trap - EXIT
  if [ -n "$runner" ]; then
    kill "$runner" 2>/dev/null
    wait "$runner" 2>/dev/null
  fi
  if [ "$made" = 1 ]; then
    remote_status=0
    cleanup > "$cleanup_out" 2>&1 || remote_status=$?
    cat "$cleanup_out"
    if [ "$remote_status" != 0 ]; then
      grep -q '^REMOTE_CLEANUP=FAIL' "$cleanup_out" ||
        echo "REMOTE_CLEANUP=FAIL the cleanup could not run (status $remote_status); work directory $label may be left on the host" |
        tee -a "$cleanup_out"
      rc=3
    fi
  fi
  if [ -n "$record" ] && [ "$ran" = 1 ]; then
    {
      grep -E '^platform: |^compiler: |^[A-Z0-9_]+=(PASS|FAIL)|^TARGET_FAILED=|^Ran [0-9]+ tests?|^OK|^FAILED|\*\*\* ' "$log" |
        sed -E 's/^(Ran [0-9]+ tests?) in [0-9.]+s$/\1/'
      echo "$targets_line"
      grep -E '^REMOTE_CLEANUP=' "$cleanup_out"
    } > "$record.tmp" && mv "$record.tmp" "$record" && echo "record written to $record"
  fi
  rm -f "$list" "$cleanup_out"
  exit "$rc"
}
trap on_exit EXIT
trap 'echo "verify_remote: interrupted (SIGINT)" >&2; exit 130' INT
trap 'echo "verify_remote: interrupted (SIGTERM)" >&2; exit 143' TERM
trap 'echo "verify_remote: interrupted (SIGHUP)" >&2; exit 129' HUP

made=1
make_status=0
# shellcheck disable=SC2086
$REMOTE_RSYNC_SSH "$REMOTE_HOST" sh -s -- "$REMOTE_TMP" "$label" "$REMOTE_LOCK" <<'EOF' || make_status=$?
tmp=$1; label=$2; lock=$3
[ -f "$lock" ] || { echo "verify_remote: REMOTE_LOCK does not exist on the host; nothing was made (a lock is never created)"; exit 4; }
[ -d "$tmp" ] || { echo "verify_remote: REMOTE_TMP is not a directory on the host; nothing was made"; exit 4; }
umask 077
mkdir -- "$tmp/$label" || exit 5
EOF
case $make_status in
  0) ;;
  4|5) made=0; refuse "could not make the work directory on the host (status $make_status)" ;;
  *) refuse "could not make the work directory on the host (status $make_status)" ;;
esac
echo "work directory $label"

rsync -a --inplace --files-from="$list" -e "$REMOTE_RSYNC_SSH" ./ "$REMOTE_HOST:$work/" &
runner=$!
copy_status=0
wait "$runner" || copy_status=$?
runner=
[ "$copy_status" = 0 ] || refuse "the copy failed (rsync status $copy_status)"

# 3. Build and run the targets under the host's lock.
status=0
# shellcheck disable=SC2086
$REMOTE_RSYNC_SSH "$REMOTE_HOST" sh -s -- "$work" "$REMOTE_LOCK" "$@" > "$log" 2>&1 <<'EOF' &
exec 2>&1
work=$1; lock=$2; shift 2
cd "$work" || exit 2
run=build/verify-remote.run
mkdir "$run" || { echo "verify_remote: the cleanup has claimed the work directory; nothing was run"; exit 2; }
ps -o pgid= -p $$ | tr -d ' ' > "$run/pgid"
unset MAKEFLAGS MFLAGS MAKELEVEL
echo "platform: $(uname -sm)"
echo "compiler: $(cc --version | head -n 1)"
status=0
if [ ! -f "$lock" ]; then
  echo "verify_remote: REMOTE_LOCK does not exist on the host; nothing was run"
  status=2
else
  exec 9< "$lock"
  flock -E 75 -w 7200 9 || status=$?
  if [ "$status" = 0 ]; then
    if make all; then
      for target in "$@"; do
        make "$target" || { echo "TARGET_FAILED=$target"; status=1; }
      done
    else
      status=1
    fi
  fi
fi
: > "$run/done"
exit "$status"
EOF
runner=$!
wait "$runner" || status=$?
runner=
grep -E '^platform: |^compiler: |^[A-Z0-9_]+=(PASS|FAIL)|^TARGET_FAILED=|^Ran [0-9]+ tests?|^OK|^FAILED|\*\*\* ' "$log" || true
case $status in
  0) targets_line="REMOTE_TARGETS=PASS $*"; ran=1 ;;
  75) targets_line="REMOTE_TARGETS=NOT_RUN the lock stayed busy for 7200 s" ;;
  2) targets_line="REMOTE_TARGETS=NOT_RUN see $log" ;;
  *) targets_line="REMOTE_TARGETS=FAIL (status $status), full output in $log"; status=1; ran=1 ;;
esac
echo "$targets_line"
exit "$status"
