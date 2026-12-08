#!/bin/sh
# Count, without printing them, the second machine's details in the files a commit could publish.
#
# usage: tools/check_private.sh [--config FILE]
#   --config FILE  the settings (default remote.local.sh at the top of the working tree; see
#                  remote.example.sh)
#
# The files searched are the ones git lists as tracked, or untracked and not ignored
# (git ls-files -co --exclude-standard), which is what committing the working tree could
# publish. remote.local.sh itself is ignored, so it is not among them unless that changes.
# For each value below the tool prints a label and the number of files and lines that contain
# it (grep -F, case-sensitive), never the value:
#   host           the host part of REMOTE_HOST
#   user           the user part of REMOTE_HOST, when it has one
#   address        the host name ssh connects to, from REMOTE_RSYNC_SSH -G REMOTE_HOST (reads the
#                  ssh configuration; nothing is sent), when it differs from host
#   ssh user       the user ssh logs in as, the same way, when REMOTE_HOST has no user part
#   jump host      ssh's ProxyJump, the same way, when one is set
#   lock           REMOTE_LOCK
#   tmp            REMOTE_TMP, unless it is unset or /tmp
# A short value can match unrelated text; the label says which value to look for by hand.
#
# Exit status: 0 no value found, 1 some value found, 2 a missing setting or a bad argument.
set -eu
set -f
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
refuse() { echo "check_private: $*" >&2; exit 2; }

config=./remote.local.sh
while [ $# -gt 0 ]; do
  case $1 in
    --config) [ $# -ge 2 ] || refuse "--config needs a file"; config=$2; shift 2 ;;
    *) refuse "unknown argument '$1'" ;;
  esac
done
[ -f "$config" ] || refuse "$config is missing (copy remote.example.sh to remote.local.sh and fill it in)"
case $config in /*|./*) ;; *) config=./$config ;; esac
# shellcheck source=remote.example.sh disable=SC1091
. "$config"
[ -n "${REMOTE_HOST:-}" ] || refuse "$config: REMOTE_HOST is empty or not set"
[ -n "${REMOTE_RSYNC_SSH:-}" ] || refuse "$config: REMOTE_RSYNC_SSH is empty or not set"
case $REMOTE_RSYNC_SSH in
  *[!A-Za-z0-9\ @._/:=,+-]*) refuse "$config: REMOTE_RSYNC_SSH may contain only letters, digits, single spaces and @ . _ / : = , + -" ;;
esac

found=0
count() {
  # grep -H -c prints FILE:N for every file (/dev/null keeps grep off stdin); the last field
  # is the count.
  counts=$(git ls-files -z -co --exclude-standard |
    xargs -0 grep -H -F -c -e "$2" -- /dev/null 2>/dev/null |
    awk -F: '$NF > 0 { f++; n += $NF } END { print f + 0 " files, " n + 0 " lines" }')
  echo "$1: $counts"
  case $counts in "0 files"*) ;; *) found=1 ;; esac
}

case $REMOTE_HOST in
  *@*) user=${REMOTE_HOST%@*}; host=${REMOTE_HOST#*@} ;;
  *) user=; host=$REMOTE_HOST ;;
esac
count host "$host"
[ -z "$user" ] || count user "$user"
# shellcheck disable=SC2086  # split into words, as tools/verify_remote.sh does
resolved=$($REMOTE_RSYNC_SSH -G "$REMOTE_HOST" 2>/dev/null) || resolved=
if [ -z "$resolved" ]; then
  echo "address: ssh -G gave nothing, not counted"
else
  address=$(printf '%s\n' "$resolved" | awk '$1 == "hostname" { print $2; exit }')
  ssh_user=$(printf '%s\n' "$resolved" | awk '$1 == "user" { print $2; exit }')
  jump=$(printf '%s\n' "$resolved" | awk '$1 == "proxyjump" { print $2; exit }')
  if [ "$address" = "$host" ]; then
    echo "address: the same as host"
  elif [ -n "$address" ]; then
    count address "$address"
  fi
  if [ -z "$user" ] && [ -n "$ssh_user" ]; then count "ssh user" "$ssh_user"; fi
  if [ -n "$jump" ] && [ "$jump" != none ]; then count "jump host" "$jump"; fi
fi
[ -z "${REMOTE_LOCK:-}" ] || count lock "$REMOTE_LOCK"
case ${REMOTE_TMP:-/tmp} in /tmp|/tmp/) ;; *) count tmp "$REMOTE_TMP" ;; esac
echo "files searched: $(git ls-files -z -co --exclude-standard | tr -cd '\0' | wc -c | tr -d ' ')"
if [ "$found" = 0 ]; then echo "CHECK_PRIVATE=PASS"; else echo "CHECK_PRIVATE=FAIL"; exit 1; fi
