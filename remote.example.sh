# Second-machine settings for tools/verify_remote.sh and tools/check_private.sh.
# Copy this file to remote.local.sh (untracked: .gitignore) and fill in your own
# values. The values below are invented examples. Host names, addresses, users
# and paths of real machines belong only in remote.local.sh, never in a tracked
# file; make check-private counts them in the files a commit could publish.

# The ssh command; rsync uses it as its -e. Words separated by single spaces,
# no quotes; options that need quotes belong in ~/.ssh/config.
REMOTE_RSYNC_SSH="ssh -p 2222 -o BatchMode=yes"
# The login, user@host.
REMOTE_HOST="builder@cpu-host.example"
# The host's shared lock, an absolute path: every job on that host takes it
# with flock, so only one runs at a time. It must already exist on the host;
# the tool refuses to run without it and never creates it.
REMOTE_LOCK="/var/lock/shared-jobs.lock"
# Optional, default /tmp, absolute: where the work directory is made.
REMOTE_TMP="/tmp"
