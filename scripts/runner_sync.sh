#!/usr/bin/env bash
# Runner side of the branch workflow (docs/OPERATIONS.md, section 4). Each runner owns one branch on GitHub:
# the Acer pushes to "acer", the GPU server to "pc". The Mac merges both into main.
#
#   bash scripts/runner_sync.sh acer            # commit finished runs and push them (safe while a sweep runs)
#   bash scripts/runner_sync.sh acer --update   # also take the newest code and sweep files from main
#                                               # (only between sweeps: a running sweep keeps its old code)
set -euo pipefail
BRANCH=${1:?usage: runner_sync.sh <acer|pc> [--update]}
cd "$(dirname "$0")/.."
if [ "$(git branch --show-current)" = main ]; then   # the Mac's hub branch: running this there renames main and
  echo "on main: this is the hub (use scripts/hub_collect.sh); a runner renames its branch first (OPERATIONS.md 4)"
  exit 1                                             # force-pushes it over the runner's branch on GitHub
fi
if [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ]; then   # an update from before 2026-12-04 stopped halfway
  echo "an earlier update stopped halfway; clean it up once by hand (docs/OPERATIONS.md, 2026-12-04), then rerun" >&2
  exit 1                          # not undone here: undoing resets tracked files a running sweep may have changed
fi
[ "$(git branch --show-current)" = "$BRANCH" ] || git branch -M "$BRANCH"
for d in outputs outputs_parity outputs_env outputs_pilot; do
  if [ -d "$d" ]; then git add "$d"; fi
done
git diff --cached --quiet || git commit -q -m "$BRANCH results $(date +%Y-%m-%d_%H%M)"
git fetch -q origin
if [ "${2:-}" = "--update" ]; then
  # Uncommitted code edits are set aside and put back (--autostash). The Mac commits copies of this machine's run
  # folders into main, often taken while a run was still going, so main and this branch can hold the same file with
  # different contents; -X theirs keeps this machine's newest copy (just committed above) instead of stopping. A
  # conflict git still cannot resolve undoes the update and stops, rather than leaving a rebase half done.
  if ! git rebase --autostash -X theirs origin/main; then
    git rebase --abort
    echo "update not applied: a conflict git could not resolve; nothing changed. Send the output of git status." >&2
    exit 1
  fi
fi
git push -q --force-with-lease origin "HEAD:$BRANCH"
echo "$BRANCH: $(git log -1 --format='%h %s')"
echo "runs on this machine: $(ls outputs | wc -l); behind main by $(git rev-list --count HEAD..origin/main) commit(s)"
