#!/usr/bin/env bash
# Copy generation.db from the cluster checkout to this one.
#
#   bash cluster/slurm/pull_db.sh [DB]
#
# The store may be open in WAL mode (a merge job writing it), so the remote
# copy is taken with SQLite's online backup API, which gives a consistent
# snapshot including anything still in the -wal file; the snapshot is then
# copied down. The local database it replaces is kept as DB.bak.
#
# Settings (environment): DTAM_HOST, an ssh host (default "cluster", as in
# ~/.ssh/config); DTAM_REPO, the checkout on the cluster (default
# ~/dense-tensorized-am, where the README clones it).
set -euo pipefail

DB="${1:-generation.db}"
HOST="${DTAM_HOST:-cluster}"
REPO="${DTAM_REPO:-dense-tensorized-am}"   # relative to the remote $HOME
SNAP=".pull_db.$$.snapshot"

cd "$(dirname "$0")/../.."

echo "snapshotting $HOST:$REPO/$DB"
# The project's Python (env.sh's run_py): a system python3 may predate
# sqlite3's backup API (3.7).
ssh "$HOST" "cd $REPO && source cluster/slurm/env.sh && run_py - '$DB' '$SNAP'" <<'EOF'
import sqlite3, sys
src = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
dst.execute("PRAGMA journal_mode=DELETE")
dst.close()
src.close()
EOF

trap 'ssh "$HOST" "rm -f $REPO/$SNAP"' EXIT

rsync -az --progress "$HOST:$REPO/$SNAP" "$DB.part"

if [[ -f "$DB" ]]; then
    mv "$DB" "$DB.bak"
fi
# A stale -wal/-shm beside the new file would be replayed into it.
rm -f "$DB-wal" "$DB-shm"
mv "$DB.part" "$DB"

echo "pulled $DB ($(du -h "$DB" | cut -f1)); previous copy in $DB.bak"
