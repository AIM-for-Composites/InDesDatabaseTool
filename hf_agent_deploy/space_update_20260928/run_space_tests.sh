#!/usr/bin/env bash
# Run every Space test script against a freshly rebuilt scratch DB each.
#   bash run_space_tests.sh [checkout_dir] [test files...]
# Needs a local Postgres 16 reachable as user pgtest on port 55432 (socket
# in /tmp) — see rebuild_scratch_db.sh. test_pages_smoke.py expects a DB that
# already holds at least one run (run test_e2e.py first, without rebuilding).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CHECKOUT="${1:-$HERE/space}"; shift || true
TESTS=("$@"); [ ${#TESTS[@]} -eq 0 ] && TESTS=(test_frontier_rotation_e2e.py test_agent_state.py test_harvest_loop.py test_e2e.py test_figures_e2e.py test_keep_running.py test_counters_e2e.py test_review_queue_page.py)
export PGHOST=/tmp PGPORT=55432 PGUSER=pgtest
export DATABASE_URL="postgresql://pgtest@/aim_scratch?host=/tmp&port=55432" DB_SSLMODE=disable
export AGENT_WORK_DIR=/tmp/agent_test
fail=0
for t in "${TESTS[@]}"; do
  bash "$HERE/rebuild_scratch_db.sh" "$CHECKOUT" aim_scratch >/dev/null 2>&1 || { echo "!! rebuild failed"; exit 1; }
  rm -rf /tmp/agent_test /tmp/agent_rotation_test
  out=$(cd "$CHECKOUT" && timeout 600 python3 "$t" 2>&1); rc=$?
  npass=$(grep -c '^PASS' <<<"$out"); nfail=$(grep -c '^FAIL' <<<"$out")
  printf '%-30s rc=%d  PASS=%s FAIL=%s\n' "$t" "$rc" "$npass" "$nfail"
  if [ $rc -ne 0 ]; then fail=1; echo "$out" | grep -v '^PASS' | tail -25; fi
done
exit $fail
