#!/usr/bin/env bash
# Every Space test script, each on a freshly rebuilt team-schema scratch DB.
#   PY=/path/to/python PSQL=/path/to/psql bash run_space_tests.sh <checkout_dir> [test files...]
# Default: every test_*.py. test_pages_smoke.py reads an e2e-populated DB,
# so test_e2e.py runs right before it on the same database.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY="${PY:-python}"
CHECKOUT="${1:?checkout}"; shift || true
TESTS=("$@"); if [ ${#TESTS[@]} -eq 0 ]; then TESTS=($(cd "$CHECKOUT" && ls test_*.py)); fi
DB="${SCRATCH_DB:-aim_scratch}"
export DATABASE_URL="postgresql://pgtest@127.0.0.1:${PGPORT:-55432}/$DB" DB_SSLMODE=disable PYTHONIOENCODING=utf-8 PYTHONUTF8=1
fail=0
for t in "${TESTS[@]}"; do
  bash "$HERE/rebuild_scratch_db.sh" "$CHECKOUT" "$DB" >/dev/null 2>&1 || { echo "!! rebuild failed"; bash "$HERE/rebuild_scratch_db.sh" "$CHECKOUT" "$DB"; exit 1; }
  rm -rf /c/tmp/agent_* /tmp/agent_* 2>/dev/null
  if [ "$t" = "test_pages_smoke.py" ]; then (cd "$CHECKOUT" && timeout 900 "$PY" test_e2e.py >/dev/null 2>&1); fi
  out=$(cd "$CHECKOUT" && timeout 900 "$PY" "$t" 2>&1); rc=$?
  npass=$(grep -c '^PASS' <<<"$out"); nfail=$(grep -c '^FAIL' <<<"$out")
  printf '%-32s rc=%d  PASS=%s FAIL=%s\n' "$t" "$rc" "$npass" "$nfail"
  if [ $rc -ne 0 ]; then fail=1; echo "$out" | grep -v '^PASS' | tail -${TAIL:-25}; fi
done
exit $fail
