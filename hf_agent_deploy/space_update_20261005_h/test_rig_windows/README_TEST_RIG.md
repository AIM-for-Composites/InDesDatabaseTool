# Test rig used for update "h" (Windows 11, Git Bash)

How "h" was tested on 5 Oct 2026, so the result can be reproduced.

1. **Postgres**: the pgserver binaries in `C:\aim\venv\Lib\site-packages\pgserver\pginstall\bin`:
   `initdb -D <dir> -U pgtest --auth=trust -E UTF8 --locale=C`, then (PowerShell, detached)
   `Start-Process postgres.exe -ArgumentList '-D','<dir>','-p','55432','-c','listen_addresses=127.0.0.1'`.
   A throwaway instance; `C:\aim\pgdata` (port 5433) was not touched.
2. **Python**: a fresh `uv venv --python 3.11` with `uv pip install -r requirements.txt openpyxl`.
   Smart App Control on this PC blocks some pandas / pyarrow DLLs: **pandas 2.3.3** and **pyarrow 19.0.1**
   load; the newest pandas and pyarrow 20+ do not ("An Application Control policy has blocked this file").
   The old `C:\aim\venv` has the same problem with pandas.
3. **Run**: `PY=<venv>\Scripts\python.exe PSQL=<bin>\psql.exe bash run_space_tests.sh <checkout>`.
   One suite at a time per database (`SCRATCH_DB=` picks another one).
