# SuperDARN archive ingestion and conditional cleanup

User request: ingest all useful radar data before deleting source radar downloads.

## Verified inventory

Source: `C:/Users/User/Documents/superdarn-unwin`.
Inventory from the executed audit: 29,908 files, 66,982,941,655 bytes;
29,905 files end in `.fitacf.bz2`. The folder is not Unwin-only.
An earlier limited count found 9,074 Unwin paths, 9,064 distinct Unwin filenames,
and 771 Unwin filename dates. Filename coverage is not proof of accepted measurements.
Existing live `data/raw/superdarn.unwin/daily.parquet` has 483 days; comparing
file counts to daily rows alone does not establish which files were ingested.

## Local reproducibility

- Script: `scripts/research/superdarn_archive_audit.py`.
- Tests: `tests/test_superdarn_archive_audit.py` plus existing `tests/test_unwin.py`.
- Run directory: `data/eval/research/superdarn_archive_audit_run1/`.
- `inventory.jsonl`: every source path, size, modification time and file classification.
- `per_file.jsonl`: compressed-file SHA-256, parser status, record count and daily contributions.
- `execution.log`: stdout/stderr from full audit ingestion.
- `daily_by_station.parquet` and `.csv`: separate station/day aggregates.
- `summary.json`: counts and limitations; updated at completion.

Run (resumes per-file checkpoints against an unchanged inventory):

```
.venv/Scripts/python.exe scripts/research/superdarn_archive_audit.py --out data/eval/research/superdarn_archive_audit_run1
```

Initial executed result: six targeted tests passed; first five real files passed
boundary checks and daily parsing. Full ingestion subsequently launched; consult
execution.log and the checkpoint for actual progress. Initial summary reflects
only five files until the full run finishes.

## Limits and deletion gate

This is research backfill, not a new forecast or evidence of prediction skill.
The +3-day available_at is an assumed latency, not verified historical publication.
The existing parser extracts only quality flags, ground/ionospheric classification,
and velocity aggregates. Other FITACF fields and within-day spatial/temporal details
are NOT preserved by these summaries. Complete record-boundary validation does not
prove that every measurement inside each record was accepted by that parser.

Therefore daily ingestion alone is NOT a lossless substitute for the raw archive.
No source deletion is performed by the audit script. No live daily parquet,
frozen model, ledger, issued card or schedule is changed by that script.

## Final NZ-only audit and cleanup — verified from saved receipts

The initial five-file run above is not the final run. The NZ-only run is saved in
`data/eval/research/superdarn_nz_audit/`. Its per-file receipts contain 9,074
unique Unwin paths and 9,074 compressed-file SHA-256 digests. Of those, 5,571
passed the parser and 3,503 returned `no accepted daily measurements`. The
successful rows contain 10,282,687 parsed records in total (not a count of
accepted measurements), and the output has 483 station-days. This was not a
full ingestion of the mixed global archive; no forecasting test was run.

A separate user-directed cleanup removed all 29,905 `.fitacf.bz2` files in the
mixed source folder (66,980,068,917 bytes, 62.38 GiB). The set of successful
deletion paths matches the full FITACF inventory exactly, and a follow-up scan
found zero raw radar files remaining in that folder. See the preserved
`deletion_results_20261129T214003Z.jsonl`, `deletion_summary_20261129T214003Z.json`
and `closeout_*.log`. The older parser summary's `Raw files retained` note is
pre-cleanup, not the present state. Inventory, digests and daily aggregates are
not a recoverable copy of the raw data, and the 3,503 files did not contribute
accepted daily measurements under this parser.

MVT clarification: the previous disk scan showed the large component is the phone
APK acquisition, not the small executable/tool installation. No MVT deletion was
performed during this radar ingestion.
