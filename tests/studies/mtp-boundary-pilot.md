# Boundary diagnostics

Run from the checkout root with its src and root first on PYTHONPATH.
Copy the two initial files boundaries_ltmle_p4.parquet and
boundaries_sdr_p4.parquet from plans/rows/X334/evidence/studies-build
to a new directory named pilot. Keep these inputs unchanged. The seed is
the first uint32 from SeedSequence([33419291, *cell.encode(), rep]).
Each cell has 1,000 draws, numbered 0 through 999. LTMLE has 0 through
372, so start at shard 2. SDR is complete. No registered draws are used.

Each shard is one process. Use one at a time on a 14 GB machine until peak
resident memory is known. Each writes a separate checkpoint. Repeat a command
after interruption. Copy all shard files to pilot before the final two
commands. Never launch two writers for a shard or merge while writing.

```sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for j in 2 3 4 5 6 7
do
    python -m tests.studies.mtp_boundary_pilot boundaries_ltmle_p4 pilot --shard "$j"
done
python -m tests.studies.mtp_boundary_pilot boundaries_ltmle_p4 pilot
python -m tests.studies.mtp_boundary_pilot boundaries_sdr_p4 pilot
```

For reproduction from empty storage only, shards 0 through 7 for either
cell use the same command with --shard and the zero-based number.
Shard j covers [125j,125(j+1)). At 24.3984 and 24.3115 CPU seconds per
draw, full LTMLE and SDR cost 6.78 and 6.75 CPU hours or 0.85 and 0.84
per full shard. The 627 remaining draws cost 4.25 CPU hours. The slowest
observed draw for either was under 37 CPU seconds. The earlier runner
recorded no peak memory. Reading and merging the complete SDR file peaked at
242,933,760 bytes on Windows. This measures the merge alone. The new runner
saves process peak resident bytes
after each fit and prints the maximum on merge. Check it before increasing
concurrency, leaving memory for the operating system. Only *-complete.parquet
is a full merged sample. Keep the original cell names for design inputs.
