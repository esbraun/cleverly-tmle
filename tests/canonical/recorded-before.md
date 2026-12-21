# Records that predate a change

A registered study reruns for one of two reasons only
([method benchmarking](../../docs/development/method-benchmarking.md#when-a-study-reruns)): a
change is meant to fix it, or there is strong reason to believe its passing result is false for the
code that ships now. A change that only *can* move a study's numbers is no reason. The study keeps
its result, and this ledger says which later change its committed run predates and why the result
stands. A study with a reason to rerun goes in [`reruns-pending.md`](reruns-pending.md) instead.

Each row pins the `manifest.json` of the committed run by its sha256. The row is a gate, checked by
`tests/unit/test_recorded_before.py`:

- The manifest must still have that digest. A regeneration writes a new manifest, so the row then
  fails until the registering change removes it.
- The row's section of its method-evidence page holds a **Recorded before** note that links here,
  names the change, and says why the result stands. A note with no row fails.
- A study is never in both ledgers. A rerun reason supersedes a `stands` judgement, so the row
  moves to `reruns-pending.md`.
- A row changes no label, verdict, grid row or runtime limit, and it never by itself puts a study
  in a run.
- A study that stands was only able to move, so a refit of its committed rows may still match. A
  refit test marks it as a non-strict expected failure (`tests.canonical.recorded_before.is_dated`);
  only a pending rerun (`is_pending`) drives a strict one.

The `change` column names the change the run predates, as a pull request (`#1234`) or a roadmap
fix. The `moved` column says which results the change can move. The `stands` column gives the
judgement: a theory argument, a paired probe and its reading, or that the study licenses no label.

| manifest | sha256 | section | change | moved | stands |
| --- | --- | --- | --- | --- | --- |
