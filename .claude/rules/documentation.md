---
paths:
  - "README.md"
  - "docs/**"
---

# Documentation writing

`docs/development/writing-for-readers.md` holds the rules and names the reader of each area.

| area | reader |
| --- | --- |
| `README.md`, `docs/examples/`, `docs/getting-started/`, `docs/user-guide/`, `docs/index.md`, `docs/workflow.md` | a data scientist who knows Python and regression but not causal inference or `cleverly`, and who wants to run the analysis and explain the result |
| `docs/technical-reference/` | a statistician who wants the exact estimand, conditions, and evidence. Terms of art and formulas stay; the table stays the main device where rows are compared |
| `docs/development/` and other pages under `docs/` (`docs/README.md`, `architecture-invariants.md`, `roadmap.md`, `references.md`) | contributors |

The points agents miss most:

- On the data-scientist pages, lead with the answer. Put the main path first and theory after it,
  or in a Details dropdown.
- For the data-scientist pages, define each technical term in plain words where it first
  appears, and do not lean on `cleverly`'s own vocabulary (protocol, identify, nuisance,
  targeting, rung, registry, review probe). Say what the code does, then give the API name.
  The user guide may name the stages of an analysis with their standard terms (identification,
  estimand, estimation, inference, diagnostics, refutation, sensitivity analysis), each defined
  at first use; the tutorials keep plain phrases, except the "Refutation" heading.
- Keep every statistical claim accurate. Simplify by choosing what to say, not by saying
  something false. A condition a claim needs stays, in plain words.
- Write paragraphs of at most six sentences. Use a table only when the reader compares items
  across the same columns.
- Remove machine-writing tells: boilerplate openers, narration of the page ("the table below
  shows"), restated output, repeated caveats, stacked qualifiers, runs of one-idea sentences,
  em dashes, empty transitions. The guide lists them with examples.
- Headings are landmarks a newcomer recognizes, not numbered method steps. Link to another
  page's file, or to the heading that answers the reader; the link test resolves anchors only
  against headings. Every cell of a "where to read" style column carries a working link, never
  "this section" or a section named in quotes beside its page.
- Give evidence for each material claim: a source, a test or artifact, or the condition it
  needs. Check scientific claims against code, tests, artifacts, and sources.
- A reader page borrows facts about refusals, intervals, support labels and study status from
  pages that tests tie to the code. Read them there, link the owning page, and do not copy a full
  list of cases. [Facts a reader page borrows](../../docs/development/writing-for-readers.md#facts-a-reader-page-borrows)
  names the owners.

When you rewrite a whole data-scientist page, or write a new one, run the reader review in the
guide before you hand off. For any doc change, follow the
[documentation procedure](../../docs/development/contributing.md#write-documentation): run
`python -m tests.prose`, judge every finding, refresh the ledger with
`python -m tests.prose --update`, and record `accepted: <reason>` for each retained finding in
`tests/prose-report.md`, keeping existing reasons if they still apply. The fast tier rejects
unjudged findings and stale ledger rows. No tool here certifies plain language or verifies a
scientific claim.

Scope is `README.md` and every reader-facing Markdown, RST, or notebook source under `docs/`.
Generated API pages and `docs/_build/` are not source. Rewrite the text a change touches. Do not
sweep unrelated pages unless the user asks.
