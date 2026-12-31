# Stacked point-treatment CV-TMLE evidence at five folds

This fixture holds the `five-fold-cvtmle` study: the `canonical-cvtmle` laws, learners, margins and
property families, and the `default_fit` band cell of `default-simultaneous-bands`, at five outer
folds. It has no comparator. `tests/studies/five_fold_cvtmle.py` declares the design and the red
reading, and `tests/unit/test_five_fold_cvtmle_design.py` checks them.

Run a disposable smoke into a scratch directory outside the repository.

```console
python -m tests.canonical.five_fold_cvtmle.regenerate --replicates 20 --output <scratch>
```

Run the declared study once, from a clean pushed commit, with every thread variable set to 1.

```console
python -m tests.canonical.five_fold_cvtmle.regenerate --output <empty scratch> --jobs 4
python -m tests.studies.evidence.document --slug five-fold-cvtmle
```

The declared run form of `tests/canonical/declared_run.py` writes the artifacts, the manifest and
`run.log` to the scratch directory, and it copies them here.

The run fits 4,000 primary replications per law, 10,000 replications of the calibration cell, 6,000
of the band pair and 4,000 of every other property cell. Every gate passes.
