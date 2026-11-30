# Nuisance learners

Every estimator in `cleverly` starts from fitted nuisance functions: an outcome regression, a
treatment mechanism and, where the design has them, missingness, censoring, intermediate and
hazard models. This page states how the learners in `src/cleverly/learners/` build those fits,
which checks exist for them, and what none of the checks establishes. How the rows of each fit are
chosen is the subject of [CV-TMLE and cross-fitting](cv-tmle.md). The user guide's
[methods and learners](../user-guide/methods-learners.md) page shows how to pass a learner.

## What a learner must provide

A nuisance slot takes a scikit-learn estimator object with `fit` and either `predict` or
`predict_proba`. A string such as `"glm"` is refused at configuration time, so the configuration
always names the model that is fitted (`_validate_learner` in
`src/cleverly/learners/library.py`; `tests/unit/test_learner_object_contract.py` checks every slot
of `ModelSpec`, `TMLE`, `LTMLE` and `DRTMLE`, and a string library). A learner whose `fit` names
`sample_weight` or takes `**kwargs` receives the fit's observation weights. A learner that takes
neither is fitted unweighted: with a `UserWarning` when the estimator fits it, and silently inside
a Super Learner's cross-validation. The cluster codes reach only a `fit` that names `groups`
(`fit_learner`, `supports_sample_weight` and `accepts_groups` in
`src/cleverly/learners/_fitting.py`).

When an estimator carries a seed, every `random_state` of the learner that is `None`, at any depth
of `get_params(deep=True)`, takes that seed on a clone, and an explicit seed is kept
(`seed_unset` in `src/cleverly/learners/_fitting.py`). A seeded fit is then a function of its data
and its seed. `tests/unit/test_learner_seeding.py` checks it under two global seeds, after showing
that the global seed does move an unseeded SAGA fit.

## The default learner

`resolve_learner` (`src/cleverly/learners/super_learner.py`) turns an empty slot with no fallback
into `SuperLearner(task=task, n_folds=learner_folds, clip=(0.0, 1.0), random_state=seed, n_jobs=1)`
over the default library. `learner_folds` is an estimator argument, 5 by default, and the
adaptive TMLE passes its own count (`inner_folds` of `fit_adaptive_tmle`). A `SuperLearner` that
the caller constructs keeps its own `n_folds`, 10 unless set.

A classification role gives its task to a `SuperLearner` with `task=None`, on a clone. Left to infer
its task, that learner reads only a 0/1 target as classification. On a treatment with three or more
arms, it would fit a regression ensemble with no class probabilities
(`tests/unit/test_untasked_super_learner_roles.py`). A regression role leaves `task=None` to the
target. Several slots never reach that default.

| empty slot | what it fits | code |
| --- | --- | --- |
| missingness and intermediate (`TMLE`); censoring (`LTMLE`, `SDR`, `IPSI`) | the treatment learner, and the default ensemble only when the treatment slot is empty too | `TMLE._plan_learners` in `src/cleverly/estimators/tmle.py`; `_SequentialEstimator` in `src/cleverly/longitudinal/estimator.py` |
| an eliminated competing event | the censoring learner | `_SequentialEstimator` |
| the pseudo-outcome regression of the earlier nodes | the outcome learner | `_SequentialEstimator._pseudo_learner` |
| the `DRTMLE` reduced regressions | the outcome learner for the reduced outcome and the mechanism residual, the treatment learner for the reduced treatment | `src/cleverly/estimators/drtmle.py` |
| the `SDR` and `IPSI` pseudo-outcome regression, with the outcome slot empty too | the default ensemble with no clip, because a transformed pseudo-outcome leaves $[0, 1]$ | `SDR._pseudo_learner`, `IPSI._pseudo_learner` |
| a regression of `StructuralNestedMean` | the outcome learner, and when that slot is empty too, the default ensemble with no clip; its classifications keep the clip | `src/cleverly/longitudinal/structural.py` |
| every learner of `SequentialGComputation`, `SequentialIPW` and `ParametricGFormula` | a main-terms `GLM`, as R `ltmle`'s `SL.library="glm"` | `_Baseline` in `src/cleverly/longitudinal/estimator.py`; `src/cleverly/longitudinal/gformula.py` |

The outer split is separate. `TMLE` cross-fits by default at ten outer folds, so the default fit
of one nuisance trains each library candidate sixty times: fifty on the inner folds and ten on the
outer training sets ([CV-TMLE and cross-fitting](cv-tmle.md)).

## Super Learner

`SuperLearner` (`src/cleverly/learners/super_learner.py`) is a cross-validated convex ensemble.
On each call to `fit` it:

1. draws the inner folds with `make_folds`. A classification task is stratified on its target
   (`StratifiedKFold`, or `StratifiedGroupKFold` with clusters), and a regression task takes the
   package's `random_partition`, grouped when clusters are passed. The fold count is capped at the
   rarer class count and at the cluster count (`resolve_n_folds`). With clusters, no candidate is
   scored on a row of a cluster it trained on. A candidate's own internal cross-validation, such as
   the penalty choice of the default library's lasso, receives no cluster codes;
2. fits each candidate on each inner training set and predicts the held-out rows, after
   clipping to `clip` when one is set;
3. drops, with a `UserWarning`, a candidate that raised on any fold, and raises `DataError` when
   every candidate raised;
4. scores each remaining candidate by its weighted cross-validated risk: squared error for a
   regression task, and the negative log-likelihood for a classification task, with predictions
   clipped to $[10^{-9}, 1 - 10^{-9}]$ before the log;
5. combines the out-of-fold predictions with the meta-learner, and refits the kept candidates on
   every row.

| `meta_learner` | what it solves | R `SuperLearner` analogue | when its solver fails |
| --- | --- | --- | --- |
| `"cc_ls"` | weighted least squares over the simplex, by SLSQP and an exact re-solve on the active set | `method.CC_LS` | the discrete selector, also used when the solution's risk exceeds the best candidate's |
| `"nnloglik"` | weighted negative log-likelihood over the simplex | `method.NNloglik` | `"cc_ls"`, and through it the discrete selector |
| `"nnls"` | non-negative least squares, then divided by the sum of the weights | `method.NNLS` | the discrete selector |
| `"discrete"` | all weight on the candidate of smallest cross-validated risk | `discreteSL = TRUE` | none needed |
| `"auto"`, the default | `"nnloglik"` for a classification task, `"cc_ls"` otherwise | none | as above |

A target with more than two levels is fitted one-vs-rest: one binary ensemble per class, each
with its own weights and risks, normalized at prediction time so each row sums to one. A row whose
class ensembles all predict zero reads the uniform distribution.

### What the oracle result covers

Polley (2010, Theorem 1) states the Super Learner oracle result under bounded data, squared-error
loss, folds drawn independently of the data, and a finite grid of meta-learner values, as
[references](../references.md) records them. Under those conditions the selected combination does
asymptotically as well as the best combination on the grid. `"cc_ls"` and `"discrete"` on a
regression task minimize squared error. The package solves `"cc_ls"` on the continuous simplex,
which the theorem reaches only through a grid approximation that the package does not state.

For `"nnloglik"`, and for `"discrete"` on a classification task, the package applies the
bounded-loss oracle inequality that its `SuperLearner` docstring attributes to van der Laan, Polley
and Hubbard (2007). This project has not read that source, so the claim is unverified here. The
log-likelihood loss is bounded only because predictions are clipped to $[10^{-9}, 1 - 10^{-9}]$,
which bounds it by about $\log 10^{9} \approx 20.7$. An oracle inequality's constants grow with
that bound and with a variance bound of the loss, so even granted, the statement is asymptotic and
says nothing usable at a practical sample size. This affects the default combination of every
binary nuisance.

When `"nnloglik"` falls back to `"cc_ls"` on a binary target, that fit minimizes squared error,
so its oracle statement is the squared-error one. Its reported `cv_risk` stays the log-likelihood
risk, because the reported loss follows the task. No oracle result covers `"nnls"`: the division
does not give the simplex minimizer, and
`tests/unit/test_super_learner_refit_and_simplex.py::TestTheSimplexLeastSquaresMetaLearner` holds a
law on which it keeps the weight on a much worse candidate. None covers the one-vs-rest
normalization or the stratified and grouped inner split either. The package keeps the inner split
as part of the training algorithm and makes no oracle claim for it
([the Super Learner inner split](cv-tmle.md#the-super-learner-inner-split)).

## The default library

`default_library(task)` (`src/cleverly/learners/library.py`) returns three scikit-learn
estimators. The settings are fixed in the code. Only the two penalized models choose a tuning
parameter from the data, by their own internal cross-validation.

| candidate | classification task | regression task |
| --- | --- | --- |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier` | `HistGradientBoostingRegressor` |
| `random_forest` | `RandomForestClassifier` | `RandomForestRegressor` |
| `lasso` | standardization, then `LogisticRegressionCV` with an L1 penalty (`saga`) over eight penalties `np.logspace(-3, 2, 8)`, chosen by 5-fold log loss | standardization, then `LassoCV` with 5 folds |

Both boosting models use 200 iterations, learning rate 0.05, 15 leaves, at least 20 rows per leaf
and no early stopping. Both forests use 300 trees with at least 10 rows per leaf. Every candidate
that takes a `random_state` receives the ensemble's seed.

## Parametric learners with a stacked score

A Super Learner has no estimating equation the package can differentiate. `GLM`,
`ParametricOutcome` and `ParametricMechanism` are parametric fits whose score an estimator can
stack with its own.

| learner | model | used by |
| --- | --- | --- |
| `GLM` (`src/cleverly/learners/glm.py`) | unpenalized maximum likelihood with a canonical link, in the families of R `glm`: binomial (a fractional target is quasi-binomial), baseline-category multinomial, Gaussian. Main terms, with products up to `interactions`. A column aliased on the weighted fit rows takes a zero coefficient and leaves the score, as in R | the stacked intervals of [sequential g-computation and IPW](sequential-baselines.md) and of the [parametric g-formula](parametric-gformula.md) |
| `ParametricOutcome`, `ParametricMechanism` (`src/cleverly/learners/parametric.py`) | unpenalized logistic regression on a fixed vocabulary of feature maps, solved by Newton steps on equilibrated columns. Non-convergence or an ill-conditioned information matrix raises `DataError` | the stacked interval of the per-arm outcome-adaptive C-TMLE ([parametric per-arm intervals](collaborative-tmle.md#parametric-per-arm-intervals)) |

## Learners built from classifiers

A continuous treatment has a conditional density, which no scikit-learn learner predicts. The
binned density (`src/cleverly/learners/density.py`) factorizes it into discrete hazards on a grid
of bins, so one binary classifier fitted on the long `(unit, bin)` expansion estimates all of
them (Díaz Muñoz and van der Laan 2011, Section 2). The package refines the outer bins and reads
the density as a corrected log frequency polygon, its own construction.
[Modified treatment policies](point-treatment-tmle.md#modified-treatment-policies) states the grid,
the reading and their conditions, and [the density route](longitudinal-tmle.md#the-density-route)
gives its memory cost over time.

The classifier density ratio (`src/cleverly/learners/density_ratio.py`) stacks the observed rows
and the rows the policy assigns. A classifier of the copy label then gives the ratio as the odds
$\hat u / (1 - \hat u)$ (Díaz, Williams, Hoffman and Schenck 2023, Section 5.4). Two of its
rules are stated on no other page. First, $\hat u$ is read below $1 - 10^{-12}$. That guard
prevents a division by zero and caps the ratio near $10^{12}$, far above any ratio a fit that
passes the positivity checks reports. Second, the outer folds split
units, never stacked rows, and the Super Learner's inner folds are grouped by unit, because a
unit's two copies share its covariates.

## Neural-network learners

`TorchMLPRegressor` and `TorchMLPClassifier` (`cleverly.learners.torch`, roadmap X94 part (a)) are
scikit-learn estimators backed by a multilayer perceptron. They need the optional extra
`cleverly[torch]`, which installs PyTorch; construction works without it, and `fit` raises an
`ImportError` that names the extra and the CPU wheel. Each one fits any nuisance slot that takes a
learner, and serves as a `SuperLearner` candidate. `learner_family` reads them as adaptive.

| setting | default | why |
| --- | --- | --- |
| `hidden` | `(64, 64)` | two hidden layers, no dropout or batch norm, which would make a prediction depend on the batch. On the development laws, a wider (128, 128) SiLU network and a deeper (64, 64, 64) ReLU network did no better |
| `activation` | `"silu"` | smooth, $x\,\sigma(x)$ (Elfwing, Uchibe and Doya 2018); `"relu"` gives the piecewise-linear network that Farrell, Liang and Misra (2021) study |
| `lr`, `weight_decay` | `3e-3`, `1e-4` | AdamW. A rate of `1e-3` under-trained the SiLU network at n = 500; a decay of `1e-1` nearly doubled the error of the Kang and Schafer regression at n = 10,000 |
| `batch_size`, `max_epochs` | `128`, `500` | |
| `validation_fraction`, `patience` | `0.2`, `40` | early stopping on a held-out fifth of the rows passed to `fit`, keeping the weights of the epoch with the lowest validation loss (Kvamme and Borgan 2021, Sec 2.2). At the rate of `3e-3`, a patience of 20 left errors up to about 40% larger at n = 500 |

The defaults were chosen by held-out error against the truth on three development laws that no
registered study uses: Friedman's first regression function, the Kang and Schafer (2007)
transformed covariates, and a law of sines and products, each with a regression and a binary
target, at n = 500, 2,000 and 10,000. The earlier ReLU defaults (`lr=1e-3`, `patience=20`) were
not stopped too soon: at n = 2,000 a patience of 100 kept the same epoch in 13 of 18 fits and
lowered no error by more than 1%. They reached their validation minimum with a piecewise-linear
fit of smooth functions.

Against those ReLU defaults, the SiLU defaults lowered the geometric mean of the paired
held-out error ratios, over both targets and the three sizes, by about 41% on the Friedman law
and 17% on the law of sines. They left the Kang and Schafer law about level (0.97, 2-SE interval
0.91 to 1.03). Three of the 18 law, target and size cells are worse, by 11% to 14%. A single
network fit costs about 1.5 times as much on average and up to about 2 times at n = 10,000; a
cross-fitted TMLE fit with three networks at n = 2,000 costs about 1.4 times as much.

The inputs, and a regression target, are standardized with the weighted mean and SD of the rows
passed to `fit`. In a cross-fitted fit those are a fold's training rows, so the validation split
and the stopping rule read no held-out row. `sample_weight` weights every loss. The fitted
weights of the default network are stored as NumPy arrays, so a fitted learner pickles and
predicts without PyTorch.

A seeded fit draws its initial weights and its batches from a local PyTorch generator and its
validation split from a NumPy generator of the same seed; no fit reads or moves PyTorch's global
generator. It runs at `get_thread_limit()` threads and restores the thread count after it, or
leaves it alone when the limit is `None`. The same data, seed and thread count give bitwise-equal
fits on one machine and one PyTorch build.

The interval of a fit with these learners assumes each nuisance converges in $L_2$ fast enough
that the products of the errors are $o(n^{-1/2})$. Farrell, Liang and Misra (2021, Theorems 1 and
3) prove such a rate for the exact empirical-risk minimizer over a growing ReLU network class;
no theorem covers the network as the package trains it, with Adam and early stopping, and the
default SiLU activation is outside that class. A
cross-fitted fit needs no Donsker condition. An in-sample fit with an adaptive learner, such as a
network, in any slot or among a Super Learner's candidates has no Donsker argument behind its
interval, so cross-fitting (the default: `cross_fit=True` on a point estimator, `n_folds` of 2
or more on `LTMLE`) is the supported route. The package labels no
nuisance learner by name: a fit with a network reads the support row of the same fit with any other
adaptive learner ([what the checks do not establish](#what-the-checks-do-not-establish)).

### Reaching the network

Each learner gives two levels of access to its network. The constructor parameters above set the
architecture and the training. The parameters below hand the PyTorch objects to the user, and
each defaults to `None` (or the value shown), which is the shipped fit, bitwise: a test fits the
defaults against a frozen copy of the loop as it shipped and requires equal weights
(`tests/unit/test_torch_hooks.py::TestNeutrality`).

| parameter | what it takes | refused |
| --- | --- | --- |
| `module` | `module(spec, generator) -> torch.nn.Module`, a new network on each call, in place of the package's. `spec` is a `ModuleSpec` (`n_inputs`, `n_outputs`, `task`); `generator` is the fit's seeded `torch.Generator` | a live module; a returned object that is no module; outputs of another shape than `(b, n_outputs)` |
| `param_groups` | `param_groups(module) -> list[dict]`, the optimizer's parameter groups (per-layer rates, no decay on biases) | groups holding parameters that are not the module's |
| `optimizer` | `optimizer(params) -> torch.optim.Optimizer`, in place of AdamW, for example `functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)` | a live optimizer; a non-default `lr` or `weight_decay` beside it, which it would ignore; an optimizer over other parameters |
| `lr_scheduler` | `lr_scheduler(optimizer)`, a scheduler. A `ReduceLROnPlateau` is stepped with the validation loss, or the training loss when nothing is held | a live scheduler |
| `lr_scheduler_interval` | `"epoch"` (default) or `"step"`: step the scheduler after each epoch or after each mini-batch update | `"step"` with `ReduceLROnPlateau` |
| `train_step` | `train_step(step)`, one mini-batch update. `step` is a `TrainStep` with `module`, `optimizer`, `scheduler`, `closure`, `rows` and `epoch`; `closure()` zeroes the gradients, computes the weighted batch loss, calls `backward()` and returns the loss. The package steps a scheduler whether or not the step called `optimizer.step()`, so a step that skips it makes PyTorch warn "Detected call of `lr_scheduler.step()` before `optimizer.step()`" | |
| `train_fn` | `train_fn(module, data, *, generator)`, the whole loop (below) | beside `param_groups`, `optimizer`, `lr_scheduler`, `train_step`, `keep_optimizer_state=True` or a non-default `lr_scheduler_interval`, all of which configure the package's loop |
| `keep_optimizer_state` | `True` keeps the optimizer's `state_dict` at the kept epoch as `optimizer_state_` | with `train_fn` |
| `predict_batch_size` | rows per forward pass of a `module=` network; `None` gives 4,096 | a non-positive value; any value on the default network, which predicts in NumPy in one pass |

The hooks take factories because a cross-fitted estimator clones the learner for each fold, and
`sklearn.base.clone` would deep-copy a live object: every fold would start from one
initialization drawn outside the fit's seed, and a module already trained on the full data would
carry the held-out rows into each fold. A live module, optimizer or scheduler is refused with a
`TypeError` before any fit, also inside a `SuperLearner` library or a pipeline.

A factory can still
return shared state, such as a closure that caches one module. The package records each tensor a
fit with `module=` changed, and refuses a module that holds one: "the module that `module=`
returned holds parameters or buffers that an earlier fit trained". A tensor no fit changed, such as
a frozen layer shared by reference, may be shared. This check fires only where the objects are
shared (`n_jobs=1`, threads, one worker's batch), so the rule is "return a new module" at every
`n_jobs`. A module pretrained on the rows of this fit leaks the held-out rows, which no check can
see.

Seeding under the hooks. The fit's seed, its `generator` and its validation split come from the
same place as on the default fit, and every hook runs inside the fit's thread limit. User code
often draws from PyTorch's global generator (`nn.Linear`'s own initialization, `nn.Dropout`), so
when `module`, `train_step` or `train_fn` is set the fit runs inside
`torch.random.fork_rng(devices=[])` with the fork seeded from the fit's seed. Such a fit is still a
function of its data and seed, and the caller's global state is restored after it. The package
does not seed NumPy's or Python's global generators for user code; concurrent fits on threads
race on the forked global state; and kernels or devices the user picks carry their own
determinism.

Prediction runs on one of two paths. With `module=None`, whatever the other hooks, the network is
the package's `nn.Sequential`, its weights are `coefs_` and `intercepts_`, and prediction is the
NumPy forward pass as shipped, which pickles and predicts without PyTorch. With `module=` the
fitted learner keeps the module's `state_dict` as NumPy arrays (`state_`) and its `spec_`, and
predicts with the module in `eval()` mode, in chunks of `predict_batch_size` rows. The
learner pickles its hooks with `cloudpickle`, so a lambda or a closure travels under plain
`pickle` too. Loading them needs PyTorch when they build PyTorch objects, which is the usual case,
and a load without PyTorch, from `pickle` or from `cleverly.load()` of a saved result, raises an
`ImportError` that names the learner and its hooks.

After every fit with `module=` the package predicts up to 16 training rows as one batch, one at a time and permuted, and refuses a
difference above $10^{-5}$ of the output scale: "The module that `module=` built gives row {i} a
different output when the other rows of its batch change, so a held-out row's prediction would read
other held-out rows." Cross-fitting needs each held-out prediction to be a function of the
training fold at that row alone.

`train_fn` receives a `TrainingData`: `tensors` (the standardized inputs and the targets),
`weights` (as passed to `fit`), `train_rows` and `validation_rows` (the package's seeded split),
`loss` (the per-row loss of what the slot estimates: the squared error, or the log loss),
`batch_loss(rows)` (the weighted loss the package's own loop minimizes) and `settings` (the
high-level values). Every row belongs to the rows passed to `fit`, so a split the function makes
stays inside the fold. It returns a `TrainingRecord` or `None`; `None` leaves `training_record`,
`n_epochs_` and `best_epoch_` as `None`. After it returns, the package moves the module to CPU in
`float32` and refuses a non-finite parameter. On the default network it also compares the module
with the NumPy forward pass on training rows, and refuses a function that added a forward hook or
changed a layer: "`train_fn` changed what the network computes". Under `train_fn`, the use of the
weights, the validation rows and the kept epoch are the function's.

The support-row rule is the rule for non-default hyperparameters. A network built by `module=`,
or trained by your own `optimizer=`, `lr_scheduler=`, `train_step=` or `train_fn=`, leaves the
configuration the limits below measured, as a non-default setting does. Its fit reads the same
support rows: the support key reads the configuration and not the learner, so a cross-fitted fit
reads the row of the same fit with any other adaptive learner (`TestNeutrality` pins this for a `module=`
fit, alone and in a library). The slot still estimates what it always does, the conditional mean
or the class probabilities, and a `train_fn` that minimizes another loss estimates something
else; the targeting step then corrects only through the other nuisances. The package adds no loss
option for that reason.

After the fit, `build_module()` returns a new `torch.nn.Module` holding the fitted weights, in
`eval()` mode, on either path; changing it leaves the learner as fitted. `to_tensor(X, device=None)`
is the input map, the standardized `float32` tensor, and `from_outputs(outputs)` is the output map,
which takes a tensor on any device and of any float dtype, or an array, and returns `predict` for
the regressor and `predict_proba` for the classifier. The composition equals the prediction to
`float32` rounding. `x_centre_`, `x_scale_`, `y_centre_`, `y_scale_` and `classes_` are the maps'
constants, for folding into an exported module. `optimizer_state_` (with
`keep_optimizer_state=True`) is the optimizer's `state_dict` taken with the kept weights, or at the
last epoch when nothing is held; for Adam it holds about twice the parameters. No estimator keeps
its fitted fold learners, so this access is for a learner fitted directly.

```python
# Needs PyTorch: pip install cleverly[torch]
import numpy as np
import torch

from cleverly.learners.torch import TorchMLPRegressor

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(300, 3))
y = X[:, 0] - X[:, 1] ** 2 + 0.1 * rng.normal(size=300)
learner = TorchMLPRegressor(hidden=(16,), max_epochs=50, random_state=0).fit(X, y)

# Inference on another device; the GPU route is not tested in CI.
device = "cuda" if torch.cuda.is_available() else "cpu"
network = learner.build_module().to(device)
with torch.no_grad():
    predictions = learner.from_outputs(network(learner.to_tensor(X, device=device)))


# An exported module that takes raw rows and returns predictions, with the maps folded in.
class Exported(torch.nn.Module):
    def __init__(self, learner):
        super().__init__()
        self.network = learner.build_module()
        self.register_buffer("centre", torch.as_tensor(learner.x_centre_, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(learner.x_scale_, dtype=torch.float32))
        self.y_centre, self.y_scale = learner.y_centre_, learner.y_scale_

    def forward(self, x):
        return self.network((x - self.centre) / self.scale) * self.y_scale + self.y_centre


exported = Exported(learner).eval()
with torch.no_grad():
    raw = exported(torch.as_tensor(X, dtype=torch.float32)).reshape(-1).numpy()
```

### Measured limits

At the defaults, with no hook set, on one six-covariate law at n = 2,000 (cleverly-tmle commit cab70c7e1, branch
`claude/x94-sa-run`, 2,800 draws per law), cross-fitted `TMLE` with both MLP learners had an SE
ratio of 1.027 (99% interval 0.994 to 1.062) and coverage 0.956 with complete outcomes. With
outcomes missing at random it had an SE ratio of 1.041 (1.005 to 1.080), which is conservative by
up to about 8%, coverage 0.957 and a bias of 0.0020 (95% interval 0.0003 to 0.0036, 0.06 SD). In the re-pilot and its
diagnosis (commits 90d2db477 and 232c9fbb9), the extra spread came from the outcome and treatment
fits, and no defect was found. This describes one law; it does not show that the learner meets the
rate condition on yours.

## Other learners

| learner | what it fits | where it is stated |
| --- | --- | --- |
| the covariate screen (`src/cleverly/learners/screeners.py`) | a lasso of the outcome on the treatment-model covariates with the treatment held fixed, which keeps the covariates the treatment mechanism then reads. R `tmle`'s `prescreenW.g` screens marginally instead | [covariate screening](point-treatment-tmle.md#covariate-screening) |
| the L1 logistic path (`src/cleverly/learners/_l1_logistic.py`) | the propensity candidates of `strategy="lasso"` on a penalty path: the R `glmnet` binomial objective, and the ungrouped multinomial one, with standardized columns and an unpenalized intercept. A proximal Newton solver accepts a solution at a Karush-Kuhn-Tucker residual of at most $10^{-10}$ and otherwise raises `L1ConvergenceError`. No estimator stacks its score | [candidate sequences](collaborative-tmle.md#candidate-sequences) |
| hazard learners (`cleverly.survival`) | Cox models, selected by cross-validated partial likelihood, and stratified Nelson-Aalen estimators as a one-member library | [hazard learners](continuous-time-survival.md#hazard-learners) |
| rule learners | each fold's treatment rule, fitted to a doubly robust pseudo-outcome by any learner the caller passes | [learned rules](point-treatment-tmle.md#learned-rules), "Rule learners" |
| the EP learner | the efficient plug-in curve of a conditional effect | [the EP learner](conditional-effects.md#the-ep-learner), and [learned rules](point-treatment-tmle.md#learned-rules), "The EP rule learner" |

## Fitted learners on the result

With `keep_learners=True` a fit keeps, in every draw, each fold's fitted learner of every
nuisance whose predictions enter the estimate. The option is a constructor keyword of `TMLE`,
`DRTMLE`, `AdaptiveIPTW`, `DoseResponseTMLE`, `EPEstimator` and `StructuralNestedMean`, a
keyword of `fit_adaptive_tmle`, and `Runtime(keep_learners=True)` on the method route. It is off
by default, and keeping changes no reported number: the package never reads a kept learner after
the fit, and keeping draws no random numbers. `tests/unit/test_keep_learners.py` checks that
every estimate, standard error and influence curve is bitwise equal with the option on and off,
at `n_jobs=1` and `n_jobs=2`.

`result.fitted_learners` holds the reported draw's learners, and
`result.repeats[r].nuisance.fitted_learners` each draw's, as a
`cleverly.learners.kept.FittedLearners`: a mapping from a `LearnerKey` to a `FoldFits`, which
maps a fold label to the fitted learner. A result that keeps nothing returns `None`.

| key field | what it indexes |
| --- | --- |
| `nuisance` | the name the fit's diagnostics give the nuisance: `"propensity"`, `"outcome"`, `"missingness"`, `"treatment_observation"`, `"intermediate"`, `"density"`, `"ratio"`, `"tuner"`, `"rule"`, a reduced regression, A-TMLE's `"g"`, `"pi"`, `"pibar"`, `"theta"`, `"qt"`, `"q"` and `"delta"`, EP's `"final"`, and the structural nested mean's `"outcome"` and `"treatment"` |
| `node`, `horizon` | the time node, and the horizon, of a structural nested mean's nuisance |
| `arm`, `level`, `regimen`, `stratum` | the arm, intermediate level, regimen or baseline stratum of a nuisance fit separately for each |
| `component` | a dose component of a vector treatment, or `"cells"` for its cell classifier |
| `round`, `term` | the round of a reduced regression refitted in every round, and the basis term that weights it |
| `scope` | tells apart two fits of one nuisance on the same rows |

Fold label `k` is a learner trained without fold `k` of the draw's split (`fits.folds`), so it
predicts fold `k`'s rows out of fold. Label `(k, m)` is trained without folds `k` and `m`: the
inner designs of DR-TMLE, the leave-two-folds-out mechanisms of adaptive IPTW and A-TMLE's fold
pairs. Label `"all"` is a fit on every analysis row of a draw with two or more folds: a tuned
cap's tuner on every row and EP's final learner. A fit with one fold has the only label `0`. A
fold whose binary target took one value keeps a `ConstantFit`, whose `predict_proba` returns
that value. `fits.role` names the method field the learner came from, such as
`"outcome_learner"`. A string looks up the one key with that `nuisance`, `select(**fields)`
filters the keys, and `candidates(key, fold)` returns a kept Super Learner's refitted library
members by name, per class for a one-vs-rest ensemble.

These fits are not kept. A learner's own inner fits (a Super Learner's candidates and its
inner-fold fits, a screener's fit) are held by the kept outer learner. Fits that only select
run under an explicit not-kept frame: a learned rule's inner cross-fit, the EP-loss rule's
per-size fits, EP's size step under `size="cv"`, and a tuned cap's preflight. Bootstrap
replicates, cluster-jackknife refits and every post-fit refit or check (`refit`, `refute`,
`stability`, `targeting_curve`) keep nothing. A supplied nuisance, A-TMLE's working basis and a
`FittedPolicy` are not learners of a nuisance and have no key.
`tests/unit/test_keep_learners_sites.py` fails on a direct fit call that files nothing and
names no reason, and on a not-kept frame without a reason.

The kept learners do not depend on `n_jobs` or the joblib backend: each task returns its
learners with its value, and the parent files them in task order. A learner fitted in a worker
process must pickle; one that cannot is refused with a message naming its class, and fits at
`n_jobs=1` or under the threading backend. A class defined in a notebook comes back from a
worker process as a pickled copy. `result.save()` and `cleverly.load()` round-trip the kept
learners. A load that cannot import a module raises `ImportError` naming it, and says when the
result keeps its fold learners, which then need the learner's library.

No memory guard counts kept learners. They cost about draws × folds × kept nuisances fitted
learners, a Super Learner holding its library and its out-of-fold predictions;
`fitted_learners.pickled_size()` gives the uncompressed pickled size in bytes.

The option is refused (`MethodConfigurationError`, reason `IMPLEMENTATION_GAP`) where the fit
cannot yet keep its learners: `CTMLE`, whose collaborative search fits on selection splits of
its own; the longitudinal estimators (`LTMLE`, `SDR`, `IPSI`, `SurvivalDRTMLE`,
`SurvivalCTMLE`, `SequentialGComputation`, `SequentialIPW`, `ParametricGFormula`), which keep
them in a later release; the continuous-time survival engine; and `rank_exposures`. The
[scope and refusals](scope-and-refusals.md) page lists the texts.

## The checks that exist

| check | what it establishes | test or study |
| --- | --- | --- |
| the object contract | every nuisance slot and a library refuse a string, and a learner the fit cannot clone is refused by name | `tests/unit/test_learner_object_contract.py` |
| seeding | a seeded ensemble and a seeded learner are functions of their data and seed; explicit seeds are kept and the caller's object is not mutated | `tests/unit/test_learner_seeding.py` |
| the default library | the three candidate names and their regression classes, and the library's naming and refusal rules. No test asserts the settings above, whose source is `default_library` | `tests/unit/test_learners.py::TestLibrary` |
| the ensemble | simplex weights, the discrete selector following the cross-validated risk, `"nnloglik"` as the binary default, a failing candidate dropped and all failing refused, clusters kept whole by the inner folds, weights moving the fit | `tests/unit/test_learners.py::TestSuperLearner` |
| the meta-learners | `"cc_ls"` returns the simplex minimizer (against a brute-force search) independently of the outcome's scale, `"nnls"` does not, and both fallbacks fire | `tests/unit/test_super_learner_refit_and_simplex.py::TestTheSimplexLeastSquaresMetaLearner` |
| refits | a refit replaces every fitted attribute, whichever branch either fit took | `tests/unit/test_super_learner_refit_and_simplex.py::TestARefitReplacesTheEarlierFit` |
| the inner split | flipping a held-out row's target moves no inner split of the fold that holds it out, and does move the others | `tests/unit/test_fold_policy_rules.py::TestTheInnerSplitDoesNotReadHeldOutRows` |
| grouped folds | a learner that can memorize a cluster reproduces held-out outcomes exactly under an ungrouped split and cannot under the grouped one | `tests/unit/test_crossfit_leakage.py` |
| the L1 path | agreement with a frozen copy of the coordinate-descent solver it replaced, with mutation controls on its branches | `tests/unit/test_l1_solver.py` |
| the L1 path against `glmnet` | the solver meets its residual tolerance, reads R `glmnet`'s coefficients as near-optimal on the same objective, and matches its predictions within ten times `glmnet`'s own gap, weighted and unweighted | `tests/unit/test_ctmle_sequence_witness.py::TestTheSolver` |
| `GLM` | equality with the unpenalized maximum-likelihood fits, the Jacobian and information against finite differences, aliasing and the refusals | `tests/unit/test_glm.py` |
| the parametric C-TMLE learners | equality with unpenalized scikit-learn fits, invariance to column scale, the refusals, and parity with the study pipelines, which a mutated basis breaks | `tests/unit/test_parametric_learners.py` |
| the binned density | exact arithmetic invariants; the grid and the reading against closed forms with deliberate-mutation controls; a tail error that falls with $n$ under the default bin count | `tests/unit/test_density.py`, `tests/unit/test_density_reconstruction.py`, `tests/unit/test_density_bins_consistency.py` |
| the classifier ratio | the folds split units on a vector treatment block | `tests/unit/test_density_ratio_vector.py` |
| the covariate screen | each component of the screen (partialling on the treatment, the interactions, the spline basis, the floor), each with a mutation control that fails | `tests/unit/test_outcome_screen.py` |
| an adaptive learner at few clusters | interval calibration of stacked `TMLE` at 10 to 40 clusters and cross-fitted `LTMLE` at 20, with the default library on every nuisance | the reporting [few-cluster default library](method-evidence/few-cluster-adaptive-learners.md) study |
| the density and classifier routes | interval calibration of a point modified treatment policy through the classifier ratio, and through the binned density with an oracle hazard learner, which isolates the grid and the reading from the learner | the gated [density tails](method-evidence/mtp-density-tails.md) study |
| weights reaching the learners | with linear and logistic learners, the plug-in from weighted nuisance fits is on target for the weighted population and the unweighted plug-in is not; R `tmle` agrees on the same samples | the gated [learned weighted point-treatment TMLE](method-evidence/learned-weighted-point-treatment-tmle.md) study |
| the PyTorch perceptrons | a seed gives bitwise-equal fits and two seeds differ; the caller's random state and thread count are untouched; integer weights equal duplicated rows; the kept epoch is the validation minimum on a fixture that overfits; an interaction a linear model misses is learned | `tests/unit/test_torch_mlp.py`, run by the CI torch job |
| the access hooks | with no hook set a fit equals a frozen copy of the shipped loop bitwise; each hook acts (a nonzero witness) and has a control; live objects and caching factories are refused; a batch-reading module is refused; a held-out row leaves its fold's network unchanged; a hooked fit is a function of its seed and leaves the global generator alone, with a mutation that removes the fork failing; the accessors reproduce the prediction | `tests/unit/test_torch_hooks.py`, run by the CI torch job |
| network support labels | a fit with a network in a slot, a library or a reduced regression reads the key and row of the same fit with scikit-learn's perceptron, in-sample and cross-fitted | `tests/unit/test_torch_support_labels.py` |
| rule learners | interval calibration of the learned-rule value with the blip and weighted-classification learners | the gated [rule learners](method-evidence/learned-rule-learners.md) study |

[Nuisance model quality](validation-methods.md#nuisance-model-quality) reports the loss,
calibration and Super Learner weights of one fit's nuisances. It describes that fit and makes no
repeated-sampling claim.

## What the checks do not establish

The unit tests above establish that each learner computes what its construction states. The
studies measure estimators on their own laws with their own learners. Neither kind certifies a
learner on a user's law.

No check shows that a learner meets the rate an influence-curve interval needs: that the product
of the $L_2(P_0)$ errors of the outcome regression and the treatment mechanism is $o_P(n^{-1/2})$.
Over time, and with missingness or censoring, the condition covers the other mechanisms too.
The interval assumes it ([CV-TMLE and cross-fitting](cv-tmle.md) lists it among the conditions a
valid interval needs). A fit that is not cross-fitted also needs the nuisance estimators to lie in
a Donsker class, which a data-adaptive learner need not satisfy. Cross-fitting removes that
condition, though it still needs $L_2$ consistency. It is the default for `TMLE` and `LTMLE`, but
not for every estimator: the C-TMLE selection uses its own folds, and the sequential baselines fit
in sample.

The package decides "data-adaptive" by exact class (`learner_family` in `src/cleverly/_support.py`).
A learner is parametric when its class is exactly `LogisticRegression`, `LinearRegression` or
`GLM`, or declares `cleverly_learner_family = "parametric"`. Every other learner is adaptive,
`Ridge`, `LogisticRegressionCV`, any subclass and the default library included. On the $t$ tier
below, `nuisance_family` also counts as parametric a `SuperLearner` whose candidates are all
parametric, and a `Pipeline` of fixed-basis transforms before a parametric step.

The package applies these conditions to the support label of every estimator only on a clustered
fit on the $t$ tier, from its interval floor to 39 positive-mass clusters. There, an in-sample fit
with a data-adaptive learner is experimental by the Donsker argument, with its interval shown. A
cross-fitted fit is experimental unless every adaptive learner is the default library and the fit
lies inside the ground that `few-cluster-adaptive-learners` measured (`adaptive_nuisance_shortfall`
and `_adaptive_qualifiers` in `src/cleverly/_support.py`; [few clusters](inference.md#few-clusters)
states the rule).

Some fits read the learner at any cluster count. `AdaptiveIPTW` ([adaptive IPTW](adaptive-iptw.md#contract))
and the learned rule fitted on all rows ([learned rules](point-treatment-tmle.md#learned-rules),
"One rule fitted on all rows") read `learner_family` in their support keys: an adaptive learner
there matches no support row, so the fit reads experimental. Some support rows also pin the
learner class: the parametric g-formula rows require `GLM`, and the ratio-trim rows require
`LinearRegression`, so a fit with another class matches none of them (`SupportRow.matches`;
`src/cleverly/_support_rows.py` declares the rows). Apart from the density-route policy fits
below, every other fit off the $t$ tier keeps its row's label whatever learner it uses, so the
rate and Donsker conditions are the analyst's to judge.

An in-sample point policy fit of a continuous dose on the density route reads
`density_learner_family`. It is `known` when the treatment learner's class declares
`cleverly_density = "known"`, meaning the learner returns the law's exact density, as the oracle
learners of the shift studies do; otherwise it is the learner's family. The shift rows give the
method the exact density and declare `known`, so a fit that learns its density matches none of them
and reads experimental, with the shift row as the nearest. A user who passes the true density may
declare it the same way.

A longitudinal policy fit with the TMLE or SDR engine reads the density learner too when its
ratio is on the density route and some treatment node is continuous or mixed
(`longitudinal_key`). In sample it reads `density_learner_family`, and out of fold it reads
`density_learner_signature` and the bin count, as the point fit does. Most of these rows give the
method the exact dose density, so they declare `known`; out of fold that is the signature `known`
on the 320 bins the studies fit at n = 2,000. The pricing rows `G40.tau2`,
`G40.tau3` and `G40.tau5` and the hazard row `G61.density` fit a correctly specified density with
finitely many parameters on the data, a logistic hazard on a fixed spline basis and a (truncated)
Gaussian location model, whose classes declare `cleverly_learner_family = "parametric"`. Those rows declare
`parametric`, so an adaptive density learner reads experimental on them, and a parametric one
matches them, its specification being the analyst's to judge. A fit that
learns its density matches no exact-density row, and
`tests/unit/test_support_rows.py` swaps the density on each kind of row to check that the fit
leaves it.

A cross-fitted point density-route fit does not read the family: the
[learned-density study](method-evidence/point-shift-learned-density.md) measured a cross-fitted
additive shift whose density is a regularized `HistGradientBoostingClassifier` on 40 bins. Out
of fold the key reads the density learner's class and every setting but its seed
(`density_learner_signature`) and the bin count, so only a fit with exactly that learner and bin
count matches the study's row; the row's limits name what it does not read, among them the outcome
learner and the policy kind. The same study found the in-sample learned interval narrow, covering
0.8967 for a `+1.0` shift.

The rate at which a density ratio read from the binned density converges is the package's own
argument, measured by the witnesses and the density-tails study, and not a published theorem
(module docstring of `src/cleverly/learners/density.py`). The oracle gaps of the Super Learner are
stated [above](#what-the-oracle-result-covers).

TMLE is doubly robust in this exact sense: under positivity, the point estimate is consistent when
either the outcome regression or the treatment mechanism is estimated consistently. The interval
needs both, at the product rate above.
