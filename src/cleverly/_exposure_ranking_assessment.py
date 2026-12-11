"""The assessment of an exposure-ranking run: each candidate's fit, asked the same question.

:attr:`cleverly.ExposureRankingResult.diagnostics` and ``.sensitivity`` route here.  A run
is a finite partition: each candidate is its own point fit, so each operation runs on each
candidate's fit through that fit's own facade, with that fit's gates, and returns a
:class:`~cleverly.assessment.CandidateReports`.  Nothing here reads the run as one point fit.

A row is composed from the candidates' rows for the same request.  It is available when every
candidate's row is, deferred when no candidate refuses and some defers, and otherwise carries
the first refusing candidate's status and record, named after that candidate.  A run with
``keep_fits=False`` keeps no fit, so every row refuses with
:data:`~cleverly.exposure_ranking.KEEP_FITS_REFUSAL`.
"""

from __future__ import annotations

import re
import traceback
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from ._assessment_cache import (
    _RETAIN_PACKED,
    NoExactKey,
    _cache_key,
    _cached,
    _pack_cached,
    _result_backend,
)
from .assessment import (
    _FAMILY_METHODS,
    _NO_ARGUMENTS,
    ASSESSMENT_CAPABILITIES,
    INTERPRETERS,
    SENSITIVITY_ROUTES,
    VALIDATION_OPERATIONS,
    AssessmentCapability,
    AssessmentItem,
    AssessmentStatus,
    CandidateReports,
    DiagnosticReport,
    DiagnosticsFacade,
    SensitivityFacade,
    TruncationCurve,
    _cache_arguments,
    _capability,
    _CapabilityFacade,
    _combined_candidate_item,
    _item_from_capability,
    _require_argument_mapping,
    _single_pass,
)
from .exceptions import CapabilityError, Refusal, RefusalReason
from .utils.memory import return_freed_heap

__all__ = ["CandidateDiagnostics", "CandidateSensitivity"]

_FAMILY = "exposure_ranking"
_COST_RANK = {"cheap": 0, "moderate": 1, "expensive": 2}
_EXECUTION_RANK = {"summarize": 0, "retarget": 1, "refit": 2}


def _named(candidate: str, refusal: Refusal | None, row: AssessmentCapability) -> Refusal:
    """A candidate's refusal, its condition prefixed with the candidate's name."""
    record = refusal or Refusal(RefusalReason.INVALID_DECLARATION, row.interpretation)
    return replace(record, condition=f"candidate {candidate}: {record.condition}")


def _keep_fits_error() -> CapabilityError:
    from .exposure_ranking import KEEP_FITS_REFUSAL

    return CapabilityError(refusal=KEEP_FITS_REFUSAL)


def compose_rows(operation: str, rows: Mapping[str, AssessmentCapability]) -> AssessmentCapability:
    """One row for ``operation`` from each candidate's row for the same request.

    Parameters
    ----------
    operation : str
        The operation.
    rows : mapping of str to AssessmentCapability
        Each candidate's resolved row, in candidate order.

    Returns
    -------
    AssessmentCapability
        Available when every candidate's row is; deferred, on every argument any candidate
        waits on, when none refuses and some defers; otherwise the first refusing
        candidate's row with its record named after that candidate.  The cost, the
        execution and the seed are the most expensive candidate's.
    """

    def stamped(row: AssessmentCapability, **fields: Any) -> AssessmentCapability:
        return replace(row, result_family=_FAMILY, methods=_FAMILY_METHODS[_FAMILY], **fields)

    for candidate, row in rows.items():
        if not row.available and row.status is not AssessmentStatus.DEFERRED:
            return stamped(row, refusal=_named(candidate, row.refusal, row))
    values = list(rows.values())
    costliest = max(values, key=lambda row: (_COST_RANK[row.cost], _EXECUTION_RANK[row.execution]))
    shared = {
        "requires_arguments": tuple(
            dict.fromkeys(name for row in values for name in row.requires_arguments)
        ),
        "required_artifacts": tuple(
            dict.fromkeys(name for row in values for name in row.required_artifacts)
        ),
        "deterministic_from_saved": all(row.deterministic_from_saved for row in values),
        "accepts_random_state": any(row.accepts_random_state for row in values),
    }
    deferred = [
        (name, row) for name, row in rows.items() if row.status is AssessmentStatus.DEFERRED
    ]
    if not deferred:
        return stamped(costliest, **shared)
    candidate, row = deferred[0]
    return stamped(
        costliest,
        available=False,
        status=AssessmentStatus.DEFERRED,
        refusal=None if row.refusal is None else _named(candidate, row.refusal, row),
        **shared,
    )


@dataclass(frozen=True)
class _Record:
    """What one candidate's facade answers before any request.  It holds no fit or design.

    Parameters
    ----------
    names : tuple of str
        The operations the facade declares, in its order.
    gated : mapping of str to AssessmentCapability
        Each operation's row after the method and replay gates.
    capability : mapping of str to AssessmentCapability
        Each operation's row for the bare request.
    estimands : mapping of str to tuple of str
        The estimands each operation would choose between.
    """

    names: tuple[str, ...]
    gated: Mapping[str, AssessmentCapability]
    capability: Mapping[str, AssessmentCapability]
    estimands: Mapping[str, tuple[str, ...]]


def _release(fit: Any) -> None:
    """Drop the facades a rebuilt fit memoized, so its design goes when the visit ends.

    A fit keeps its facades and each facade keeps the fit, and only the cycle collector
    frees such a pair.  A visit that ended with the pair alive would leave the fit's design
    for a later collection, so a pass over many candidates could hold many designs at once.
    """
    for attribute in ("diagnostics", "sensitivity"):
        vars(fit).pop(attribute, None)


def _detached(error: BaseException) -> BaseException:
    """``error``, and every error it chains to, without the frames that held a fit.

    Each traceback is kept as text in the error's notes, so the frame where a candidate's
    call failed is still shown.
    """
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            frames = "".join(traceback.format_tb(current.__traceback__)).rstrip()
            current.add_note(
                f"Traceback of the candidate's call (most recent call last):\n{frames}"
            )
        current.__traceback__ = None
        pending += [current.__cause__, current.__context__]
    return error


#: A composed refusal and the candidate's own error it was raised from.
_Refused = tuple[CapabilityError, BaseException]


class _CandidateFacade(_CapabilityFacade):
    """The composition both exposure-ranking facades share.

    Every row, every request and every call goes to the candidates' own facades, which apply
    their method, replay, estimand and request gates.  No gate runs at the level of the run.

    A composer holds no candidate's fit.  What a candidate's facade answers before any
    request is a :class:`_Record`, built once per ranking and kept on its ``kept_fits``.
    Everything a call's arguments decide is asked of a rebuilt fit, one candidate at a time:
    a composed call visits each candidate once to ask its gates and once to run, and each
    visit releases the fit before the next candidate is rebuilt.
    """

    #: The operations a facade of this kind declares on a point fit, for a run that keeps
    #: no fit to ask.
    _operations: tuple[str, ...]

    @cached_property
    def _records(self) -> dict[str, _Record]:
        """Each candidate's record, in candidate order; empty without fits."""
        kept = self._result.kept_fits
        if not kept:
            return {}
        records: dict[str, _Record] = kept.records(self._attribute, self._record)
        return records

    def _record(self, name: str, fit: Any) -> _Record:
        del name
        try:
            facade = getattr(fit, self._attribute)
            names = tuple(facade._capability_map)
            return _Record(
                names,
                {operation: facade._gated(operation) for operation in names},
                {operation: facade.capability(operation) for operation in names},
                {operation: facade._estimand_candidates(operation) for operation in names},
            )
        finally:
            _release(fit)

    def _visit(self, name: str, visit: Callable[[str, Any], Any]) -> Any:
        """``visit(name, facade)`` on candidate ``name``'s rebuilt fit, released after.

        Once the fit is gone the visit returns the freed heap (:func:`return_freed_heap`):
        the reports a pass keeps would otherwise hold each rebuilt design's freed pages
        resident, and a pass over 100 candidates at 100,000 rows grew by about 1.7 GB that way
        (X160-F2).  A fit that a reference cycle still holds, such as a recursive closure in
        :meth:`tipping_gamma`'s search, is collected first.  A visit whose call raised keeps
        the fit until its traceback goes, so its pages wait for the next visit's trim.
        """
        fit = self._result.kept_fits[name]
        try:
            return visit(name, getattr(fit, self._attribute))
        finally:
            _release(fit)
            released = weakref.ref(fit)
            del fit
            return_freed_heap(released)

    def _each(self, visit: Callable[[str, Any], Any]) -> None:
        """:meth:`_visit` every candidate in candidate order, one rebuilt fit at a time."""
        for name in self._result.kept_fits:
            self._visit(name, visit)

    def _composed(self, operation: str, read: str) -> AssessmentCapability:
        """Compose every candidate's recorded ``read`` row of ``operation``."""
        if not self._records:
            return self._without_fits(operation)
        return compose_rows(
            operation,
            {
                name: self._lookup(getattr(record, read), operation)
                for name, record in self._records.items()
            },
        )

    def _without_fits(self, operation: str) -> AssessmentCapability:
        from .exposure_ranking import KEEP_FITS_REFUSAL

        return _capability(
            operation,
            _FAMILY,
            artifacts=("candidate fits",),
            interpretation=f"each candidate fit's {operation}",
            available=False,
            status=AssessmentStatus.UNAVAILABLE,
            refusal=KEEP_FITS_REFUSAL,
        )

    def _names(self) -> tuple[str, ...]:
        if not self._records:
            return self._operations
        return next(iter(self._records.values())).names

    @property
    def _declared(self) -> tuple[AssessmentCapability, ...]:
        return tuple(self._gated_map.values())

    @cached_property
    def _gated_map(self) -> dict[str, AssessmentCapability]:
        return {operation: self._composed(operation, "gated") for operation in self._names()}

    @cached_property
    def _capability_map(self) -> dict[str, AssessmentCapability]:
        return {operation: self._composed(operation, "capability") for operation in self._names()}

    def _capability_for_arguments(
        self, operation: str, arguments: Mapping[str, Any]
    ) -> AssessmentCapability:
        self._lookup(self._gated_map, operation)
        if not self._records:
            return self._without_fits(operation)
        rows: dict[str, AssessmentCapability] = {}

        def ask(name: str, facade: Any) -> None:
            rows[name] = facade._capability_for_arguments(operation, arguments)

        self._each(ask)
        return compose_rows(operation, rows)

    def _estimand_candidates(self, operation: str) -> tuple[str, ...]:
        """The estimands every candidate's row would choose between, in the first's order."""
        if not self._records:
            return ()
        each = [record.estimands[operation] for record in self._records.values()]
        return tuple(name for name in each[0] if all(name in other for other in each[1:]))

    def _default_candidates(self, operation: str) -> tuple[str, ...]:
        """The first candidate's estimands: a request binds as that candidate's facade does."""
        if not self._records:
            return ()
        return next(iter(self._records.values())).estimands[operation]

    def _validated_arguments(
        self,
        arguments: Mapping[str, Mapping[str, Any]] | None,
        random_state: int | None,
    ) -> dict[str, dict[str, Any]]:
        """Each candidate's facade clears the request; a run without fits checks its shape."""
        if self._records and arguments:
            cleared: dict[str, dict[str, Any]] = {}

            def clear(name: str, facade: Any) -> None:
                nonlocal cleared
                cleared = facade._validated_arguments(arguments, random_state)

            self._each(clear)
            return cleared
        # No fit to ask, or nothing to clear: the shape is all there is to check, and every
        # candidate's facade would answer an empty block with an empty block.
        _require_argument_mapping(arguments)
        if arguments is None:
            return {}
        unknown = sorted(set(arguments) - set(self._operations))
        if unknown:
            raise KeyError(f"unknown {self._kind} operation(s): {unknown}")
        validated: dict[str, dict[str, Any]] = {}
        for operation, values in arguments.items():
            if not isinstance(values, Mapping):
                raise TypeError(f"arguments[{operation!r}] must be a mapping")
            _, validated[operation] = _single_pass((), values)
        return validated

    def _require(
        self,
        operation: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        called_as: str | None = None,
    ) -> AssessmentCapability:
        """Refuse a call that some candidate's own call refuses, naming that candidate.

        ``called_as`` is accepted for the base signature; the candidate's refusal names the
        operation its own facade was asked for.
        """
        del called_as
        self._require_call(operation, (), arguments or {})
        return self._capability_for_arguments(operation, arguments or {})

    def _refusal(
        self,
        operation: str,
        name: str,
        facade: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> _Refused | None:
        """The composed refusal candidate ``name``'s call would raise first, if any."""
        try:
            facade._require_call(operation, args, kwargs)
        except CapabilityError as error:
            return self._candidate_error(operation, name, facade, error), _detached(error)
        return None

    def _require_call(
        self,
        operation: str,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        *,
        rows: dict[str, AssessmentCapability] | None = None,
    ) -> None:
        """Refuse the call some candidate's own call refuses, visiting each candidate once.

        ``rows``, when given, receives each candidate's row for the request, asked in the
        same visit.
        """
        self._lookup(self._gated_map, operation)
        if not self._records:
            raise _keep_fits_error()

        def ask(name: str, facade: Any) -> _Refused | None:
            refused = self._refusal(operation, name, facade, args, kwargs)
            if refused is None and rows is not None:
                rows[name] = facade._capability_for_arguments(operation, kwargs)
            return refused

        for name in self._result.kept_fits:
            refused = self._visit(name, ask)
            if refused is not None:
                raise refused[0] from refused[1]

    def _candidate_error(
        self, operation: str, name: str, facade: Any, error: CapabilityError
    ) -> CapabilityError:
        """A candidate's refusal, raised as this facade raises the composed row's.

        A candidate facade that refuses by its row puts ``"<kind> '<operation>' is
        <status>: "`` before the condition, or ``"<kind> '<preview>' previews
        '<operation>', which is <status>: "`` from a preview.  The composed row's record
        names the candidate inside that prefix, so the raise reads ``"<kind> '<operation>' is
        <status>: candidate <name>: <condition>"``, which is the composed row's message under
        the same prefix.  A record raised bare by the call itself stays bare, named after the
        candidate.
        """
        record = _named(name, error.refusal, self._gated(operation))
        bare = (error.refusal.condition if error.refusal is not None else "") or ""
        # A preview (``planned_refits`` of ``refute``) names itself before the operation.
        match = re.match(
            rf"{re.escape(facade._kind)} (?:'\w+' previews {re.escape(repr(operation))}, which "
            rf"|{re.escape(repr(operation))} )is (\w+): ",
            bare,
        )
        if match is None:
            return CapabilityError.from_refusal(record)
        condition = (
            f"{self._kind} {operation!r} is {match.group(1)}: candidate {name}: "
            f"{bare[match.end() :]}"
        )
        return CapabilityError.from_refusal(replace(record, condition=condition))

    def _invoke(self, operation: str, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        """Run ``operation`` on every candidate's fit, with the same arguments and seed.

        Every candidate's refusal is asked first, so no candidate refits before another
        refuses.  A candidate whose call still refuses makes the whole call refuse, named
        after it, so no partial report is returned.  The composed reports are filed in the
        run's assessment cache under the request, as a point fit files its own, so the same
        request again rebuilds no candidate.  The budget may drop them only when the composed
        row summarizes or retargets deterministically from saved artifacts.
        """
        args, kwargs = _single_pass(args, kwargs)
        name = f"{self._attribute}.{operation}"
        keyed = _cache_arguments(operation, dict(kwargs))
        try:
            filed = bool(self._records) and (
                _cache_key(name, args, keyed) in self._result.assessment_cache
            )
        except NoExactKey:
            filed = False
        evictable = False
        if not filed:
            rows: dict[str, AssessmentCapability] = {}
            self._require_call(operation, args, kwargs, rows=rows)
            row = compose_rows(operation, rows)
            evictable = (
                row.execution in ("summarize", "retarget")
                and row.deterministic_from_saved
                and not kwargs.get("assume_consistent_mechanism")
            )

        def compute() -> CandidateReports:
            reports = {}

            def run(name: str, facade: Any) -> None:
                try:
                    reports[name] = getattr(facade, operation)(
                        *args, **_candidate_checkpoint(operation, name, kwargs, record=True)
                    )
                except CapabilityError as error:
                    raise self._candidate_error(operation, name, facade, error) from error

            self._each(run)
            return CandidateReports(operation, reports, self._result.backend)

        composed: CandidateReports = _cached(
            self._result, name, args, keyed, compute, evictable=evictable
        )
        return composed

    def _compose_report(
        self,
        *,
        include_refits: bool,
        include_retargets: bool,
        supplied: Mapping[str, Mapping[str, Any]],
        random_state: int | None,
    ) -> DiagnosticReport:
        """The combined report, from one gate visit and one run visit to each candidate.

        It reports what the operation-major report of a point fit would: each row composed
        from the candidates' rows for the same request, a skip or a refusal where that row
        or a candidate's call declines, and otherwise the candidates' reports, each read
        against its own fit.  Every refusal a gate raises is known before any operation
        runs.  A refusal an operation raises while it runs drops that operation's reports,
        names the first candidate that raised it, and is not asked of later candidates.
        """
        if not self._records:
            return super()._compose_report(
                include_refits=include_refits,
                include_retargets=include_retargets,
                supplied=supplied,
                random_state=random_state,
            )
        operations = [row.operation for row in self.capabilities]
        requests = {operation: dict(supplied.get(operation, {})) for operation in operations}
        # Whether a row takes the seed is known only once its candidates' rows are composed,
        # so the gates are asked both with and without it.
        seeds = (False,) if random_state is None else (False, True)
        rows: dict[str, dict[str, AssessmentCapability]] = {op: {} for op in operations}
        gated: dict[tuple[str, bool], _Refused] = {}

        def request(operation: str, seeded: bool) -> dict[str, Any]:
            if seeded:
                return {**requests[operation], "random_state": random_state}
            return requests[operation]

        def gate(name: str, facade: Any) -> None:
            for operation in operations:
                rows[operation][name] = facade._capability_for_arguments(
                    operation, requests[operation]
                )
                for seeded in seeds:
                    if (operation, seeded) not in gated:
                        args, kwargs = _single_pass((), request(operation, seeded))
                        refused = self._refusal(operation, name, facade, args, kwargs)
                        if refused is not None:
                            gated[operation, seeded] = refused

        self._each(gate)
        settled: dict[str, AssessmentItem] = {}
        runs: dict[str, dict[str, Any]] = {}
        for operation in operations:
            capability = compose_rows(operation, rows[operation])
            seeded = capability.accepts_random_state and random_state is not None
            arguments = request(operation, seeded)
            skipped = self._skipped(
                capability,
                arguments,
                include_refits=include_refits,
                include_retargets=include_retargets,
            )
            if skipped is not None:
                settled[operation] = skipped
            elif (operation, seeded) in gated:
                settled[operation] = self._declined(
                    operation, arguments, gated[operation, seeded][0]
                )
            else:
                runs[operation] = arguments
        reports, read, effective, failed = self._run(runs, retain=True)
        items = []
        for operation in operations:
            if operation in settled:
                items.append(settled[operation])
            elif operation in failed:
                items.append(self._declined(operation, runs[operation], failed[operation][0]))
            else:
                items.append(
                    replace(
                        _combined_candidate_item(operation, read[operation]),
                        _report=self._packed(operation, reports[operation]),
                        arguments=effective[operation],
                    )
                )
        return DiagnosticReport(
            tuple(items),
            include_refits=include_refits,
            include_retargets=include_retargets,
            backend=_result_backend(self._result),
            surface=self._attribute,
        )

    def _run(
        self, runs: Mapping[str, Mapping[str, Any]], *, retain: bool
    ) -> tuple[
        dict[str, dict[str, Any]],
        dict[str, dict[str, AssessmentItem]],
        dict[str, dict[str, Any]],
        dict[str, _Refused],
    ]:
        """Run each operation of ``runs`` on every candidate, one visit per candidate.

        Returns each operation's reports and their rows, each read against its own
        candidate's fit, the effective arguments of the first candidate's report, and the
        composed refusal of each operation that some candidate's call raised while it ran.
        ``retain`` keeps each packed report in the assessment cache, as a combined report
        of a point fit does.
        """
        reports: dict[str, dict[str, Any]] = {operation: {} for operation in runs}
        read: dict[str, dict[str, AssessmentItem]] = {operation: {} for operation in runs}
        effective: dict[str, dict[str, Any]] = {}
        failed: dict[str, _Refused] = {}
        if not runs:
            return reports, read, effective, failed
        first = next(iter(self._result.kept_fits))

        def run(name: str, facade: Any) -> None:
            for operation, arguments in runs.items():
                if operation in failed:
                    continue
                token = _RETAIN_PACKED.set(True) if retain else None
                try:
                    report = getattr(facade, operation)(
                        **_candidate_checkpoint(operation, name, arguments, record=True)
                    )
                except CapabilityError as error:
                    composed = self._candidate_error(operation, name, facade, error)
                    failed[operation] = composed, _detached(error)
                    reports[operation].clear()
                    read[operation].clear()
                    continue
                finally:
                    if token is not None:
                        _RETAIN_PACKED.reset(token)
                if name == first:
                    effective[operation] = facade._effective_arguments(operation, arguments, report)
                reports[operation][name] = report
                # A curve is read as its frame, as the combined report of one fit reads it.
                read[operation][name] = INTERPRETERS[operation](
                    report.to_frame() if isinstance(report, TruncationCurve) else report,
                    facade._result,
                    arguments,
                )

        self._each(run)
        return reports, read, effective, failed

    def _packed(self, operation: str, reports: Mapping[str, Any]) -> Any:
        return _pack_cached(
            CandidateReports(operation, dict(reports), self._result.backend),
            _result_backend(self._result),
        )


def _candidate_checkpoint(
    operation: str, name: str, kwargs: Mapping[str, Any], *, record: bool
) -> dict[str, Any]:
    """``kwargs`` for one candidate: its own checkpoint subdirectory, its name on progress.

    One directory records one request, so each candidate keeps its draws in a subdirectory of
    the one passed (X106 G3), and each progress record names the candidate.
    """
    out = dict(kwargs)
    if operation != "refute":
        return out
    checkpoint = out.get("checkpoint")
    if checkpoint is not None:
        out["checkpoint"] = checkpoint.child(name, record=record)
    progress = out.get("progress")
    if progress is not None:
        out["progress"] = lambda record_: progress(replace(record_, candidate=name))
    return out


class CandidateDiagnostics(_CandidateFacade, DiagnosticsFacade):
    """The diagnostics of an exposure-ranking run, read on each candidate's fit.

    Each operation runs on ``result.fits[candidate].diagnostics`` for every candidate and
    returns a :class:`~cleverly.assessment.CandidateReports`.  Each report uses that
    candidate's own estimate and unadjusted interval, not the multiplicity-adjusted test.

    Parameters
    ----------
    result : ExposureRankingResult
        The run.
    """

    _operations = tuple(
        dict.fromkeys(
            row.operation for row in ASSESSMENT_CAPABILITIES if row.result_family == "point"
        )
    )

    def _routed_callable(self, operation: str) -> tuple[Callable[..., Any], bool]:
        function, result_first = super()._routed_callable(operation)
        if not result_first:
            # The signature of the call each candidate runs, not this facade's forwarder.
            function = getattr(DiagnosticsFacade, operation)
        return function, result_first

    def support(self) -> CandidateReports:
        """Each candidate fit's support report.

        Returns
        -------
        CandidateReports
            One support report per candidate.
        """
        return self._invoke("support", (), {})

    def nuisance_models(self) -> CandidateReports:
        """Each candidate fit's held-out nuisance diagnostics.

        Returns
        -------
        CandidateReports
            One nuisance report per candidate.
        """
        return self._invoke("nuisance_models", (), {})

    def score_equations(self, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's score-equation check.

        Parameters
        ----------
        **kwargs
            Passed to each fit's ``diagnostics.score_equations``.

        Returns
        -------
        CandidateReports
            One score check per candidate.
        """
        return self._invoke("score_equations", (), kwargs)

    def corrections(self, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's correction-equation check.

        Parameters
        ----------
        **kwargs
            Passed to each fit's ``diagnostics.corrections``.

        Returns
        -------
        CandidateReports
            One correction check per candidate.
        """
        return self._invoke("corrections", (), kwargs)

    def truncation_curve(self, *args: Any, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's truncation curve.

        Parameters
        ----------
        *args, **kwargs
            Passed to each fit's ``diagnostics.truncation_curve``.

        Returns
        -------
        CandidateReports
            One curve per candidate.
        """
        return self._invoke("truncation_curve", args, kwargs)

    def refute(self, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's refutation, with the same tests and seed.

        Parameters
        ----------
        **kwargs
            Passed to each fit's ``diagnostics.refute``. With ``sample_limit=``, each
            candidate refutes its own sample; the candidates draw the same units only when
            they share a root seed, that is under an explicit ``random_state=`` or seeded
            fits.

        Returns
        -------
        CandidateReports
            One refutation result per candidate.
        """
        return self._invoke("refute", (), kwargs)

    def planned_refits(self, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's planned refits, counted as :meth:`refute` would make them.

        Parameters
        ----------
        **kwargs
            Passed to each fit's ``diagnostics.planned_refits``.

        Returns
        -------
        CandidateReports
            One :class:`~cleverly.validation.PlannedRefits` per candidate. Its ``to_frame``
            stacks the candidates' test rows.
        """
        _, kwargs = _single_pass((), kwargs)
        self._lookup(self._gated_map, "refute")
        if not self._records:
            raise self._as_preview(_keep_fits_error())
        # One visit per candidate: its gate, then its preview, which counts and fits nothing.
        # The first gate refusal is raised before a refusal a preview raised, as asking every
        # gate first would raise it.
        reports = {}
        gated: list[_Refused] = []
        failed: list[_Refused] = []

        def preview(name: str, facade: Any) -> None:
            refused = self._refusal("refute", name, facade, (), kwargs)
            if refused is not None:
                gated.append(refused)
                return
            if failed:
                return
            try:
                reports[name] = facade.planned_refits(
                    **_candidate_checkpoint("refute", name, kwargs, record=False)
                )
            except CapabilityError as error:
                failed.append(
                    (self._candidate_error("refute", name, facade, error), _detached(error))
                )

        for name in self._result.kept_fits:
            if gated:
                break
            self._visit(name, preview)
        for composed, cause in (*gated, *failed)[:1]:
            raise self._as_preview(composed) from cause
        return CandidateReports("planned_refits", reports, self._result.backend)

    def _as_preview(self, error: CapabilityError) -> CapabilityError:
        """The composed refusal of ``refute``, named as :meth:`planned_refits` previews it.

        The per-fit facade names the preview (``"<kind> 'planned_refits' previews
        'refute', which is <status>: "``), so the composed call does too.
        """
        refusal = error.refusal
        prefix = f"{self._kind} 'refute' is "
        if refusal is None or not (refusal.condition or "").startswith(prefix):
            return error
        condition = (
            f"{self._kind} 'planned_refits' previews 'refute', which is "
            f"{refusal.condition[len(prefix) :]}"
        )
        return CapabilityError.from_refusal(replace(refusal, condition=condition))

    def learners(self, **kwargs: Any) -> CandidateReports:
        """Each candidate fit's learner assessment.

        Parameters
        ----------
        **kwargs
            Passed to each fit's ``diagnostics.learners``.

        Returns
        -------
        CandidateReports
            One :class:`~cleverly.validation.LearnerAssessment` per candidate.
        """
        _, kwargs = _single_pass((), kwargs)
        self._bind_arguments("learners", kwargs, partial=False)
        # The candidates' refusals are asked inside the call, before any candidate runs.
        return self._invoke("learners", (), kwargs)

    def _validation_items(self) -> tuple[AssessmentItem, ...]:
        """The validation rows, from one gate visit and one run visit to each candidate.

        A refusal that a candidate's gate or call raises escapes, as it does from a point
        fit's validation: the first operation's, in declared order.  Every gate refusal is
        known before any operation runs.
        """
        if not self._records:
            return super()._validation_items()
        runnable = {
            name: _NO_ARGUMENTS for name in VALIDATION_OPERATIONS if self.capability(name).available
        }
        gated: dict[str, _Refused] = {}

        def gate(name: str, facade: Any) -> None:
            for operation in runnable:
                if operation not in gated:
                    refused = self._refusal(operation, name, facade, (), {})
                    if refused is not None:
                        gated[operation] = refused

        if runnable:
            self._each(gate)
        for operation in runnable:
            if operation in gated:
                raise gated[operation][0] from gated[operation][1]
        reports, read, _, failed = self._run(runnable, retain=False)
        for operation in runnable:
            if operation in failed:
                raise failed[operation][0] from failed[operation][1]
        items = []
        for name in VALIDATION_OPERATIONS:
            if name not in runnable:
                items.append(_item_from_capability(self.capability(name)))
                continue
            items.append(
                replace(
                    _combined_candidate_item(name, read[name]),
                    _report=self._packed(name, reports[name]),
                )
            )
        return tuple(items)

    def _validated_with(
        self,
        sensitivity: SensitivityFacade,
        diagnostic_arguments: Mapping[str, Mapping[str, Any]],
        sensitivity_arguments: Mapping[str, Mapping[str, Any]],
        random_state: int | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Clear both blocks on each candidate in one visit, diagnostics first.

        The diagnostics block's first error is raised before the sensitivity block's, as
        clearing every candidate's diagnostics block first would raise it.
        """
        if not (self._records and (diagnostic_arguments or sensitivity_arguments)):
            return super()._validated_with(
                sensitivity, diagnostic_arguments, sensitivity_arguments, random_state
            )
        cleared: list[dict[str, dict[str, Any]]] = [{}, {}]
        errors: list[Exception | None] = [None, None]
        blocks = (diagnostic_arguments, sensitivity_arguments)

        def clear(name: str, facade: Any) -> None:
            del name
            # The visit releases both of the fit's facades when it ends.
            surfaces = (facade, facade._result.sensitivity)
            for index, (surface, block) in enumerate(zip(surfaces, blocks, strict=True)):
                if errors[index] is None:
                    try:
                        cleared[index] = surface._validated_arguments(block, random_state)
                    except Exception as error:  # raised after the visits, as a pin would
                        errors[index] = error

        self._each(clear)
        for error in errors:
            if error is not None:
                raise error
        return cleared[0], cleared[1]

    def influence(self) -> Any:
        """Refused: each candidate's influence curves are its own fit's.

        Returns
        -------
        InfluenceReport
            Never; the call always raises.

        Raises
        ------
        CapabilityError
            An ``API_REDIRECTION`` to ``result.fits[candidate].diagnostics.influence()``, or
            the ``keep_fits=False`` refusal on a run that kept no fit.
        """
        if not self._result.kept_fits:
            raise _keep_fits_error()
        raise CapabilityError(
            "an exposure-ranking run holds one fit per candidate, and each fit's estimates "
            "carry its own influence curves.",
            reason=RefusalReason.API_REDIRECTION,
            alternative="Call result.fits[candidate].diagnostics.influence() for one candidate.",
        )


class CandidateSensitivity(_CandidateFacade, SensitivityFacade):
    """The sensitivity analyses of an exposure-ranking run, run on each candidate's fit.

    Each analysis runs on ``result.fits[candidate].sensitivity`` for every candidate and
    returns a :class:`~cleverly.assessment.CandidateReports`.  A bound or a benchmark of one
    candidate reads that candidate's own estimate and unadjusted interval, never the
    multiplicity-adjusted test.

    Parameters
    ----------
    result : ExposureRankingResult
        The run.
    """

    _operations = tuple(SENSITIVITY_ROUTES)

    def _dispatch(self, operation: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        return self._invoke(operation, args, kwargs)
