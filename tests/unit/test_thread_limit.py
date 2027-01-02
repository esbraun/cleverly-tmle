"""The thread limiter: still limiting, and no longer rebuilding its controller.

``cleverly.learners._threads`` caches one ``ThreadpoolController`` for the process
because building one walks every loaded shared object, which measured 57% of a DR-TMLE
``retarget``.  Caching a piece of process-global state is exactly the kind of change that
is fast and wrong, so what is checked here is the *behaviour* the cache could break:

* the limit is still applied inside the block and restored after it, including when the
  block raises;
* ``set_thread_limit(None)`` still disables the limiting;
* nesting works, and the inner block's exit restores the outer block's limit rather than
  the original one;
* a pool loaded *after* the cache was built is picked up once something says so, which is
  the one real hazard and the reason :func:`refresh_thread_pools` exists;
* concurrent entry from several threads yields one controller, not one per thread.

The reuse itself is asserted by identity rather than by timing: "the same object came
back" is deterministic where "it was faster" is a measurement on a shared box.

Then a second thing the cache did *not* break and did not fix either: a limiter writes back
whatever it snapshotted, so two overlapping blocks used to restore each other's saved
state.  The concurrency test above cannot see that, because it never enters a limit at all
-- :class:`TestOverlappingBlocks` is what does, and
``test_nested_limits_restore_the_enclosing_one_not_the_original`` is what keeps the
single-threaded LIFO semantics the fix had to preserve.

That class also pins the reason the obvious version of the fix is wrong.  "The limits are
process-global" is only half true: the BLAS pools are, and OpenMP's count is an ICV per
*calling thread*, so a block that took a reference on another thread's instead of applying
its own would leave OpenMP unlimited.  Every block applies; only the outermost snapshot is
kept and restored.
"""

from __future__ import annotations

import contextvars
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from cleverly.learners import _threads
from cleverly.learners._threads import (
    get_thread_limit,
    refresh_thread_pools,
    set_thread_limit,
    thread_limit,
)

threadpoolctl = pytest.importorskip("threadpoolctl")


@pytest.fixture(autouse=True)
def _restore_global_state():
    """Every test here mutates process-global state; put it back.

    The stack is asserted empty *after* each test rather than merely cleared, so a leaked
    entry is reported by the test that leaked it instead of by whichever unrelated one
    runs next and finds the process still limited.
    """
    limit = get_thread_limit()
    yield
    set_thread_limit(limit)
    refresh_thread_pools()
    assert _threads._STACK == [], "a block was left open"
    assert _threads._ROOT is None, "the root limiter was left holding the original"
    assert not _threads._TORCH_ROOTS


def _limits() -> list[int | None]:
    """The current thread count of every pool threadpoolctl can see."""
    return [info["num_threads"] for info in threadpoolctl.threadpool_info()]


def _needs_a_multi_thread_pool() -> list[int | None]:
    """The pools, skipping unless one of them has room to be limited."""
    before = _limits()
    if not before or all(count == 1 for count in before):  # pragma: no cover
        pytest.skip("need a pool with more than one thread to tell the two apart")
    return before


def test_the_controller_is_built_once_and_reused():
    refresh_thread_pools()
    with thread_limit(1):
        pass
    first = _threads._CONTROLLER
    assert first is not None
    with thread_limit(1):
        pass
    assert _threads._CONTROLLER is first


def test_a_refresh_builds_a_new_one():
    with thread_limit(1):
        pass
    first = _threads._CONTROLLER
    refresh_thread_pools()
    assert _threads._CONTROLLER is None
    with thread_limit(1):
        pass
    assert _threads._CONTROLLER is not None
    assert _threads._CONTROLLER is not first


def test_the_limit_is_applied_and_restored():
    before = _limits()
    if not before:  # pragma: no cover - a build with no supported pool loaded
        pytest.skip("no thread pools visible to threadpoolctl")
    with thread_limit(1):
        assert all(count == 1 for count in _limits())
    assert _limits() == before


def test_the_limit_is_restored_after_an_exception():
    before = _limits()
    if not before:  # pragma: no cover - a build with no supported pool loaded
        pytest.skip("no thread pools visible to threadpoolctl")
    with pytest.raises(RuntimeError, match="deliberate"), thread_limit(1):
        raise RuntimeError("deliberate")
    assert _limits() == before


def test_nested_limits_restore_the_enclosing_one_not_the_original():
    before = _limits()
    if not before or all(count == 1 for count in before):  # pragma: no cover
        pytest.skip("need a pool with more than one thread to tell the two apart")
    with thread_limit(2):
        outer = _limits()
        with thread_limit(1):
            assert all(count == 1 for count in _limits())
        assert _limits() == outer
    assert _limits() == before


def test_none_disables_the_limiting_entirely():
    before = _limits()
    if not before or all(count == 1 for count in before):  # pragma: no cover
        pytest.skip("need a pool with more than one thread to tell the two apart")
    set_thread_limit(None)
    with thread_limit():
        assert _limits() == before


def test_an_explicit_limit_overrides_the_configured_default():
    before = _limits()
    if not before:  # pragma: no cover - a build with no supported pool loaded
        pytest.skip("no thread pools visible to threadpoolctl")
    set_thread_limit(None)
    with thread_limit(1):
        assert all(count == 1 for count in _limits())
    assert _limits() == before


def test_a_pool_loaded_after_the_cache_is_seen_once_something_says_so(monkeypatch):
    """A late-loaded native backend is visible after an explicit refresh.

    A controller cached before a library is loaded cannot know about its pool.  Nothing
    detects that automatically -- the detection *is* the walk the cache exists to avoid --
    so callers that load a native backend later can refresh the controller explicitly.
    """
    seen: list[int] = []

    class FakeController:
        lib_controllers = ()

        def __init__(self) -> None:
            seen.append(len(seen))

    monkeypatch.setattr(_threads, "_ThreadpoolController", FakeController)
    refresh_thread_pools()
    assert isinstance(_threads._controller(), FakeController)
    assert _threads._controller() is _threads._controller()
    assert seen == [0]

    refresh_thread_pools()
    _threads._controller()
    assert seen == [0, 1]


def test_concurrent_entry_builds_one_controller(monkeypatch):
    """A thread-backed joblib enters this from several threads at once.

    The construction is made deliberately slow so that four threads are inside
    :func:`_controller` together: without the lock they would each build one, which is
    harmless but is precisely the walk the cache exists to avoid paying.
    """
    built: list[int] = []
    ready = threading.Barrier(4)

    class SlowController:
        lib_controllers = ()

        def __init__(self) -> None:
            time.sleep(0.05)
            built.append(1)

    monkeypatch.setattr(_threads, "_ThreadpoolController", SlowController)
    refresh_thread_pools()

    results: list[object] = []
    lock = threading.Lock()

    def enter() -> None:
        ready.wait(timeout=10)  # all four arrive before any of them builds
        controller = _threads._controller()
        with lock:
            results.append(controller)

    threads = [threading.Thread(target=enter) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(results) == 4
    assert len({id(item) for item in results}) == 1
    assert built == [1]


def test_without_threadpoolctl_the_block_is_a_no_op(monkeypatch):
    monkeypatch.setattr(_threads, "_ThreadpoolController", None)
    refresh_thread_pools()
    with thread_limit(1):
        pass
    assert _threads._CONTROLLER is None


class TestOverlappingBlocks:
    """Two blocks open at once, which is what the limits being process-global costs.

    ``thread_limit`` is public and an ambient ``joblib.parallel_backend("threading")``
    reaches it in one step, so this is a supported use rather than a hypothetical one --
    even though nothing inside the package produces it, every ``map_parallel`` call
    leaving ``prefer=None`` and joblib therefore dispatching to processes.
    """

    def test_one_thread_leaving_does_not_unlimit_another_that_is_still_inside(self):
        """The failure the refcount exists for, and it failed on both counts.

        Without it: B snapshots A's limit rather than the process's, so A's exit writes
        back the original *while B is still in its block*, and B's exit then writes back
        A's limit and leaves the process limited for good.  Both assertions below are what
        that broke.
        """
        before = _needs_a_multi_thread_pool()
        both_inside = threading.Barrier(2, timeout=30)
        a_has_left = threading.Event()
        seen: dict[str, list[int | None]] = {}
        failures: list[BaseException] = []

        def first() -> None:
            try:
                with thread_limit(1):
                    both_inside.wait()
                    seen["a"] = _limits()
            except BaseException as error:  # pragma: no cover - reported below
                failures.append(error)
            finally:
                a_has_left.set()

        def second() -> None:
            try:
                with thread_limit(1):
                    both_inside.wait()
                    assert a_has_left.wait(timeout=30), "the first thread never left"
                    seen["b"] = _limits()
            except BaseException as error:  # pragma: no cover - reported below
                failures.append(error)

        threads = [threading.Thread(target=target) for target in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)

        assert not failures, failures
        assert all(count == 1 for count in seen["a"]), seen
        # Read *after* the other thread's block closed: this is the assertion that fails
        # without the refcount, because the exit above restored the original.
        assert all(count == 1 for count in seen["b"]), seen
        assert _limits() == before

    def test_every_block_applies_and_only_the_outermost_snapshot_is_restored(self, monkeypatch):
        """The design in one assertion: refcount the *snapshots*, not the applies.

        Skipping the apply for a block that asks for the limit already in force is the
        obvious optimisation and it is wrong, because the limits are not uniformly
        process-global: OpenMP's count is an ICV that ``omp_set_num_threads`` sets for the
        calling thread, so a block that took a reference instead of applying would run its
        OpenMP regions unlimited.  ``test_a_second_thread_limits_its_own_thread_local_pool``
        is the same claim measured rather than argued.

        What must not repeat is the *restore*: only the outermost block's snapshot is the
        process's own setting, so it is the only one kept and the only one written back.
        """
        calls: list[str] = []

        class Handle:
            prefix = internal_api = "unknown"
            num_threads = 8

            def set_num_threads(self, n):
                calls.append("restore" if n == 8 else f"apply {n}")
                self.num_threads = n

        monkeypatch.setattr(
            _threads, "_ThreadpoolController", lambda: SimpleNamespace(lib_controllers=[Handle()])
        )
        refresh_thread_pools()
        with thread_limit(1), thread_limit(1), thread_limit(1):
            pass

        # Three applies going in; coming out, two re-applies of the limit that is now
        # innermost, and exactly one restore -- of the first block's snapshot.
        assert calls == ["apply 1", "apply 1", "apply 1", "apply 1", "apply 1", "restore"]
        assert calls.count("restore") == 1

    def test_a_second_thread_limits_its_own_thread_local_pool(self):
        """OpenMP's thread count is per-thread, so a second block cannot be a no-op.

        Skipped where no OpenMP pool is loaded, which is a build without LightGBM or
        scikit-learn's histogram boosting -- there the claim has nothing to be about.  The
        BLAS pools alongside it *are* process-global, which is why the two have to be
        checked by name rather than by "all the pools are at 1".
        """
        pools = threadpoolctl.threadpool_info()
        openmp = [info for info in pools if info["user_api"] == "openmp"]
        if not openmp or all(info["num_threads"] == 1 for info in openmp):  # pragma: no cover
            pytest.skip("no OpenMP pool with more than one thread")

        seen: list[int] = []
        with thread_limit(1):

            def inner() -> None:
                with thread_limit(1):
                    seen.extend(
                        info["num_threads"]
                        for info in threadpoolctl.threadpool_info()
                        if info["user_api"] == "openmp"
                    )

            thread = threading.Thread(target=inner)
            thread.start()
            thread.join(timeout=30)

        assert seen and all(count == 1 for count in seen), seen

    def test_an_out_of_order_exit_still_restores_the_original(self):
        """Non-LIFO release, which one thread cannot produce and two can.

        The inner exit re-*applies* what is now outermost rather than restoring its own
        snapshot, and only the first block's limiter is kept -- so the process's own
        setting comes back whichever order the exits arrive in.
        """
        before = _needs_a_multi_thread_pool()

        # Each block in a context of its own, as on two threads: a block's setting is a
        # ContextVar, which one context cannot leave out of order.
        first, second = contextvars.copy_context(), contextvars.copy_context()
        outer = thread_limit(2)
        inner = thread_limit(1)
        first.run(outer.__enter__)
        second.run(inner.__enter__)
        assert all(count == 1 for count in _limits())

        first.run(outer.__exit__, None, None, None)  # the *enclosing* block leaves first
        assert all(count == 1 for count in _limits()), "the inner block lost its limit"
        second.run(inner.__exit__, None, None, None)

        assert _limits() == before
        assert get_thread_limit() == _threads._LIMIT, "a block's setting outlived it"

    def test_a_forked_child_starts_with_no_open_blocks(self, backend):
        """Called directly rather than by forking: pytest under xdist is a poor place to.

        A child inheriting the stack would record blocks no frame in it will ever exit, so
        its own first block would refcount onto one of them and never restore.
        """
        with thread_limit(1):
            assert _threads._STACK
            _threads._before_fork()
            _threads._after_fork_in_child()
            assert _threads._STACK == []
            assert _threads._ROOT is None
            # The locks came back free, so the child's first entry does not deadlock.
            with thread_limit(1):
                pass
        assert _threads._STACK == []


class TestTheSharedOpenBLASPool:
    """threadpoolctl 3.8 gives a pthreads OpenBLAS pool to one Python thread at a time."""

    def test_a_block_in_another_thread_limits_blas_while_this_thread_holds_a_limiter(self):
        """Under 3.8 the main thread's ``with`` makes it the pool's owner.

        A worker's block must still put BLAS at one, put back the main thread's setting when
        it leaves, and leave no owner behind that would drop the next thread's write. Before
        3.8 there is no owner and this reads the same.
        """
        seen: list[int | None] = []
        failures: list[BaseException] = []

        def worker() -> None:
            try:
                with thread_limit(1):
                    seen.extend(_limits())
            except BaseException as error:  # pragma: no cover - reported below
                failures.append(error)

        with threadpoolctl.threadpool_limits(limits=2):
            before = _needs_a_multi_thread_pool()
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(timeout=60)
            after = _limits()

        assert not failures, failures
        assert seen and all(count == 1 for count in seen), seen
        assert after == before
        shared = getattr(_threads._OpenBLASController, "_SHARED_STATE", None)
        assert getattr(shared, "controlling_thread", None) is None


class Pool:
    user_api = internal_api = "openmp"

    def __init__(self, name, initial):
        self.prefix = self.filepath = name
        self.initial, self.local = initial, threading.local()

    def get_num_threads(self):
        return getattr(self.local, "n", self.initial)

    def set_num_threads(self, n):
        self.local.n = n

    num_threads = property(get_num_threads)

    def info(self, **kw):
        return {"num_threads": self.num_threads, "user_api": self.user_api, "prefix": self.prefix}


class Torch:
    def __init__(self):
        self.omp = Pool("libgomp", 6)
        self.default = None
        self.local = threading.local()
        self.writes = []

    def get_num_threads(self):
        if not hasattr(self.local, "ready"):
            self.local.ready = True
            if self.default is not None:
                self.omp.set_num_threads(self.default)
                self.local.hidden = self.default
        return self.omp.num_threads

    def set_num_threads(self, n):
        self.get_num_threads()
        self.writes.append(n)
        self.default = self.local.hidden = n
        self.omp.set_num_threads(n)

    def pair(self):
        n = self.get_num_threads()
        return n, getattr(self.local, "hidden", n)


def fresh(f):
    with ThreadPoolExecutor(1) as ex:
        return ex.submit(f).result(5)


class StubController(threadpoolctl.ThreadpoolController):
    def __init__(self, pools):
        self.lib_controllers = pools.copy()


@pytest.fixture
def backend(monkeypatch):
    m = Torch()
    m.set_num_threads(4)
    m.pools = [m.omp]
    monkeypatch.setitem(sys.modules, "torch", m)
    monkeypatch.setattr(_threads, "_ThreadpoolController", lambda: StubController(m.pools))
    refresh_thread_pools()
    return m


def test_hidden_count(backend):
    backend.omp.set_num_threads(1)
    with thread_limit(1):
        assert backend.pair() == (1, 1)


def test_first_use(backend):
    def run():
        with thread_limit(1):
            pass
        return backend.pair()

    assert fresh(run) == (4, 4)


def test_default_repaired(backend):
    with thread_limit(1):
        assert fresh(backend.pair) == (4, 4)


def test_writer(backend):
    with thread_limit(1):
        backend.set_num_threads(4)
        with thread_limit():
            assert backend.pair() == (1, 1)
            backend.set_num_threads(4)
        assert backend.pair() == (1, 1)


def test_readiness(backend, monkeypatch):
    backend.__spec__ = SimpleNamespace(_initializing=True)
    backend.pools.clear()
    with thread_limit(2):
        first = _threads._controller()
        assert backend.pair() == (4, 4)
        backend.__spec__._initializing = False
        refresh_thread_pools()
        with thread_limit(3):
            assert _threads._controller() is first
            assert backend.pair() == (3, 3)
            monkeypatch.delitem(sys.modules, "torch")
            with pytest.raises(RuntimeError), thread_limit(1):
                pass
            assert backend.pair() == (3, 3)
    assert backend.pair() == (4, 4)
    assert _threads._controller() is not first


def test_atomic_selection(backend, monkeypatch):
    def discover():
        assert _threads._STATE_LOCK.locked() and _threads._CONTROLLER_LOCK.locked()
        return StubController(backend.pools)

    monkeypatch.setattr(_threads, "_ThreadpoolController", discover)
    with thread_limit(2):
        pass


@pytest.mark.parametrize("order", [0, 1])
def test_local_roots(backend, order):
    local = Pool("libgomp", 6)
    shared = Pool("other", 12)
    shared.internal_api = "unknown"
    shared.local = SimpleNamespace()
    shared.set_num_threads = lambda n: setattr(shared.local, "n", n)
    backend.pools.extend([local, shared])
    events = [threading.Event() for _ in range(3)]

    def worker(i):
        local.set_num_threads(7 + i)
        if i:
            assert events[0].wait(10)
        with thread_limit(2 + i):
            events[i].set()
            assert events[1].wait(10)
            if i != order:
                assert events[2].wait(10)
            assert backend.pair() == (2 + i, 2 + i)
            assert local.num_threads == 2 + i
            assert shared.num_threads == (3 if i == order else 2 + i)
        events[2].set()
        assert local.num_threads == 7 + i
        assert backend.pair() == (4, 4)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker, [0, 1]))
    assert shared.num_threads == 12
    assert fresh(backend.pair) == (4, 4)


@pytest.mark.parametrize("phase", ["entry", "exit"])
@pytest.mark.parametrize(
    "fault", ["start", "read", "setter", "helper", "before", "native", "after"]
)
def test_fault(backend, monkeypatch, phase, fault):
    owner = threading.current_thread()
    armed = phase == "entry"

    def trip(kind):
        nonlocal armed
        if armed and kind == fault:
            armed = False
            raise RuntimeError(kind)

    setter = backend.set_num_threads
    getter = backend.get_num_threads
    start = threading.Thread.start
    extra = Pool("libomp", 8)
    backend.pools.append(extra)
    native = extra.set_num_threads

    def write(n):
        trip("before")
        setter(n)
        trip("setter" if threading.current_thread() is owner else "helper")

    def read():
        if threading.current_thread() is not owner:
            trip("read")
        return getter()

    def launch(thread):
        trip("start")
        start(thread)

    def apply(n):
        trip("native")
        native(n)
        trip("after")

    monkeypatch.setattr(backend, "set_num_threads", write)
    monkeypatch.setattr(backend, "get_num_threads", read)
    monkeypatch.setattr(threading.Thread, "start", launch)
    monkeypatch.setattr(extra, "set_num_threads", apply)
    before = get_thread_limit()
    with pytest.raises(RuntimeError, match=fault), thread_limit(2):
        armed = True
    assert get_thread_limit() == before and extra.num_threads == 8
    assert backend.pair() == fresh(backend.pair) == (4, 4)


def test_permanent_failure(backend, monkeypatch):
    with pytest.raises(RuntimeError, match="start") as caught, thread_limit(2):

        def fail(_):
            raise RuntimeError("start")

        monkeypatch.setattr(threading.Thread, "start", fail)
        raise ValueError("body")
    assert isinstance(caught.value.__context__, ValueError)
    assert "start" in caught.value.__notes__[0]
    assert backend.omp.num_threads == 4
    assert backend.writes == [4, 2, 4]


def test_nested_and_close(backend, monkeypatch):
    def generate():
        with thread_limit(2):
            yield backend.pair()

    stream = generate()
    assert next(stream) == (2, 2)
    writes = backend.writes.copy()
    with monkeypatch.context() as mp:
        mp.setattr(_threads, "_helper", lambda *_: pytest.fail("covered helper"))
        with thread_limit(2):
            assert backend.pair() == (2, 2)
    assert backend.writes == writes
    with thread_limit(3):
        assert backend.pair() == (3, 3)
    assert backend.pair() == (2, 2)
    stream.close()
    assert backend.pair() == (4, 4)


def test_aliases_and_unreadable(backend, monkeypatch):
    other = Pool("libgomp", 8)
    bad = Pool("libgomp", 0)
    backend.pools.extend([other, other, bad])
    with thread_limit(3):
        assert other.num_threads == 3 and bad.num_threads == 0
        bad.set_num_threads(7)
        with thread_limit(2):
            assert bad.num_threads == 7
    assert other.num_threads == 8 and bad.num_threads == 7

    def fail():
        raise LookupError

    monkeypatch.setattr(bad.local, "n", None, raising=False)
    bad.local = type("Bad", (), {"n": property(lambda _: fail())})()
    with pytest.raises(LookupError), thread_limit(2):
        pass
    assert other.num_threads == 8 and backend.pair() == (4, 4)


def test_refresh_race(backend, monkeypatch):
    chosen, waiting, published, entered = [threading.Event() for _ in range(4)]
    late = Pool("libomp", 8)
    built = []

    def make():
        controller = StubController(backend.pools)
        built.append(controller)
        if len(built) == 1:
            chosen.set()
            assert waiting.wait(10)
        return controller

    monkeypatch.setattr(_threads, "_ThreadpoolController", make)

    def first():
        with thread_limit(2):
            published.set()
            assert entered.wait(10)
            assert _threads._controller() is built[0]

    def second():
        assert chosen.wait(10)
        backend.pools.append(late)
        waiting.set()
        refresh_thread_pools()
        refresh_thread_pools()
        assert published.wait(10)
        with thread_limit(3):
            assert late.num_threads == 8
            entered.set()

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.submit(first), pool.submit(second)
        a.result(30)
        b.result(30)
    with thread_limit(1):
        assert late.num_threads == 1
    assert late.num_threads == 8 and len(built) == 2


def test_torch_out_of_order(backend):
    a, b = contextvars.Context(), contextvars.Context()
    outer, inner = thread_limit(2), thread_limit(3)
    a.run(outer.__enter__)
    b.run(inner.__enter__)
    a.run(outer.__exit__, None, None, None)
    assert backend.pair() == (3, 3)
    b.run(inner.__exit__, None, None, None)
    assert backend.pair() == fresh(backend.pair) == (4, 4)


def test_failed_walk_and_removal(backend, monkeypatch):
    calls = []

    def build():
        calls.append(1)
        if len(calls) == 1:
            raise LookupError
        return StubController(backend.pools)

    monkeypatch.setattr(_threads, "_ThreadpoolController", build)
    with thread_limit(None):
        assert not calls
    with pytest.raises(LookupError), thread_limit(2):
        pass
    with thread_limit(2):
        assert backend.pair() == (2, 2)
    monkeypatch.delitem(sys.modules, "torch")
    with thread_limit(1):
        assert "torch" not in sys.modules
    assert len(calls) == 3


def test_a_fit_that_outlives_the_main_thread():
    """Python waits for a thread the script did not join, so its limited blocks must work."""
    script = """
import sys, threading
from tests.unit.test_thread_limit import Torch
from cleverly.learners import thread_limit
m = sys.modules["torch"] = Torch()
m.set_num_threads(4)
def work():
    threading.main_thread().join()
    with thread_limit(1):
        inside = m.pair()
    print(inside, m.pair())
threading.Thread(target=work).start()
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert done.stdout.strip() == "(1, 1) (4, 4)", done.stderr
