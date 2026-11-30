import threading

from rca_mock_llm.config import Fault, MockConfig
from rca_mock_llm.engine import MockEngine
from rca_mock_llm.request_view import RequestView


def _view(text: str = "hi") -> RequestView:
    return RequestView(endpoint="chat", model="mock-model", last_user=text, prompt_text=text)


def _engine(*faults: Fault, log_size: int = 1000) -> MockEngine:
    return MockEngine(MockConfig(faults=faults), log_size=log_size)


def test_in_flight_call_is_visible() -> None:
    engine = _engine(Fault(id="slow", delay_ms=5000))
    decision = engine.decide(_view())
    (pending,) = engine.calls()
    assert (pending.fault, pending.status, pending.fault_applied) == ("slow", None, None)
    engine.complete(decision, rule="default", status=200)
    (done,) = engine.calls()
    assert (done.status, done.fault_applied) == (200, True)


def test_reset_drops_stale_completions() -> None:
    engine = _engine(Fault(id="slow", delay_ms=5000))
    stale = engine.decide(_view())
    engine.reset()
    fresh = engine.decide(_view())
    engine.complete(stale, rule="default", status=200)
    engine.complete(fresh, rule="default", status=200)
    assert [(c.seq, c.status) for c in engine.calls()] == [(1, 200)]
    assert engine.fault_stats()["slow"].applied == 1


def test_replace_faults_isolates_stats() -> None:
    engine = _engine(Fault(id="a", status=500))
    old = engine.decide(_view())
    engine.replace_faults((Fault(id="a", status=503),))
    engine.complete(old, rule=None, status=500)
    assert engine.calls()[0].status == 500  # old call still completes in the log
    assert engine.fault_stats()["a"].applied == 0  # but not in the new fault's stats


def test_log_eviction_counts_dropped() -> None:
    engine = _engine(log_size=3)
    for _ in range(5):
        engine.complete(engine.decide(_view()), rule="default", status=200)
    assert [c.seq for c in engine.calls()] == [3, 4, 5]
    assert engine.dropped() == 2
    engine.reset()
    assert engine.dropped() == 0 and engine.calls() == []


def test_concurrent_decisions_are_exact() -> None:
    engine = _engine(Fault(id="rl", times=100, status=429), log_size=10_000)

    def worker() -> None:
        for _ in range(250):
            d = engine.decide(_view())
            engine.complete(d, rule=None, status=429 if d.fault else 200)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats = engine.fault_stats()["rl"]
    assert (stats.matched, stats.fired, stats.applied) == (2000, 100, 100)
    calls = engine.calls()
    assert sorted(c.seq for c in calls) == list(range(1, 2001))
    assert sorted(c.fault_call or 0 for c in calls if c.fault) == list(range(1, 101))


def test_occurrence_counts_per_prompt() -> None:
    engine = _engine()
    occ = [engine.decide(_view(t)).occurrence for t in ("a", "b", "a", "a")]
    assert occ == [1, 1, 2, 3]
