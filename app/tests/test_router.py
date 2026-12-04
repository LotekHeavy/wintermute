"""Unit tests for the 0-ms deterministic HeuristicRouter."""

from wintermute.config import RouterConfig
from wintermute.router import HeuristicRouter, should_use_web


def test_router_defaults_to_fast() -> None:
    router = HeuristicRouter(RouterConfig())
    decision = router.route("Hallo, wie geht es dir?")
    assert decision.mode == "fast"
    assert decision.enable_thinking is False
    assert decision.temperature == 0.15


def test_router_explicit_overrides() -> None:
    router = HeuristicRouter(RouterConfig())
    d_think = router.route("hi", force_mode="think")
    assert d_think.mode == "think"
    assert d_think.enable_thinking is True
    assert d_think.reason == "explicit:think"

    d_fast = router.route(
        "Bitte analysiere diesen riesigen Architektur-Refactor " * 20,
        force_mode="fast",
    )
    assert d_fast.mode == "fast"
    assert d_fast.enable_thinking is False


def test_router_detects_length_stacktrace_multifile_and_keywords() -> None:
    router = HeuristicRouter(RouterConfig(think_min_chars=100))

    long_dec = router.route("a" * 101)
    assert long_dec.mode == "think"
    assert "length>" in long_dec.reason

    trace_dec = router.route(
        'Traceback (most recent call last):\n  File "app.py", line 12, in <module>'
    )
    assert trace_dec.mode == "think"
    assert trace_dec.reason == "stacktrace_detected"

    multi_dec = router.route("Vergleiche wintermute/router.py mit wintermute/client.py")
    assert multi_dec.mode == "think"
    assert multi_dec.reason == "multi_file_context"

    kw_dec = router.route("Bitte prüfe einen Edge Case")
    assert kw_dec.mode == "think"
    assert kw_dec.reason == "keyword:edge case"


def test_should_use_web_heuristic() -> None:
    assert should_use_web("Was ist die aktuelle Python Version 2026?") is True
    assert should_use_web("Wie ist der Bitcoin Preis heute?") is True
    assert should_use_web("Prüfe https://example.com/docs") is True
    assert should_use_web("Wieviel Memory verbrauchst du aktuell?") is True
    assert should_use_web("Erkläre den Unterschied zwischen List und Tuple in Python.") is False
    assert should_use_web("Schreibe eine FastAPI Route für Healthcheck.") is False
