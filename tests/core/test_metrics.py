from agentic_rag.core.metrics import CANDIDATES_IN, CANDIDATES_OUT, LATENCY_MS


def test_metric_constants_are_stable() -> None:
    assert LATENCY_MS == "latency_ms"
    assert CANDIDATES_IN == "candidates_in"
    assert CANDIDATES_OUT == "candidates_out"
