from app.orchestrator.loop_safety import RepeatedActionDetector


def test_distinct_actions_never_trigger():
    detector = RepeatedActionDetector(threshold=3)
    assert not detector.would_be_stuck("web_search", {"query": "a"})
    detector.record("web_search", {"query": "a"})
    assert not detector.would_be_stuck("web_search", {"query": "b"})
    detector.record("web_search", {"query": "b"})
    assert not detector.would_be_stuck("web_search", {"query": "c"})


def test_repeated_identical_action_triggers_at_threshold():
    detector = RepeatedActionDetector(threshold=3)
    args = {"query": "same"}

    assert not detector.would_be_stuck("web_search", args)
    detector.record("web_search", args)

    assert not detector.would_be_stuck("web_search", args)
    detector.record("web_search", args)

    # third consecutive identical call would cross the threshold
    assert detector.would_be_stuck("web_search", args)


def test_reset_clears_history():
    detector = RepeatedActionDetector(threshold=2)
    args = {"query": "same"}
    detector.record("web_search", args)
    assert detector.would_be_stuck("web_search", args)

    detector.reset()
    assert not detector.would_be_stuck("web_search", args)


def test_argument_order_does_not_affect_signature():
    detector = RepeatedActionDetector(threshold=2)
    detector.record("code_execution", {"language": "python", "code": "print(1)"})
    assert detector.would_be_stuck("code_execution", {"code": "print(1)", "language": "python"})
