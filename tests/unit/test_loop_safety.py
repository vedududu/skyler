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


def test_varied_arguments_returning_the_same_observation_trigger():
    """SPEC.md 6.3 counts repeats "without a materially different observation".
    A model rewording its query each time and getting the same empty result back
    is the loop that actually happens — exact-argument matching walks past it and
    burns the entire step budget."""
    detector = RepeatedActionDetector(threshold=3)
    empty = {"semantic": [], "episodic": []}

    assert not detector.would_be_stuck("memory_recall", {"query": "user preferences"})
    detector.record("memory_recall", {"query": "user preferences"}, empty)

    assert not detector.would_be_stuck("memory_recall", {"query": "what the user likes"})
    detector.record("memory_recall", {"query": "what the user likes"}, empty)

    # Third reworded attempt, same useless answer -> stuck, despite differing args
    assert detector.would_be_stuck("memory_recall", {"query": "user's stated preferences"})


def test_varied_arguments_making_progress_do_not_trigger():
    """The counterpart: differing observations mean the model is getting
    somewhere, so repeated use of one tool must stay allowed."""
    detector = RepeatedActionDetector(threshold=3)

    detector.record("web_search", {"query": "a"}, {"results": ["alpha"]})
    assert not detector.would_be_stuck("web_search", {"query": "b"})
    detector.record("web_search", {"query": "b"}, {"results": ["beta"]})
    assert not detector.would_be_stuck("web_search", {"query": "c"})
    detector.record("web_search", {"query": "c"}, {"results": ["gamma"]})
    assert not detector.would_be_stuck("web_search", {"query": "d"})


def test_switching_tools_clears_the_no_progress_signal():
    detector = RepeatedActionDetector(threshold=2)
    empty = {"results": []}
    detector.record("web_search", {"query": "a"}, empty)
    detector.record("web_search", {"query": "b"}, empty)
    # a different tool is a genuinely new approach
    assert not detector.would_be_stuck("code_execution", {"language": "python", "code": "x"})


def test_missing_observation_never_counts_as_no_progress():
    """Callers that don't record observations must not accidentally trip the
    detector just by using one tool repeatedly."""
    detector = RepeatedActionDetector(threshold=2)
    detector.record("web_search", {"query": "a"})
    detector.record("web_search", {"query": "b"})
    assert not detector.would_be_stuck("web_search", {"query": "c"})
