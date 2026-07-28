import jsonschema

from app.llm.action_schema import FINAL_ANSWER_TOOL_NAME, build_action_envelope_schema
from app.tools.schemas import WEB_SEARCH_SCHEMA


def test_envelope_accepts_a_valid_tool_call():
    schema = build_action_envelope_schema([WEB_SEARCH_SCHEMA])
    instance = {
        "thought": "I should search for this",
        "action": {"tool": "web_search", "arguments": {"query": "skyler agent"}},
    }
    jsonschema.validate(instance, schema)


def test_envelope_accepts_final_answer():
    schema = build_action_envelope_schema([WEB_SEARCH_SCHEMA])
    instance = {
        "thought": "Done",
        "action": {"tool": FINAL_ANSWER_TOOL_NAME, "arguments": {"answer": "42"}},
    }
    jsonschema.validate(instance, schema)


def test_envelope_rejects_unknown_tool_name():
    schema = build_action_envelope_schema([WEB_SEARCH_SCHEMA])
    instance = {
        "thought": "Trying something not offered",
        "action": {"tool": "not_a_real_tool", "arguments": {}},
    }
    try:
        jsonschema.validate(instance, schema)
    except jsonschema.ValidationError:
        pass
    else:
        raise AssertionError("expected ValidationError for an unregistered tool name")


def test_envelope_rejects_wrong_argument_shape():
    schema = build_action_envelope_schema([WEB_SEARCH_SCHEMA])
    instance = {
        "thought": "Missing required query",
        "action": {"tool": "web_search", "arguments": {"max_results": 3}},
    }
    try:
        jsonschema.validate(instance, schema)
    except jsonschema.ValidationError:
        pass
    else:
        raise AssertionError("expected ValidationError when 'query' is missing")
