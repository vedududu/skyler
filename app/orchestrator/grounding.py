"""Grounding gate for factual-recall goals — SPEC.md section 6.8.

Motivated by a real failure: asked offline to "name the PMs of India
alphabetically", the local model invented names with complete confidence. A
larger local model (Phi-4-14B) was measured against the same prompt and still
fabricated two of sixteen entries, so this is not something a bigger model
fixes — the answer has to be either sourced or hedged.

The gate does not judge whether an answer is *true*; nothing here can. It
enforces the weaker, checkable property that a factual-recall answer must
either be backed by a tool observation in this task, or be visibly hedged
about the parts that aren't.
"""
from __future__ import annotations

import re

# The only tools that can actually source world knowledge. Everything else the
# agent can call is either the model's own memory wearing a disguise or a
# sandbox with no network, and both were observed laundering recall into
# apparent evidence:
#
# - memory_recall returns real data, but semantic memory holds facts about the
#   user and episodic memory holds past task summaries — neither contains world
#   knowledge. Asked for "the PMs of India" it returned
#   `prefers_concise_answers` plus a summary of the earlier run that fabricated
#   the list, which would have counted as a successful lookup.
# - code_execution runs offline with no network, so it can derive but never
#   look up. Asked for the first three US presidents it ran
#   `print(['George Washington', 'John Adams', 'Thomas Jefferson'][:3])` —
#   the model's own recall, hardcoded, executed, and returned as "output".
#
# Both defeat the gate on exactly the goals it exists for, and the model
# reached for them unprompted on the first attempt. Keeping the set this narrow
# means a derivable-but-recall-phrased goal ("list all primes below 100") can
# still cost one wasted pushback; that is a step, not a wrong answer, and
# `_LOCAL_OR_COMPUTED_PATTERNS` keeps the common phrasings from arming at all.
#
# `fetch_page` joined `web_search` here when the search-only version was measured
# failing on its own: the snippets SearXNG returns frequently do not contain the
# answer, so a "successful" search can ground nothing at all (see
# `_ONLINE_CORRECTION`). Both stay in the set because both put text the agent did
# not author into the transcript — which is the property this gate can check.
GROUNDING_TOOLS = frozenset({"web_search", "fetch_page"})

# Recorded in task_steps.action_json when the gate hands an answer back, so the
# pushback shows up in the trace like any other step. Not a real tool — it is
# never registered in the ToolRegistry and the model can never call it.
GROUNDING_CHECK_ACTION = "grounding_check"

# Asks the model to produce world knowledge from memory — the shape of request
# that confabulates. Deliberately narrow: a false positive costs a wasted step
# on a task that was going to succeed anyway, so only clear enumeration and
# recall phrasing qualifies.
_RECALL_PATTERNS = (
    r"\b(list|name|enumerate)\s+(all\s+|the\s+|every\s+)",
    r"\bwho\s+(is|was|were|are)\b",
    r"\bwhen\s+(did|was|were|is)\b",
    r"\bwhere\s+(is|was|were)\b",
    r"\bwhich\s+\w+\s+(is|was|were|are|have|has)\b",
    r"\bwhat\s+year\b",
    r"\bhow\s+many\s+\w+.*\b(are|were|have)\s+there\b",
)

# Overrides the above: the goal is about the user's own machine or data, or is
# a computation. Neither is recall of world knowledge, and forcing a search on
# them would be actively unhelpful ("list the files in my project" must not
# trigger a web lookup).
_LOCAL_OR_COMPUTED_PATTERNS = (
    r"\b(compute|calculate|solve|evaluate|derive|simplify)\b",
    r"\b(my|this|the)\s+(file|files|repo|repository|project|codebase|directory|folder|database)\b",
    r"\b(in|from)\s+(this|the)\s+(code|codebase|repo|repository|project)\b",
    r"\bremember\b",
)


def looks_like_factual_recall(goal: str) -> bool:
    """True when the goal asks the model to recall world knowledge.

    A regex rather than an LLM classifier on purpose: the local model runs at
    ~6 tok/s, so a classification call would add seconds to *every* task to
    decide something this narrow. Being conservative is what makes that
    affordable — the patterns are meant to miss ambiguous phrasing rather than
    over-trigger.
    """
    text = goal.lower()
    if any(re.search(p, text) for p in _LOCAL_OR_COMPUTED_PATTERNS):
        return False
    return any(re.search(p, text) for p in _RECALL_PATTERNS)


# The first version of this text said only "call web_search once to check it",
# and the resulting trace is why `fetch_page` exists. Measured online on "name
# the first three Prime Ministers of India": the model searched, got five
# snippets, none of which contained a single one of the three names, and
# reported that the results "confirm" the list it had invented. It was not
# ignoring contradicting evidence — no evidence, contradicting or otherwise,
# ever reached it. Then it alternated web_search and memory_recall until the
# local model timed out and the task failed with no answer at all.
#
# Hence the two changes here: searching is explicitly only step one, and the
# escape hatch is spelled out. A 7B told to verify with nothing to verify
# against will loop rather than concede, so "say which parts you could not
# verify" has to read as a legitimate way to finish, not a consolation prize.
_ONLINE_CORRECTION = (
    "Hold on — that answer states real-world facts recalled from memory, with "
    "no source behind it. Answers like that are frequently wrong in ways that "
    "look convincing.\n\n"
    "Check it in two steps. First call web_search. Then — because search "
    "snippets are short and usually do NOT contain the answer — call "
    "fetch_page on the most promising result's URL, passing `query` to "
    "describe what you are looking for. Read what comes back and treat it as "
    "the truth even where it contradicts what you wrote.\n\n"
    "Do not search the same thing twice. If the page does not answer it "
    "either, stop looking and give your final answer now, stating plainly "
    "which parts you could not verify — that is an acceptable answer, and "
    "searching again instead is not."
)

# This text has to win two fights at once, and both were lost by a version that
# got the other one right — worth recording, because the failures look nothing
# alike from the trace:
#
# 1. Don't refuse. "Keep only what you are genuinely certain of ... and say
#    plainly that you could not verify it offline" reads to a 7B as an offer to
#    drop everything and file the caveat alone: asked for the first three US
#    presidents it replied "I could not verify this offline" — something it
#    plainly knows. So answering is mandatory and the caveat is a suffix to the
#    answer, never a substitute for it.
# 2. Don't go tool-hunting. Spelling out (1) at length buried the no-tool rule
#    under qualifications, and the model resolved the tension the way it always
#    does — by calling something. It re-queried memory_recall on a loop until
#    the step budget ran out, never answering at all.
#
# Only (1) is actually carried by this text. (2) turned out not to be winnable
# by wording at all — tightening it still left the model reaching for a tool —
# so the runner enforces it structurally instead, withholding every tool schema
# for the step after this fires (see `force_final_answer` there). The
# prohibition stays in the prose regardless: the model meets a grammar that
# offers only `final_answer`, and this is the sentence that explains why.
_OFFLINE_CORRECTION = (
    "Hold on — that answer states real-world facts recalled from memory, with "
    "no source behind it, and web search is unavailable in offline mode. "
    "No tool can verify this: memory_recall only returns notes about the user "
    "and past tasks, not world knowledge. Do not call any tool now.\n\n"
    "Your next message must be the final answer itself. Answer from your own "
    "knowledge — refusing, or replying only that you could not verify it, is "
    "not acceptable. State the parts you are confident in, leave out any name "
    "or date you are unsure genuinely exists rather than guessing to fill out "
    "a list, and end with one short line noting you could not verify this "
    "offline."
)


class GroundingGate:
    """Intercepts a final answer that recalls facts nothing in the task sourced.

    Fires at most once per task. The point is to make the model take a second
    look with the absence of a source made explicit — not to litigate the
    revised answer, which would risk trading a confabulation loop for a
    self-doubt loop, and would burn a step budget the 14B measurements showed
    is already tight.

    Offline, where both network tools are unregistered (SPEC.md 6.6), a
    factual-recall answer can never be grounded and so always draws one pushback. That is
    the intended behaviour rather than a degenerate case: with no lookup
    available, "say what you're sure of and flag the rest" is the only honest
    answer available.
    """

    def __init__(self, goal: str, *, offline: bool) -> None:
        self._armed = looks_like_factual_recall(goal)
        self._offline = offline
        self._grounded = False
        self._fired = False

    def record_tool_use(self, tool_name: str, observation: dict | None = None) -> None:
        """Feed in each action as it happens, and each replayed one on resume.

        A tool observation counts as grounding unless it errored — a failed
        search leaves the model exactly as unsourced as before it tried.
        """
        if tool_name == GROUNDING_CHECK_ACTION:
            # Replayed from a previous run of this task: the gate already fired
            # before the crash. Without this it would fire a second time on
            # resume, and a task that crashed repeatedly could never finish.
            self._fired = True
            return
        if tool_name not in GROUNDING_TOOLS:
            return
        if isinstance(observation, dict) and observation.get("error"):
            return
        self._grounded = True

    def correction_for_final_answer(self) -> str | None:
        """Returns the nudge to feed back, or None to accept the answer."""
        if not self._armed or self._grounded or self._fired:
            return None
        self._fired = True
        return _OFFLINE_CORRECTION if self._offline else _ONLINE_CORRECTION
