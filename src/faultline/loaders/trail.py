"""Loader for PatronusAI/TRAIL: OpenTelemetry spans plus human-labeled errors.

Each labeled error points (by span id) at a span. The clustering text comes ONLY from
that span's own content. The human category is stored in `label` and used for grading.
"""
import json
import re

from ..schema import Failure

_NUM = re.compile(r"0x[0-9a-f]+|\d+")

_CANON = {
    "contexthandlingfailure": "Context Handling Failures", "contexthandlingfailures": "Context Handling Failures",
    "incorrectproblemidentification": "Incorrect Problem Identification",
    "toolselection": "Tool Selection Errors", "toolselectionerrors": "Tool Selection Errors",
    "taskorchestration": "Task Orchestration", "taskorchestrationerror": "Task Orchestration",
    "taskorchestrationerrors": "Task Orchestration",
    "goaldeviation": "Goal Deviation", "languageonly": "Language-only",
    "formattingerror": "Formatting Errors", "formattingerrors": "Formatting Errors",
    "poorinformationretrieval": "Poor Information Retrieval",
    "instructionnoncompliance": "Instruction Non-compliance", "instructionnoncomplience": "Instruction Non-compliance",
    "toolrelated": "Tool-related", "tooloutputmisinterpretation": "Tool Output Misinterpretation",
    "resourceabuse": "Resource Abuse", "environmentsetuperrors": "Environment Setup Errors",
    "resourcenotfound": "Resource Not Found", "authenticationerrors": "Authentication Errors",
    "tooldefinitionissues": "Tool Definition Issues", "timeoutissues": "Timeout Issues",
    "resourceexhaustion": "Resource Exhaustion", "serviceerrors": "Service Errors",
    "incorrectmemoryusage": "Incorrect Memory Usage",
}


def canonical_category(raw: str) -> str:
    """Merge spelling and case variants in the dataset's labels (e.g. 'Language-Only' / 'Language-only')."""
    return _CANON.get(re.sub(r"[^a-z]", "", raw.lower()), raw.strip())


def fix_trailing_commas(s: str) -> str:
    out, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch in "]}":
            j = len(out) - 1
            while j >= 0 and out[j] in " \t\r\n":
                j -= 1
            if j >= 0 and out[j] == ",":
                del out[j]
        out.append(ch)
    return "".join(out)


def loads_tolerant(s: str):
    """json.loads, repairing stray trailing commas. Returns (value, was_repaired)."""
    try:
        return json.loads(s), False
    except json.JSONDecodeError:
        return json.loads(fix_trailing_commas(s)), True


def _walk(spans, out):
    for s in spans:
        out[s.get("span_id")] = s
        for v in s.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "span_id" in v[0]:
                _walk(v, out)


def span_text(span: dict, cap: int = 1500) -> str:
    a = span.get("span_attributes") or {}
    out = a.get("output.value")
    if not isinstance(out, str):
        out = " ".join(str(v) for k, v in a.items() if "output" in k and isinstance(v, (str, int, float)))
    return f"{span.get('span_name', '')} {out}"[:cap]


def clean(text: str) -> str:
    return " ".join(_NUM.sub("<n>", text.lower()).split())


def _json_or_none(s):
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return None


def span_content(span: dict) -> str:
    """The meaningful text of a span: the assistant's content (plus tool calls) for LLM spans,
    or tool name + arguments for tool spans. Empty string if the span has neither."""
    a = span.get("span_attributes") or {}
    out = a.get("output.value")
    if isinstance(out, str) and out.strip():
        j = _json_or_none(out)
        if isinstance(j, dict) and "content" in j:
            c = j.get("content")
            parts = [c if isinstance(c, str) else json.dumps(c)]
            if j.get("tool_calls"):
                parts.append("tool_calls " + json.dumps(j["tool_calls"])[:300])
            return " ".join(p for p in parts if p)
        return out
    inp = a.get("input.value")
    if isinstance(inp, str) and a.get("tool.name"):
        return f"{a['tool.name']} {inp}"
    return ""


def _struct_tokens(span: dict, content: str, rank: int, total: int) -> list[str]:
    a = span.get("span_attributes") or {}
    kind = "llm" if any(k.startswith("llm.") for k in a) else ("tool" if a.get("tool.name") else "other")
    low, n = content.lower(), len(content)
    size = "empty" if n == 0 else "short" if n < 200 else "medium" if n < 800 else "long"
    pos = rank / max(total - 1, 1)
    t = [f"kind_{kind}", f"size_{size}", "pos_" + ("early" if pos < .33 else "mid" if pos < .66 else "late"),
         "span_" + re.sub(r"\W+", "_", span.get("span_name", "").lower())]
    if "```" in content:
        t.append("has_code")
    if "thought:" in low:
        t.append("has_thought")
    if "final_answer" in low:
        t.append("has_final_answer")
    if "error" in low or "traceback" in low:
        t.append("mentions_error")
    return t


MODES = ("raw", "clean", "struct", "ctx")
_INPUT = re.compile(r"llm\.input_messages\.(\d+)\.message\.content$")


def last_input_message(span: dict, cap: int = 600):
    """The last message the model was given before this call (usually the latest observation or
    instruction), and how many messages it had in total. Taken from the trace, never from labels."""
    a = span.get("span_attributes") or {}
    nums = [int(m.group(1)) for k in a if (m := _INPUT.match(k))]
    if not nums:
        return "", 0
    n = max(nums)
    c = a.get(f"llm.input_messages.{n}.message.content")
    if not isinstance(c, str):
        c = json.dumps(c) if c is not None else ""
    return c[:cap], n + 1


def _text(mode, span, content, rank, total):
    if mode == "raw":  # v1 behavior: raw attribute text, JSON wrapper included
        return clean(span_text(span))
    base = clean(f"{span.get('span_name', '')} {content}"[:1500])
    if mode == "clean":
        return base
    struct = base + " " + " ".join(_struct_tokens(span, content, rank, total))
    if mode == "struct":
        return struct
    prev, n = last_input_message(span)
    hist = "hist_none" if n == 0 else "hist_few" if n < 5 else "hist_some" if n < 12 else "hist_many"
    return f"{struct} {hist} previous {clean(prev)}"


def load_split_multi(rows, modes=("raw",)):
    """One pass over the rows, building the failures for several text modes.
    Returns ({mode: [Failure]}, info)."""
    out = {m: [] for m in modes}
    skipped = repaired = empty = 0
    for row in rows:
        trace, r1 = loads_tolerant(row["trace"])
        labels, r2 = loads_tolerant(row["labels"])
        repaired += r1 + r2
        idx: dict = {}
        _walk(trace["spans"], idx)
        order = {sid: r for r, sid in enumerate(sorted(idx, key=lambda k: idx[k].get("timestamp") or ""))}
        for e in labels.get("errors", []):
            sp = idx.get(e.get("location"))
            if sp is None:
                skipped += 1
                continue
            content = span_content(sp)
            empty += not content.strip()
            for m in modes:
                text = _text(m, sp, content, order[e["location"]], len(idx))
                out[m].append(Failure(run_id=trace["trace_id"], step=0, tool=sp.get("span_name", ""),
                                      error=(content or sp.get("span_name", ""))[:300], text=text,
                                      label=canonical_category(e["category"])))
    return out, {"skipped": skipped, "repaired": repaired, "empty": empty}


def load_split(rows, mode="raw"):
    """rows: iterable of {'trace': str, 'labels': str}. Returns (failures, info)."""
    out, info = load_split_multi(rows, (mode,))
    return out[mode], {"skipped": info["skipped"], "repaired": info["repaired"]}
