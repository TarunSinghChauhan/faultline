"""Synthetic agent traces with KNOWN root causes.

Because every failure is generated from a known cause, we can check whether clustering recovers
those causes. This is a sanity benchmark for mechanical failures (schema errors, retry loops,
timeouts...). It is NOT evidence about real agents: the messages are written by us.
"""
import json
import random

TOOLS = ["create_ticket", "update_user", "send_email", "search_docs", "fetch_invoice", "run_query",
         "post_message", "get_weather"]
FIELDS = ["priority", "user_id", "email", "due_date", "amount", "status", "limit", "title"]
TYPES = ["int", "str", "float", "bool", "list", "date"]
GHOST_TOOLS = ["fetch_invoices", "send_mail", "lookup_user", "create_task", "get_forecast"]
SCOPES = ["tickets.write", "users.read", "mail.send", "billing.read"]

CAUSES = {
    "schema_mismatch": [
        "ValidationError: field '{f}' expected {t1} got {t2}",
        "400 Bad Request: parameter {f} must be of type {t1}",
        "TypeError: {f} should be {t1}, received {t2}",
        "invalid argument {f}: cannot convert {t2} to {t1}",
    ],
    "retry_loop": [
        "retry limit reached for {tool} after {n} attempts with identical arguments",
        "loop detected: {tool} invoked {n} times with unchanged input",
        "RecursionError: repeated call to {tool} with same args ({n}x)",
        "agent stuck calling {tool} again and again, no progress after {n} tries",
    ],
    "rate_limit": [
        "429 Too Many Requests: retry after {n}s",
        "RateLimitError: quota exceeded for {tool}, try again in {n} seconds",
        "rate limit hit on {tool}; wait {n}s before the next call",
        "too many requests, slow down (limit {n} per minute)",
    ],
    "timeout": [
        "TimeoutError: {tool} did not respond within {n}s",
        "504 Gateway Timeout from upstream service",
        "request timed out after {n} ms while calling {tool}",
        "deadline exceeded waiting for {tool} ({n}s)",
    ],
    "unknown_tool": [
        "ToolNotFoundError: no tool named '{x}'",
        "unknown function {x}; available tools: {tool}",
        "KeyError: '{x}' is not a registered tool",
        "agent tried to call {x} which does not exist",
    ],
    "auth": [
        "401 Unauthorized: invalid API key for {tool}",
        "AuthenticationError: token expired",
        "403 Forbidden: missing scope '{s}'",
        "permission denied calling {tool}: credentials rejected",
    ],
    "context_overflow": [
        "context_length_exceeded: {n} tokens > limit",
        "maximum context length is {n} tokens, prompt too long",
        "prompt of {n} tokens does not fit the model window",
        "input truncated: conversation exceeded {n} tokens",
    ],
    "malformed_output": [
        "JSONDecodeError: Expecting ',' delimiter: line {n} column {c}",
        "OutputParserException: could not parse model output",
        "invalid JSON in tool call arguments near position {n}",
        "model returned text instead of a tool call (parse failed at {n})",
    ],
}
GENERIC = ["Tool {tool} failed unexpectedly", "something went wrong while calling {tool}", "unhandled error in step"]
PREFIX = ["", "", "Error: ", "[agent] ", "Tool call failed: "]


def _message(rnd, cause, noise):
    tool = rnd.choice(TOOLS)
    vals = dict(f=rnd.choice(FIELDS), t1=rnd.choice(TYPES), t2=rnd.choice(TYPES), tool=tool,
                n=rnd.randint(2, 9000), c=rnd.randint(1, 80), x=rnd.choice(GHOST_TOOLS), s=rnd.choice(SCOPES))
    pool = GENERIC if rnd.random() < noise else CAUSES[cause]
    msg = rnd.choice(PREFIX) + rnd.choice(pool).format(**vals)
    return (vals["x"] if cause == "unknown_tool" else tool), msg


def generate(per_cause=40, seed=0, passed_runs=60, noise=0.08):
    """Return a list of run dicts (JSONL-ready). The cause is stored in 'label' for grading only."""
    rnd = random.Random(seed)
    runs = []
    for cause in CAUSES:
        for _ in range(per_cause):
            tool, msg = _message(rnd, cause, noise)
            ok = [{"tool": rnd.choice(TOOLS), "args": {}, "error": None} for _ in range(rnd.randint(0, 3))]
            runs.append({"input": f"task {rnd.randint(1, 10**6)}", "passed": False, "label": cause,
                         "steps": ok + [{"tool": tool, "args": {}, "error": msg}]})
    for _ in range(passed_runs):
        runs.append({"input": f"task {rnd.randint(1, 10**6)}", "passed": True,
                     "steps": [{"tool": rnd.choice(TOOLS), "args": {}, "error": None} for _ in range(rnd.randint(1, 4))]})
    rnd.shuffle(runs)
    for i, r in enumerate(runs):
        r["run_id"] = f"r{i}"
    return runs


def write_jsonl(runs, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r) + "\n")