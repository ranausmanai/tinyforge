"""Verification strategies for different task types.

Each verifier returns (passed_count, total_count, feedback_lines).
Feedback lines tell the model exactly what went wrong so it can fix it.
"""

import json
import multiprocessing as mp
import re
from typing import Any, Dict, List, Tuple

from finetuneqwen.tinyforge.task import Task

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", re.DOTALL)


def verify(task: Task, output: str) -> Tuple[int, int, List[str]]:
    """Route to the right verifier based on task type."""
    if task.task_type == "code":
        return _verify_code(task, output)
    if task.task_type == "json":
        return _verify_json(task, output)
    if task.task_type == "text":
        return _verify_text(task, output)
    raise ValueError(f"Unknown task type: {task.task_type!r}")


# ---------------------------------------------------------------------------
# Output extraction
# ---------------------------------------------------------------------------

def extract_output(raw: str, task: Task) -> str:
    """Pull the useful output from model response (strip thinking, fences)."""
    text = THINK_RE.sub("", raw).strip()

    if task.task_type == "code":
        m = CODE_BLOCK_RE.search(text)
        if m:
            return m.group(1).strip()
        if text.startswith("```"):
            lines = text.splitlines()[1:]
            while lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            return "\n".join(lines).strip()
        return text

    if task.task_type == "json":
        m = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
        if m:
            return m.group(1).strip()
        for ch in ("{", "["):
            idx = text.find(ch)
            if idx >= 0:
                return text[idx:].strip()
        return text

    # text tasks — just strip
    m = CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    return text


# ---------------------------------------------------------------------------
# Code verifier  (runs untrusted code in a subprocess for safety)
# ---------------------------------------------------------------------------

def _run_case(code: str, entry_point: str, case_input: list, queue: mp.Queue):
    try:
        scope: Dict[str, Any] = {}
        exec(code, scope)  # noqa: S102
        fn = scope.get(entry_point)
        if not callable(fn):
            queue.put((False, f"function '{entry_point}' not found", None))
            return
        got = fn(*case_input)
        queue.put((True, "", got))
    except Exception as exc:
        queue.put((False, repr(exc), None))


def _verify_code(task: Task, code: str) -> Tuple[int, int, List[str]]:
    passed = 0
    feedback: List[str] = []
    for idx, test in enumerate(task.tests):
        inputs = test["input"]
        if not isinstance(inputs, list):
            inputs = [inputs]
        expected = test["expected"]

        queue: mp.Queue = mp.Queue()
        proc = mp.Process(target=_run_case, args=(code, task.entry_point, inputs, queue))
        proc.start()
        proc.join(timeout=5)

        if proc.is_alive():
            proc.terminate()
            proc.join()
            feedback.append(f"test#{idx}: timeout")
            continue

        if queue.empty():
            feedback.append(f"test#{idx}: no result")
            continue

        ok, err, got = queue.get()
        if not ok:
            feedback.append(f"test#{idx}: {err}")
        elif got != expected:
            feedback.append(
                f"test#{idx}: input={test['input']!r} expected={expected!r} got={got!r}"
            )
        else:
            passed += 1

    return passed, len(task.tests), feedback


# ---------------------------------------------------------------------------
# JSON verifier
# ---------------------------------------------------------------------------

def _verify_json(task: Task, output: str) -> Tuple[int, int, List[str]]:
    feedback: List[str] = []
    total = (1 if task.schema.get("required") else 0) + len(task.checks)
    passed = 0

    try:
        data = json.loads(output)
    except json.JSONDecodeError as exc:
        feedback.append(f"Invalid JSON: {exc}")
        return 0, max(total, 1), feedback

    # Check required fields
    required = task.schema.get("required", [])
    if required:
        missing = [f for f in required if f not in data]
        if missing:
            feedback.append(f"Missing required fields: {missing}")
        else:
            passed += 1

    # Value checks
    for check in task.checks:
        field_name = check.get("field", "")
        value = data.get(field_name) if isinstance(data, dict) else None

        if "equals" in check:
            if value == check["equals"]:
                passed += 1
            else:
                feedback.append(f"'{field_name}': expected {check['equals']!r}, got {value!r}")
        elif "contains" in check:
            if isinstance(value, str) and check["contains"] in value:
                passed += 1
            else:
                feedback.append(f"'{field_name}': should contain {check['contains']!r}")
        elif "type" in check:
            type_map = {
                "string": str, "number": (int, float), "integer": int,
                "boolean": bool, "array": list, "object": dict,
            }
            expected_type = type_map.get(check["type"])
            if expected_type and isinstance(value, expected_type):
                passed += 1
            else:
                feedback.append(f"'{field_name}': expected type {check['type']}, got {type(value).__name__}")
        elif "min" in check:
            if isinstance(value, (int, float)) and value >= check["min"]:
                passed += 1
            else:
                feedback.append(f"'{field_name}': expected >= {check['min']}, got {value!r}")
        elif "max" in check:
            if isinstance(value, (int, float)) and value <= check["max"]:
                passed += 1
            else:
                feedback.append(f"'{field_name}': expected <= {check['max']}, got {value!r}")

    return passed, total, feedback


# ---------------------------------------------------------------------------
# Text / rule-based verifier
# ---------------------------------------------------------------------------

def _verify_text(task: Task, output: str) -> Tuple[int, int, List[str]]:
    passed = 0
    feedback: List[str] = []

    for rule in task.rules:
        kind = rule.get("check", "")

        if kind == "max_length":
            if len(output) <= rule["value"]:
                passed += 1
            else:
                feedback.append(f"Too long: {len(output)} chars (max {rule['value']})")

        elif kind == "min_length":
            if len(output) >= rule["value"]:
                passed += 1
            else:
                feedback.append(f"Too short: {len(output)} chars (min {rule['value']})")

        elif kind == "max_words":
            n = len(output.split())
            if n <= rule["value"]:
                passed += 1
            else:
                feedback.append(f"Too many words: {n} (max {rule['value']})")

        elif kind == "min_words":
            n = len(output.split())
            if n >= rule["value"]:
                passed += 1
            else:
                feedback.append(f"Too few words: {n} (min {rule['value']})")

        elif kind == "contains":
            if rule["value"] in output:
                passed += 1
            else:
                feedback.append(f"Missing required text: {rule['value']!r}")

        elif kind == "not_contains":
            if rule["value"] not in output:
                passed += 1
            else:
                feedback.append(f"Contains forbidden text: {rule['value']!r}")

        elif kind == "contains_any":
            if any(v in output for v in rule["values"]):
                passed += 1
            else:
                feedback.append(f"Must contain at least one of: {rule['values']}")

        elif kind == "contains_all":
            missing = [v for v in rule["values"] if v not in output]
            if not missing:
                passed += 1
            else:
                feedback.append(f"Missing required terms: {missing}")

        elif kind == "regex":
            if re.search(rule["pattern"], output):
                passed += 1
            else:
                feedback.append(f"Doesn't match pattern: {rule['pattern']}")

        elif kind == "starts_with":
            if output.startswith(rule["value"]):
                passed += 1
            else:
                feedback.append(f"Should start with: {rule['value']!r}")

        elif kind == "ends_with":
            if output.endswith(rule["value"]):
                passed += 1
            else:
                feedback.append(f"Should end with: {rule['value']!r}")

    return passed, len(task.rules), feedback
