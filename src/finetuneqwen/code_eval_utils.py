import json
import multiprocessing as mp
import re
from typing import Any, Dict, List, Tuple

CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\n(.*?)```", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    text = THINK_BLOCK_RE.sub("", text).strip()

    m = CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()

    # Handle incomplete fenced outputs (opening fence without closing fence).
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()

    return text.strip()


def load_tasks(path: str, max_tasks: int = 0) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
            if max_tasks > 0 and len(tasks) >= max_tasks:
                break
    if not tasks:
        raise ValueError(f"No tasks in {path}")
    return tasks


def normalize_value(v: Any, comparator: str = "") -> Any:
    if comparator == "int_key_dict" and isinstance(v, dict):
        out = {}
        for k, val in v.items():
            try:
                out[int(k)] = val
            except Exception:
                out[k] = val
        return out
    return v


def _run_case(code: str, entry_point: str, case_input: List[Any], queue: mp.Queue):
    try:
        scope: Dict[str, Any] = {}
        exec(code, scope)
        fn = scope.get(entry_point)
        if not callable(fn):
            queue.put((False, f"missing function: {entry_point}", None))
            return
        got = fn(*case_input)
        queue.put((True, "", got))
    except Exception as e:
        queue.put((False, repr(e), None))


def run_test_case(
    code: str,
    entry_point: str,
    case_input: List[Any],
    expected: Any,
    comparator: str,
    timeout_sec: float,
) -> Tuple[bool, str]:
    queue: mp.Queue = mp.Queue()
    p = mp.Process(target=_run_case, args=(code, entry_point, case_input, queue))
    p.start()
    p.join(timeout_sec)

    if p.is_alive():
        p.terminate()
        p.join()
        return False, "timeout"

    if queue.empty():
        return False, "no_result"

    ok, err, got = queue.get()
    if not ok:
        return False, err

    got_n = normalize_value(got, comparator)
    exp_n = normalize_value(expected, comparator)
    if got_n != exp_n:
        return False, f"expected={exp_n!r}, got={got_n!r}"
    return True, ""


def evaluate_code_on_task(
    code: str,
    task: Dict[str, Any],
    timeout_sec: float = 4.0,
) -> Tuple[int, int, List[str]]:
    passed_tests = 0
    errors: List[str] = []

    for idx, t in enumerate(task["tests"]):
        comparator = t.get("comparator", "")
        passed, msg = run_test_case(
            code=code,
            entry_point=task["entry_point"],
            case_input=t["input"],
            expected=t["output"],
            comparator=comparator,
            timeout_sec=timeout_sec,
        )
        if passed:
            passed_tests += 1
        else:
            errors.append(f"test#{idx}: {msg}")

    return passed_tests, len(task["tests"]), errors
