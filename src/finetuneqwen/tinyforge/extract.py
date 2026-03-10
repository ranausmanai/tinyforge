"""Extract weak-to-strong repair pairs from evolutionary search candidates.

For each task, pairs the weakest candidates with the strongest ones,
creating training data that teaches the model to fix its own mistakes.
"""

import json
import os
from typing import Any, Dict, List

from finetuneqwen.tinyforge.task import Task, load_tasks


def _repair_prompt(task: Task, weak_output: str, passed: int, total: int, feedback: List[str]) -> str:
    """Build the repair prompt that will be used as training input."""
    fb = ""
    if feedback:
        fb = "Issues found:\n" + "\n".join(f"- {line}" for line in feedback[:3]) + "\n\n"

    if task.task_type == "code":
        return (
            "Improve this Python solution. Fix correctness bugs and edge cases.\n"
            "Return only Python code. No markdown fences, no explanation, no tests.\n"
            "You may rewrite the whole solution.\n\n"
            f"Task:\n{task.prompt}\n\n"
            f"Current solution:\n{weak_output}\n\n"
            f"Test score: {passed}/{total}\n\n"
            f"{fb}"
        )
    if task.task_type == "json":
        return (
            "Fix this JSON output. Address the issues listed below.\n"
            "Return only valid JSON. No markdown fences, no explanation.\n\n"
            f"Task:\n{task.prompt}\n\n"
            f"Current output:\n{weak_output}\n\n"
            f"Checks passed: {passed}/{total}\n\n"
            f"{fb}"
        )
    return (
        "Improve this output. Address the issues listed below.\n"
        "Return only the improved output, no explanation.\n\n"
        f"Task:\n{task.prompt}\n\n"
        f"Current output:\n{weak_output}\n\n"
        f"Checks passed: {passed}/{total}\n\n"
        f"{fb}"
    )


def extract_repair_pairs(
    tasks_path: str,
    candidates_path: str,
    output_path: str,
    min_delta: int = 1,
) -> List[Dict[str, Any]]:
    """Extract weak->strong pairs from candidates.jsonl.

    For each task, finds all candidates weaker than the best and creates
    a training pair: (repair_prompt_with_weak_code, strong_code).
    """
    tasks = {t.id: t for t in load_tasks(tasks_path)}

    # Group candidates by task
    by_task: Dict[str, List[Dict]] = {}
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            by_task.setdefault(c["task_id"], []).append(c)

    pairs: List[Dict[str, Any]] = []
    for task_id, candidates in sorted(by_task.items()):
        if task_id not in tasks:
            continue
        task = tasks[task_id]

        # Find best candidate
        best = max(candidates, key=lambda c: (c["passed"], -len(c["output"])))

        # Pair each weaker candidate with the best
        for weak in candidates:
            delta = best["passed"] - weak["passed"]
            if delta < min_delta:
                continue

            prompt = _repair_prompt(
                task, weak["output"],
                weak["passed"], weak["total"],
                weak.get("feedback", []),
            )
            pairs.append({
                "prompt": prompt,
                "completion": best["output"],
                "task_id": task_id,
                "weak_score": weak["passed"],
                "strong_score": best["passed"],
                "total": best["total"],
                "delta": delta,
            })

    # Deduplicate by content
    seen: set = set()
    unique: List[Dict[str, Any]] = []
    for p in pairs:
        key = (p["task_id"], p["prompt"][:300])
        if key not in seen:
            seen.add(key)
            unique.append(p)

    if not unique:
        print("  Warning: no repair pairs found (model may already be perfect)")
        return []

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for p in unique:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"  Extracted {len(unique)} repair pairs -> {output_path}")
    return unique
