"""Task definition and loading."""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Task:
    """A single task the model should learn to solve."""

    id: str
    prompt: str
    task_type: str  # "code", "json", "text"
    # Code tasks
    entry_point: str = ""
    tests: List[Dict[str, Any]] = field(default_factory=list)
    # JSON tasks
    schema: Dict[str, Any] = field(default_factory=dict)
    checks: List[Dict[str, Any]] = field(default_factory=list)
    # Text tasks
    rules: List[Dict[str, Any]] = field(default_factory=list)


def load_tasks(path: str) -> List[Task]:
    """Load tasks from a JSONL file."""
    tasks: List[Task] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            tasks.append(
                Task(
                    id=d["id"],
                    prompt=d["prompt"],
                    task_type=d.get("type", "code"),
                    entry_point=d.get("entry_point", ""),
                    tests=d.get("tests", []),
                    schema=d.get("schema", {}),
                    checks=d.get("checks", []),
                    rules=d.get("rules", []),
                )
            )
    if not tasks:
        raise ValueError(f"No tasks found in {path}")
    return tasks
