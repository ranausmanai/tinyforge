#!/usr/bin/env bash
set -euo pipefail

BASE_FILE="${1:-results/pilot/base_probe_eval.json}"
TUNED_FILE="${2:-results/pilot/tuned_probe_eval.json}"

python - "$BASE_FILE" "$TUNED_FILE" << 'PY'
import json
import sys

base_path = sys.argv[1]
tuned_path = sys.argv[2]

base = json.load(open(base_path))
tuned = json.load(open(tuned_path))

print('Base task pass rate :', f"{base['task_pass_rate']:.3f}", f"({base['task_passed']}/{base['task_total']})")
print('Tuned task pass rate:', f"{tuned['task_pass_rate']:.3f}", f"({tuned['task_passed']}/{tuned['task_total']})")
print('Delta task pass rate:', f"{(tuned['task_pass_rate'] - base['task_pass_rate']):+.3f}")
print()
print('Base test pass rate :', f"{base['test_pass_rate']:.3f}", f"({base['test_passed']}/{base['test_total']})")
print('Tuned test pass rate:', f"{tuned['test_pass_rate']:.3f}", f"({tuned['test_passed']}/{tuned['test_total']})")
print('Delta test pass rate:', f"{(tuned['test_pass_rate'] - base['test_pass_rate']):+.3f}")

bmap = {r['task_id']: r for r in base['results']}
tmap = {r['task_id']: r for r in tuned['results']}

improved = []
regressed = []
for tid, b in bmap.items():
    t = tmap.get(tid)
    if t is None:
        continue
    if (not b['passed']) and t['passed']:
        improved.append(tid)
    if b['passed'] and (not t['passed']):
        regressed.append(tid)

print()
print('Improved tasks:', ', '.join(improved) if improved else 'none')
print('Regressed tasks:', ', '.join(regressed) if regressed else 'none')
PY
