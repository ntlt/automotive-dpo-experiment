"""Audit the bundled data and evaluate a text-to-JSON rule baseline."""

import itertools
import json
import operator
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from experiment import load, score


DATA = Path(__file__).resolve().parent / "data"
COMPARE = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
PROMPT = re.compile(
    r"[A-Z]+_\d+: The software shall set LimitationActive to 1 if (.+?)"
    r"; otherwise set it to 0\. Inputs are integer values with valid range "
    r"0 to 250 and resolution 1\. Design software unit tests\."
)
CONDITION = re.compile(r"([A-Za-z][A-Za-z0-9_]*) (>=|<=|>|<) (\d+)")
METRICS = ("format", "logic", "era", "bvc", "truth_coverage", "hallucination", "suite_pass")
OPERATOR_WORDS = {">=": "at least", "<=": "at most", ">": "greater than", "<": "less than"}
SYMBOL_PATTERN = re.compile(r" (>=|<=|>|<) (?=\d)")
WORD_PATTERN = re.compile(r" (at least|at most|greater than|less than) (?=\d)")
WORD_OPERATORS = {words: op for op, words in OPERATOR_WORDS.items()}


def rule_baseline(prompt):
    """Read the text only and enumerate the local grid around each threshold."""
    match = PROMPT.fullmatch(prompt)
    if not match:
        raise ValueError("Prompt does not match the pilot grammar")
    parts = re.split(r" (AND|OR) ", match[1])
    if len(parts) not in (1, 3):
        raise ValueError("Expected one or two conditions")
    logic = parts[1] if len(parts) == 3 else "SINGLE"
    conditions = []
    for part in parts[::2]:
        condition = CONDITION.fullmatch(part)
        if not condition:
            raise ValueError(f"Invalid condition: {part}")
        name, op, threshold = condition.groups()
        conditions.append((name, COMPARE[op], int(threshold)))

    grid = [range(t - 1, t + 2) for _, _, t in conditions]
    names = [name for name, _, _ in conditions]
    tests = []
    for values in itertools.product(*grid):
        bits = [compare(value, t) for (_, compare, t), value in zip(conditions, values)]
        expected = int(any(bits) if logic == "OR" else all(bits))
        tests.append({"inputs": dict(zip(names, values)), "expected": expected})
    return json.dumps({"logic": logic, "tests": tests})


def summary(results):
    return {key: round(100 * mean(row[key] for row in results), 2) for key in METRICS}


def smallest_grid_suite(requirement, response):
    """Find the fewest grid cases that cover every metric obligation."""
    conditions = requirement["conditions"]
    k = len(conditions)
    logic = requirement["logic"]
    suite = json.loads(response)
    candidates = suite["tests"]
    full = (1 << (3 * k + 2 ** k)) - 1
    masks = []
    for case in candidates:
        inputs = case["inputs"]
        bits = [COMPARE[c["op"]](inputs[c["signal"]], c["threshold"]) for c in conditions]
        truth_index = sum(int(bit) << i for i, bit in enumerate(bits))
        mask = 1 << (3 * k + truth_index)
        for i, condition in enumerate(conditions):
            offset = inputs[condition["signal"]] - condition["threshold"]
            if abs(offset) <= 1 and all(
                bit == (logic != "OR") for j, bit in enumerate(bits) if i != j
            ):
                mask |= 1 << (3 * i + offset + 1)
        masks.append(mask)

    for n in range(1, len(candidates) + 1):
        for selected in itertools.combinations(range(len(candidates)), n):
            coverage = 0
            for index in selected:
                coverage |= masks[index]
            if coverage == full:
                result = {"logic": suite["logic"], "tests": [candidates[i] for i in selected]}
                if not score(requirement, json.dumps(result))["suite_pass"]:
                    raise ValueError(f"Minimum suite failed evaluator: {requirement['id']}")
                return n
    raise ValueError(f"Grid has incomplete coverage: {requirement['id']}")


def audit_operator_wording(requirements):
    """Compare matched prompts with symbolic and spelled-out operators."""
    settings = ("symbols", "words_strict", "words_normalized", "words_drop_equality")
    results = {name: [] for name in settings}
    rejected = Counter()
    for requirement in requirements:
        symbols = requirement["prompt"]
        words = SYMBOL_PATTERN.sub(lambda m: f" {OPERATOR_WORDS[m[1]]} ", symbols)
        restored = WORD_PATTERN.sub(lambda m: f" {WORD_OPERATORS[m[1]]} ", words)
        if symbols == words or restored != symbols:
            raise ValueError(f"Operator round trip failed: {requirement['id']}")
        wrong = WORD_PATTERN.sub(lambda m: f" {WORD_OPERATORS[m[1]][0]} ", words)

        for setting, prompt in zip(settings, (symbols, words, restored, wrong)):
            try:
                prediction = rule_baseline(prompt)
            except ValueError:
                rejected[setting] += 1
                prediction = ""
            results[setting].append(score(requirement, prediction))

    for setting, scores in results.items():
        print(setting, "n", len(scores), "parser_rejects", rejected[setting],
              "passed", sum(r["suite_pass"] for r in scores), summary(scores))


def main():
    splits = {split: load(DATA / f"{split}.jsonl") for split in ("train", "validation", "test", "ood")}
    keys = set()
    for split, requirements in splits.items():
        reference = [score(r, r["chosen"]) for r in requirements]
        responses = [rule_baseline(r["prompt"]) for r in requirements]
        baseline = [score(r, response) for r, response in zip(requirements, responses)]
        minimum = [smallest_grid_suite(r, response) for r, response in zip(requirements, responses)]
        for r in requirements:
            c = tuple(sorted((c["signal"], c["op"], c["threshold"]) for c in r["conditions"]))
            key = (r["logic"], c)
            if key in keys:
                raise ValueError(f"Repeated requirement structure: {r['id']}")
            keys.add(key)
        print(split, "n", len(requirements), "logic", dict(Counter(r["logic"] for r in requirements)))
        print("refs", summary(reference), "cases", sum(x["test_count"] for x in reference))
        print("rule", summary(baseline), "cases", sum(x["test_count"] for x in baseline))
        print("grid minimum", "cases", sum(minimum), "distribution", dict(sorted(Counter(minimum).items())))
    train_by_id = {r["id"]: r for r in splits["train"]}
    by_error = {}
    for pair in load(DATA / "preferences.jsonl"):
        r = train_by_id[pair["id"]]
        if (pair["chosen"], pair["prompt"]) != (r["chosen"], r["prompt"]):
            raise ValueError(f"Preference pair mismatch: {pair['id']}")
        by_error.setdefault(pair["error"], []).append(score(r, pair["rejected"]))
    for error, results in by_error.items():
        print(error, "n", len(results), summary(results))
    audit_operator_wording(splits["test"])


if __name__ == "__main__":
    main()
