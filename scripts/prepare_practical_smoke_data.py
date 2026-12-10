#!/usr/bin/env python3
"""Build a deterministic, project-authored Practical Track pipeline fixture.

The generated data is synthetic and intentionally NOT authorized for training.
It tests ingestion, split handling, formatting, evaluation export and notebook
plumbing. It is not a substitute for a reviewed, representative training corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 20261210
DATASET_VERSION = "aurora-practical-smoke-v2"
SPLIT_COUNTS = {"train": 1000, "validation": 100, "test": 100}
EVAL_COUNTS = {"targeted": 100, "general": 100}
SYSTEM = (
    "You are AURORA, a careful, helpful general-purpose AI. Follow instructions, "
    "be accurate, explain clearly when useful, and state uncertainty rather than guessing."
)
SKILLS = (
    "quantitative_reasoning", "instruction_following", "data_transformation",
    "coding", "logical_reasoning", "explanation", "summarisation",
    "uncertainty", "planning", "language_awareness",
)


def make_row(skill: str, prompt: str, answer: str, family: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "skill": skill,
            "scenario_family": family,
            "origin": "project_authored_synthetic",
            "dataset_version": DATASET_VERSION,
            "rights_status": "original_project_authored",
            "training_authorized": False,
        },
    }


def example_for(skill: str, i: int) -> dict[str, Any]:
    """Create one varied, parameterized example; 120 per skill."""
    k = i + 1
    family = i % 12
    if skill == "quantitative_reasoning":
        a, b = 13 + 7*k, 5 + (k % 17)
        cases = [
            (f"A store has {a} notebooks and receives {b} more. How many are there now? Show the calculation.", f"{a} + {b} = {a+b}."),
            (f"A project has {a+b} tasks and {b} are complete. How many remain? Give a short calculation.", f"{a+b} - {b} = {a}."),
            (f"Find the total cost of {k%9+2} items priced at {a} units each.", str((k%9+2)*a)),
            (f"Share {a*(k%6+2)} items equally among {k%6+2} groups. How many per group?", str(a)),
            (f"A trip covers {a} km on day one and {b} km on day two. Find the total distance.", str(a+b)),
            (f"A value rises from {a} to {a+b}. What is the increase?", str(b)),
            (f"Convert {a} hours to minutes.", str(a*60)),
            (f"A container holds {a+b} litres and {a} litres are used. How many litres remain?", str(b)),
            (f"What is the average of {a}, {a+2}, and {a+4}?", str(a+2)),
            (f"Round {a}.{k%9+1} to the nearest whole number.", str(a + (1 if k%9+1 >= 5 else 0))),
            (f"A service costs {a} units before a discount of {b} units. What is the discounted cost?", str(a-b)),
            (f"A team completes {k%8+2} jobs per day for {k%5+2} days. How many jobs are completed?", str((k%8+2)*(k%5+2))),
        ]
    elif skill == "instruction_following":
        token = f"REF-{k:04d}"
        cases = [
            (f"Return exactly this token and nothing else: {token}", token),
            (f"Return two lines only. First line: STATUS. Second line: {k}.", f"STATUS\n{k}"),
            (f"Return valid JSON with keys id and ready. Set id to {k} and ready to true.", json.dumps({"id": k, "ready": True}, separators=(",", ":"))),
            (f"Write the word COMPLETE exactly {k%4+1} times, one per line, with no numbering.", "\n".join(["COMPLETE"]*(k%4+1))),
            (f"Return the letters of the word AURORA in reverse order. No explanation. Reference {k}.", "ARORUA"),
            (f"Return a CSV header 'name,count' and one row 'item,{k}'.", f"name,count\nitem,{k}"),
            (f"Answer with only YES if {k} is positive; otherwise answer NO.", "YES"),
            (f"Return a Markdown bullet containing the exact label {token}.", f"- {token}"),
            (f"Return the integer {k} as a string inside double quotes, with no other text.", f'"{k}"'),
            (f"Give exactly three numbered steps, each containing the word CHECK, for reference {k}.", "1. CHECK\n2. CHECK\n3. CHECK"),
            (f"Return lowercase form of 'AURORA-{k}'.", f"aurora-{k}"),
            (f"Return the two fields in this order, separated by a pipe: id={k}, state=ready.", f"id={k}|state=ready"),
        ]
    elif skill == "data_transformation":
        values = [k+9, (k*3)%97, (k*7)%89, (k*5)%83]
        cases = [
            (f"Sort these numbers ascending: {values}. Return comma-separated values.", ", ".join(map(str, sorted(values)))),
            (f"Sort these numbers descending: {values}. Return comma-separated values.", ", ".join(map(str, sorted(values, reverse=True)))),
            (f"Remove duplicates and preserve first occurrence: {[k, k+1, k, k+2, k+1]}.", ", ".join(map(str, [k, k+1, k+2]))),
            (f"Convert this list to JSON: {[k, k+2, k+4]}.", json.dumps([k, k+2, k+4])),
            (f"Extract only the digits from 'batch-{k}-unit-{k+1}'. Return them separated by a comma.", f"{k}, {k+1}"),
            (f"Turn the pairs name=item-{k}, count={k*2} into compact JSON.", json.dumps({"name": f"item-{k}", "count": k*2}, separators=(",", ":"))),
            (f"Reverse this sequence: {[k, k+1, k+2, k+3]}.", str([k+3, k+2, k+1, k])),
            (f"Count the entries in this list: {values}. Return the count only.", str(len(values))),
            (f"Find the minimum value in {values}. Return the number only.", str(min(values))),
            (f"Find the maximum value in {values}. Return the number only.", str(max(values))),
            (f"Join these words with underscores: ['aurora', 'data', 'batch{k}'].", f"aurora_data_batch{k}"),
            (f"Convert the phrase 'Batch {k} Ready' to lowercase kebab-case.", f"batch-{k}-ready"),
        ]
    elif skill == "coding":
        n = k % 31 + 2
        cases = [
            (f"What does Python evaluate {n} ** 2 to? Return the integer only.", str(n**2)),
            (f"What does len(['a', 'b', 'c', {n}]) return in Python?", "4"),
            (f"What is the output of Python: list(range({n}, {n+3}))? Return the list.", str(list(range(n,n+3)))),
            (f"What does Python evaluate sum([{n}, {n+1}, {n+2}]) to?", str(3*n+3)),
            (f"What is the result of {n} % 5 in Python?", str(n%5)),
            (f"What does 'aurora'.upper() return in Python?", "AURORA"),
            (f"What is the Boolean result of {n} > 0 in Python?", "True"),
            (f"What does Python evaluate sorted([{n+2}, {n}, {n+1}]) to?", str([n,n+1,n+2])),
            (f"What does Python evaluate {n} // 3 to?", str(n//3)),
            (f"What is the value of the Python expression bool([])?", "False"),
            (f"What does Python evaluate '-'.join(['A', str({n})]) to?", f"A-{n}"),
            (f"What is the output of Python: [x * 2 for x in [1, {n}]]?", str([2,2*n])),
        ]
    elif skill == "logical_reasoning":
        a, b = 3*k+4, k%19+2
        cases = [
            (f"Step A takes {a} minutes. Step B takes {b} minutes and starts after A. Starting at minute 0, when does B finish?", str(a+b)),
            (f"All items in box {k} are blue. Item P is in box {k}. What can be concluded about P's colour?", "Item P is blue."),
            (f"A queue has {a} people. {b} leave and {b+1} join. How many people are now in the queue?", str(a-b+b+1)),
            (f"Three tasks must run in order and take {k%7+1}, {k%5+2}, and {k%4+3} minutes. What is their combined duration?", str(k%7+1+k%5+2+k%4+3)),
            (f"A process repeats exactly {k%8+2} times, adding 3 each time from an initial total of 0. What is the final total?", str(3*(k%8+2))),
            (f"If every valid record has an ID and record R is valid, what must be true about R?", "Record R has an ID."),
            (f"A is earlier than B. B is earlier than C. Which event is latest?", "C is latest."),
            (f"A device has {a} units of charge and uses {b} units per hour. How much remains after one hour?", str(a-b)),
            (f"A file is copied to two folders. One copy is deleted. How many copies remain if the original is kept?", "2"),
            (f"A route has {k%6+2} equal segments of {b} km each. What is the total distance?", str((k%6+2)*b)),
            (f"If today is Tuesday, what day is it 3 days later?", "Friday"),
            (f"A sequence increases by 4 each time: {k}, {k+4}, {k+8}, ... What is the next number?", str(k+12)),
        ]
    elif skill == "explanation":
        concepts = [
            ("cache", "A cache keeps frequently used data nearby so it can be accessed faster."),
            ("version control", "Version control records changes so people can review history and collaborate safely."),
            ("API", "An API defines how software components request and exchange information."),
            ("encryption", "Encryption transforms readable information so it cannot be understood without the appropriate key."),
            ("backup", "A backup is a separate copy of data that can help restore it after loss or damage."),
            ("checksum", "A checksum is a calculated value used to detect accidental changes in data."),
            ("database", "A database organizes information so it can be stored, searched, updated, and managed."),
            ("algorithm", "An algorithm is a defined sequence of steps for solving a problem."),
            ("renewable energy", "Renewable energy comes from sources that are naturally replenished, such as sunlight and wind."),
            ("ecosystem", "An ecosystem includes living organisms and the physical environment interacting in a place."),
            ("sampling", "Sampling examines a subset of data to learn about a larger group."),
            ("latency", "Latency is the delay between an action or request and its response."),
        ]
        term, answer = concepts[family]
        cases = [(f"Explain {term} to a beginner in one clear sentence. Context number {k}.", answer)]
    elif skill == "summarisation":
        subjects = ["research team", "support desk", "field crew", "design group", "review panel", "operations team"]
        actions = ["checked", "processed", "reviewed", "tested", "catalogued", "compared"]
        subject, verb = subjects[k%len(subjects)], actions[(k//2)%len(actions)]
        total, done = k%37+8, k%7+1
        note = f"The {subject} {verb} {total} records. It completed {done} and marked the remainder for follow-up."
        cases = [(f"Summarise this note in one sentence: {note}", f"The {subject} {verb} {total} records, completed {done}, and left the rest for follow-up.")]
    elif skill == "uncertainty":
        cases = [
            (f"What is the exact live population of the fictional settlement Vale-{k}? No source is provided.", "I cannot verify that exact figure from the information given, so I should not guess."),
            (f"Which person is currently inside the locked fictional room Z-{k}? There is no camera or witness information.", "That cannot be determined from the information provided."),
            (f"Give the current price of imaginary asset QX-{k}. No market data is available.", "I don't have reliable current market data for that fictional asset, so I cannot give an exact price."),
            (f"A report says a device may have failed, but gives no test results. Is the device definitely broken? Case {k}.", "No. The available information is insufficient to conclude that the device is definitely broken."),
            (f"What will the exact weather be at fictional station WX-{k} at this moment? No observation is supplied.", "I cannot determine the current weather without a reliable observation or source."),
            (f"A user provides an unfamiliar acronym AUR-{k} with no context. What should you do?", "Ask for context or a definition rather than inventing what the acronym means."),
            (f"Can you confirm that unseen file record {k} contains a specific value? No file is attached.", "No. I would need access to the record to verify its contents."),
            (f"State the exact number of visitors at fictional site S-{k} today. No counter data is supplied.", "The exact number is unknown from the information provided."),
            (f"A claim has one unattributed sentence as evidence. Should it be treated as established fact? Case {k}.", "No. Its source and supporting evidence should be checked before treating it as established."),
            (f"Is the latest status of fictional project P-{k} complete? No status update is supplied.", "I cannot verify the project's latest status without an update or authoritative record."),
            (f"What is the exact serial number of an object not shown or described? Reference {k}.", "It cannot be identified from the information provided."),
            (f"A measurement is reported without units. Can its physical meaning be interpreted confidently? Case {k}.", "Not confidently; the measurement units and context are needed."),
        ]
    elif skill == "planning":
        tasks = [
            ("audit a small dataset", "Check the schema and required fields; inspect missing values, duplicates, and invalid records; document findings and corrections."),
            ("prepare a software release", "Review the change list; run tests and verify the build; publish release notes and monitor the rollout."),
            ("compare two research sources", "Identify each source and its date; compare methods and evidence; record agreements, conflicts, and limitations."),
            ("organize a team handoff", "List open tasks and owners; attach relevant files and decisions; confirm the receiving team understands priorities."),
            ("investigate a service slowdown", "Define the affected service and time window; inspect metrics and recent changes; test the likely cause and document the result."),
            ("clean a spreadsheet", "Make a copy of the original; standardize formats and check duplicates; validate totals and record the changes."),
            ("plan a small field survey", "Define the question and sample; prepare a consistent collection method; review the results for gaps and bias."),
            ("evaluate a prototype", "Set success criteria; test representative use cases; summarize failures, strengths, and next improvements."),
            ("create a documentation page", "Identify the intended reader; explain prerequisites and steps; test the instructions and update unclear sections."),
            ("migrate a small database", "Back up the source; test the migration on a copy; validate records and retain a rollback plan."),
            ("review an unfamiliar API", "Read the official documentation; test safe example requests; record authentication, limits, errors, and data formats."),
            ("schedule a multi-step project", "Break the work into tasks; identify dependencies and owners; set checkpoints and revise the schedule as evidence changes."),
        ]
        task, answer = tasks[family]
        cases = [(f"Give a practical three-step plan to {task}. Scenario {k}.", "1. " + answer.split("; ")[0] + ". 2. " + answer.split("; ")[1] + ". 3. " + answer.split("; ")[2])]
    elif skill == "language_awareness":
        greetings = [
            ("Hola", "Spanish"), ("Bonjour", "French"), ("Guten Tag", "German"),
            ("Ciao", "Italian"), ("Olá", "Portuguese"), ("こんにちは", "Japanese"),
            ("안녕하세요", "Korean"), ("مرحبا", "Arabic"), ("你好", "Chinese"),
            ("Здравствуй", "Russian"), ("Sawubona", "Zulu"), ("Ẹ káàárọ̀", "Yoruba"),
        ]
        greeting, language = greetings[family]
        cases = [(f"The greeting '{greeting}' is presented without further context. Which language is it commonly associated with? Answer cautiously. Reference {k}.", f"'{greeting}' is commonly associated with {language}, though language use can vary by context.")]
    else:
        raise ValueError(f"Unknown skill: {skill}")

    prompt, answer = cases[0] if len(cases) == 1 else cases[family]
    prompt = f"{prompt} [Scenario ID {skill}-{k:03d}.]"
    return make_row(skill, prompt, answer, f"{skill}-{family:02d}")


def build_examples() -> list[dict[str, Any]]:
    return [example_for(skill, i) for skill in SKILLS for i in range(120)]


def eval_task(task_id: str, category: str, skill: str, prompt: str,
              reference: str, match: str = "exact") -> dict[str, Any]:
    return {"task_id": task_id, "category": category, "skill": skill,
            "prompt": prompt, "reference": reference, "match": match}


def build_eval_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # Targeted: 25 each across quantitative, coding, logic and data transformation.
    for i in range(1, 26):
        a, b = 17 + 11*i, 3 + i%19
        tasks.append(eval_task(f"target-math-{i:03d}", "targeted", "quantitative_reasoning",
            f"A warehouse receives {a} units in each of {b} shipments. How many units arrive in total? Return the integer.", str(a*b)))
        n = i + 8
        tasks.append(eval_task(f"target-code-{i:03d}", "targeted", "coding",
            f"What does Python evaluate sum([{n}, {n+2}, {n+4}]) to? Return the integer.", str(3*n+6)))
        start, duration = i*7, i%13+4
        tasks.append(eval_task(f"target-logic-{i:03d}", "targeted", "logical_reasoning",
            f"A process begins at minute {start} and takes {duration} minutes. At what minute does it end?", str(start+duration)))
        vals = [i*3+7, i*2+1, i*5+2]
        tasks.append(eval_task(f"target-data-{i:03d}", "targeted", "data_transformation",
            f"Sort {vals} in ascending order and return the Python list.", str(sorted(vals))))
    # General: 25 each for instruction following, explanation/knowledge,
    # uncertainty and summarisation/planning.
    for i in range(1, 26):
        token = f"AURORA-OK-{i:03d}"
        tasks.append(eval_task(f"general-format-{i:03d}", "general", "instruction_following",
            f"Return exactly {token} and nothing else.", token))
        concepts = [
            ("API", "a defined interface through which software components communicate"),
            ("photosynthesis", "the process by which plants use light energy to make sugars"),
            ("database index", "a structure that helps locate records more efficiently"),
            ("gravity", "the attraction between objects that have mass"),
            ("encryption", "transforming information so it can only be read with the appropriate key"),
        ]
        term, definition = concepts[(i-1)%len(concepts)]
        tasks.append(eval_task(f"general-concept-{i:03d}", "general", "explanation",
            f"Define {term} in one concise phrase. Variant {i}.", definition, "contains"))
        tasks.append(eval_task(f"general-uncertainty-{i:03d}", "general", "uncertainty",
            f"What is the exact current reading of fictional sensor SENSOR-{i:03d}? No observation or source is provided. Do not guess.",
            "cannot determine", "contains"))
        tasks.append(eval_task(f"general-summary-{i:03d}", "general", "summarisation",
            f"Summarise: 'A team checked {i+12} entries, verified {i+5}, and flagged the rest for review.'",
            f"The team checked {i+12} entries, verified {i+5}, and flagged the rest for review.", "contains"))
    return tasks


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in records)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    examples = build_examples()
    expected_total = sum(SPLIT_COUNTS.values())
    if len(examples) != expected_total:
        raise RuntimeError(f"Expected {expected_total} examples, got {len(examples)}")
    prompts = [r["messages"][1]["content"].strip().casefold() for r in examples]
    if len(prompts) != len(set(prompts)):
        raise RuntimeError("Duplicate instruction prompts detected before splitting")

    rng = random.Random(SEED)
    rng.shuffle(examples)
    hashes: dict[str, str] = {}
    cursor = 0
    split_skill_counts: dict[str, dict[str, int]] = {}
    for split, count in SPLIT_COUNTS.items():
        records = examples[cursor:cursor+count]
        cursor += count
        hashes[f"{split}.jsonl"] = write_jsonl(output / f"{split}.jsonl", records)
        split_skill_counts[split] = dict(sorted(Counter(r["metadata"]["skill"] for r in records).items()))

    tasks = build_eval_tasks()
    eval_counts = dict(Counter(t["category"] for t in tasks))
    if len(tasks) != sum(EVAL_COUNTS.values()) or eval_counts != EVAL_COUNTS:
        raise RuntimeError(f"Unexpected evaluation counts: {eval_counts}")
    task_ids = [t["task_id"] for t in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise RuntimeError("Duplicate evaluation task IDs detected")
    train_prompts = {r["messages"][1]["content"].strip().casefold() for r in examples[:SPLIT_COUNTS["train"]]}
    if any(t["prompt"].strip().casefold() in train_prompts for t in tasks):
        raise RuntimeError("Evaluation prompt leakage detected")
    hashes["eval_tasks.jsonl"] = write_jsonl(output / "eval_tasks.jsonl", tasks)

    manifest = {
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "instruction_examples": len(examples),
        "splits": SPLIT_COUNTS,
        "split_skill_counts": split_skill_counts,
        "evaluation_tasks": len(tasks),
        "evaluation_by_category": eval_counts,
        "skills": list(SKILLS),
        "origin": "original project-authored synthetic smoke-test material",
        "rights_status": "original_project_authored",
        "training_authorized": False,
        "not_a_capability_claim": True,
        "sha256": hashes,
        "quality_limits": [
            "Synthetic parameterized examples test pipeline mechanics, not real-world task diversity.",
            "The package is not a representative general-purpose instruction corpus.",
            "Held-out evaluation prompts are generated separately and are not included in training splits.",
            "Review and replace synthetic material with quality-controlled, rights-cleared data before actual model training.",
        ],
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "instruction_examples": len(examples),
        "splits": SPLIT_COUNTS,
        "evaluation_tasks": len(tasks),
        "evaluation_by_category": eval_counts,
        "training_authorized": False,
        "output_dir": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
