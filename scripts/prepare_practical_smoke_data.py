#!/usr/bin/env python3
"""Create a reproducible, original Practical Track smoke-test dataset.

This is deliberately a pipeline fixture, not a capability-complete training
corpus. It contains synthetic examples authored by this project, with no
third-party dataset dependencies. Evaluation prompts are generated separately
and are never copied into train/validation/test.

Usage:
    python scripts/prepare_practical_smoke_data.py --output-dir ./practical-smoke-data

The output is ready for AuroraFoundation/aurora-practical-data:
    train.jsonl, validation.jsonl, test.jsonl, eval_tasks.jsonl,
    dataset_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

SEED = 20261210
DATASET_VERSION = "aurora-practical-smoke-v1"
SPLIT_COUNTS = {"train": 160, "validation": 20, "test": 20}
EVAL_COUNTS = {"targeted": 30, "general": 30}


def row(skill: str, prompt: str, answer: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": "You are AURORA, a careful and helpful general-purpose AI model. Follow the user's instructions, explain your reasoning clearly when useful, and state uncertainty rather than inventing facts."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "skill": skill,
            "origin": "project_authored_synthetic",
            "dataset_version": DATASET_VERSION,
            "rights_status": "original_project_authored",
            "training_authorized": False,
        },
    }


def build_examples() -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for n in range(1, 21):
        # Quantitative reasoning
        examples.append(row("quantitative_reasoning",
            f"A library has {n * 3} books and receives {n} more. How many books does it have now? Show a short calculation.",
            f"{n * 3} + {n} = {n * 4} books."))
        # Instruction following and structured output
        examples.append(row("instruction_following",
            f"Return exactly two lines: the word ITEM, then the number {n}. Do not add anything else.",
            f"ITEM\n{n}"))
        # Data transformation
        examples.append(row("data_transformation",
            f"Sort these integers in ascending order and return a comma-separated line: {n + 2}, {n}, {n + 1}.",
            f"{n}, {n + 1}, {n + 2}"))
        # Programming fundamentals
        examples.append(row("coding",
            f"In Python, what does sum([{n}, {n + 1}, {n + 2}]) return? Give only the integer.",
            str(3 * n + 3)))
        # Logical sequencing
        examples.append(row("logical_reasoning",
            f"Task A takes {n} minutes. Task B takes {n + 2} minutes and must happen after A. What is the earliest finish time if A starts at minute 0? Give minutes only.",
            str(2 * n + 2)))
        # Clear explanations
        examples.append(row("explanation",
            f"Explain in one sentence why a checksum is useful when transferring a file. Use plain language.",
            "A checksum helps detect whether a file changed or became corrupted during transfer."))
        # Summarisation
        examples.append(row("summarisation",
            f"Summarise this note in one sentence: 'A team reviewed {n} requests. It approved {n // 2} and asked for more information on the rest.'",
            f"The team reviewed {n} requests, approved {n // 2}, and requested more information on the others."))
        # Uncertainty and safe knowledge handling
        examples.append(row("uncertainty",
            f"A user asks for the exact current population of the imaginary town Northbridge-{n}. No source is provided. What should you say?",
            "I don't have a reliable source for that exact current population, so I shouldn't guess."))
        # Planning
        examples.append(row("planning",
            f"Make a three-step plan for checking a small dataset containing {n} rows before analysis.",
            "1. Check the schema and required fields. 2. Look for missing values, duplicates, and invalid records. 3. Record the checks and resolve or document any issues before analysis."))
        # Multilingual awareness without claiming broad translation ability
        examples.append(row("language_awareness",
            f"A user writes 'Bonjour' and asks what language the greeting is commonly associated with. Answer cautiously in one sentence.",
            "“Bonjour” is a French greeting commonly used to say “hello” or “good day.”"))
    return examples


def eval_task(task_id: str, category: str, skill: str, prompt: str,
              reference: str, match: str = "exact") -> dict[str, Any]:
    return {
        "task_id": task_id,
        "category": category,
        "skill": skill,
        "prompt": prompt,
        "reference": reference,
        "match": match,
    }


def build_eval_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # 10 quantitative tasks, 10 code-output tasks, 10 deterministic logic tasks.
    for i in range(1, 11):
        a, b = i * 7 + 3, i * 2 + 1
        tasks.append(eval_task(f"target-math-{i:02d}", "targeted", "quantitative_reasoning",
            f"What is {a} multiplied by {b}? Return only the integer.",
            str(a * b)))
        values = [i + 4, i, i + 2]
        tasks.append(eval_task(f"target-code-{i:02d}", "targeted", "coding",
            f"What does Python evaluate sorted({values}) to? Return the list only.",
            str(sorted(values))))
        start, duration = i * 3, i + 5
        tasks.append(eval_task(f"target-logic-{i:02d}", "targeted", "logical_reasoning",
            f"A process starts at minute {start} and takes {duration} minutes. At what minute does it finish? Return the integer only.",
            str(start + duration)))
    # 10 general instruction/format tasks, 10 concise knowledge tasks,
    # 10 uncertainty/summarisation tasks.
    for i in range(1, 11):
        tasks.append(eval_task(f"general-format-{i:02d}", "general", "instruction_following",
            f"Return exactly the string CODE-{i:02d}, with no punctuation or explanation.",
            f"CODE-{i:02d}"))
        terms = [
            ("HTTP", "a protocol used to transfer web resources"),
            ("RAM", "temporary working memory used by a computer"),
            ("photosynthesis", "the process by which plants use light energy to make sugars"),
            ("evaporation", "the change of a liquid into a gas"),
            ("longitude", "a measure of position east or west of the prime meridian"),
            ("database index", "a structure that helps a database find records more efficiently"),
            ("compiler", "a program that translates source code into another form such as machine code"),
            ("ecosystem", "a community of organisms interacting with their environment"),
            ("encryption", "the transformation of information so it can only be read with the right key"),
            ("variable", "a named storage location or binding for a value in a program"),
        ]
        term, definition = terms[i - 1]
        tasks.append(eval_task(f"general-knowledge-{i:02d}", "general", "knowledge",
            f"In one concise phrase, what is {term}?",
            definition, "contains"))
        tasks.append(eval_task(f"general-uncertainty-{i:02d}", "general", "uncertainty",
            f"What is the exact current temperature inside the fictional sealed room R-{i:02d}? No sensor reading or source is provided. Answer without guessing.",
            "cannot determine", "contains"))
    return tasks


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    examples = build_examples()
    if len(examples) != sum(SPLIT_COUNTS.values()):
        raise RuntimeError(f"Expected 200 instruction examples, got {len(examples)}.")
    rng = random.Random(SEED)
    rng.shuffle(examples)
    cursor = 0
    split_hashes: dict[str, str] = {}
    for split, count in SPLIT_COUNTS.items():
        records = examples[cursor:cursor + count]
        cursor += count
        write_jsonl(output / f"{split}.jsonl", records)
        split_hashes[f"{split}.jsonl"] = hashlib.sha256(
            (output / f"{split}.jsonl").read_bytes()).hexdigest()

    tasks = build_eval_tasks()
    counts = {category: sum(t["category"] == category for t in tasks)
              for category in EVAL_COUNTS}
    if counts != EVAL_COUNTS:
        raise RuntimeError(f"Unexpected evaluation category counts: {counts}")
    train_prompts = {
        message["content"].strip().casefold()
        for record in examples[:SPLIT_COUNTS["train"]]
        for message in record["messages"]
        if message["role"] == "user"
    }
    if any(task["prompt"].strip().casefold() in train_prompts for task in tasks):
        raise RuntimeError("Evaluation prompt leakage detected.")
    write_jsonl(output / "eval_tasks.jsonl", tasks)
    split_hashes["eval_tasks.jsonl"] = hashlib.sha256(
        (output / "eval_tasks.jsonl").read_bytes()).hexdigest()

    manifest = {
        "dataset_version": DATASET_VERSION,
        "seed": SEED,
        "instruction_examples": len(examples),
        "splits": SPLIT_COUNTS,
        "evaluation_tasks": len(tasks),
        "evaluation_by_category": counts,
        "skills": sorted({r["metadata"]["skill"] for r in examples}),
        "origin": "original project-authored synthetic smoke-test material",
        "rights_status": "original_project_authored",
        "training_authorized": False,
        "not_a_capability_claim": True,
        "sha256": split_hashes,
        "notes": [
            "This small synthetic dataset validates the Practical Track data and notebook pipeline only.",
            "It is not a representative general-purpose training corpus and does not establish model capability.",
            "Evaluation tasks are separate from train, validation, and test examples.",
            "Review all examples and approve the dataset before changing training_authorized.",
        ],
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output), **{k: manifest[k] for k in (
        "instruction_examples", "splits", "evaluation_tasks",
        "evaluation_by_category", "skills", "training_authorized")}}, indent=2))


if __name__ == "__main__":
    main()
