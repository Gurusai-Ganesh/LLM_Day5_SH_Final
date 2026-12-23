
import json
from pathlib import Path

import requests
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api

BASE_DIR = Path(__file__).resolve().parent
RESUME_DIR = BASE_DIR / "golden_resumes"
GOLDEN_FILE = BASE_DIR / "golden_set.json"
REPORT_DIR = BASE_DIR.parent / "reports"

REPORT_DIR.mkdir(exist_ok=True)

with open(GOLDEN_FILE, "r", encoding="utf-8") as file:
    golden_data = json.load(file)

def normalize(skills):
    return {skill.strip().lower() for skill in skills}

def extract_with_prompt(resume_text, job_description, prompt_file):
    template = prompt_file.read_text(encoding="utf-8")

    prompt = template.format(
        resume_text=resume_text,
        job_description=job_description
    )

    payload = {
        "model": api.OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": api.ResumeData.model_json_schema(),
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        api.OLLAMA_URL,
        json=payload,
        timeout=api.LLM_TIMEOUT
    )

    response.raise_for_status()

    raw_output = response.json()["message"]["content"]

    candidate = api.ResumeData.model_validate_json(
        raw_output
    )

    return candidate.model_dump()

def evaluate_prompt(prompt_file):
    total_tp = 0
    total_fp = 0
    total_fn = 0
    exact_matches = 0

    for filename, details in golden_data.items():
        resume_text = (
            RESUME_DIR / filename
        ).read_text(encoding="utf-8")

        expected = normalize(
            details["expected_skills"]
        )

        job_description = (
            "Required skills: "
            + ", ".join(details["expected_skills"])
        )

        result = extract_with_prompt(
            resume_text,
            job_description,
            prompt_file
        )

        extracted = normalize(result["skills"])

        tp = len(expected & extracted)
        fp = len(extracted - expected)
        fn = len(expected - extracted)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if expected == extracted:
            exact_matches += 1

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    accuracy = exact_matches / len(golden_data) * 100

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "exact_match_accuracy": round(accuracy, 2)
    }

if __name__ == "__main__":
    before = evaluate_prompt(
        BASE_DIR / "prompt_v1.txt"
    )

    after = evaluate_prompt(
        BASE_DIR / "prompt_v2.txt"
    )

    comparison = {
        "before_prompt_improvement": before,
        "after_prompt_improvement": after,
        "precision_improvement": round(
            after["precision"] - before["precision"], 4
        ),
        "recall_improvement": round(
            after["recall"] - before["recall"], 4
        )
    }

    with open(
        REPORT_DIR / "prompt_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=4)

    print("\n========== PROMPT COMPARISON ==========")

    print("\nBefore Improvement:")
    print("Precision:", before["precision"])
    print("Recall:", before["recall"])
    print("Accuracy:", before["exact_match_accuracy"], "%")

    print("\nAfter Improvement:")
    print("Precision:", after["precision"])
    print("Recall:", after["recall"])
    print("Accuracy:", after["exact_match_accuracy"], "%")

    print("\nPrecision Improvement:",
          comparison["precision_improvement"])

    print("Recall Improvement:",
          comparison["recall_improvement"])

    print("\nComparison report saved successfully.")
