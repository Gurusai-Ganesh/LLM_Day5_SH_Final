
import json
import statistics
from pathlib import Path

from fastapi.testclient import TestClient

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

client = TestClient(api.app)

def normalize(skills):
    return {skill.strip().lower() for skill in skills}

def calculate_metrics(expected, extracted):
    expected_set = normalize(expected)
    extracted_set = normalize(extracted)

    true_positive = len(expected_set & extracted_set)
    false_positive = len(extracted_set - expected_set)
    false_negative = len(expected_set - extracted_set)

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0
    )

    return true_positive, false_positive, false_negative, precision, recall

def analyze_all_resumes():
    all_results = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    exact_matches = 0
    score_differences = []

    for filename, details in golden_data.items():
        resume_path = RESUME_DIR / filename
        resume_text = resume_path.read_text(encoding="utf-8")

        expected = details["expected_skills"]
        job_description = "Required skills: " + ", ".join(expected)

        run_scores = []
        extracted_skills = []

        for run_number in range(2):
            response = client.post(
                "/analyze",
                data={
                    "resume_text": resume_text,
                    "job_description": job_description
                }
            )

            if response.status_code != 200:
                raise RuntimeError(
                    f"Analysis failed for {filename}: {response.text}"
                )

            result = response.json()
            extracted = result["skills"]

            extracted_skills.append(extracted)
            run_scores.append(result["score"])

        tp, fp, fn, precision, recall = calculate_metrics(
            expected,
            extracted_skills[0]
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if normalize(expected) == normalize(extracted_skills[0]):
            exact_matches += 1

        score_difference = abs(run_scores[0] - run_scores[1])
        score_differences.append(score_difference)

        all_results.append({
            "filename": filename,
            "expected_skills": expected,
            "extracted_skills_run_1": extracted_skills[0],
            "extracted_skills_run_2": extracted_skills[1],
            "score_run_1": run_scores[0],
            "score_run_2": run_scores[1],
            "score_difference": score_difference,
            "precision": precision,
            "recall": recall
        })

        print(f"\nResume: {filename}")
        print("Expected Skills:", expected)
        print("Extracted Skills:", extracted_skills[0])
        print("Run 1 Score:", run_scores[0])
        print("Run 2 Score:", run_scores[1])
        print("Score Difference:", score_difference)

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    accuracy = exact_matches / len(golden_data) * 100

    average_difference = statistics.mean(score_differences)

    report = {
        "total_resumes": len(golden_data),
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "exact_match_accuracy": round(accuracy, 2),
        "average_score_difference": round(average_difference, 2),
        "results": all_results
    }

    report_path = REPORT_DIR / "evaluation_results.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== EVALUATION SUMMARY ==========")
    print("Total Resumes:", len(golden_data))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("Extraction Accuracy:", round(accuracy, 2), "%")
    print("Average Score Difference:", round(average_difference, 2))
    print("Report Saved:", report_path)

if __name__ == "__main__":
    analyze_all_resumes()
