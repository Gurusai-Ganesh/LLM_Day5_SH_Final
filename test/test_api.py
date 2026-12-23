
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api

client = TestClient(api.app)

sample_candidate = {
    "candidate_name": "ARUN KUMAR",
    "skills": ["Python", "MySQL", "Django"],
    "years_of_experience": 2,
    "education": ["Bachelor of Computer Applications"],
    "strengths": ["Problem solving", "Teamwork"],
    "certifications": []
}

def create_mock_response(content):
    response = Mock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "message": {
            "content": content
        },
        "prompt_eval_count": 100,
        "eval_count": 50
    }
    return response

def test_successful_resume_analysis(monkeypatch):
    monkeypatch.setattr(
        api.requests,
        "post",
        lambda *args, **kwargs: create_mock_response(
            json.dumps(sample_candidate)
        )
    )

    response = client.post(
        "/analyze",
        data={
            "resume_text": "Arun Kumar Python MySQL Django",
            "job_description": "Python MySQL Django"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["candidate_name"] == "ARUN KUMAR"
    assert "Python" in result["skills"]
    assert result["score"] == 100

def test_invalid_json_then_success(monkeypatch):
    responses = [
        create_mock_response("{invalid json"),
        create_mock_response(json.dumps(sample_candidate))
    ]

    monkeypatch.setattr(
        api.requests,
        "post",
        lambda *args, **kwargs: responses.pop(0)
    )

    monkeypatch.setattr(api.time, "sleep", lambda seconds: None)

    response = client.post(
        "/analyze",
        data={
            "resume_text": "Arun Kumar Python MySQL Django",
            "job_description": "Python MySQL Django"
        }
    )

    assert response.status_code == 200
    assert response.json()["candidate_name"] == "ARUN KUMAR"

def test_empty_resume_file():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python MySQL"
        },
        files={
            "resume_file": (
                "empty.txt",
                b"",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["error"] == "Resume contains no readable text."

def test_wrong_file_type():
    response = client.post(
        "/analyze",
        data={
            "job_description": "Python MySQL"
        },
        files={
            "resume_file": (
                "resume.docx",
                b"Sample resume",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
        }
    )

    assert response.status_code == 415
    assert response.json()["error"] == "Only PDF and TXT files are allowed."
