# AI Resume Analyzer

## 1. Project Overview

The AI Resume Analyzer is an application that extracts structured information from resumes and evaluates how well a candidate's skills match a given job description.

The application uses Python, FastAPI, Pydantic, and Ollama to process resumes and generate structured candidate information.

The system extracts candidate details such as:
- Candidate name
- Technical skills
- Years of experience
- Education
- Strengths
- Certifications

It also calculates a skill-matching score based on the required skills in the job description.

## 2. Project Purpose

The main purpose of this project is to simplify the initial resume-screening process.

Instead of manually reviewing every resume, the application extracts relevant information and compares candidate skills against job requirements.

It helps users understand:
- Which required skills the candidate possesses.
- Which skills are missing.
- How closely the candidate matches the job description.
- Why the candidate received a particular matching score.

The application is designed to assist recruiters and should not independently make final hiring decisions.

## 3. Architecture

The project follows this workflow:

1. The user uploads a PDF or TXT resume.
2. FastAPI receives the resume and job description.
3. PyMuPDF extracts text from PDF files.
4. The extracted resume text is sent to the Ollama language model.
5. The language model generates structured JSON output.
6. Pydantic validates the generated information.
7. The application identifies required and matched skills.
8. A matching score is calculated.
9. The API returns the structured candidate information and evaluation results.

### Technologies Used

- Python – Main programming language.
- FastAPI – Backend API framework.
- Ollama – Local language model integration.
- Pydantic – Structured output validation.
- PyMuPDF – PDF text extraction.
- Requests – HTTP communication.
- Pytest – Automated testing.

## 4. Project Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd LLM_Day5_SH
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a `.env` file in the project root.

Refer to `.env.example` for the required configuration.

### Step 5: Start Ollama

Make sure Ollama is installed and the configured model is available locally.

### Step 6: Start the FastAPI application

```bash
uvicorn api:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 5. Environment Configuration

The application uses environment variables to manage configuration.

Refer to `.env.example` for the available settings.

Do not upload API keys, passwords, or private credentials to GitHub.

## 6. API Endpoints

### Health Check

Method: GET

Endpoint:

```text
/health
```

Checks whether the application is running.

### Resume Analysis

Method: POST

Endpoint:

```text
/analyze
```

Accepts a resume file or resume text and a job description.

### Batch Resume Analysis

Method: POST

Endpoint:

```text
/analyze-batch
```

Accepts multiple resumes for batch processing.

## 7. Example cURL Request

```bash
curl -X POST "http://127.0.0.1:8000/analyze" ^
  -F "job_description=Python developer with MySQL and Django experience" ^
  -F "resume_file=@resumes/resume_01.txt"
```

The API returns structured candidate information, matched skills, missing skills, matching score, and reasoning.

## 8. Testing and Evaluation

The project includes automated tests using Pytest.

Run the tests using:

```bash
python -m pytest -v
```

Run the tests with coverage:

```bash
python -m pytest --cov=api --cov-report=term-missing --cov-report=html
```

The evaluation dataset contains eight golden resumes with expected skill information.

Precision and recall can be used to evaluate the accuracy of extracted skills against the expected results.

## 9. Limitations

- The accuracy of extracted information depends on resume quality and language model performance.
- Scanned PDFs may not produce readable text because OCR is not implemented.
- The application supports PDF and TXT files.
- Language models can occasionally generate incorrect or incomplete information.
- Skill matching depends on the predefined skill list.
- Matching scores represent skill overlap and do not represent overall candidate quality.
- The application requires a running Ollama service and an available model.

## 10. Fairness and Responsible AI

The application is intended to assist resume analysis, not replace human recruitment decisions.

The system should focus on job-related qualifications and skills.

Recruiters should independently verify extracted information and avoid making decisions based only on automated scores.

The system may produce biased or inaccurate results because of limitations in training data, language models, and resume formats.

Human review is necessary to ensure fair and responsible use.

## 11. Future Improvements

- Add OCR support for scanned resumes.
- Improve skill extraction accuracy.
- Support additional resume formats.
- Add more comprehensive evaluation datasets.
- Improve fairness testing.
- Introduce a graphical user interface.

## 12. Conclusion

The AI Resume Analyzer demonstrates how language models, structured output validation, and API development can be combined to automate parts of resume analysis.

It provides structured candidate information and job-related skill matching while keeping human review essential.