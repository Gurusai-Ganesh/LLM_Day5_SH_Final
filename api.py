import re
import os
import json
import uuid
import time
import logging
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

import requests
import pymupdf
import tiktoken

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError


load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY")
OLLAMA_URL = os.getenv("OLLAMA_URL")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 5242880))
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", 12000))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", 45))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 2))
MAX_CONCURRENT_REQUESTS = int(
    os.getenv("MAX_CONCURRENT_REQUESTS", 2)
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)

encoding = tiktoken.get_encoding("cl100k_base")

semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


class ResumeData(BaseModel):
    candidate_name: str
    skills: list[str]
    years_of_experience: float
    education: list[str]
    strengths: list[str]
    certifications: list[str]


class LLMTimeoutError(Exception):
    pass


class LLMRateLimitError(Exception):
    pass


class LLMServiceError(Exception):
    pass


def count_tokens(text):
    return len(encoding.encode(text))


def extract_text(file_bytes, filename):

    extension = Path(filename).suffix.lower()

    if extension == ".pdf":

        document = pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        )

        text = "\n".join(
            page.get_text() for page in document
        )

        document.close()

        return text

    if extension == ".txt":

        return file_bytes.decode("utf-8-sig")

    raise HTTPException(
        status_code=415,
        detail="Unsupported file type. Upload PDF or TXT."
    )


def validate_resume_size(text):

    tokens = count_tokens(text)

    if tokens > MAX_RESUME_TOKENS:

        raise HTTPException(
            status_code=413,
            detail="Resume exceeds the maximum token limit."
        )

    return tokens


def get_required_skills(job_description):
    skill_list = [
        "Python", "Java", "C++", "JavaScript", "SQL",
        "MySQL", "PostgreSQL", "MongoDB", "FastAPI",
        "Flask", "Django", "React", "HTML", "CSS",
        "Machine Learning", "Deep Learning",
        "Artificial Intelligence", "TensorFlow",
        "PyTorch", "Power BI", "Tableau", "Excel",
        "AWS", "Azure", "Docker", "Git", "REST API"
    ]

    required_skills = []

    for skill in skill_list:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, job_description, re.IGNORECASE):
            required_skills.append(skill)

    return required_skills


def calculate_score(candidate_skills, job_description):

    required_skills = get_required_skills(
        job_description
    )

    candidate_skills_lower = [
        skill.lower() for skill in candidate_skills
    ]

    matched_skills = [
        skill for skill in required_skills
        if skill.lower() in candidate_skills_lower
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill.lower() not in candidate_skills_lower
    ]

    if not required_skills:

        score = 0

    else:

        score = round(
            len(matched_skills) /
            len(required_skills) * 100
        )

    return {
        "score": score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "reasoning": (
            f"Matched {len(matched_skills)} "
            f"out of {len(required_skills)} "
            f"identified job skills."
        )
    }


def call_ollama(resume_text, job_description):

    prompt = f"""
    Analyze the following resume against the job description.

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Extract the following information:

    1. Candidate name
    2. Skills
    3. Years of experience
    4. Education
    5. Strengths
    6. Certifications

    Return only valid JSON.
    Do not invent information.
    Use an empty list when information is unavailable.
    Use 0 for unknown years of experience.
    """

    schema = ResumeData.model_json_schema()

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    for attempt in range(MAX_RETRIES + 1):

        try:

            response = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=LLM_TIMEOUT
            )

            if response.status_code == 429:

                raise LLMRateLimitError(
                    "LLM rate limit exceeded."
                )

            if response.status_code >= 500:

                raise LLMServiceError(
                    "LLM service is temporarily unavailable."
                )

            response.raise_for_status()

            result = response.json()

            raw_output = result["message"]["content"]

            parsed_output = json.loads(raw_output)

            validated_output = ResumeData.model_validate(
                parsed_output
            )

            usage = {
                "prompt_tokens": result.get(
                    "prompt_eval_count", 0
                ),
                "completion_tokens": result.get(
                    "eval_count", 0
                )
            }

            return validated_output.model_dump(), usage

        except requests.Timeout:

            if attempt == MAX_RETRIES:

                raise LLMTimeoutError(
                    "LLM request timed out."
                )

            time.sleep(1)

        except LLMRateLimitError:

            if attempt == MAX_RETRIES:

                raise

            time.sleep(2)

        except (json.JSONDecodeError, ValidationError, KeyError):

            if attempt == MAX_RETRIES:

                raise LLMServiceError(
                    "LLM returned invalid structured data."
                )

            time.sleep(1)

        except requests.RequestException:

            if attempt == MAX_RETRIES:

                raise LLMServiceError(
                    "Unable to communicate with the LLM service."
                )

            time.sleep(1)


async def analyze_resume(
    resume_text,
    job_description
):

    resume_tokens = validate_resume_size(resume_text)

    try:

        candidate, usage = await asyncio.to_thread(
            call_ollama,
            resume_text,
            job_description
        )

        matching = calculate_score(
            candidate["skills"],
            job_description
        )

        total_tokens = (
            usage["prompt_tokens"] +
            usage["completion_tokens"]
        )

        result = {
            **candidate,
            **matching,
            "token_usage": {
                "resume_tokens": resume_tokens,
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "total_tokens": total_tokens
            },
            "estimated_cost_usd": 0.0
        }

        return result

    except LLMTimeoutError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except LLMRateLimitError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except LLMServiceError as error:

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


app = FastAPI(
    title="AI Resume Analyzer API",
    description="API for analyzing resumes against job descriptions",
    version="1.0.0"
)


@app.middleware("http")
async def request_logging(request: Request, call_next):

    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    start_time = time.time()

    logger.info(
        "Request started: %s %s ID=%s",
        request.method,
        request.url.path,
        request_id
    )

    try:

        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "Request completed: ID=%s Status=%s Duration=%.2fs",
            request_id,
            response.status_code,
            time.time() - start_time
        )

        return response

    except Exception:

        logger.exception(
            "Request failed: ID=%s",
            request_id
        )

        raise


@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "service": "AI Resume Analyzer",
        "model": OLLAMA_MODEL
    }


@app.post("/analyze")
async def analyze(
    request: Request,
    job_description: str = Form(...),
    resume_file: UploadFile = File(None),
    resume_text: str = Form(None)
):

    if not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty."
        )

    if resume_file is not None:

        allowed_types = [
            "application/pdf",
            "text/plain"
        ]

        if resume_file.content_type not in allowed_types:

            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are allowed."
            )

        file_bytes = await resume_file.read()

        if len(file_bytes) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds 5 MB."
            )

        resume_content = extract_text(
            file_bytes,
            resume_file.filename
        )

    elif resume_text and resume_text.strip():

        resume_content = resume_text

    else:

        raise HTTPException(
            status_code=400,
            detail="Provide a resume file or resume text."
        )

    if not resume_content.strip():

        raise HTTPException(
            status_code=400,
            detail="Resume contains no readable text."
        )

    return await analyze_resume(
        resume_content,
        job_description
    )


@app.post("/analyze-batch")
async def analyze_batch(
    job_description: str = Form(...),
    resume_files: list[UploadFile] = File(...)
):

    async def process_file(file):

        async with semaphore:

            try:

                allowed_types = [
                    "application/pdf",
                    "text/plain"
                ]

                if file.content_type not in allowed_types:

                    raise HTTPException(
                        status_code=415,
                        detail="Unsupported file type."
                    )

                file_bytes = await file.read()

                if len(file_bytes) > MAX_FILE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds 5 MB."
                    )

                resume_text = extract_text(
                    file_bytes,
                    file.filename
                )

                result = await analyze_resume(
                    resume_text,
                    job_description
                )

                return {
                    "filename": file.filename,
                    "status": "success",
                    "result": result
                }

            except HTTPException as error:

                return {
                    "filename": file.filename,
                    "status": "failed",
                    "error": error.detail,
                    "status_code": error.status_code
                }

            except Exception:

                logger.exception(
                    "Batch processing failed for %s",
                    file.filename
                )

                return {
                    "filename": file.filename,
                    "status": "failed",
                    "error": "Internal processing error."
                }

    results = await asyncio.gather(
        *[
            process_file(file)
            for file in resume_files
        ]
    )

    return {
        "total_resumes": len(results),
        "results": results
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "request_id": getattr(
                request.state,
                "request_id",
                None
            )
        }
    )