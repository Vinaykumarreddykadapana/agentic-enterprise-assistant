"""
HTTP API for the enterprise assistant.

Run with: uvicorn backend.app:app --host 127.0.0.1 --port 8000
"""

import contextlib
import logging
import time

from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import httpx

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

from backend.auth import (
    User,
    authenticate,
    limit_questions,
    limit_sign_in,
    signing_key
)
from backend.jobs import Jobs

from config.settings import settings

from database.agent_connection import agent_engine

from memory import audit, conversation, persistent_memory
from memory.connection import fetch_one
from memory.security import (
    ConflictError,
    ForbiddenError,
    NotFoundError
)

from workflows import runner


logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("backend")


@contextlib.asynccontextmanager
async def lifespan(app):

    signing_key()

    app.state.jobs = Jobs()
    app.state.jobs.recover()

    yield

    app.state.jobs.stop()


app = FastAPI(
    title="Agentic Enterprise Assistant",
    lifespan=lifespan
)


# --------------------------------------------------
# ERRORS AND LOGGING
# --------------------------------------------------

@app.middleware("http")
async def log_request(request: Request, call_next):

    request_id = uuid4().hex

    start = time.perf_counter()

    try:

        response = await call_next(request)

    except Exception:

        logger.exception("Request %s failed", request_id)

        response = JSONResponse(
            {
                "detail": "Internal error",
                "request_id": request_id
            },
            status_code=500
        )

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "%s %s %s %s %.0fms",
        request_id, request.method, request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000
    )

    return response


def error_response(status):

    async def respond(_, error):

        return JSONResponse(
            {"detail": str(error)}, status_code=status
        )

    return respond


app.add_exception_handler(NotFoundError, error_response(404))
app.add_exception_handler(ForbiddenError, error_response(403))
app.add_exception_handler(ConflictError, error_response(409))


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/health")
def health():

    return {"status": "ok"}


@app.get("/ready")
def ready():

    """Check the services that a question needs."""

    def check(work):

        try:

            work()

        except Exception:

            return "unavailable"

        return "ok"

    def business_database():

        with agent_engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    def language_model():

        if settings.LLM_PROVIDER == "ollama":

            httpx.get(
                f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=3
            ).raise_for_status()

    checks = {
        "business_database": check(business_database),
        "memory_database": check(lambda: fetch_one("SELECT 1 AS x")),
        "language_model": check(language_model)
    }

    healthy = set(checks.values()) == {"ok"}

    return JSONResponse(
        {"ready": healthy, "checks": checks},
        status_code=200 if healthy else 503
    )


# --------------------------------------------------
# SIGN-IN
# --------------------------------------------------

class SignIn(BaseModel):

    user_id: str = Field(min_length=1, max_length=50)

    password: str = Field(min_length=1, max_length=200)


@app.post("/auth/token", dependencies=[Depends(limit_sign_in)])
def sign_in(body: SignIn):

    token = authenticate(body.user_id, body.password)

    if token is None:
        raise HTTPException(401, "Wrong user name or password")

    audit.record(body.user_id, "sign_in", "ok")

    return {"access_token": token, "token_type": "bearer"}


@app.get("/me")
def me(user: User):

    return {
        "user_id": user.user_id,
        "is_reviewer": user.is_reviewer
    }


# --------------------------------------------------
# CONVERSATIONS
# --------------------------------------------------

class Question(BaseModel):

    question: str = Field(min_length=1, max_length=2000)


@app.post("/threads", status_code=201)
def create_thread(user: User):

    return {"thread_id": conversation.create_thread(user.user_id)}


@app.get("/threads")
def list_threads(user: User):

    return conversation.list_threads(user.user_id)


@app.get("/threads/{thread_id}/messages")
def list_messages(thread_id: UUID, user: User):

    return conversation.recent_messages(
        thread_id, user.user_id, 200
    )


@app.get("/threads/{thread_id}/runs")
def list_runs(thread_id: UUID, user: User):

    return runner.list_runs(user, thread_id)


@app.post(
    "/threads/{thread_id}/messages",
    status_code=202,
    dependencies=[Depends(limit_questions)]
)
def ask(
    thread_id: UUID,
    body: Question,
    user: User,
    request: Request,
    idempotency_key: Annotated[
        str | None, Header(min_length=8, max_length=100)
    ] = None
):

    """Queue a question. Poll /runs/{run_id} for the result."""

    if not body.question.strip():
        raise HTTPException(422, "The question is empty")

    run_id, created = runner.create_run(
        user, thread_id, body.question, idempotency_key
    )

    if created:
        request.app.state.jobs.start_run(user.user_id, run_id)

    return {"run_id": run_id}


@app.get("/runs/{run_id}")
def get_run(run_id: UUID, user: User):

    return runner.get_run(user, run_id)


@app.get("/runs/{run_id}/charts/{index}")
def get_chart(run_id: UUID, index: int, user: User):

    result = runner.get_run(user, run_id)["result"] or {}

    charts = result.get("charts", [])

    if not 0 <= index < len(charts):
        raise NotFoundError("Chart not found")

    return send_report_file(charts[index], "image/png")


# --------------------------------------------------
# APPROVAL
# --------------------------------------------------

class Decision(BaseModel):

    # The digest of the draft that the reviewer saw.

    digest: str = Field(pattern="^[0-9a-f]{64}$")

    decision: Literal["approved", "rejected"]

    reason: str = Field(default="", max_length=500)


@app.get("/approvals")
def list_approvals(user: User):

    return runner.pending_approvals(user)


@app.post("/approvals/{request_id}")
def decide(request_id: UUID, body: Decision, user: User):

    # The reviewer is the signed-in user. It cannot be set in
    # the request.

    return {"status": runner.decide(
        user, str(request_id), body.digest,
        body.decision, body.reason
    )}


REPORT_TYPES = {
    "pdf": ("pdf_path", "application/pdf"),
    "md": ("markdown_path", "text/markdown")
}


def send_report_file(path, media_type):

    path = Path(path).resolve()

    # Paths come from the database. Check them anyway.

    if (
        not path.is_relative_to(Path("reports").resolve())
        or not path.is_file()
    ):
        raise NotFoundError("File not found")

    return FileResponse(
        path, media_type=media_type, filename=path.name
    )


@app.get("/reports/{request_id}/{file_type}")
def download_report(
    request_id: UUID,
    file_type: Literal["pdf", "md"],
    user: User
):

    key, media_type = REPORT_TYPES[file_type]

    files = runner.approved_files(user, request_id)

    audit.record(
        user.user_id, "download", "ok", request_id=request_id
    )

    return send_report_file(files[key], media_type)


# --------------------------------------------------
# MEMORIES
# --------------------------------------------------

class Memory(BaseModel):

    content: str = Field(min_length=1, max_length=500)


@app.get("/memories")
def list_memories(user: User):

    return persistent_memory.list_memories(user.user_id)


@app.post("/memories", status_code=201)
def save_memory(body: Memory, user: User):

    if not body.content.strip():
        raise HTTPException(422, "The memory is empty")

    return persistent_memory.save_memory(
        user.user_id, body.content
    )


@app.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: UUID, user: User):

    persistent_memory.delete_memory(user.user_id, memory_id)


