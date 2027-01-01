"""HTTP API and job queue. Always on and without a GPU: `worker.py` takes the jobs from here."""

import asyncio
import io
import json
import os
import signal
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal

import yaml
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from PIL import Image
from pydantic import BaseModel, Field

from schema import DEVICE, MODEL, WEIGHTS, Output, Prediction, Task

BASE_PATH = os.getenv("BASE_PATH", "").rstrip("/")
DATA = Path(os.getenv("DATA_DIR", "/tmp/jobs"))
CLASSES = json.loads(Path(__file__).with_name("classes.json").read_text())  # written by the Dockerfile
ULTRALYTICS = version("ultralytics")
MAX_BYTES = 20 * 1024 * 1024
MAX_PENDING = 200  # with MAX_BYTES this bounds the disk space of the queue to 4 GB
MAX_FINISHED = 1000
KEEP_SECONDS = 24 * 3600  # how long a finished job can be downloaded
LEASE_SECONDS = 120  # a job that runs for longer has lost its worker
MAX_ATTEMPTS = 3
TYPES = {"json": "application/json", "image": "image/jpeg"}

# Every handler that uses the database is async, so they all share the event loop's
# thread and no two of them interleave within a statement. Run one API process only.
DATA.mkdir(parents=True, exist_ok=True)
db = sqlite3.connect(DATA / "jobs.db", isolation_level=None)
db.row_factory = sqlite3.Row
db.executescript("""
    PRAGMA journal_mode = WAL;
    CREATE TABLE IF NOT EXISTS jobs (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT NOT NULL UNIQUE,
        task TEXT NOT NULL, conf REAL NOT NULL, output TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'queued',
        attempts INTEGER NOT NULL DEFAULT 0,
        error_status INTEGER, error TEXT,
        created REAL NOT NULL, started REAL, finished REAL
    );
    CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status, seq);
""")
stopping = False


def input_file(job: str) -> Path:
    return DATA / f"{job}.in"


def result_file(job: str) -> Path:
    return DATA / f"{job}.out"


def find(job: str) -> sqlite3.Row:
    row = db.execute("SELECT * FROM jobs WHERE id = ?", (job,)).fetchone()
    if row is None:
        raise HTTPException(404, "No such job. Finished jobs are deleted after a day")
    return row


def pending() -> int:
    return db.execute("SELECT count(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0]


def fail(job: str, status: int, error: str):
    db.execute(
        "UPDATE jobs SET status = 'failed', error_status = ?, error = ?, finished = ? WHERE id = ?",
        (status, error, time.time(), job),
    )
    input_file(job).unlink(missing_ok=True)


def delete(job: str):
    db.execute("DELETE FROM jobs WHERE id = ?", (job,))
    input_file(job).unlink(missing_ok=True)
    result_file(job).unlink(missing_ok=True)


def clean_up():
    """Delete finished jobs that are too old or too many."""
    old = db.execute(
        "SELECT id FROM jobs WHERE finished < ? UNION SELECT id FROM "
        "(SELECT id FROM jobs WHERE finished IS NOT NULL ORDER BY finished DESC LIMIT -1 OFFSET ?)",
        (time.time() - KEEP_SECONDS, MAX_FINISHED),
    ).fetchall()
    for row in old:
        delete(row["id"])


async def finished(job: str, seconds: float) -> sqlite3.Row:
    """Wait for a job, but not longer than `seconds` and not while the server stops."""
    deadline = time.monotonic() + seconds
    while (row := find(job))["finished"] is None and time.monotonic() < deadline and not stopping:
        await asyncio.sleep(0.1)
    return row


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Answer waiting requests with their job as soon as the server has to stop.
    previous = signal.getsignal(signal.SIGTERM)

    def stop(*args):
        global stopping
        stopping = True
        if callable(previous):
            previous(*args)

    signal.signal(signal.SIGTERM, stop)
    known = {row["id"] for row in db.execute("SELECT id FROM jobs")}
    for path in [*DATA.glob("*.in"), *DATA.glob("*.out")]:
        if path.stem not in known:  # left behind by a crash
            path.unlink()

    async def regularly():
        while True:
            clean_up()
            await asyncio.sleep(60)

    task = asyncio.create_task(regularly())
    yield
    task.cancel()


app = FastAPI(
    title="YOLO",
    summary="Object detection, segmentation and human pose in images",
    description=(
        "Finds the objects in an image, as JSON or drawn on the image. `task` adds the outline of each object, or the "
        "body keypoints of each person. `info` lists the classes the models can detect. No authentication.\n\n"
        "The GPU is shared and may be busy for minutes. `submit` queues an image and answers at once: poll `job` until "
        "`status` is `done`, then download `result_url`. `predict` does this in one call if the result is ready within "
        "`wait` seconds, and otherwise answers 202 with the job."
    ),
    version=ULTRALYTICS,
    docs_url=f"{BASE_PATH}/docs",
    redoc_url=None,
    openapi_url=f"{BASE_PATH}/openapi.json",
    lifespan=lifespan,
)
api = APIRouter(prefix=BASE_PATH)
# Outside BASE_PATH, so the ingress does not publish it. For the worker and KEDA.
internal = APIRouter(prefix="/internal", include_in_schema=False)


class Info(BaseModel):
    ultralytics: str = Field(description="Ultralytics release")
    model: str = Field(description="Model family and size", examples=["yolo26n"])
    device: str = Field(description="Device that runs inference", examples=["cuda:0", "cpu"])
    tasks: list[Task] = Field(description="Values of `task` in `predict` and `submit`")
    classes: dict[int, str] = Field(
        description="Classes of `detect` and `segment`, name by id. `pose` finds only people",
        examples=[{0: "person", 2: "car"}],
    )


class Error(BaseModel):
    detail: str


class JobFailure(Error):
    status: int = Field(description="HTTP status that `result_url` answers with", examples=[400, 413, 500])


class Job(BaseModel):
    id: str
    status: Literal["queued", "running", "done", "failed"] = Field(description="`done` and `failed` are final")
    ahead: int = Field(description="Unfinished jobs that were submitted before this one")
    created: datetime
    started: datetime | None = Field(None, description="Missing until a worker takes the job")
    finished: datetime | None = Field(None, description="Missing until the job is `done` or `failed`")
    expires: datetime | None = Field(None, description="When a finished job is deleted, earlier if over 1,000 pile up")
    status_url: str = Field(description="This job. Add `?wait=60` to get the answer as soon as it is finished")
    result_url: str | None = Field(None, description="Download of the result. Only if `status` is `done`")
    error: JobFailure | None = Field(None, description="Only if `status` is `failed`")


def describe(row: sqlite3.Row, request: Request) -> Job:
    def moment(seconds: float | None):
        return seconds and datetime.fromtimestamp(seconds, UTC)

    done, ahead = row["finished"] is not None, 0
    if not done:
        ahead = db.execute(
            "SELECT count(*) FROM jobs WHERE status IN ('queued', 'running') AND seq < ?", (row["seq"],)
        ).fetchone()[0]
    return Job(
        id=row["id"],
        status=row["status"],
        ahead=ahead,
        created=moment(row["created"]),
        started=moment(row["started"]),
        finished=moment(row["finished"]),
        expires=moment(row["finished"] + KEEP_SECONDS) if done else None,
        status_url=str(request.url_for("job", job=row["id"])),
        result_url=str(request.url_for("result", job=row["id"])) if row["status"] == "done" else None,
        error=JobFailure(status=row["error_status"], detail=row["error"]) if row["status"] == "failed" else None,
    )


def accepted(row: sqlite3.Row, request: Request) -> JSONResponse:
    job = describe(row, request)
    return JSONResponse(
        job.model_dump(mode="json", exclude_none=True), 202, {"Location": job.status_url, "Retry-After": "5"}
    )


async def enqueue(file: UploadFile, task: Task, conf: float, output: Output) -> str:
    if file.size > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 20 MiB")
    data = await file.read()
    try:
        # Reads only the header. The worker finds damage further in.
        Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")).close()
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image has too many pixels") from None
    except Exception:
        raise HTTPException(400, "File is not a readable image") from None
    if pending() >= MAX_PENDING:
        raise HTTPException(503, "The queue is full, try again later", {"Retry-After": "60"})
    job = uuid.uuid4().hex  # not guessable: who knows it can see the result
    input_file(job).write_bytes(data)
    db.execute(
        "INSERT INTO jobs (id, task, conf, output, created) VALUES (?, ?, ?, ?, ?)",
        (job, task, conf, output, time.time()),
    )
    return job


Upload = Annotated[UploadFile, File(description="JPEG, PNG or WebP image, at most 20 MiB")]
TaskQuery = Annotated[
    Task,
    Query(description="`detect` for boxes, `segment` adds outlines, `pose` finds people and adds body keypoints"),
]
ConfQuery = Annotated[float, Query(ge=0, le=1, description="Drop detections below this confidence")]
OutputQuery = Annotated[Output, Query(description="`json` for data, `image` for the annotated JPEG")]
RESULT = {"content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}}}
REJECTED = {
    400: {"model": Error, "description": "File is not a readable image"},
    413: {"model": Error, "description": "Image is larger than 20 MiB, or needs too much GPU memory"},
    503: {"model": Error, "description": "The queue is full"},
}


@app.get("/healthz", include_in_schema=False)
async def healthz():
    return {"status": "ok"}


@app.get(BASE_PATH or "/", include_in_schema=False)
def root():
    return RedirectResponse(f"{BASE_PATH}/openapi.yaml")


@api.get("/openapi.yaml", include_in_schema=False)
def openapi_yaml():
    return Response(yaml.safe_dump(app.openapi(), sort_keys=False, allow_unicode=True), media_type="application/yaml")


@api.get("/info", operation_id="info")
def info() -> Info:
    """Show the version, model, device, tasks and detectable classes. Does not need the GPU."""
    return Info(
        ultralytics=ULTRALYTICS,
        model=MODEL,
        device="cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}",
        tasks=list(WEIGHTS),
        classes=CLASSES,
    )


@api.post(
    "/predict",
    operation_id="predict",
    response_model=Prediction,
    response_description="Detections as JSON, or the annotated JPEG if `output` is `image`",
    responses={
        200: RESULT,
        202: {"model": Job, "description": "Not finished within `wait` seconds. The job goes on, see `job`"},
        **REJECTED,
        500: {"model": Error, "description": "Inference failed"},
    },
)
async def predict(
    request: Request,
    file: Upload,
    task: TaskQuery = "detect",
    conf: ConfQuery = 0.25,
    output: OutputQuery = "json",
    wait: Annotated[float, Query(ge=0, le=300, description="Seconds to wait for the result")] = 60,
):
    """Find objects or people. Returns the result if it is ready in time, and otherwise a job to poll."""
    job = await enqueue(file, task, conf, output)
    row = await finished(job, wait)
    if row["finished"] is None:
        return accepted(row, request)
    body = result_file(job).read_bytes() if row["status"] == "done" else None
    delete(job)  # delivered, and the client never saw its id
    if body is None:
        raise HTTPException(row["error_status"], row["error"])
    return Response(body, media_type=TYPES[output])


@api.post(
    "/jobs",
    operation_id="submit",
    status_code=202,
    response_model=Job,
    response_description="The queued job. `Location` holds its `status_url`",
    responses=REJECTED,
)
async def submit(
    request: Request,
    file: Upload,
    task: TaskQuery = "detect",
    conf: ConfQuery = 0.25,
    output: OutputQuery = "json",
):
    """Queue an image and return at once. Takes the same parameters as `predict`."""
    return accepted(find(await enqueue(file, task, conf, output)), request)


@api.get(
    "/jobs/{job}",
    operation_id="job",
    response_model_exclude_none=True,
    responses={404: {"model": Error, "description": "Unknown or expired job"}},
)
async def job(
    job: str,
    request: Request,
    wait: Annotated[float, Query(ge=0, le=300, description="Answer when the job is finished, or after this time")] = 0,
) -> Job:
    """Show the status of a job, and the download link once it is done."""
    return describe(await finished(job, wait), request)


@api.get(
    "/jobs/{job}/result",
    operation_id="result",
    response_model=Prediction,
    response_description="What `predict` returns for this image",
    responses={
        200: RESULT,
        400: REJECTED[400],
        404: {"model": Error, "description": "Unknown or expired job"},
        409: {"model": Error, "description": "The job is not finished"},
        413: REJECTED[413],
        500: {"model": Error, "description": "Inference failed"},
    },
)
async def result(job: str):
    """Download the result of a job. Works repeatedly until the job expires."""
    row = find(job)
    if row["finished"] is None:
        raise HTTPException(409, f"The job is {row['status']}", {"Retry-After": "5"})
    if row["status"] == "failed":
        raise HTTPException(row["error_status"], row["error"])
    extension = "jpg" if row["output"] == "image" else "json"
    return FileResponse(result_file(job), media_type=TYPES[row["output"]], filename=f"yolo-{job}.{extension}")


@internal.get("/queue")
async def queue():
    """KEDA runs a worker while this is above zero. Running jobs count, so none is cut off."""
    return {"pending": pending()}


@internal.post("/claim")
async def claim():
    """Hand the oldest queued job to a worker."""
    lost = db.execute(
        "SELECT id, attempts FROM jobs WHERE status = 'running' AND started < ?", (time.time() - LEASE_SECONDS,)
    ).fetchall()
    for row in lost:
        if row["attempts"] >= MAX_ATTEMPTS:
            fail(row["id"], 500, "The worker stopped repeatedly while it ran this job")
        else:
            db.execute("UPDATE jobs SET status = 'queued', started = NULL WHERE id = ?", (row["id"],))
    row = db.execute(
        "UPDATE jobs SET status = 'running', attempts = attempts + 1, started = ? "
        "WHERE seq = (SELECT min(seq) FROM jobs WHERE status = 'queued') RETURNING *",
        (time.time(),),
    ).fetchone()
    if row is None:
        return Response(status_code=204)
    return FileResponse(
        input_file(row["id"]),
        media_type="application/octet-stream",
        headers={
            "X-Job": row["id"],
            "X-Attempt": str(row["attempts"]),
            "X-Task": row["task"],
            "X-Conf": str(row["conf"]),
            "X-Output": row["output"],
        },
    )


@internal.post("/jobs/{job}", status_code=204)
async def complete(job: str, attempt: int, status: int, request: Request):
    """Store the result of a job, or why it failed."""
    body = await request.body()
    row = find(job)
    if row["status"] != "running" or row["attempts"] != attempt:
        raise HTTPException(409, "Another worker has this job")
    if status != 200:
        fail(job, status, body.decode())
        return
    result_file(job).write_bytes(body)
    db.execute("UPDATE jobs SET status = 'done', finished = ? WHERE id = ?", (time.time(), job))
    input_file(job).unlink(missing_ok=True)


app.include_router(api)
app.include_router(internal)
