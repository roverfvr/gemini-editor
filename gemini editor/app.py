import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
WORK_DIR = BASE_DIR / "work"
STATIC_DIR = BASE_DIR / "static"
WORK_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Gemini Video Editor MVP")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

JOBS: dict[str, dict] = {}


class CutSegment(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    label: str = ""


class CaptionCue(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    text: str


class EditPlan(BaseModel):
    title: str
    cuts: list[CutSegment]
    captions: list[CaptionCue] = Field(default_factory=list)
    broll_prompts: list[str] = Field(default_factory=list)


def get_duration_seconds(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def sanitize_cuts(cuts: list[CutSegment], duration: float) -> list[CutSegment]:
    cleaned: list[CutSegment] = []
    for c in cuts:
        s = max(0.0, min(c.start, duration))
        e = max(0.0, min(c.end, duration))
        if e - s >= 0.15:
            cleaned.append(CutSegment(start=round(s, 3), end=round(e, 3), label=c.label))
    cleaned.sort(key=lambda x: x.start)
    if not cleaned:
        cleaned = [CutSegment(start=0.0, end=duration, label="Full clip")]
    return cleaned


def format_srt_time(sec: float) -> str:
    ms = int(round((sec - int(sec)) * 1000))
    total = int(sec)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_remapped_srt(plan: EditPlan, cuts: list[CutSegment], out_srt: Path) -> None:
    # Map original timeline captions onto the concatenated cut timeline
    cut_spans = []
    cursor = 0.0
    for c in cuts:
        cut_spans.append((c.start, c.end, cursor))
        cursor += c.end - c.start

    entries = []
    idx = 1
    for cap in plan.captions:
        for s, e, out_start in cut_spans:
            ov_s = max(cap.start, s)
            ov_e = min(cap.end, e)
            if ov_e > ov_s:
                rel_s = out_start + (ov_s - s)
                rel_e = out_start + (ov_e - s)
                entries.append(
                    f"{idx}\n{format_srt_time(rel_s)} --> {format_srt_time(rel_e)}\n{cap.text.strip()}\n"
                )
                idx += 1
    out_srt.write_text("\n".join(entries), encoding="utf-8")


def render_with_ffmpeg(
    src_video: Path,
    cuts: list[CutSegment],
    srt_path: Path | None,
    out_mp4: Path,
    aspect_mode: Literal["keep", "vertical_9_16"] = "keep",
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        segment_files = []

        for i, cut in enumerate(cuts):
            seg_path = tmp_dir / f"seg_{i:03d}.mp4"
            dur = cut.end - cut.start
            vf_parts = []
            if aspect_mode == "vertical_9_16":
                vf_parts.append("crop=ih*9/16:ih,scale=1080:1920")

            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                str(cut.start),
                "-t",
                str(dur),
                "-i",
                str(src_video),
            ]
            if vf_parts:
                cmd += ["-vf", ",".join(vf_parts)]
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                str(seg_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            segment_files.append(seg_path)

        concat_list = tmp_dir / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in segment_files),
            encoding="utf-8",
        )

        merged = tmp_dir / "merged.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                str(merged),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if srt_path and srt_path.exists() and srt_path.stat().st_size > 0:
            # Escape Windows/POSIX path quirks for subtitles filter
            escaped_srt = re.sub(r"([:\\'])", r"\\\1", str(srt_path.resolve()))
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(merged),
                    "-vf",
                    f"subtitles='{escaped_srt}':force_style='FontSize=20,Outline=2'",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-c:a",
                    "copy",
                    str(out_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            shutil.copyfile(merged, out_mp4)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/plan")
async def create_plan(
    api_key: str = Form(""),
    prompt: str = Form(...),
    model: str = Form("gemini-helium"),
    video: UploadFile = File(...),
):
    key = api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="Provide a Gemini API key or set GEMINI_API_KEY.")

    job_id = str(uuid.uuid4())
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(video.filename or "input.mp4").suffix or ".mp4"
    src_path = job_dir / f"source{ext}"
    with src_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    duration = get_duration_seconds(src_path)
    client = genai.Client(api_key=key)

    uploaded = client.files.upload(file=str(src_path))
    while uploaded.state == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)

    if uploaded.state != "ACTIVE":
        raise HTTPException(status_code=500, detail=f"File processing failed: {uploaded.state}")

    system_instruction = (
        "You are a precision video editor. Analyze the uploaded video (duration "
        f"{duration:.2f}s) and return a JSON edit plan matching the schema. "
        "Keep only segments that fulfill the user's request, remove dead air, and "
        "provide accurate start/end timestamps in seconds."
    )

    response = client.models.generate_content(
        model=model,
        contents=[uploaded, prompt],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=EditPlan,
            temperature=0.2,
        ),
    )

    try:
        raw_plan = EditPlan.model_validate(json.loads(response.text))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Invalid edit plan JSON: {exc}")

    cuts = sanitize_cuts(raw_plan.cuts, duration)
    plan = EditPlan(
        title=raw_plan.title,
        cuts=cuts,
        captions=raw_plan.captions,
        broll_prompts=raw_plan.broll_prompts,
    )

    JOBS[job_id] = {
        "src_path": src_path,
        "duration": duration,
        "plan": plan.model_dump(),
        "output_path": None,
    }
    return {"job_id": job_id, "duration": duration, "plan": plan.model_dump()}


@app.post("/api/render/{job_id}")
async def render_job(
    job_id: str,
    plan_json: str = Form(...),
    burn_captions: bool = Form(True),
    aspect_mode: Literal["keep", "vertical_9_16"] = Form("keep"),
):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    plan = EditPlan.model_validate(json.loads(plan_json))
    cuts = sanitize_cuts(plan.cuts, job["duration"])

    job_dir = job["src_path"].parent
    srt_path = job_dir / "captions.srt"
    if burn_captions and plan.captions:
        build_remapped_srt(plan, cuts, srt_path)
    else:
        srt_path = None

    out_mp4 = job_dir / "output.mp4"
    render_with_ffmpeg(job["src_path"], cuts, srt_path, out_mp4, aspect_mode=aspect_mode)
    job["output_path"] = str(out_mp4)
    job["plan"] = plan.model_dump()

    return {"download_url": f"/api/download/{job_id}", "cuts": [c.model_dump() for c in cuts]}


@app.get("/api/download/{job_id}")
def download_job(job_id: str):
    job = JOBS.get(job_id)
    if not job or not job["output_path"]:
        raise HTTPException(status_code=404, detail="Rendered video not found.")
    return FileResponse(job["output_path"], media_type="video/mp4", filename=f"edited_{job_id[:8]}.mp4")
