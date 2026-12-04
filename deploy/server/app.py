import json
import os
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "scripts" / "live"))

import torch

from common import load_json
from convert import StreamConverter, load_profiles
from models import build_gesture_model, gesture_options
from postprocess import eating_speed
from run_live import GestureTracker, MealTracker, meal_summary, parse_payload, replay_source
from ui_server import build_snapshot

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))

RUNS_DIR = ROOT / "results" / "runs"
DEFAULT_GESTURE_RUN = "fd1_cnn_causal_la1_rot180"
DEFAULT_MEAL_RUN = "clemson_cnn_pw_none"
IDLE_LIMIT_SECONDS = 3 * 3600
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "40"))
STEP_SECONDS = 2.0

PROFILES = load_profiles()


def bite_f1(metrics):
    for split in ("test", "validation"):
        value = ((metrics.get(split) or {}).get("events") or {}).get("eating", {}).get("f1")
        if value is not None:
            return {"split": split, "f1": round(value, 3)}
    return None


def available_runs():
    checkpoints = json.loads((ROOT / "results" / "final_model_checkpoints.json").read_text("utf-8-sig"))["models"]
    gesture, meal = [], []

    for item in checkpoints:
        run = item["run"]
        run_dir = RUNS_DIR / run
        if not (run_dir / "best.pt").exists():
            continue
        config = load_json(run_dir / "config.json")
        metrics_path = run_dir / "metrics.json"
        metrics = load_json(metrics_path) if metrics_path.exists() else {}
        entry = {"run": run, "model": config.get("model", "episode_cnn")}

        if run.startswith("clemson"):
            meal.append(entry)
            continue

        lookahead = build_gesture_model(config["model"], **gesture_options(config)).lookahead / 16
        entry.update(
            {
                "causal": bool(config.get("causal")),
                "lookahead_seconds": round(lookahead, 2),
                "rotation_augmented": bool(config.get("rotate_degrees")),
                "bite_f1": bite_f1(metrics),
            }
        )
        gesture.append(entry)

    gesture.sort(key=lambda item: item["run"] != DEFAULT_GESTURE_RUN)
    return gesture, meal


GESTURE_RUNS, MEAL_RUNS = available_runs()
GESTURE_NAMES = {item["run"] for item in GESTURE_RUNS}
MEAL_NAMES = {item["run"] for item in MEAL_RUNS}


class Session:
    def __init__(self, session_id, gesture_run, meal_run, profile, axes, sensor_source="phone"):
        self.id = session_id
        self.lock = threading.Lock()
        self.created = time.time()
        self.touched = time.time()
        self.gesture_run = gesture_run
        self.meal_run = meal_run
        self.profile = profile
        self.axes = axes
        self.sensor_source = sensor_source
        if sensor_source == "watch" and profile != "sensor_logger":
            raise ValueError("Apple Watch requires the sensor_logger profile and Standardise Units & Frames on.")

        source = PROFILES["sources"][profile]
        self.gestures = GestureTracker(gesture_run)
        self.gesture_converter = StreamConverter(source, PROFILES["targets"]["fd1"], axes)
        self.meals = MealTracker(meal_run) if meal_run else None
        self.meal_converter = (
            StreamConverter(source, PROFILES["targets"]["clemson"], axes) if self.meals else None
        )

        self.parse_state = {}
        self.pending = np.zeros((0, 6), dtype=np.float32)
        self.step = round(STEP_SECONDS * self.gestures.rate)
        self.stream_end = 0.0
        self.counts = {"bite": 0, "sip": 0}
        self.meal_events = []
        self.meals_found = []
        self.rate_window = []
        self.messages = 0
        self.test_messages = 0
        self.last_message = None
        self.finished = False
        self.replaying = False
        self.error = None

    def info(self):
        return {
            "source": f"{self.sensor_source} replay" if self.replaying else f"{self.sensor_source} push",
            "sensor_source": self.sensor_source,
            "gesture_model": self.gesture_run,
            "meal_model": self.meal_run,
            "lookahead": self.gestures.lookahead / self.gestures.rate,
            "profile": self.profile,
            "axes": self.axes,
        }

    def push(self, data):
        with self.lock:
            self.touched = time.time()
            self.last_message = time.time()
            self.messages += 1
            if self.finished:
                return
            try:
                parsed = parse_payload(data, self.parse_state, self.sensor_source)
            except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as error:
                self.error = str(error)
                raise
            if parsed is None:
                self.test_messages += 1
                return
            self.error = None
            self._feed(*parsed)

    def feed(self, times, acc, gyro, gravity):
        with self.lock:
            self.touched = time.time()
            self._feed(times, acc, gyro, gravity)

    def _feed(self, times, acc, gyro, gravity):
        if not len(times):
            return
        self.stream_end = float(times[-1])
        converted = self.gesture_converter.push(times, acc, gyro, gravity)
        self.pending = np.vstack([self.pending, converted])
        self.rate_window.append((self.stream_end, len(times), len(converted)))
        self.rate_window = [item for item in self.rate_window if item[0] >= self.stream_end - 5]

        if len(self.pending) >= self.step:
            for event in self.gestures.update(self.pending):
                self.counts[event["type"]] += 1
            self.pending = self.pending[:0]

        if self.meals is not None and self.meal_converter is not None:
            for change in self.meals.update(self.meal_converter.push(times, acc, gyro, gravity)):
                if change["type"] == "meal started":
                    text = "meal started"
                else:
                    text = f"meal ended: {meal_summary(self.gestures.events, change['start'], change['time'])}"
                    self.meals_found.append({"start": change["start"], "end": change["time"]})
                self.meal_events.append({"type": "meal", "start": change["time"], "end": change["time"], "text": text})

    def finish(self):
        with self.lock:
            if not self.finished:
                if self.stream_end:
                    for event in self.gestures.update(self.pending, final=True):
                        self.counts[event["type"]] += 1
                    self.pending = self.pending[:0]
                self.finished = True
            self.touched = time.time()

    def snapshot(self, full=False):
        with self.lock:
            window = self.rate_window
            span = (window[-1][0] - window[0][0]) if len(window) > 1 else 0
            rates = None
            if span > 0:
                rates = {
                    "phone": sum(item[1] for item in window[1:]) / span,
                    "model": sum(item[2] for item in window[1:]) / span,
                }
            bites = [
                (round(e["start"] * 16), round(e["end"] * 16))
                for e in self.gestures.events
                if e["type"] == "bite"
            ]
            snapshot = build_snapshot(
                self.stream_end, self.gestures, self.meals, dict(self.counts), eating_speed(bites, 16), rates
            )
            snapshot["events"] = sorted(
                snapshot["events"] + self.meal_events[-10:], key=lambda e: e["start"]
            )[-40:]
            snapshot["info"] = self.info()
            snapshot["finished"] = self.finished
            snapshot["connection"] = {
                "messages": self.messages,
                "test_messages": self.test_messages,
                "seconds_since_message": None
                if self.last_message is None
                else round(time.time() - self.last_message, 1),
                "sensors": sorted(self.parse_state.get("names", [])),
                "replaying": self.replaying,
                "error": self.error,
            }
            if full:
                snapshot["all_events"] = list(self.gestures.events)
                snapshot["meals_found"] = list(self.meals_found)
                snapshot["meal_events"] = list(self.meal_events)
            return snapshot


SESSIONS = {}
SESSIONS_LOCK = threading.Lock()


def cleanup():
    now = time.time()
    with SESSIONS_LOCK:
        for key in [key for key, s in SESSIONS.items() if now - s.touched > IDLE_LIMIT_SECONDS]:
            del SESSIONS[key]


def get_session(session_id):
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(404, "Unknown or expired session")
    return session


app = FastAPI(title="Bite Monitor API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class SessionRequest(BaseModel):
    gesture_run: str = DEFAULT_GESTURE_RUN
    meal_run: str | None = DEFAULT_MEAL_RUN
    profile: str = "sensor_logger"
    axes: str = "x,y,z"
    sensor_source: Literal["phone", "watch"] = "phone"


@app.get("/")
def root():
    return {"service": "bite-monitor", "sessions": len(SESSIONS)}


@app.get("/models")
def models():
    return {
        "gesture": GESTURE_RUNS,
        "meal": MEAL_RUNS,
        "profiles": sorted(PROFILES["sources"]),
        "default_gesture": DEFAULT_GESTURE_RUN,
        "default_meal": DEFAULT_MEAL_RUN,
        "sensor_sources": ["phone", "watch"],
    }


@app.post("/sessions")
def create_session(body: SessionRequest, request: Request):
    cleanup()
    if body.gesture_run not in GESTURE_NAMES:
        raise HTTPException(400, f"Unknown gesture model {body.gesture_run}")
    if body.meal_run and body.meal_run not in MEAL_NAMES:
        raise HTTPException(400, f"Unknown meal model {body.meal_run}")
    if body.profile not in PROFILES["sources"]:
        raise HTTPException(400, f"Unknown profile {body.profile}")
    if len(SESSIONS) >= MAX_SESSIONS:
        raise HTTPException(503, "Too many live sessions, try again later")

    session_id = secrets.token_urlsafe(9)
    try:
        session = Session(session_id, body.gesture_run, body.meal_run or None, body.profile, body.axes,
                          body.sensor_source)
    except ValueError as error:
        raise HTTPException(400, str(error))

    with SESSIONS_LOCK:
        SESSIONS[session_id] = session

    base = os.environ.get("PUBLIC_URL") or str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base.startswith("http://"):
        base = "https://" + base[len("http://"):]
    return {"id": session_id, "push_url": f"{base}/push/{session_id}", "info": session.info()}


@app.post("/push/{session_id}")
async def push(session_id: str, request: Request):
    session = get_session(session_id)
    try:
        data = json.loads(await request.body())
    except ValueError:
        raise HTTPException(400, "Body is not JSON")
    try:
        session.push(data)
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError) as error:
        raise HTTPException(400, f"Could not read message: {error}")
    return {"ok": True}


@app.get("/push/{session_id}")
def push_check(session_id: str):
    get_session(session_id)
    return {"ok": True, "message": "Connected to the bite monitor session."}


@app.get("/sessions/{session_id}/state")
def state(session_id: str, full: bool = False):
    return get_session(session_id).snapshot(full=full)


@app.post("/sessions/{session_id}/stop")
def stop(session_id: str):
    session = get_session(session_id)
    session.finish()
    return session.snapshot(full=True)


def run_replay(session, path, speed):
    try:
        for times, acc, gyro, gravity in replay_source(path, speed, session.sensor_source):
            if session.finished:
                break
            session.feed(times, acc, gyro, gravity)
    except (SystemExit, Exception) as error:
        session.error = str(error)
    finally:
        session.finish()
        session.replaying = False
        os.unlink(path)


@app.post("/sessions/{session_id}/replay")
async def replay(session_id: str, file: UploadFile = File(...), speed: float = 1.0):
    session = get_session(session_id)
    if session.messages or session.replaying or session.finished or session.stream_end:
        raise HTTPException(409, "Session already has data")
    suffix = Path(file.filename or "recording.csv").suffix or ".csv"
    content = await file.read()
    if len(content) > 60 * 1024 * 1024:
        raise HTTPException(413, "File too large")
    handle, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(handle, "wb") as out:
        out.write(content)
    session.replaying = True
    threading.Thread(target=run_replay, args=(session, path, max(speed, 0)), daemon=True).start()
    return {"ok": True}
