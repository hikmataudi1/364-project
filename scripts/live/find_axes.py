import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from common import ROOT, RUNS_DIR, load_json, normalize, predict_sequence
from convert import StreamConverter, load_profiles, parse_axes
from models import build_gesture_model, gesture_options
from postprocess import gesture_events
from run_live import replay_source, run_normalization


RATE = 16


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Try every way the phone's axes can map onto the training sensor's and rank them, "
            "by known bite/sip counts when given, otherwise by how close the data looks to KU Leuven."
        )
    )
    parser.add_argument("--gesture-run", required=True)
    parser.add_argument("--recording", required=True, help="Saved session (.jsonl), Sensor Logger export or replay CSV")
    parser.add_argument("--profile", default="sensor_logger")
    parser.add_argument("--start", type=float, default=0.0, help="Only score from this many seconds in")
    parser.add_argument("--end", type=float, default=None, help="Only score up to this many seconds in")
    parser.add_argument("--true-bites", type=int, default=None)
    parser.add_argument("--true-sips", type=int, default=None)
    parser.add_argument("--top", type=int, default=8)
    return parser.parse_args()


def proper_axis_maps():
    maps = []

    for order in itertools.permutations("xyz"):
        for signs in itertools.product(("", "-"), repeat=3):
            spec = ",".join(sign + axis for sign, axis in zip(signs, order))
            if np.linalg.det(parse_axes(spec)) > 0:
                maps.append(spec)

    return maps


def load_recording(path):
    chunks = list(replay_source(path, 0))
    times = np.concatenate([chunk[0] for chunk in chunks])
    acc = np.vstack([chunk[1] for chunk in chunks])
    gyro = np.vstack([chunk[2] for chunk in chunks])
    gravity = None if chunks[0][3] is None else np.vstack([chunk[3] for chunk in chunks])
    return times, acc, gyro, gravity


def main():
    args = parse_args()
    run_dir = RUNS_DIR / args.gesture_run
    config = load_json(run_dir / "config.json")

    model = build_gesture_model(config["model"], **gesture_options(config))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()

    mean, std = run_normalization(config, ROOT / "config" / "fd1_normalization.json")
    min_length = round(config["min_event_seconds"] * RATE)
    merge_gap = round(config["merge_gap_seconds"] * RATE)

    profiles = load_profiles()
    source = profiles["sources"][args.profile]
    target = profiles["targets"]["fd1"]
    times, acc, gyro, gravity = load_recording(args.recording)

    first = round(args.start * RATE)
    last = None if args.end is None else round(args.end * RATE)
    have_counts = args.true_bites is not None or args.true_sips is not None
    rows = []

    for spec in proper_axis_maps():
        X = StreamConverter(source, target, spec).push(times, acc, gyro, gravity)
        segment = X[first:last]

        distance = float(
            np.sum(((segment.mean(axis=0) - mean) / std) ** 2)
            + np.sum(np.log(segment.std(axis=0) / std) ** 2)
        )

        logits = predict_sequence(
            model,
            normalize(X, mean, std),
            torch.device("cpu"),
            chunk=model.inference_chunk or RATE * 60 * 15,
            context=model.context,
        )
        labels = logits.argmax(dim=0).numpy().astype(np.uint8)[first:last]
        eating_score = float(torch.softmax(logits, dim=0)[1, first:last].mean())
        bites = len(gesture_events(labels, 1, min_length, merge_gap))
        sips = len(gesture_events(labels, 2, min_length, merge_gap))

        count_error = None
        if have_counts:
            count_error = abs(bites - (args.true_bites or 0)) * (args.true_bites is not None) + abs(
                sips - (args.true_sips or 0)
            ) * (args.true_sips is not None)

        rows.append(
            {
                "axes": spec,
                "distance": distance,
                "bites": bites,
                "sips": sips,
                "eating_score": eating_score,
                "count_error": count_error,
            }
        )

    rows.sort(key=lambda row: (row["count_error"], row["distance"]) if have_counts else row["distance"])
    minutes = len(labels) / RATE / 60

    print(f"Recording {Path(args.recording).name}, scored {minutes:.1f} min, model {args.gesture_run}")
    print("Ranked by " + ("count error, then " if have_counts else "") + "distance from KU Leuven statistics (lower = more alike)")
    print(f"{'axes':<10} {'distance':>8} {'bites':>6} {'sips':>5} {'bites/min':>9} {'eat score':>9}" + (" count err" if have_counts else ""))

    identity = next(row for row in rows if row["axes"] == "x,y,z")
    shown = rows[: args.top] + ([identity] if identity not in rows[: args.top] else [])

    for row in shown:
        line = (
            f"{row['axes']:<10} {row['distance']:>8.2f} {row['bites']:>6} {row['sips']:>5} "
            f"{row['bites'] / minutes:>9.1f} {row['eating_score']:>9.3f}"
        )
        if have_counts:
            line += f" {row['count_error']:>9}"
        if row["axes"] == "x,y,z":
            line += "   <- as recorded"
        print(line)

    print()
    print(f"Use the best with: run_live.py --axes {rows[0]['axes']}")


if __name__ == "__main__":
    main()
