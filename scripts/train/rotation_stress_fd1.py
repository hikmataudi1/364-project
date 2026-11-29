import argparse
import csv
import zlib
from collections import defaultdict

import numpy as np
import torch

from common import (
    ROOT,
    RUNS_DIR,
    RecordingStore,
    load_json,
    load_windows,
    normalize,
    predict_sequence,
    rotation_matrix,
    save_json,
)
from metrics import confusion_matrix, match_segments, per_class_scores, prf, segments
from models import build_gesture_model, gesture_label, gesture_options
from postprocess import gesture_events
from train_fd1 import CACHE_DIR, CLASS_NAMES, FULL_CHUNK, NORMALIZATION_PATH, SAMPLE_RATE, WINDOWS_PATH, recordings


OUTPUT_DIR = ROOT / "results"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Turn each recording by a fixed angle, as if the sensor sat differently on the wrist, "
            "and measure how much each model's scores drop."
        )
    )
    parser.add_argument("runs", nargs="+", help="Run names under results/runs")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 15, 30, 45, 90, 180])
    parser.add_argument("--repeats", type=int, default=1, help="Random axes tried per recording and angle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-name", default=None)
    return parser.parse_args()


def load_run(run):
    run_dir = RUNS_DIR / run
    config = load_json(run_dir / "config.json")
    model = build_gesture_model(config["model"], **gesture_options(config))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()

    stored = config.get("normalization")
    if stored:
        mean = np.asarray(stored["mean"], dtype=np.float32)
        std = np.asarray(stored["std"], dtype=np.float32)
    else:
        stats = load_json(NORMALIZATION_PATH)
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)

    return model, config, mean, std


def axis_for(seed, relative_file, angle, repeat):
    key = f"{seed}|{relative_file}|{angle:g}|{repeat}".encode()
    return np.random.default_rng(zlib.crc32(key)).normal(size=3)


def score(model, config, mean, std, files, store, angle, repeat, seed):
    min_length = round(config["min_event_seconds"] * SAMPLE_RATE)
    merge_gap = round(config["merge_gap_seconds"] * SAMPLE_RATE)
    confusion = np.zeros((3, 3), dtype=np.int64)
    bites = {"tp": 0, "fp": 0, "fn": 0}
    counts = defaultdict(lambda: [0, 0])

    for relative_file, (participant_id, _) in files:
        X, y = store.get(relative_file)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)

        if angle:
            R = rotation_matrix(axis_for(seed, relative_file, angle, repeat), angle).astype(np.float32)
            X = np.hstack([X[:, :3] @ R.T, X[:, 3:] @ R.T])

        logits = predict_sequence(
            model,
            normalize(X, mean, std),
            torch.device("cpu"),
            chunk=model.inference_chunk or FULL_CHUNK,
            context=model.context,
        )
        predicted = logits.argmax(dim=0).numpy().astype(np.uint8)
        confusion += confusion_matrix(y, predicted, 3)

        found = gesture_events(predicted, 1, min_length, merge_gap)
        actual = segments(y == 1)
        match = match_segments(found, actual)

        for key in bites:
            bites[key] += match[key]

        counts[participant_id][0] += len(actual)
        counts[participant_id][1] += len(found)

    per_class = per_class_scores(confusion, CLASS_NAMES)

    return {
        "eating_f1": per_class["eating"]["f1"],
        "drinking_f1": per_class["drinking"]["f1"],
        "bite_f1": prf(**bites)["f1"],
        "bite_count_mae": float(np.mean([abs(p - t) for t, p in counts.values()])),
    }


def main():
    args = parse_args()
    store = RecordingStore(CACHE_DIR)
    files = recordings(load_windows(WINDOWS_PATH, args.split))

    if not files:
        raise SystemExit(f"No {args.split} recordings found in {WINDOWS_PATH.relative_to(ROOT)}")

    rows = []

    for run in args.runs:
        model, config, mean, std = load_run(run)
        label = gesture_label(config)
        rotate = config.get("rotate_degrees", 0)

        for angle in args.angles:
            repeats = 1 if angle == 0 else args.repeats
            results = [
                score(model, config, mean, std, files, store, angle, repeat, args.seed)
                for repeat in range(repeats)
            ]
            row = {
                "run": run,
                "model": label,
                "trained_rotation_degrees": rotate,
                "angle_degrees": angle,
                **{key: float(np.mean([r[key] for r in results])) for key in results[0]},
            }
            rows.append(row)
            print(
                f"{run:<32} angle {angle:>5g}°  bite F1 {row['bite_f1']:.3f}  "
                f"eat F1 {row['eating_f1']:.3f}  drink F1 {row['drinking_f1']:.3f}  "
                f"bite MAE {row['bite_count_mae']:.1f}"
            )

    name = args.output_name or f"rotation_stress_{args.split}"
    csv_path = OUTPUT_DIR / f"{name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    save_json(
        OUTPUT_DIR / f"{name}.json",
        {
            "split": args.split,
            "recordings": len(files),
            "angles": args.angles,
            "repeats": args.repeats,
            "seed": args.seed,
            "method": "each recording turned by exactly the given angle around a random axis fixed per recording, angle and repeat; same rotation for accelerometer and gyroscope",
            "rows": rows,
        },
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None

    if plt is not None:
        figure_path = OUTPUT_DIR / "figures" / f"{name}.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)

        for run in args.runs:
            run_rows = [row for row in rows if row["run"] == run]
            ax.plot(
                [row["angle_degrees"] for row in run_rows],
                [row["bite_f1"] for row in run_rows],
                marker="o",
                label=run,
            )

        ax.set_xlabel("Sensor rotation (degrees)")
        ax.set_ylabel(f"Bite F1 ({args.split})")
        ax.set_ylim(0, 1)
        ax.set_xticks(args.angles)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("Bite detection when the sensor is worn at a different angle")
        fig.tight_layout()
        fig.savefig(figure_path)
        print(f"Saved: {figure_path.relative_to(ROOT)}")

    print(f"Saved: {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
