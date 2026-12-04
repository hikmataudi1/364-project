import csv
import io
import json
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/live"), str(ROOT / "scripts/train")]

from convert import StreamConverter, load_profiles, read_any_recording
from run_live import parse_payload, replay_source


def wrist(stamp=1_790_000_000_000_000_000):
    return {"name": "wrist motion", "time": stamp, "values": {
        "accelerationX": 1, "accelerationY": 2, "accelerationZ": 3,
        "rotationRateX": .1, "rotationRateY": .2, "rotationRateZ": .3,
        "gravityX": 0, "gravityY": 0, "gravityZ": 9.80665,
    }}


def phone(stamp=1_790_000_000_000_000_000):
    return [{"name": name, "time": stamp + i, "values": dict(zip("xyz", vector))}
            for i, (name, vector) in enumerate([
                ("gyroscope", [9, 8, 7]), ("gravity", [0, 0, 9.80665]),
                ("accelerometer", [99, 98, 97]),
            ])]


def watch_csv():
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=["time", "seconds_elapsed", *wrist()["values"]])
    writer.writeheader()
    for i in range(350):
        writer.writerow({"time": wrist()["time"] + i * 10_000_000,
                         "seconds_elapsed": i / 100, **wrist()["values"]})
    return stream.getvalue()


class WatchParserTests(unittest.TestCase):
    def test_watch_ignores_phone_and_keeps_vectors_together(self):
        parsed = parse_payload({"payload": phone() + [wrist()]}, {}, "watch")
        assert parsed is not None, "Expected usable sensor samples"
        np.testing.assert_array_equal(parsed[1], [[1, 2, 3]])
        np.testing.assert_array_equal(parsed[2], [[.1, .2, .3]])
        np.testing.assert_array_equal(parsed[3], [[0, 0, 9.80665]])

    def test_phone_mode_preserves_previous_input(self):
        parsed = parse_payload({"payload": phone() + [wrist()]}, {})
        assert parsed is not None, "Expected usable sensor samples"
        np.testing.assert_array_equal(parsed[1], [[99, 98, 97]])

    def test_phone_cannot_start_watch_session(self):
        self.assertIsNone(parse_payload({"payload": phone()}, {}, "watch"))

    def test_timestamp_precision_sorting_and_duplicates(self):
        stamp = wrist()["time"]
        state = {}
        parsed = parse_payload([wrist(stamp + 10_000_001), wrist(stamp), wrist(stamp)], state, "watch")
        assert parsed is not None, "Expected usable sensor samples"
        np.testing.assert_array_equal(parsed[0], [0, .010000001])
        self.assertIsNone(parse_payload([wrist(stamp)], state, "watch"))
        parsed = parse_payload([wrist(stamp + 20_000_002)], state, "watch")
        assert parsed is not None, "Expected usable sensor samples"
        self.assertAlmostEqual(parsed[0][0], .020000002)

    def test_rejected_batch_does_not_advance_timestamp(self):
        row = wrist(wrist()["time"] + 1)
        row["values"]["accelerationX"] = float("nan")
        state = {}
        with self.assertRaises(ValueError):
            parse_payload([wrist(), row], state, "watch")
        self.assertNotIn("watch_last_time_ns", state)
        self.assertIsNotNone(parse_payload([wrist()], state, "watch"))

    def test_missing_and_unstandardized_vectors_rejected(self):
        row = wrist()
        del row["values"]["rotationRateZ"]
        with self.assertRaises(ValueError):
            parse_payload([row], {}, "watch")
        row = wrist()
        row["values"]["gravityZ"] = 1
        with self.assertRaisesRegex(ValueError, "Standardise"):
            parse_payload([row], {}, "watch")

    def test_unit_conversion_is_applied_once(self):
        parsed = parse_payload([wrist(), wrist(wrist()["time"] + 100_000_000)], {}, "watch")
        assert parsed is not None, "Expected usable sensor samples"
        profiles = load_profiles()
        converted = StreamConverter(profiles["sources"]["sensor_logger"], profiles["targets"]["fd1"]).push(*parsed)
        np.testing.assert_allclose(converted[0, :3], [1, 2, 12.80665], rtol=1e-6)
        np.testing.assert_allclose(converted[0, 3:], np.array([.1, .2, .3]) * 180 / np.pi, rtol=1e-6)

    def test_csv_zip_and_folder_watch_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "WristMotion.csv"
            path.write_text(watch_csv(), encoding="utf-8-sig")
            for target in (path, folder):
                parsed = read_any_recording(target, "watch")
                self.assertEqual(len(parsed[0]), 350)
                np.testing.assert_array_equal(parsed[1][0], [1, 2, 3])
            with self.assertRaisesRegex(ValueError, "Select Apple Watch"):
                read_any_recording(path)
            archive = folder / "combined.zip"
            with zipfile.ZipFile(archive, "w") as out:
                out.writestr("nested/WristMotion.csv", watch_csv())
                out.writestr("Accelerometer.csv", "deliberately not watch data")
            self.assertEqual(len(read_any_recording(archive, "watch")[0]), 350)

    def test_watch_jsonl_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "watch.jsonl"
            path.write_text(json.dumps({"payload": phone() + [wrist(), wrist(wrist()["time"] + 100_000_000)]}) + "\n")
            chunks = list(replay_source(path, 0, "watch"))
            np.testing.assert_array_equal(chunks[0][1], [[1, 2, 3], [1, 2, 3]])


class WatchApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from deploy.server import app as server
        cls.server = server
        cls.client = TestClient(server.app)

    def setUp(self):
        self.server.SESSIONS.clear()

    def create(self):
        response = self.client.post("/sessions", json={"sensor_source": "watch", "meal_run": None})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["id"]

    def test_mixed_http_messages_reach_model_as_watch_only(self):
        sid = self.create()
        url = "/push/" + sid
        self.assertEqual(self.client.post(url, json={"payload": phone()}).status_code, 200)
        self.assertEqual(self.client.get(f"/sessions/{sid}/state").json()["time"], 0)
        payload = phone() + [wrist(wrist()["time"] + i * 10_000_000) for i in range(350)]
        self.assertEqual(self.client.post(url, json={"payload": payload}).status_code, 200)
        snapshot = self.client.post(f"/sessions/{sid}/stop").json()
        self.assertEqual(snapshot["info"]["sensor_source"], "watch")
        self.assertGreater(len(snapshot["signals"]["acc"]), 40)
        np.testing.assert_allclose(snapshot["signals"]["acc"][0], [1, 2, 12.81], atol=.01)
        self.assertTrue(np.isfinite(snapshot["model"]["drinking"]).all())

    def test_bad_watch_units_are_actionable_and_recoverable(self):
        sid = self.create()
        row = wrist()
        row["values"]["gravityZ"] = 1
        self.assertEqual(self.client.post("/push/" + sid, json=[row]).status_code, 400)
        self.assertIn("Standardise", self.client.get(f"/sessions/{sid}/state").json()["connection"]["error"])
        self.assertEqual(self.client.post("/push/" + sid, json=[wrist()]).status_code, 200)
        self.assertIsNone(self.client.get(f"/sessions/{sid}/state").json()["connection"]["error"])

    def test_watch_csv_upload_runs_to_completion(self):
        sid = self.create()
        response = self.client.post(f"/sessions/{sid}/replay?speed=0",
                                    files={"file": ("WristMotion.csv", watch_csv(), "text/csv")})
        self.assertEqual(response.status_code, 200, response.text)
        deadline = time.monotonic() + 10
        while self.server.SESSIONS[sid].replaying and time.monotonic() < deadline:
            time.sleep(.01)
        snapshot = self.client.get(f"/sessions/{sid}/state").json()
        self.assertTrue(snapshot["finished"])
        self.assertIsNone(snapshot["connection"]["error"])
        self.assertGreater(len(snapshot["signals"]["acc"]), 40)

    def test_watch_profile_and_source_validation(self):
        response = self.client.post("/sessions", json={"sensor_source": "watch", "profile": "iphone_user"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.post("/sessions", json={"sensor_source": "invalid"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
