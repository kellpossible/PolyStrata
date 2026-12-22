"""serve/test_thermal.py - the thermal control loop (serve/thermal.py): its settings, sensor choice and pause share,
several sensors at once, and periods on a real child process stopped and let go. Linux; no GPU or engine:

    python -m unittest serve.test_thermal
"""
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from serve import thermal


def state_of(pid: int) -> str:
    """A process's state letter from /proc (T: stopped)."""
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]


def fake_hwmon(root: Path, devices: dict) -> None:
    """devices: {name: {temp index: (label or None, millidegrees)}}, as hwmon0, hwmon1, ..."""
    for i, (name, temps) in enumerate(devices.items()):
        d = root / f"hwmon{i}"
        d.mkdir()
        (d / "name").write_text(name + "\n")
        for n, (label, milli) in temps.items():
            (d / f"temp{n}_input").write_text(f"{milli}\n")
            if label is not None:
                (d / f"temp{n}_label").write_text(label + "\n")


class Settings(unittest.TestCase):
    def test_off_unless_asked(self):
        self.assertIsNone(thermal.settings_of({}))
        self.assertIsNone(thermal.settings_of({"thermal": False}))

    def test_the_ssd_alone_by_default(self):
        s = thermal.settings_of({"thermal": {"start_c": 60, "max_c": 65}})
        self.assertEqual(s["sensors"], [{"sensor": "nvme", "label": "Composite", "role": "ssd", "start_c": 60.0, "max_c": 65.0}])
        self.assertEqual(thermal.settings_of({"thermal": {}})["sensors"][0]["max_c"], 68.0)

    def test_several_sensors(self):
        s = thermal.settings_of({"thermal": {"max_pause": 2, "sensors": [
            {"sensor": "nvme", "start_c": 60, "max_c": 65}, {"sensor": "k10temp", "start_c": 90, "max_c": 95},
            {"sensor": "gpu", "start_c": 82, "max_c": 87}]}})
        self.assertEqual([(x["role"], x["label"]) for x in s["sensors"]], [("ssd", "Composite"), ("cpu", "Tctl"), ("gpu", "")])
        self.assertEqual(s["max_pause"], 0.95)

    def test_max_must_be_above_start(self):
        with self.assertRaises(ValueError):
            thermal.settings_of({"thermal": {"sensors": [{"sensor": "k10temp", "start_c": 95, "max_c": 90}]}})


class FindSensor(unittest.TestCase):
    def test_by_name_and_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_hwmon(root, {"k10temp": {1: ("Tctl", 80000)},
                              "nvme": {1: ("Composite", 51850), 2: ("Sensor 1", 63850)}})
            self.assertEqual(thermal.find_sensor("nvme", "Composite", root), root / "hwmon1/temp1_input")
            self.assertEqual(thermal.find_sensor("nvme", "Sensor 1", root), root / "hwmon1/temp2_input")
            self.assertEqual(thermal.find_sensor("nvme", "nothing", root), root / "hwmon1/temp1_input")
            self.assertEqual(thermal.find_sensor("k10temp", "Tctl", root), root / "hwmon0/temp1_input")
            self.assertIsNone(thermal.find_sensor("acpitz", "x", root))


class Share(unittest.TestCase):
    def test_curve(self):
        self.assertEqual(thermal.pause_share(55, 60, 68, 0.8), 0.0)
        self.assertEqual(thermal.pause_share(60, 60, 68, 0.8), 0.0)
        self.assertAlmostEqual(thermal.pause_share(64, 60, 68, 0.8), 0.4)
        self.assertAlmostEqual(thermal.pause_share(68, 60, 68, 0.8), 0.8)
        self.assertAlmostEqual(thermal.pause_share(75, 60, 68, 0.8), 0.8)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux: SIGSTOP and /proc")
class Periods(unittest.TestCase):
    def setUp(self):
        self.proc = subprocess.Popen([sys.executable, "-c", "import time\nwhile True: time.sleep(0.01)"])
        self.tmp = tempfile.TemporaryDirectory()
        self.svc = types.SimpleNamespace(engine=types.SimpleNamespace(proc=self.proc))
        self.lines = []

    def tearDown(self):
        self.proc.kill()
        self.proc.wait()
        self.tmp.cleanup()

    def sensor(self, role: str, milli: int, start: float, top: float) -> thermal.Sensor:
        path = Path(self.tmp.name) / f"{role}_input"
        path.write_text(f"{milli}\n")
        return thermal.Sensor({"role": role, "start_c": start, "max_c": top}, path=path)

    def governor(self, *sensors, smooth_s: float = 0.0) -> thermal.Governor:
        s = {**thermal.DEFAULTS, "period_s": 0.5, "smooth_s": smooth_s}
        return thermal.Governor(self.svc, s, list(sensors), log=self.lines.append)

    def test_cool_leaves_the_engine_alone(self):
        self.assertEqual(self.governor(self.sensor("ssd", 55000, 60, 68)).step(), 0.0)
        self.assertEqual(self.lines, [])

    def test_hot_stops_then_lets_go(self):
        gov = self.governor(self.sensor("ssd", 64000, 60, 68))      # share 0.4: stopped 0.2 s of the 0.5 s period
        seen = []
        watcher = threading.Thread(target=lambda: [seen.append(state_of(self.proc.pid)) or time.sleep(0.02) for _ in range(15)])
        watcher.start()
        paused = gov.step()
        watcher.join()
        self.assertAlmostEqual(paused, 0.2)
        self.assertIn("T", seen)                        # stopped during the period
        self.assertNotEqual(state_of(self.proc.pid), "T")   # and going again after it
        self.assertEqual(gov.stopped, set())
        self.assertIn("40%", self.lines[0])
        self.assertIn("for the SSD", self.lines[0])

    def test_the_sensor_asking_most_decides(self):
        gov = self.governor(self.sensor("ssd", 61000, 60, 68), self.sensor("cpu", 94000, 90, 95))   # SSD 0.1, CPU 0.64
        self.assertAlmostEqual(gov.step(), 0.32)
        st = gov.status()
        self.assertEqual((st["pause"], st["by"]), (64, "CPU"))
        self.assertEqual((st["sensors"]["ssd"]["pause"], st["sensors"]["cpu"]["temp"]), (10, 94.0))

    def test_the_gpu_through_its_reader(self):
        gpu = types.SimpleNamespace(read=lambda: {"temp": 86})
        x = thermal.Sensor({"role": "gpu", "start_c": 82, "max_c": 87}, gpu=gpu)
        gov = self.governor(x)
        gov.step()
        self.assertEqual((gov.status()["by"], gov.status()["sensors"]["gpu"]["pause"]), ("GPU", 64))
        unreadable = thermal.Sensor({"role": "gpu", "start_c": 82, "max_c": 87}, gpu=types.SimpleNamespace(read=lambda: {}))
        self.assertIsNone(unreadable.read())

    def test_the_share_follows_gradually(self):
        sensor = self.sensor("ssd", 68000, 60, 68)        # asks for 0.8 at once
        gov = self.governor(sensor, smooth_s=1.0)
        shares = []
        for _ in range(4):
            gov.step()
            shares.append(gov.share)
        self.assertTrue(0 < shares[0] < 0.4)                # 0.8 * (1 - e^-0.5) = 0.31 after one period
        self.assertTrue(all(a < b for a, b in zip(shares, shares[1:])))
        self.assertLess(shares[-1], 0.8)
        sensor.path.write_text("55000\n")                   # cool again: the share falls away to 0
        for _ in range(12):
            gov.step()
        self.assertEqual(gov.share, 0.0)
        self.assertIn("runs freely again", self.lines[-1])

    def test_resume_all_after_an_error(self):
        gov = self.governor(self.sensor("ssd", 68000, 60, 68))
        gov._signal([self.proc.pid], signal.SIGSTOP)
        gov.stopped.add(self.proc.pid)
        time.sleep(0.05)
        self.assertEqual(state_of(self.proc.pid), "T")
        gov.resume_all()
        time.sleep(0.05)
        self.assertNotEqual(state_of(self.proc.pid), "T")

    def test_replica_group_and_ended_engine(self):
        ended = types.SimpleNamespace(proc=types.SimpleNamespace(poll=lambda: 0, pid=1))
        group = types.SimpleNamespace(engines=[types.SimpleNamespace(proc=self.proc), ended, types.SimpleNamespace(proc=None)])
        self.assertEqual(thermal.engine_pids(group), [self.proc.pid])


class SpeedWindow(unittest.TestCase):
    """The Monitor's live tok/s averages over three control periods while the engine is paused part of the time."""

    def test_window(self):
        from serve.server import RATE_WINDOW_S, Service
        gov = types.SimpleNamespace(share=0.0, s={"period_s": 2.0})
        svc = types.SimpleNamespace(thermal=gov)
        self.assertEqual(Service._rate_window(svc), RATE_WINDOW_S)
        gov.share = 0.5
        self.assertEqual(Service._rate_window(svc), 6.0)
        self.assertEqual(Service._rate_window(types.SimpleNamespace(thermal=None)), RATE_WINDOW_S)

    def test_rate_counts_the_pauses(self):
        from serve.server import Service
        now = time.time()
        # 60 tokens over the last 6 s, written in bursts with pauses between: 10 tok/s in effect
        rate = [(now - 6 + i * 0.5, i * 5) for i in range(13)]
        st = {"busy": True, "first_token": now - 6, "generated": 60}
        self.assertAlmostEqual(Service._rate_of(st, rate, 6.0), 10.0, places=1)


if __name__ == "__main__":
    unittest.main()
