"""serve/thermal.py - the engine paused in short bursts while the SSD, the CPU or the GPU runs hot (Linux).

On a laptop a long conversation keeps the CPU and the GPU at full load for minutes on end. The heat soaks the SSD
beside them until it throttles itself so hard that its reads time out and the kernel resets it, or the laptop's own
controller cuts the power to protect itself. A gate between requests does not help: one turn with long thinking, or a
long prompt, runs for minutes. So while a watched sensor is above its `start_c`, the server stops the engine
(SIGSTOP) for part of every `period_s` and lets it go on (SIGCONT) for the rest. Each sensor asks for a share of the
time that grows from 0 at its `start_c` to `max_pause` at its `max_c` and stays there above it; the engine is
stopped for the largest share asked, reached gradually (an exponential average over `smooth_s`), so that a sensor's
one-degree steps do not change the pace at a stroke. The CPU threads stop at once and the GPU when its queued work is
done, so the drive, the processor and the card all cool, and the answer goes on at a slower pace instead of the
computer going down. No pause is longer than `max_pause * period_s` (0.4 s by default): the text comes at a steady,
slower pace rather than in bursts, a client keeps its connection and the server's frozen-engine watchdog
(ENGINE_STALL_S) never fires.

The run config's "thermal" section turns it on ("thermal": false or no section: off):

  "sensors"    the sensors watched, each {"sensor": ..., "label": ..., "start_c": ..., "max_c": ...}:
                 "sensor"  an hwmon device's name, as in /sys/class/hwmon/*/name ("nvme": the SSD; "k10temp",
                           "zenpower", "coretemp": the CPU), or "gpu" for the engine's GPU, read as the Monitor
                           reads it (NVML on NVIDIA, sysfs on AMD)
                 "label"   the hwmon reading's label, temp*_label (default: "Composite" for nvme, "Tctl" for
                           k10temp, the device's first reading otherwise)
               default: the SSD alone, at the section's own "start_c" (default 60) and "max_c" (default 68), so
               that {"start_c": 60, "max_c": 65} still means the SSD
  "max_pause"  the most of each period the engine is stopped (default 0.8)
  "period_s"   the length of a stop-and-go cycle (default 0.5)
  "smooth_s"   how gradually the share follows the sensors: the time constant of its average (default 10; 0: at once)
"""
from __future__ import annotations

import atexit
import math
import os
import signal
import threading
import time
from pathlib import Path

DEFAULTS = {"start_c": 60.0, "max_c": 68.0, "max_pause": 0.8, "period_s": 0.5, "smooth_s": 10.0}
HWMON = Path("/sys/class/hwmon")
ROLES = {"nvme": "ssd", "k10temp": "cpu", "zenpower": "cpu", "coretemp": "cpu", "cpu_thermal": "cpu", "gpu": "gpu"}
LABELS = {"nvme": "Composite", "k10temp": "Tctl", "zenpower": "Tdie", "coretemp": "Package id 0"}
NAMES = {"ssd": "SSD", "cpu": "CPU", "gpu": "GPU"}


def settings_of(cfg: dict) -> dict | None:
    """The run config's "thermal" section with the defaults filled in, its sensors a list; None when it is off or
    absent. ValueError for marks that cannot work."""
    section = cfg.get("thermal")
    if section is None or section is False:
        return None
    section = section if isinstance(section, dict) else {}
    s = {**DEFAULTS, **{k: v for k, v in section.items() if k != "sensors"}}
    sensors = section.get("sensors") or [{"sensor": s.get("sensor", "nvme"), "label": s.get("label"),
                                          "start_c": s["start_c"], "max_c": s["max_c"]}]
    s["sensors"] = []
    for one in sensors:
        name = str(one.get("sensor") or "nvme")
        start, top = float(one.get("start_c", DEFAULTS["start_c"])), float(one.get("max_c", DEFAULTS["max_c"]))
        if not top > start:
            raise ValueError(f"thermal: {name}'s max_c ({top:g}) must be above its start_c ({start:g})")
        s["sensors"].append({"sensor": name, "label": one.get("label") or LABELS.get(name, ""),
                             "role": one.get("role") or ROLES.get(name, name), "start_c": start, "max_c": top})
    s["max_pause"] = min(0.95, max(0.05, float(s["max_pause"])))
    s["period_s"] = min(10.0, max(0.1, float(s["period_s"])))
    s["smooth_s"] = max(0.0, float(s["smooth_s"]))
    return s


def find_sensor(name: str, label: str, root: Path = HWMON) -> Path | None:
    """The temp*_input file of the hwmon device `name` whose label is `label`, else that device's first reading."""
    for dev in sorted(root.glob("hwmon*")):
        try:
            if (dev / "name").read_text().strip() != name:
                continue
        except OSError:
            continue
        inputs = sorted(dev.glob("temp*_input"))
        for path in inputs:
            try:
                if (dev / path.name.replace("_input", "_label")).read_text().strip() == label:
                    return path
            except OSError:
                pass
        if inputs:
            return inputs[0]
    return None


def pause_share(temp_c: float, start_c: float, max_c: float, max_pause: float) -> float:
    """The share of each period the engine is stopped at this temperature: 0 up to start_c, max_pause from max_c."""
    if temp_c <= start_c:
        return 0.0
    return min(max_pause, max_pause * (temp_c - start_c) / (max_c - start_c))


def engine_pids(engine) -> list[int]:
    """The running processes of an engine, or of each engine of a replica group (`engines`)."""
    pids = []
    for e in getattr(engine, "engines", None) or [engine]:
        proc = getattr(e, "proc", None)
        if proc is not None and proc.poll() is None:
            pids.append(proc.pid)
    return pids


class Sensor:
    """One watched temperature: an hwmon file, or the engine's GPU through the Monitor's reader."""

    def __init__(self, conf: dict, path: Path | None = None, gpu=None):
        self.conf, self.path, self.gpu = conf, path, gpu
        self.role, self.start_c, self.max_c = conf["role"], conf["start_c"], conf["max_c"]
        self.temp: float | None = None
        self.share = 0.0

    @property
    def where(self) -> str:
        return f"{self.path.parent.name}/{self.path.name}" if self.path else "the engine's GPU"

    def read(self) -> float | None:
        try:
            if self.gpu is not None:
                t = (self.gpu.read() or {}).get("temp")
                return float(t) if t is not None else None
            return int(self.path.read_text()) / 1000
        except (OSError, ValueError, TypeError):
            return None


class Governor:
    """The control loop: one thread, reading the sensors once a period, stopping the service's current engine for the
    largest share they ask for. `svc.engine` is read each period, so a model switch's new engine is the one paused."""

    def __init__(self, svc, settings: dict, sensors: list[Sensor], log=print):
        self.svc, self.s, self.sensors, self.log = svc, settings, sensors, log
        self.stopped: set[int] = set()               # the processes stopped right now, to let go on exit
        self.lock = threading.Lock()
        self.paused_s = 0.0                          # the engine's time stopped, in all
        self.share = 0.0
        self.by: Sensor | None = None                # the sensor that asks for the most, while one asks
        self.said_at = 0.0                           # when the last line about throttling was written (monotonic)

    def status(self) -> dict:
        """For the Monitor: the share of the time the engine is stopped now (%), which sensor asks for it, each
        sensor's last reading and marks, and the time stopped in all."""
        return {"pause": round(100 * self.share), "by": NAMES.get(self.by.role, self.by.role) if self.by else None,
                "max_pause": round(100 * self.s["max_pause"]), "paused_s": round(self.paused_s),
                "period_s": self.s["period_s"],
                "sensors": {x.role: {"temp": x.temp, "start_c": x.start_c, "max_c": x.max_c,
                                     "pause": round(100 * x.share), "where": x.where} for x in self.sensors}}

    def _signal(self, pids, sig) -> None:
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass

    def resume_all(self) -> None:
        with self.lock:
            self._signal(list(self.stopped), signal.SIGCONT)
            self.stopped.clear()

    def step(self) -> float:
        """One period: read, then stop the engine for the largest share asked and let it go on. The seconds it was
        stopped."""
        period = self.s["period_s"]
        for x in self.sensors:
            x.temp = x.read()
            x.share = pause_share(x.temp, x.start_c, x.max_c, self.s["max_pause"]) if x.temp is not None else 0.0
        by = max(self.sensors, key=lambda x: x.share)
        target, smooth = by.share, self.s["smooth_s"]
        share = target if smooth <= 0 else self.share + (target - self.share) * (1 - math.exp(-period / smooth))
        if target == 0 and share < 0.01:                # the tail of the average: done
            share = 0.0
        now = time.monotonic()
        if bool(share) != bool(self.share) or (share and now - self.said_at >= 60):   # starts, stops, and once a minute
            temps = ", ".join(f"{NAMES.get(x.role, x.role)} {x.temp:.0f} C" for x in self.sensors if x.temp is not None)
            self.log("[strata] thermal: " + (f"the engine stopped {share:.0%} of the time, for the {NAMES.get(by.role, by.role)}"
                                              if share else "the engine runs freely again") +
                     f" ({temps}; {self.paused_s:.0f} s stopped so far)")
            self.said_at = now
        self.share, self.by = share, (by if share else None)
        pids = engine_pids(self.svc.engine) if share else []
        if not pids:
            time.sleep(period)
            return 0.0
        pause = share * period
        with self.lock:
            self._signal(pids, signal.SIGSTOP)
            self.stopped.update(pids)
        try:
            time.sleep(pause)
        finally:
            self.resume_all()
        self.paused_s += pause
        time.sleep(period - pause)
        return pause

    def run(self) -> None:
        while True:
            try:
                self.step()
            except Exception as e:                      # noqa: BLE001 - the engine must never stay stopped, and the loop goes on
                self.resume_all()
                self.log(f"[strata] thermal: {e!r}")
                time.sleep(self.s["period_s"])


def gpu_of(svc):
    """The engine's GPU as the Monitor reads it, or None when it has no readable temperature."""
    try:
        from serve.telemetry import gpu_reader
        g = gpu_reader(int(getattr(svc, "gpu_index", 0) or 0), amd=getattr(svc, "backend", None) == "hip")
        return g if (g.read() or {}).get("temp") is not None else None
    except Exception:                                   # noqa: BLE001 - no GPU reader: that sensor is left out
        return None


def start(svc, cfg: dict, log=print) -> Governor | None:
    """The control loop for the run config's "thermal" section, started as a daemon thread; None when it is off,
    not Linux, or none of its sensors is there (each said; a sensor that is missing is left out)."""
    try:
        s = settings_of(cfg)
    except (TypeError, ValueError) as e:
        log(f"[strata] thermal: off, the config's section is not usable: {e}")
        return None
    if s is None:
        return None
    if not hasattr(signal, "SIGSTOP"):
        log("[strata] thermal: off, it needs Linux")
        return None
    sensors = []
    for conf in s["sensors"]:
        if conf["sensor"] == "gpu":
            gpu = gpu_of(svc)
            found = Sensor(conf, gpu=gpu) if gpu is not None else None
        else:
            path = find_sensor(conf["sensor"], conf["label"]) if HWMON.is_dir() else None
            found = Sensor(conf, path=path) if path is not None else None
        if found is None:
            log(f"[strata] thermal: no {conf['sensor']} sensor here; it is left out")
        else:
            sensors.append(found)
    if not sensors:
        log("[strata] thermal: off, none of its sensors is here")
        return None
    gov = Governor(svc, s, sensors, log)
    atexit.register(gov.resume_all)                     # a server that ends never leaves its engine stopped
    threading.Thread(target=gov.run, name="thermal", daemon=True).start()
    marks = "; ".join(f"{NAMES.get(x.role, x.role)} ({x.where}) at {x.read() or 0:.0f} C, from {x.start_c:g} to {x.max_c:g} C"
                      for x in sensors)
    log(f"[strata] thermal: the engine is stopped for part of every {s['period_s']:g} s, up to {s['max_pause']:.0%}, "
        f"while a sensor is past its start: {marks}")
    return gov
