"""The Monitor's added series: the CPU temperature from psutil's sensors and the experts in VRAM, which strata-poly's
CSTAT lines keep current in the engine's info (no GPU or model pack).

    python -m unittest serve.test_monitor_series -v
"""
import unittest
from types import SimpleNamespace

from serve.server import Service
from serve.telemetry import cpu_temp


def reading(label, current):
    return SimpleNamespace(label=label, current=current, high=None, critical=None)


class CpuTemp(unittest.TestCase):
    def test_amd_tctl(self):
        temps = {"acpitz": [reading("", 67.0)], "nvme": [reading("Composite", 73.85)],
                 "k10temp": [reading("Tccd1", 60.0), reading("Tctl", 67.625)]}
        self.assertEqual(cpu_temp(temps), 67.625)

    def test_intel_package(self):
        temps = {"coretemp": [reading("Core 0", 50.0), reading("Package id 0", 55.0)]}
        self.assertEqual(cpu_temp(temps), 55.0)

    def test_an_unlabelled_sensor_of_a_known_driver(self):
        self.assertEqual(cpu_temp({"cpu_thermal": [reading("", 48.2)]}), 48.2)
        self.assertEqual(cpu_temp({"k10temp": [reading("Tccd1", 61.0)]}), 61.0)

    def test_no_cpu_sensor(self):
        self.assertIsNone(cpu_temp({"acpitz": [reading("", 67.0)], "nvme": [reading("Composite", 73.85)]}))
        self.assertIsNone(cpu_temp({}))


class ExpertSlots(unittest.TestCase):
    def test_the_engines_info_now(self):
        svc = SimpleNamespace(engine=SimpleNamespace(info={"expert_slots": 910, "expert_cache_mib": 1662}))
        self.assertEqual(Service._expert_slots(svc), 910)
        svc.engine.info = {**svc.engine.info, "expert_slots": 732}     # what a CSTAT line does as the context grows
        self.assertEqual(Service._expert_slots(svc), 732)

    def test_no_engine_or_no_info(self):
        self.assertIsNone(Service._expert_slots(SimpleNamespace()))
        self.assertIsNone(Service._expert_slots(SimpleNamespace(engine=None)))
        self.assertIsNone(Service._expert_slots(SimpleNamespace(engine=SimpleNamespace(info=None))))


if __name__ == "__main__":
    unittest.main()
