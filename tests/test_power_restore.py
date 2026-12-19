"""Restart restore and step-anchored windows for the pure power estimator."""

from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import sys
import unittest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "custom_components/midea_auto_cloud/power_estimation.py"
)
SPEC = importlib.util.spec_from_file_location("power_estimation_restore", MODULE_PATH)
pe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pe
SPEC.loader.exec_module(pe)

UTC = timezone.utc
T0 = datetime(2026, 12, 1, 7, 30, tzinfo=UTC)
STEP_KWH = 0.16  # 美的云端月电量按约 0.16 kWh 跳变


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class EstimatorHarness:
    def __init__(self):
        self.clock = Clock()
        self.est = pe.PowerEstimator(clock=self.clock)

    def state(self, running="on", online=True):
        self.est.observe_state(online=online, running=running)

    def energy(self, kwh, period="2026-12"):
        self.est.observe_energy(
            elapsed=self.clock.t,
            sampled_at=T0 + timedelta(seconds=self.clock.t),
            energy_kwh=kwh, period=period,
        )

    def poll(self, kwh, running="on"):
        """Mirror poll_device_state: state, cloud energy, then snapshot."""
        self.state(running)
        self.energy(kwh)
        self.state(running)
        return self.resolve()

    def resolve(self, measured=None):
        return self.est.resolve(elapsed=self.clock.t, measured_power_w=measured)

    def advance(self, seconds):
        self.clock.t += seconds


def chunked_series(start, minutes, watts=613.0, phase_s=0.0):
    """Cloud counter that only moves in STEP_KWH steps (like the real API)."""
    seconds_per_step = STEP_KWH * 3_600_000 / watts

    def at(t):
        steps = int((t - start + phase_s) // seconds_per_step)
        return round(50.0 + steps * STEP_KWH, 2)

    return at


class RestoreTest(unittest.TestCase):

    def test_restart_while_running_holds_restored_until_two_steps(self):
        h = EstimatorHarness()
        h.state("on")
        self.assertIsNone(h.resolve().value)
        self.assertEqual(h.resolve().status, "insufficient_samples")
        self.assertTrue(h.est.restore_value(614.1, age_seconds=120))
        r = h.resolve()
        self.assertEqual((r.value, r.source, r.status), (614.1, "held", "restored"))
        h.poll(39.00)                       # 首个读数，相位未知
        h.advance(300)
        r = h.poll(39.16)                   # 第一次跳变
        self.assertEqual((r.value, r.status), (614.1, "restored"))
        for _ in range(2):
            h.advance(300)
            self.assertEqual(h.poll(39.16).status, "restored")
        h.advance(300)
        r = h.poll(39.32)                   # 第二次跳变 → 两次跳变之间的窗口
        self.assertEqual(r.source, "estimated")
        self.assertAlmostEqual(r.value, 0.16 * 3_600_000 / 900)
        self.assertIsNone(h.est._restored_value)

    def test_restored_value_expires_after_hold_limit(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(500, age_seconds=60)
        h.advance(pe.RESTORE_HOLD_SECONDS - 1)
        h.state("on")
        self.assertEqual(h.resolve().value, 500)
        h.advance(2)
        h.state("on")
        self.assertIsNone(h.resolve().value)

    def test_restored_survives_long_gap_between_cloud_steps(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(620, age_seconds=200)
        h.poll(50.00)
        for _ in range(4):                  # 20 分钟内云端电量不变
            h.advance(300)
            r = h.poll(50.00)
        self.assertEqual((r.value, r.status), (620, "restored"))

    def test_after_hold_expiry_falls_back_to_ordinary_rule(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(620, age_seconds=200)
        start = h.clock.t
        h.poll(50.00)
        while h.clock.t - start < 25 * 60:
            h.advance(300)
            r = h.poll(50.00 if h.clock.t - start < 25 * 60 else 50.16)
        self.assertEqual(r.status, "restored")
        while h.clock.t - start <= pe.RESTORE_HOLD_SECONDS:
            h.clock.t = min(h.clock.t + 300, start + pe.RESTORE_HOLD_SECONDS + 1)
            r = h.poll(50.16)
        self.assertEqual(r.source, "estimated")
        self.assertIsNotNone(r.value)

    def test_ac_off_at_startup_rejects_restore(self):
        h = EstimatorHarness()
        h.state("off")
        r = h.resolve()
        self.assertEqual((r.value, r.status), (0.0, "assumed_off"))
        self.assertFalse(h.est.restore_value(700, age_seconds=60))

    def test_turn_off_after_restore_then_on_uses_normal_warmup(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(800, age_seconds=60)
        h.state("off")
        self.assertEqual(h.resolve().value, 0.0)
        h.advance(60)
        h.state("on")
        r = h.resolve()
        self.assertEqual((r.value, r.source, r.status), (0.0, "held", "warming_up"))

    def test_restore_before_first_poll_online_or_offline(self):
        for first_online in (True, False):
            with self.subTest(first_online=first_online):
                h = EstimatorHarness()
                self.assertTrue(h.est.restore_value(1786.5, age_seconds=290))
                h.state("on", online=first_online)
                h.energy(39.00)
                h.state("on", online=first_online)
                r = h.resolve()
                if first_online:
                    self.assertEqual((r.value, r.status), (1786.5, "restored"))
                else:
                    self.assertIsNone(r.value)
                    h.advance(20)
                    h.state("on")
                    r = h.resolve()
                    self.assertEqual((r.value, r.status), (1786.5, "restored"))

    def test_measured_value_wins_and_clears_restore(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(650, age_seconds=90)
        r = h.resolve(measured=420)
        self.assertEqual((r.value, r.source), (420, "measured"))
        self.assertIsNone(h.resolve().value)

    def test_short_outage_keeps_restore_window(self):
        h = EstimatorHarness()
        h.state("on")
        h.est.restore_value(700, age_seconds=60)
        h.state("on", online=False)
        self.assertIsNone(h.resolve().value)
        h.advance(20)
        h.state("on")
        self.assertEqual(h.resolve().status, "restored")

    def test_normal_power_on_still_holds_zero(self):
        h = EstimatorHarness()
        h.state("off")
        h.resolve()
        h.energy(10.0)
        h.advance(30)
        h.state("on")
        r = h.resolve()
        self.assertEqual((r.value, r.status), (0.0, "warming_up"))


class RestorablePowerTest(unittest.TestCase):

    def attrs(self, **over):
        base = {"power_source": "estimated", "estimation_status": "ready",
                "last_energy_sample_at": (T0 - timedelta(minutes=3)).isoformat()}
        base.update(over)
        return base

    def test_accepts_recent_estimate(self):
        value, age = pe.restorable_power("614.15", self.attrs(), T0)
        self.assertEqual(value, 614.15)
        self.assertAlmostEqual(age, 180)
        self.assertIsNotNone(pe.restorable_power("500", self.attrs(power_source="held"), T0))
        tz8 = timezone(timedelta(hours=8))
        self.assertIsNotNone(pe.restorable_power(
            "614.1", self.attrs(last_energy_sample_at="2026-12-01T07:25:55+08:00"),
            datetime(2026, 12, 1, 7, 30, 2, tzinfo=tz8)))

    def test_rejects(self):
        cases = {
            "measured": ("500", self.attrs(power_source="measured")),
            "assumed_off": ("0", self.attrs(estimation_status="assumed_off")),
            "unknown": ("unknown", self.attrs()),
            "too_old": ("500", self.attrs(last_energy_sample_at=(T0 - timedelta(minutes=16)).isoformat())),
            "future": ("500", self.attrs(last_energy_sample_at=(T0 + timedelta(minutes=1)).isoformat())),
            "missing": ("500", self.attrs(last_energy_sample_at=None)),
            "naive": ("500", self.attrs(last_energy_sample_at="2026-12-01T07:27:00")),
        }
        for name, (state, attrs) in cases.items():
            with self.subTest(name):
                self.assertIsNone(pe.restorable_power(state, attrs, T0))


class StepAnchoredWindowTest(unittest.TestCase):

    def replay(self, energy_at, start, restore_w, minutes=60, poll=300):
        h = EstimatorHarness()
        h.clock.t = start
        if restore_w is not None:
            h.est.restore_value(restore_w, age_seconds=200)
        shown = []
        t = start
        while t <= start + minutes * 60:
            h.clock.t = t
            r = h.poll(energy_at(t))
            shown.append((t, r.value, r.source, r.status))
            t += poll
        return shown

    def test_restart_replay_no_unknown_and_no_inflated_estimate(self):
        worst_first_old, worst_any_new = 0.0, 0.0
        for phase in range(0, 900, 30):         # 30 个不同的重启时刻
            at = chunked_series(0.0, 60, watts=613.0, phase_s=phase)
            new = self.replay(at, 0.0, 613.0)
            old = self.replay(at, 0.0, None)
            self.assertTrue(all(v is not None for _, v, _, _ in new), new)
            estimates = [v for _, v, s, _ in new if s == "estimated"]
            worst_any_new = max([worst_any_new] + estimates)
            first_old = next((v for _, v, s, _ in old if s == "estimated"), 0.0)
            worst_first_old = max(worst_first_old, first_old)
        # 不沿用时首个估算可达 2～3 倍；沿用 + 跳变窗口后不超过约 1.3 倍
        self.assertGreater(worst_first_old, 1200)
        self.assertLess(worst_any_new, 800)

    def test_after_second_step_window_starts_at_first_step(self):
        h = EstimatorHarness()
        h.state("off")
        h.resolve()
        h.energy(60.00)
        h.advance(30)
        h.state("on")
        h.resolve()
        h.advance(400)
        r = h.poll(60.16)
        self.assertAlmostEqual(r.value, 0.16 * 3_600_000 / 400)   # 首次跳变：用开机基线
        for _ in range(3):
            h.advance(300)
            h.poll(60.16)
        h.advance(300)
        r = h.poll(60.32)
        self.assertEqual(r.window_seconds, 1200)                  # 已有 ≥15 分钟跳变窗口
        self.assertAlmostEqual(r.value, 0.16 * 3_600_000 / 1200)

    def test_short_step_window_does_not_replace_baseline(self):
        """Two steps closer than ANCHORED_MIN_WINDOW_SECONDS keep the baseline."""
        h = EstimatorHarness()
        h.state("off")
        h.resolve()
        h.energy(60.00)
        h.advance(30)
        h.state("on")
        h.resolve()
        h.advance(600)
        h.poll(60.16)
        h.advance(300)
        r = h.poll(60.32)                                          # 跳变间隔仅 5 分钟
        self.assertEqual(r.window_seconds, 900)                   # 仍从开机基线起算
        self.assertAlmostEqual(r.value, 0.32 * 3_600_000 / 900)


if __name__ == "__main__":
    unittest.main()
