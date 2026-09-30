"""Measured docking state machine; no pose writes or scripted joint actions."""
from dataclasses import dataclass
import math

# Calibration knobs for the simulated belly touchdown, in SI units.
RADIUS = .25
TILT_DEG = 10.
TOUCHDOWN_SPEED = .15
CONTACT_FORCE_MAX = 1800.
HFE_MIN = .85
KFE_MIN = 1.7


@dataclass
class DockingState:
    phase: str = "approach"
    stopped_s: float = 0.
    held_s: float = 0.
    failed: bool = False
    touchdown_speed: float = 0.

    def update(self, sample, dt):
        tilt = max(abs(sample["roll_deg"]), abs(sample["pitch_deg"]))
        stable = sample["speed"] < .05 and tilt <= TILT_DEG
        inside = sample["distance"] < RADIUS
        if self.phase in ("approach", "brake"):
            self.phase = "brake" if sample["distance"] < .15 else "approach"
            self.stopped_s = self.stopped_s + dt if self.phase == "brake" and stable and sample["feet_supported"] >= 3 else 0.
            if self.stopped_s >= .5:
                self.phase = "lower"
        contact = sample["belly_force_n"] > 1.
        point = sample["belly_contact_position"]
        point_inside = point is not None and all(math.isfinite(v) for v in point) and math.dist(point[:2], sample["goal"][:2]) < RADIUS
        recent_point = point if contact else sample.get("recent_belly_contact_position")
        recent_inside = recent_point is not None and all(math.isfinite(v) for v in recent_point) and math.dist(recent_point[:2], sample["goal"][:2]) < RADIUS
        folded = sample["min_hfe_abs"] >= HFE_MIN and sample["min_kfe_abs"] >= KFE_MIN
        # Match the native body's three physics samples; contact bounce cannot turn stale body history into a fall.
        allowed = self.phase in ("lower", "hold", "done") and inside and stable and folded and sample.get("belly_contact_recent",contact) and recent_inside
        if contact and self.phase == "lower":
            self.touchdown_speed = max(self.touchdown_speed,sample["previous_linear_speed"])
            self.failed |= self.touchdown_speed > TOUCHDOWN_SPEED
        self.failed |= (tilt > 45 or sample["cargo_lost"] or sample["belly_force_n"] > CONTACT_FORCE_MAX
                        or (sample["body_contact"] and not allowed))
        if self.phase in ("lower", "hold", "done"):
            holding = allowed and contact and point_inside and sample["linear_speed"] < .05 and sample["angular_speed"] < .2 and not self.failed
            self.held_s = self.held_s + dt if holding else 0.
            self.phase = "done" if self.held_s >= 1. else ("hold" if holding else "lower")
        return self.phase == "done" and not self.failed
