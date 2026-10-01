"""Cargo-on-tray physics probe: one small Newton/MJWarp world on CPU, no RL and no policy.

Question: with the installed Newton USD importer and MuJoCo-Warp contact mixing, can the 8 kg cargo slide on the
delivery tray, and what does it push back with? The tray is driven by a position servo with a heavy armature (it
stands in for the 50 kg robot). That is PRESCRIBED kinematics: it tests solver mechanics and the generated asset and
is never evidence of learned behaviour.

    python scripts/cargo_physics_probe.py [--quick] [--legacy-asset OLD.usda] [--json OUT.json]
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "artifacts/verification/continuous-20261001/cargo-physics-probe.json"
G, DT = 9.81, .005
CARGO_MASS, CARGO_HALF = 8., .06
# Isaac Lab MJWarpSolverCfg defaults plus the production per-world contact budget (configs/gui_learning.json).
SOLVER = dict(njmax=256, nconmax=64, iterations=100, ls_iterations=50, solver="newton", integrator="euler",
              cone="pyramidal", impratio=1., tolerance=1.e-6)
# Heavy armature keeps the explicit position servo stable at dt=.005 and makes the tray track its target to <1 mm.
SERVO = dict(ke=1.e5, kd=6.e3, armature=100.)
PANELS = ("floor", "front", "rear", "left", "right")


def newton_cpu():
    import warp as wp
    import newton
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
    wp.set_device("cpu")  # Contacts/sensors default to CUDA otherwise and segfault against a CPU model
    newton.use_coord_layout_targets = True
    return wp, newton


def rotate(q, v):
    """Rotate v by quaternion q=(x,y,z,w); q:(...,4) v:(...,3)."""
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def rotate_inverse(q, v):
    return rotate(np.concatenate((-q[..., :3], q[..., 3:4]), -1), v)


def import_asset(path):
    wp, newton = newton_cpu()
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_usd(str(path))
    return builder, newton


def cargo_stage():
    """The cargo exactly as the scene spawner authors it (isaaclab CuboidCfg with its RigidBodyMaterialCfg)."""
    from isaaclab.sim.utils import stage as stage_utils
    from loadshift_q.isaac.delivery import DeliveryCfg
    stage = stage_utils.create_new_stage()
    spawn = DeliveryCfg().scene.cargo.spawn
    spawn.func("/World/Cargo", spawn, translation=(0., 0., 1.))
    return stage, spawn


def audit_asset(path):
    """The production audit (delivery.physics_audit) applied to a generated asset plus the spawned cargo."""
    from loadshift_q.isaac.delivery import physics_audit, audit_problems
    builder, _ = import_asset(path)
    stage, spawn = cargo_stage()
    builder.add_usd(stage)
    model = builder.finalize(device="cpu")
    audit = physics_audit(model)
    return dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(), audit=audit,
                problems=audit_problems(audit, CARGO_MASS),
                authored_cargo_material=dict(static=spawn.physics_material.static_friction,
                                             dynamic=spawn.physics_material.dynamic_friction))


def tray_panels(path):
    """Collision panels of the box body as the importer resolved them (half extents, local pose, mu, ke, kd)."""
    builder, _ = import_asset(path)
    model = builder.finalize(device="cpu")
    labels = list(model.shape_label)
    scale, pose = model.shape_scale.numpy(), model.shape_transform.numpy()
    mu, ke, kd = (getattr(model, f"shape_material_{k}").numpy() for k in ("mu", "ke", "kd"))
    panels = {}
    for name in PANELS:
        i = next(i for i, label in enumerate(labels) if label.endswith(f"/Robot/box/{name}"))
        panels[name] = dict(half=scale[i].tolist(), pos=pose[i][:3].tolist(), quat=pose[i][3:7].tolist(),
                            mu=float(mu[i]), ke=float(ke[i]), kd=float(kd[i]))
    return panels


class Rig:
    """Tray (hinge about y, or slider along x) with a cargo cube resting on it; contact sensors on both bodies."""

    def __init__(self, panels, tray_mu=None, cargo_mu=.08, drive="hinge", pivot_below=0., cargo=True, cargo_x=0.):
        wp, newton = newton_cpu()
        self.drive, self.with_cargo, self.newton = drive, cargo, newton
        b = newton.ModelBuilder()
        b.default_shape_cfg.gap, b.default_shape_cfg.margin = .01, 0.
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        shape = lambda mu, ke, kd, density=0.: newton.ModelBuilder.ShapeConfig(
            mu=mu, ke=ke, kd=kd, gap=.01, margin=0., density=density)
        tray = b.add_link(xform=wp.transform((0., 0., 0.), wp.quat_identity()), mass=1.,
                          inertia=wp.mat33(np.eye(3) * .05), label="tray")
        for name, p in panels.items():
            b.add_shape_box(tray, xform=wp.transform(tuple(p["pos"]), wp.quat(*p["quat"])), hx=p["half"][0],
                            hy=p["half"][1], hz=p["half"][2],
                            cfg=shape(p["mu"] if tray_mu is None else tray_mu, p["ke"], p["kd"]), label=f"tray/{name}")
        servo = dict(target_ke=SERVO["ke"], target_kd=SERVO["kd"], armature=SERVO["armature"], label="drive")
        if drive == "hinge":
            frame = wp.transform((0., 0., -pivot_below), wp.quat_identity())
            joint = b.add_joint_revolute(parent=-1, child=tray, parent_xform=frame, child_xform=frame, axis=(0, 1, 0), **servo)
        else:
            joint = b.add_joint_prismatic(parent=-1, child=tray, axis=(1, 0, 0), **servo)
        b.add_articulation([joint])
        floor_top = panels["floor"]["pos"][2] + panels["floor"]["half"][2]
        if cargo:
            c = b.add_body(xform=wp.transform((cargo_x, 0., floor_top + CARGO_HALF + 5.e-4), wp.quat_identity()),
                           mass=0., label="cargo")
            b.add_shape_box(c, hx=CARGO_HALF, hy=CARGO_HALF, hz=CARGO_HALF,
                            cfg=shape(cargo_mu, panels["floor"]["ke"], panels["floor"]["kd"],
                                      density=CARGO_MASS / (2 * CARGO_HALF) ** 3), label="cargo/box")
        self.model = b.finalize(device="cpu")
        self.sensors = []
        if cargo:
            from newton.sensors import SensorContact
            self.sensors = [SensorContact(self.model, sensing_shapes=["cargo/box"], counterpart_shapes=["tray/*"]),
                            SensorContact(self.model, sensing_shapes=["tray/*"], counterpart_shapes=["cargo/box"])]
        self.solver = newton.solvers.SolverMuJoCo(self.model, **SOLVER)
        self.contacts = newton.Contacts(self.solver.get_max_contact_count(), 0, device="cpu",
                                        requested_attributes=self.model.get_requested_contact_attributes())
        self.state, self.control = self.model.state(), self.model.control()
        self.slots = self.control.joint_target_q.shape[0]
        self.time, self.rows = 0., []

    def step(self, target):
        q, qd = self.state.joint_q.numpy(), self.state.joint_qd.numpy()
        effort = SERVO["ke"] * (target - q[0]) - SERVO["kd"] * qd[0]  # the servo law, evaluated before the solver step
        goal = np.zeros(self.slots, dtype=np.float32)
        goal[0] = target
        self.control.joint_target_q.assign(goal)
        self.state.clear_forces()
        self.solver.step(self.state, self.state, self.control, None, DT)
        self.solver.update_contacts(self.contacts, self.state)
        for sensor in self.sensors:
            sensor.update(self.state, self.contacts)
        self.time += DT
        body_q, body_qd = self.state.body_q.numpy(), self.state.body_qd.numpy()
        row = dict(t=self.time, joint=float(self.state.joint_q.numpy()[0]), effort=float(effort),
                   tray_q=body_q[0].copy(), tray_qd=body_qd[0].copy())
        if self.with_cargo:
            on_cargo, on_tray = self.sensors
            row.update(cargo_q=body_q[1].copy(), cargo_qd=body_qd[1].copy(),
                       force_on_cargo=on_cargo.total_force.numpy()[0].copy(),
                       friction_on_cargo=on_cargo.total_force_friction.numpy()[0].copy(),
                       force_on_tray=on_tray.total_force.numpy().sum(0))
        self.rows.append(row)
        return row

    def run(self, seconds, target):
        end = self.time + seconds
        while self.time < end - 1.e-9:
            self.step(target(self.time))
        return self.arrays()

    def arrays(self):
        return {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]}

    def cargo_in_tray(self, a=None):
        a = a or self.arrays()
        return rotate_inverse(a["tray_q"][:, 3:7], a["cargo_q"][:, :3] - a["tray_q"][:, :3])

    def description(self):
        m, n = self.model, self.newton
        joints = [n.JointType(int(t)).name for t in m.joint_type.numpy()]
        return dict(body_mass_kg=[round(float(x), 5) for x in m.body_mass.numpy()],
                    body_flags=[int(x) for x in m.body_flags.numpy()],
                    joints=joints, dofs_per_joint=m.joint_dof_dim.numpy().sum(1).tolist(),
                    cargo_joint_stiffness_damping=0. if not self.with_cargo else float(
                        abs(m.joint_target_ke.numpy()[1:]).sum() + abs(m.joint_target_kd.numpy()[1:]).sum()),
                    gravity=m.gravity.numpy()[0].tolist(), servo=SERVO, solver=SOLVER, dt=DT)


def slide_prediction(theta, mu):
    return G * (math.sin(theta) - mu * math.cos(theta)) if math.tan(theta) > mu else 0.


def window_fit(t, x, lo, hi):
    """Quadratic fit of x(t) over the samples whose x stays inside (lo, hi): (acceleration, samples, duration)."""
    keep = (x > lo) & (x < hi)
    if keep.sum() < 20:
        return None, int(keep.sum()), 0.
    first = np.argmax(keep)
    last = first + np.argmin(keep[first:]) if not keep[first:].all() else len(keep)
    seg = slice(first, last)
    return float(2 * np.polyfit(t[seg] - t[first], x[seg], 2)[0]), int(last - first), float(t[last - 1] - t[first])


def tilt_hold(panels, tray_mu, deg, cargo_mu=.08, ramp=.5, hold=2.5, settle=.4):
    """Tilt the tray to deg over `ramp` s, hold, and report how the cargo moved and what it pushed with."""
    rig = Rig(panels, tray_mu, cargo_mu, cargo_x=-.10)
    theta = math.radians(deg)
    smooth = lambda t: theta * min(max((t - settle) / ramp, 0.), 1.)
    a = rig.run(settle + ramp + hold, smooth)
    x = rig.cargo_in_tray(a)[:, 0]
    after = a["t"] > settle + ramp
    angle = float(np.mean(2 * np.arctan2(a["tray_q"][after, 4], a["tray_q"][after, 6])))  # pitch from quat (x,y,z,w)
    acc, n, span = window_fit(a["t"][after], x[after], -.145, .145)
    mu_pair = max(tray_mu, cargo_mu)
    rest = x[a["t"] < settle].mean()
    out = dict(tray_mu=tray_mu, cargo_mu=cargo_mu, angle_deg=deg, measured_angle_deg=math.degrees(angle),
               slip_threshold_deg=math.degrees(math.atan(mu_pair)), predicted_slides=bool(math.tan(angle) > mu_pair),
               displacement_m=float(x[-1] - rest), max_displacement_m=float(np.abs(x - rest).max()),
               hit_wall=bool(x[-1] > .16), slide_window_s=span)
    if acc is not None:
        out.update(observed_acceleration=acc, predicted_acceleration=slide_prediction(angle, mu_pair),
                   observed_mu=math.tan(angle) - acc / (G * math.cos(angle)))
    out["slid"] = bool(out["max_displacement_m"] > .02)
    contact = np.linalg.norm(a["force_on_cargo"], axis=1) > 1.
    out["reaction_equal_opposite_error"] = equal_opposite(a, contact)
    free = (a["t"] > settle + ramp) & (x < .145)
    out["impulse_balance_error"] = impulse_balance_error(a, free)
    if free.sum() > 20:
        push = a["force_on_cargo"][free].mean(0)
        tray_z = rotate(a["tray_q"][free][:, 3:7], np.array([0., 0., 1.])).mean(0)
        tray_x = rotate(a["tray_q"][free][:, 3:7], np.array([1., 0., 0.])).mean(0)
        out["mean_normal_N"], out["mean_friction_N"] = float(push @ tray_z), float(push @ tray_x)
        out["normal_expected_N"] = CARGO_MASS * G * math.cos(angle)
        out["observed_mu_from_forces"] = -out["mean_friction_N"] / out["mean_normal_N"]
    return out, a, rig


def accelerate(panels, tray_mu, a_t, cargo_mu=.08, run=1.6, t0=.4):
    """Accelerate the tray along x at a_t [m/s^2]; return motion, contact forces and the servo-side reaction estimate."""
    profile = lambda t: .5 * a_t * max(t - t0, 0.) ** 2
    rig = Rig(panels, tray_mu, cargo_mu, drive="slide", cargo_x=.10)
    a = rig.run(t0 + run, profile)
    x = rig.cargo_in_tray(a)[:, 0]
    # Steady part of the run, ending before the cargo reaches the rear wall (a wall hit is not friction).
    exit_index = int(np.argmax((x < -.15) & (a["t"] > t0))) if ((x < -.15) & (a["t"] > t0)).any() else len(x)
    window = (a["t"] > t0 + .15) & (a["t"] < t0 + 1.0) & (np.arange(len(x)) < exit_index)
    tray_acc = np.gradient(a["tray_qd"][:, 0], DT)
    cargo_acc = np.gradient(a["cargo_qd"][:, 0], DT)
    mu_pair = max(tray_mu, cargo_mu)
    out = dict(tray_mu=tray_mu, cargo_mu=cargo_mu, tray_acceleration_target=a_t, window_samples=int(window.sum()),
               tray_acceleration=float(tray_acc[window].mean()) if window.any() else None,
               limit_mu_g=mu_pair * G, cargo_acceleration=float(cargo_acc[window].mean()) if window.any() else None,
               relative_displacement_m=float(x[window][-1] - x[window][0]) if window.any() else None)
    out["slipped"] = bool(window.any() and abs(out["relative_displacement_m"]) > .02)
    if window.any():
        out["observed_mu_from_cargo_acceleration"] = out["cargo_acceleration"] / G if out["slipped"] else None
        out["friction_force_x_N"] = float(a["force_on_cargo"][window, 0].mean())
        out["normal_force_N"] = float(a["force_on_cargo"][window, 2].mean())
        out["expected_force_x_N"] = float(CARGO_MASS * (mu_pair * G if out["slipped"] else out["tray_acceleration"]))
        out["reaction_on_tray_x_N"] = float(a["force_on_tray"][window, 0].mean())
    if window.any():
        # Independent channel: the tray alone obeys M_eff a = F_servo + F_from_cargo, so the servo effort and the tray
        # acceleration give the push the cargo exerts, without touching the contact sensors.
        moving_mass = 1. + SERVO["armature"]
        out["reaction_from_servo_x_N"] = float((moving_mass * tray_acc[window] - a["effort"][window]).mean())
    return out


def equal_opposite(a, mask):
    """Largest |F_on_cargo + F_on_tray| relative to the largest contact force over the masked samples."""
    peak = np.linalg.norm(a["force_on_cargo"][mask], axis=1).max()
    return float(np.linalg.norm(a["force_on_cargo"][mask] + a["force_on_tray"][mask], axis=1).max() / max(peak, 1.e-9))


def impulse_balance_error(a, mask):
    """|m dv - integral(F_contact + m g) dt| / (m g T) over the longest contiguous run of masked samples.

    Momentum form of Newton's second law: it uses measured cargo velocity and the measured contact force, and is
    insensitive to the sample-to-sample contact chatter that a pointwise F = m a comparison would amplify.
    """
    index = np.flatnonzero(mask)
    if len(index) < 20:
        return None
    runs = np.split(index, np.flatnonzero(np.diff(index) > 1) + 1)
    run = max(runs, key=len)
    lo, hi = run[0], run[-1]
    weight = CARGO_MASS * np.array([0., 0., -G])
    impulse = (a["force_on_cargo"][lo + 1:hi + 1] + weight).sum(0) * DT
    momentum = CARGO_MASS * (a["cargo_qd"][hi, :3] - a["cargo_qd"][lo, :3])
    return float(np.linalg.norm(momentum - impulse) / (CARGO_MASS * G * (hi - lo) * DT))


def relative_velocity_check(panels):
    """The delivery telemetry formula against a tray pitching about a pivot below its COM."""
    import torch
    from loadshift_q.isaac.delivery import relative_velocity
    result = {}
    for label, tray_mu in (("carried cargo (tray mu 1.0, cargo stays put)", 1.0), ("sliding cargo (tray mu .08)", .08)):
        rig = Rig(panels, tray_mu, .08, pivot_below=.2, cargo_x=0.)
        amplitude = math.radians(7. if tray_mu < 1 else 4.)
        a = rig.run(3., lambda t: amplitude * math.sin(2 * math.pi * .8 * max(t - .4, 0.)) if t > .4 else 0.)
        f = lambda v: torch.tensor(v, dtype=torch.float32)
        tq, cq = a["tray_q"], a["cargo_q"]
        rel = relative_velocity(f(tq[:, 3:7]), f(tq[:, :3]), f(a["tray_qd"][:, :3]), f(a["tray_qd"][:, 3:]),
                                f(cq[:, :3]), f(a["cargo_qd"][:, :3])).numpy()
        naive = rotate_inverse(tq[:, 3:7], a["cargo_qd"][:, :3] - a["tray_qd"][:, :3])
        x = rig.cargo_in_tray(a)
        # Reference: cargo position in the tray frame, differentiated in time (no velocity channel involved).
        reference = np.gradient(x, DT, axis=0)
        window = a["t"] > .6
        result[label] = dict(
            true_relative_speed_max=float(np.linalg.norm(rel[window], axis=1).max()),
            naive_cargo_minus_com_speed_max=float(np.linalg.norm(naive[window], axis=1).max()),
            formula_vs_position_derivative_rms=float(np.sqrt(((rel[window] - reference[window]) ** 2).sum(1).mean())),
            max_tray_angular_speed_rad_s=float(np.abs(a["tray_qd"][window, 4]).max()),
            peak_cargo_displacement_m=float(np.abs(x[window, 0] - x[:50, 0].mean()).max()))
    return result


def run(quick=False, legacy=None, asset=None):
    t0 = time.time()
    asset = Path(asset or ROOT / "assets/generated/anymal_c_box.usda")
    import newton, warp, mujoco_warp
    report = dict(scope="CPU Newton/MJWarp, prescribed tray kinematics: solver mechanics and asset audit only",
                  versions=dict(newton=newton.__version__, warp=warp.__version__, mujoco_warp=mujoco_warp.__version__),
                  solver=SOLVER, servo=SERVO, dt=DT)
    report["asset"] = audit_asset(asset)
    if legacy and Path(legacy).is_file():
        report["legacy_asset"] = audit_asset(legacy)
    panels = tray_panels(asset)
    new_mu = panels["floor"]["mu"]
    report["tray_panels_from_importer"] = panels
    angles = [8.] if quick else [3., 4., 5., 6., 8., 12.]
    holds = {}
    for label, mu in (("matching_tray", new_mu), ("legacy_tray_mu_1", 1.0)):
        holds[label], first = [], None
        for deg in angles:
            out, _, rig = tilt_hold(panels, mu, deg, hold=1.5 if quick else 2.5)
            holds[label].append(out)
            first = first or rig.description()
        report.setdefault("dofs_and_bodies", first)
    report["tilt_holds"] = holds
    accel = {}
    for label, mu in (("matching_tray", new_mu), ("legacy_tray_mu_1", 1.0)):
        limit = max(mu, .08) * G
        accel[label] = [accelerate(panels, mu, f * limit) for f in ((.6, 1.5) if quick else (.6, .9, 1.5))]
    report["acceleration"] = accel
    if not quick:
        pairs = [(1.0, .08), (.08, .08), (.02, .08), (.08, .5), (.5, .5)]
        matrix = []
        for tray_mu, cargo_mu in pairs:
            limit = max(tray_mu, cargo_mu) * G
            lo, hi = accelerate(panels, tray_mu, .6 * limit, cargo_mu), accelerate(
                panels, tray_mu, 1.5 * limit, cargo_mu)
            matrix.append(dict(tray_mu=tray_mu, cargo_mu=cargo_mu, max_rule_mu=max(tray_mu, cargo_mu),
                               min_rule_mu=min(tray_mu, cargo_mu), mean_rule_mu=(tray_mu + cargo_mu) / 2,
                               stuck_below_max_rule=not lo["slipped"], slips_above_max_rule=hi["slipped"],
                               observed_mu_when_slipping=hi["observed_mu_from_cargo_acceleration"]))
        report["material_combination"] = matrix
        report["relative_velocity_formula"] = relative_velocity_check(panels)
    report["wall_s"] = time.time() - t0
    return report


def summarize(report):
    lines = ["asset mu (importer): tray %s, cargo %s, belly pad %s, feet %s" % (
        report["asset"]["audit"]["tray_mu"], report["asset"]["audit"]["cargo_mu"],
        report["asset"]["audit"]["belly_pad_mu"], sorted(set(report["asset"]["audit"]["foot_mu"])))]
    lines.append("asset audit problems: %s" % (report["asset"]["problems"] or "none"))
    for label, rows in report["tilt_holds"].items():
        for r in rows:
            lines.append("tilt %-18s %5.1f deg  slid=%-5s predicted_slide=%-5s moved=%+.3f m  a_obs=%s a_pred=%s mu_forces=%s" % (
                label, r["angle_deg"], r["slid"], r["predicted_slides"], r["displacement_m"],
                "%.3f" % r["observed_acceleration"] if "observed_acceleration" in r else "-",
                "%.3f" % r["predicted_acceleration"] if "observed_acceleration" in r else "-",
                "%.4f" % r["observed_mu_from_forces"] if "observed_mu_from_forces" in r else "-"))
    for label, rows in report["acceleration"].items():
        for r in rows:
            lines.append("accel %-18s a_tray=%.2f limit=%.2f slipped=%-5s cargo_a=%.2f F_on_cargo=%.2f N servo-side=%.2f N" % (
                label, r["tray_acceleration"], r["limit_mu_g"], r["slipped"], r["cargo_acceleration"],
                r["friction_force_x_N"], r["reaction_from_servo_x_N"]))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="one tilt angle, two accelerations, no matrix")
    p.add_argument("--asset", type=Path)
    p.add_argument("--legacy-asset", type=Path, help="optional pre-material asset for the old-vs-new audit")
    p.add_argument("--json", type=Path, default=OUT)
    a = p.parse_args()
    report = run(a.quick, a.legacy_asset, a.asset)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(summarize(report))
    print("wrote", a.json)


if __name__ == "__main__":
    main()
