"""How the workflow wires the perceptive layout: the grid of every built world, the layout in every episode row, the manifest wording (CPU, with the
simulator replaced by the stand-ins of tests/test_continuous_pipeline.py)."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from loadshift_q.training_gate import LEGACY_LAYOUT, LEGACY_SCHEMA, OBSERVATION_LAYOUT, SCHEMA, Schedule, read_json
from test_continuous_pipeline import batch_args, native_args, native_standins


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "_PROVENANCE", None)
    (tmp_path/"runs/delivery").mkdir(parents=True)
    return module


def perceptive_standins(workflow, monkeypatch, tmp_path):
    """native_standins plus the three things the perceptive path asks of the physics env: set_height_grid, an observation manager and obs_buf."""
    native = native_standins(workflow, monkeypatch, tmp_path)
    native.calls, native.built = [], []
    env_class = sys.modules["loadshift_q.isaac.delivery"].DeliveryEnv
    place = env_class.set_goal_ground_height
    monkeypatch.setattr(env_class, "set_height_grid", lambda self, grid: native.calls.append(("grid", grid)), raising=False)
    monkeypatch.setattr(env_class, "set_goal_ground_height", lambda self, index, height: (native.calls.append(("goals",)), place(self, index, height))[1])
    monkeypatch.setattr(env_class, "observation_manager", NS(compute=lambda: {"policy": torch.full((4, 300), 7.)}), raising=False)
    monkeypatch.setattr(env_class, "obs_buf", None, raising=False)
    def fake_grid(vertices, faces, resolution=.05, device="cuda:0"):
        native.built.append((np.asarray(vertices).shape, np.asarray(faces).shape, device))
        return NS(tag="grid")
    import loadshift_q.height_map as height_map
    monkeypatch.setattr(height_map, "build_height_grid", fake_grid)
    return native


def test_a_perceptive_world_gets_the_grid_of_its_own_mesh_before_the_goals_and_a_refreshed_first_observation(workflow, tmp_path, monkeypatch):
    native = perceptive_standins(workflow, monkeypatch, tmp_path);folder = tmp_path/"batch";folder.mkdir()
    env = workflow.EpisodeEnv(batch_args(1, perception=True), folder)
    assert native.cfgs[0].perception is True
    assert native.built == [((4, 3), (2, 3), "cpu")]  # the mesh arrays the goal ground is measured on, on the env's device
    assert native.calls[0] == ("grid", None) and native.calls[1][0] == "grid" and native.calls[1][1].tag == "grid"
    assert native.calls[2] == ("goals",)  # a flat plane first, the generated mesh's grid next, then the goals (place_goals)
    assert env.env.obs_buf["policy"].shape == (4, 300)  # the wrapper's reset ran before the grid existed: the cached observation is computed again
    assert env.scenario["observation_layout"] == OBSERVATION_LAYOUT
    # A rebuilt batch is a new env with its own grid: nothing of the closed one is passed on.
    native.script[:] = [([1, 1, 1, 1], [1, 1, 1, 1], [[0., 0.]]*4, [0, 0, 0, 0], [{"world": i, "arrived": True, "cargo_lost": False} for i in range(4)])]
    env.step(torch.ones(4, 3))
    assert len(native.envs) == 2 and native.built == [((4, 3), (2, 3), "cpu")]*2 and [c for c in native.calls if c[0] == "grid"][-1][1].tag == "grid"
    assert {row["observation_layout"] for row in env.history} == {OBSERVATION_LAYOUT}  # every terminal row names the layout it was played in


def test_a_legacy_world_builds_no_grid_and_its_rows_say_legacy(workflow, tmp_path, monkeypatch):
    native = perceptive_standins(workflow, monkeypatch, tmp_path);folder = tmp_path/"legacy";folder.mkdir()
    env = workflow.EpisodeEnv(batch_args(1), folder)  # no perception requested: the 49-input world
    assert native.cfgs[0].perception is False and native.built == [] and not [call for call in native.calls if call[0] == "grid"] and env.env.obs_buf is None
    assert env.scenario["observation_layout"] == LEGACY_LAYOUT
    other = tmp_path/"baseline";other.mkdir()
    baseline = workflow.EpisodeEnv(batch_args(0, perception=True), other, baseline=True)
    assert native.cfgs[-1].perception is False and baseline.scenario["observation_layout"] == LEGACY_LAYOUT  # the unloaded gait baseline never gets the scan
    assert native.built == [] and not [call for call in native.calls if call[0] == "grid"]


def test_the_manifest_states_the_real_layout(workflow, tmp_path):
    folder = tmp_path/"run";folder.mkdir()
    trainer = workflow.Trainer(native_args(start_completed=0, mode="train", schedule=Schedule()), folder, tmp_path/"source.pt")
    trainer.env, trainer.source_hash = NS(num_envs=4, cfg=NS(), env=NS()), "source"
    trainer.write_manifest()
    manifest = read_json(folder/"manifest.json")
    assert manifest["schema"] == SCHEMA
    assert manifest["actor_observations"] == "300 inputs (perceptive-300-v1): 49 legacy inputs + goal_relative 4 + noisy height_scan 247 (sensor-like), simulator base velocity"
    assert "src/loadshift_q/height_map.py" in manifest["code_sha256"]  # the grid builder is part of the recorded code


def test_the_preview_world_has_the_layout_of_the_snapshot_it_shows(workflow):
    import live_viewer
    record = {"level": 3, "cargo_mass": 8., "mission_distance": 8., "master_seed": 7}
    assert live_viewer.preview_args({**record, "schema": SCHEMA}).perception is True
    assert live_viewer.preview_args({**record, "schema": LEGACY_SCHEMA}).perception is False and live_viewer.preview_args(record).perception is False


# ---- Trainer.prepare on the real RSL-RL runner (CPU), with only the simulated env replaced ---------------------------------------------

class PreparedEnv:
    """What Trainer.prepare reads from an EpisodeEnv; the policy observation is the 300-input layout."""
    def __init__(self, args, folder):
        from tensordict import TensorDict
        self.control, self.history, self.episode, self.env = Path(folder)/"control.json", [], args.episode_start or 0, NS(stop_requested=False)
        self.num_envs, self.num_actions, self.device, self.cfg = 8, 12, "cpu", NS(perception=True)
        self.unwrapped = NS(cfg=NS(docking_required=True, perception=True))
        self.observation = TensorDict({"policy": torch.randn(8, 300)}, batch_size=[8])

    def get_observations(self):
        return self.observation

    def close(self):
        pass


def policy_input(tensor):
    from tensordict import TensorDict
    return TensorDict({"policy": tensor}, batch_size=[len(tensor)])


def trainer_for(workflow, tmp_path, monkeypatch, checkpoint, name="new", pretrained=False, **changes):
    """The real Trainer, its env replaced by PreparedEnv, a CPU RSL-RL runner, the official teacher file under the fake root."""
    from test_perception_migration import official_like
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(workflow, "EpisodeEnv", PreparedEnv)
    monkeypatch.setattr(workflow, "log_root", lambda folder: tmp_path/"logs")
    teacher = tmp_path/"assets/pretrained/anymal-c-flat-official.pt"
    if not teacher.exists():
        teacher.parent.mkdir(parents=True);teacher.write_bytes(official_like(tmp_path).read_bytes())
    folder = tmp_path/"runs/delivery"/name;folder.mkdir(parents=True)
    values = dict(start_completed=3250, episode_start=900, mode="continue", distance=8., perception=True);values.update(changes)
    return workflow.Trainer(native_args(**values), folder, checkpoint, pretrained), folder


def migration_record():
    return {"kind": "perception-upgrade", "from_schema": LEGACY_SCHEMA, "to_schema": SCHEMA, "from_actor_inputs": 49, "to_actor_inputs": 300}


def saved_runner(workflow, tmp_path, width, schema, steps=2):
    from test_perception_migration import adam_steps, legacy_infos, make_runner
    runner = make_runner(workflow, width, seed=1 if width == 49 else 2)
    adam_steps(runner, width, steps)
    path = tmp_path/"runs/delivery/old/interrupt_3250.pt";path.parent.mkdir(parents=True)
    runner.current_learning_iteration = 3250
    runner.save(str(path), infos={**legacy_infos(), "schema": schema})
    return runner, path


def test_prepare_migrates_a_legacy_policy_through_the_real_runner_and_keeps_the_exact_preservation_check(workflow, tmp_path, monkeypatch):
    legacy, source = saved_runner(workflow, tmp_path, 49, LEGACY_SCHEMA)
    trainer, folder = trainer_for(workflow, tmp_path, monkeypatch, source, migration=migration_record())
    trainer.prepare()
    preserved = read_json(folder/"startup-preservation.json")
    assert preserved["actor_observation_dim"] == 300 and all(preserved["exact_tensor_and_optimizer_checks"].values())  # policy, critic and Adam state exactly kept
    assert (preserved["start_completed_updates"], preserved["next_episode"], preserved["master_seed"]) == (3250, 900, 7)
    assert (trainer.completed, trainer.window_from, trainer.runner.current_learning_iteration) == (3250, 3250, 3250)
    manifest = read_json(folder/"manifest.json")
    assert manifest["migration"]["kind"] == "perception-upgrade" and manifest["start_completed"] == 3250 and manifest["source_checkpoint_sha256"]
    assert trainer.runner.alg.optimizer.param_groups[0]["lr"] == .0001  # the profile's rate, as for any restart
    # The learner now computes with 300 inputs and the old behaviour; the teacher still sees the first 49 columns of them.
    obs = trainer.obs
    assert torch.allclose(trainer.runner.alg.actor(obs), legacy.alg.actor(policy_input(obs["policy"][:, :49])), atol=1.e-6)
    assert trainer.env.teacher(obs).shape == (8, 12)


def test_prepare_refuses_a_legacy_policy_without_the_migration_and_leaves_a_recoverable_state(workflow, tmp_path, monkeypatch):
    _, source = saved_runner(workflow, tmp_path, 49, LEGACY_SCHEMA, steps=1)
    trainer, folder = trainer_for(workflow, tmp_path, monkeypatch, source)  # no migration record: nothing allows the move
    with pytest.raises(ValueError, match="--perception-upgrade"):trainer.run()
    state = read_json(folder/"state.json")
    assert state["status"] == "awaiting_correction" and state["bootstrap_failed"] is True and state["completed_updates"] == 3250  # the source stays the latest policy


def test_prepare_continues_a_perceptive_checkpoint_strictly_and_starts_a_fresh_run_from_the_padded_teacher(workflow, tmp_path, monkeypatch):
    runner, source = saved_runner(workflow, tmp_path, 300, SCHEMA)
    trainer, folder = trainer_for(workflow, tmp_path, monkeypatch, source)  # no migration: a perceptive checkpoint loads strictly
    trainer.prepare()
    assert all(read_json(folder/"startup-preservation.json")["exact_tensor_and_optimizer_checks"].values()) and trainer.runner.current_learning_iteration == 3250
    assert torch.equal(trainer.runner.alg.actor.state_dict()["mlp.0.weight"], runner.alg.actor.state_dict()["mlp.0.weight"])
    official = tmp_path/"assets/pretrained/anymal-c-flat-official.pt"
    fresh, _ = trainer_for(workflow, tmp_path, monkeypatch, official, name="fresh", pretrained=True, mode="train", start_completed=None, episode_start=None)
    fresh.prepare()  # train from the official policy: 48 trained columns, a zero dock-phase column, zero perception columns
    weight = fresh.runner.alg.actor.state_dict()["mlp.0.weight"]
    assert tuple(weight.shape) == (128, 300) and not weight[:, 48:].any() and weight[:, :48].abs().max() > 0
    assert fresh.runner.alg.actor.distribution.std_param.eq(.15).all() and fresh.runner.current_learning_iteration == 0
    obs = fresh.obs
    assert torch.allclose(fresh.runner.alg.actor(obs), fresh.env.teacher(obs), atol=1.e-6)  # at the start the learner IS the (zero-padded) teacher
