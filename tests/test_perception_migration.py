"""The one-time move from the legacy 49-input policy to the 300-input perceptive layout, and what keeps the two layouts apart (CPU only).

expand_policy_inputs is proved on networks built by the real RSL-RL 5 runner (rsl_rl classes through the workflow's own runner_for) with a trained
Adam state; the CLI rules (--perception-upgrade), load_policy, the schema readers and the promotion statistics run on the real code with fakes
for the simulator, as tests/test_continuous_pipeline.py does."""
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from tensordict import TensorDict

import loadshift_q.promotion_rule as rule
from loadshift_q.training_gate import (ACTOR_INPUTS, LEGACY_ACTOR_INPUTS, LEGACY_LAYOUT, LEGACY_SCHEMA, OBSERVATION_LAYOUT, PIPELINE, SCHEMA, SCHEMAS,
    convert_legacy_flat, digest, expand_policy_inputs, layout_of, read_json, stage_counter, unlock_level, write_json)
from test_continuous_pipeline import curriculum_path, promoted_run, recording_train, run_cli, teacher_file
from test_lenient_gate import STRICT_FAILED, corner_report
from test_promotion_rule import V5, TERRAIN, lineage, record, sweep


@pytest.fixture
def workflow(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "_PROVENANCE", None)
    (tmp_path/"runs/delivery").mkdir(parents=True)
    return module


class VecEnv:
    """The few things the RSL-RL OnPolicyRunner reads from an env."""
    def __init__(self, width, count=8):
        self.num_envs, self.num_actions, self.device, self.cfg = count, 12, "cpu", NS()
        self.unwrapped = NS(cfg=NS(docking_required=True))
        self.obs = TensorDict({"policy": torch.randn(count, width)}, batch_size=[count])

    def get_observations(self):
        return self.obs


def make_runner(workflow, width, seed=0):
    torch.manual_seed(seed)
    return workflow.runner_for(VecEnv(width), None, .0001)


def adam_steps(runner, width, steps=3, extra=None, seed=5):
    """Optimizer steps on a loss that reaches every parameter (mean and std of the actor, the critic), so the Adam state is as full as a trained one."""
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        observation = torch.randn(32, 49, generator=generator)
        if width > 49:observation = torch.cat((observation, torch.randn(32, width-49, generator=generator) if extra is None else extra), 1)
        obs = TensorDict({"policy": observation}, batch_size=[32])
        actor, critic = runner.alg.actor, runner.alg.critic
        actor(obs, stochastic_output=True)  # updates the distribution; the sample is not used, so the loss is the same function of the weights in every runner
        actions = torch.randn(32, 12, generator=generator)
        loss = -actor.get_output_log_prob(actions).mean()+critic(obs).square().mean()+actor(obs).square().mean()
        runner.alg.optimizer.zero_grad();loss.backward();runner.alg.optimizer.step()


def fingerprint(value):
    """The tensor_fingerprint of Trainer.prepare: shapes, dtypes and bytes of every tensor, in key order."""
    import hashlib
    digest = hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):digest.update(str(tuple(x.shape)).encode());digest.update(str(x.dtype).encode());digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):digest.update(str(k).encode());add(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:add(v)
        else:digest.update(repr(x).encode())
    add(value)
    return digest.hexdigest()


def legacy_infos(**extra):
    return dict(schema=LEGACY_SCHEMA, pipeline=PIPELINE, counter_scope="stage", completed_updates=3250, level=0, cargo_mass=8., mission_distance=8.,
        next_episode=900, master_seed=7, migration=None, **extra)


@pytest.fixture
def legacy(workflow, tmp_path):
    runner = make_runner(workflow, 49, seed=1)
    adam_steps(runner, 49)
    path = tmp_path/"legacy.pt"
    runner.current_learning_iteration = 3250
    runner.save(str(path), infos=legacy_infos())
    return NS(runner=runner, path=path, saved=torch.load(path, weights_only=True))


def official_like(tmp_path):
    """A checkpoint in the official RSL-RL 2 flat ANYmal C layout: 48 inputs, 12 actions."""
    generator = torch.Generator().manual_seed(3)
    model = {"std": torch.ones(12)}
    for network, output in (("actor", 12), ("critic", 1)):
        for index, (rows, columns) in zip((0, 2, 4, 6), ((128, 48), (128, 128), (128, 128), (output, 128))):
            model[f"{network}.{index}.weight"] = torch.randn(rows, columns, generator=generator)*.1
            model[f"{network}.{index}.bias"] = torch.randn(rows, generator=generator)*.1
    path = tmp_path/"official.pt"
    torch.save({"model_state_dict": model}, path)
    return path


# ---- expand_policy_inputs -------------------------------------------------------------------------------------------------------------

def test_the_real_checkpoint_layout_is_what_the_expansion_expects(legacy):
    saved = legacy.saved
    assert list(saved) == ["actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos"]
    assert list(saved["actor_state_dict"]) == ["distribution.std_param"]+[f"mlp.{i}.{p}" for i in (0, 2, 4, 6) for p in ("weight", "bias")]
    assert tuple(saved["actor_state_dict"]["mlp.0.weight"].shape) == (128, 49) and tuple(saved["critic_state_dict"]["mlp.0.weight"].shape) == (128, 49)
    state = saved["optimizer_state_dict"]["state"]
    assert sorted(state) == list(range(17)) and saved["optimizer_state_dict"]["param_groups"][0]["params"] == list(range(17))
    assert tuple(state[1]["exp_avg"].shape) == (128, 49) and tuple(state[9]["exp_avg_sq"].shape) == (128, 49)  # actor and critic first weights


def test_the_expansion_appends_zero_columns_and_copies_everything_else_bitwise(legacy):
    before = copy.deepcopy(legacy.saved)
    expanded = expand_policy_inputs(legacy.saved)
    assert all(torch.equal(a, b) for k in ("actor_state_dict", "critic_state_dict") for a, b in zip(legacy.saved[k].values(), before[k].values()))  # input untouched
    for kind in ("actor_state_dict", "critic_state_dict"):
        assert list(expanded[kind]) == list(before[kind])
        for key, tensor in expanded[kind].items():
            if key == "mlp.0.weight":
                assert tuple(tensor.shape) == (128, 300) and torch.equal(tensor[:, :49], before[kind][key]) and not tensor[:, 49:].any()
            else:
                assert torch.equal(tensor, before[kind][key])
    assert expanded["iter"] == before["iter"] == 3250 and expanded["infos"] == before["infos"]
    old, new = before["optimizer_state_dict"], expanded["optimizer_state_dict"]
    assert new["param_groups"] == old["param_groups"] and sorted(new["state"]) == sorted(old["state"])
    for index, entry in old["state"].items():
        assert torch.equal(new["state"][index]["step"], entry["step"])  # the step counts, so the Adam bias correction, continue
        for moment in ("exp_avg", "exp_avg_sq"):
            if index in (1, 9):
                padded = new["state"][index][moment]
                assert tuple(padded.shape) == (128, 300) and torch.equal(padded[:, :49], entry[moment])
                if moment == "exp_avg":assert not padded[:, 49:].any()
                else:assert torch.equal(padded[:, 49:], entry[moment].mean(1, keepdim=True).expand(-1, 251))  # each row's mean: no Adam warm-up burst
            else:
                assert torch.equal(new["state"][index][moment], entry[moment])
    expanded["actor_state_dict"]["mlp.2.weight"].add_(1.)  # an independent copy: the source is not aliased
    assert torch.equal(legacy.saved["actor_state_dict"]["mlp.2.weight"], before["actor_state_dict"]["mlp.2.weight"])


def test_the_migrated_policy_gives_the_old_actions_and_values_for_any_new_inputs(workflow, legacy):
    migrated = make_runner(workflow, ACTOR_INPUTS, seed=9)
    loaded = workflow.load_policy(migrated, legacy.path, upgrade=True)  # the real load path: strict load of the expanded weights and optimizer state
    assert migrated.current_learning_iteration == 3250 and tuple(loaded["actor_state_dict"]["mlp.0.weight"].shape) == (128, 300)
    restored = migrated.alg.save()  # Trainer.prepare compares exactly this with what load_policy returned, and refuses a continuation that differs
    assert all(fingerprint(loaded[key]) == fingerprint(restored[key]) for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"))
    generator = torch.Generator().manual_seed(8)
    old = torch.randn(1000, 49, generator=generator)
    new = torch.cat((old, torch.randn(1000, 251, generator=generator)*10.), 1)  # arbitrary, even large, values in the 251 new inputs
    actor_before, actor_after = legacy.runner.alg.actor(TensorDict({"policy": old}, batch_size=[1000])), migrated.alg.actor(TensorDict({"policy": new}, batch_size=[1000]))
    value_before, value_after = legacy.runner.alg.critic(TensorDict({"policy": old}, batch_size=[1000])), migrated.alg.critic(TensorDict({"policy": new}, batch_size=[1000]))
    assert torch.allclose(actor_before, actor_after, atol=1.e-6) and torch.allclose(value_before, value_after, atol=1.e-6)
    assert torch.equal(migrated.alg.actor.distribution.std_param, legacy.runner.alg.actor.distribution.std_param)  # exploration noise unchanged
    # Adam accepted the expanded state for the new parameters, and one more step moves the old weights exactly as the legacy optimizer would.
    state = migrated.alg.optimizer.state_dict()["state"]
    assert tuple(state[1]["exp_avg"].shape) == (128, 300) and tuple(state[9]["exp_avg_sq"].shape) == (128, 300)
    extra = torch.randn(32, 251)
    adam_steps(legacy.runner, 49, steps=1, seed=21);adam_steps(migrated, 300, steps=1, extra=extra, seed=21)
    for kind in ("actor", "critic"):
        for key, tensor in getattr(legacy.runner.alg, kind).state_dict().items():
            moved = getattr(migrated.alg, kind).state_dict()[key]
            assert torch.allclose(moved[:, :49] if key == "mlp.0.weight" else moved, tensor, atol=1.e-6), (kind, key)
    assert migrated.alg.actor.state_dict()["mlp.0.weight"][:, 49:].abs().max() > 0  # the new inputs started to learn


def test_an_unexpected_layout_is_refused(legacy):
    good = legacy.saved
    for old_dim, new_dim in ((48, 300), (49, 49), (300, 49)):
        with pytest.raises(ValueError):expand_policy_inputs(good, old_dim, new_dim)
    with pytest.raises(ValueError):expand_policy_inputs(expand_policy_inputs(good))  # already 300 inputs: not expanded twice
    for broken in ({}, {**good, "actor_state_dict": None}, {k: v for k, v in good.items() if k != "optimizer_state_dict"}, [good]):
        with pytest.raises(ValueError):expand_policy_inputs(broken)
    extra_buffer = copy.deepcopy(good)
    extra_buffer["actor_state_dict"]["obs_normalizer._mean"] = torch.zeros(1, 49)  # a normalizer would shift the optimizer indices
    with pytest.raises(ValueError, match="Unexpected actor_state_dict"):expand_policy_inputs(extra_buffer)
    no_first = copy.deepcopy(good);del no_first["critic_state_dict"]["mlp.0.weight"]
    with pytest.raises(ValueError, match="critic_state_dict"):expand_policy_inputs(no_first)
    two_groups = copy.deepcopy(good)
    two_groups["optimizer_state_dict"]["param_groups"].append({"params": []})
    with pytest.raises(ValueError, match="optimizer"):expand_policy_inputs(two_groups)
    shifted = copy.deepcopy(good)
    shifted["optimizer_state_dict"]["param_groups"][0]["params"] = list(range(1, 18))
    with pytest.raises(ValueError, match="optimizer"):expand_policy_inputs(shifted)
    wrong_moment = copy.deepcopy(good)
    wrong_moment["optimizer_state_dict"]["state"][1]["exp_avg"] = torch.zeros(128, 10)
    with pytest.raises(ValueError, match="does not match"):expand_policy_inputs(wrong_moment)
    fresh = copy.deepcopy(good)
    fresh["optimizer_state_dict"]["state"] = {}  # an optimizer that never stepped has nothing to widen
    assert tuple(expand_policy_inputs(fresh)["actor_state_dict"]["mlp.0.weight"].shape) == (128, 300) and expand_policy_inputs(fresh)["optimizer_state_dict"]["state"] == {}


def test_a_checkpoint_dict_saved_on_the_gpu_keeps_its_device_and_dtype(legacy):
    expanded = expand_policy_inputs(legacy.saved)
    assert expanded["actor_state_dict"]["mlp.0.weight"].dtype == legacy.saved["actor_state_dict"]["mlp.0.weight"].dtype == torch.float32
    assert expanded["optimizer_state_dict"]["state"][1]["exp_avg"].dtype == torch.float32 and expanded["actor_state_dict"]["mlp.0.weight"].device.type == "cpu"


# ---- load_policy ----------------------------------------------------------------------------------------------------------------------

def test_load_policy_is_strict_about_which_layout_goes_where(workflow, legacy, tmp_path):
    with pytest.raises(ValueError, match="--perception-upgrade"):workflow.load_policy(make_runner(workflow, 300), legacy.path)  # legacy into 300: only by migration
    replay = make_runner(workflow, 49, seed=4)
    loaded = workflow.load_policy(replay, legacy.path)  # legacy into 49: replaying and evaluating a frozen legacy policy
    assert loaded["infos"]["schema"] == LEGACY_SCHEMA and replay.current_learning_iteration == 3250
    assert torch.equal(replay.alg.actor.state_dict()["mlp.0.weight"], legacy.saved["actor_state_dict"]["mlp.0.weight"])
    migrated_file = tmp_path/"migrated.pt"
    migrated = make_runner(workflow, 300)
    workflow.load_policy(migrated, legacy.path, upgrade=True)
    record = {"kind": "perception-upgrade", "from_schema": LEGACY_SCHEMA, "to_schema": SCHEMA, "added": ["goal_relative:4", "height_scan:247"], "previous": None}
    migrated.save(str(migrated_file), infos={**legacy_infos(), "schema": SCHEMA, "migration": record})  # what the migrated learner saves
    assert torch.load(migrated_file, weights_only=True)["infos"]["migration"] == record  # the record is plain data: every reader can load it
    fresh = make_runner(workflow, 300, seed=6)
    workflow.load_policy(fresh, migrated_file)  # a perceptive checkpoint loads strictly, with no flag
    assert fresh.current_learning_iteration == 3250 and torch.equal(fresh.alg.actor.state_dict()["mlp.0.weight"], migrated.alg.actor.state_dict()["mlp.0.weight"])
    workflow.load_policy(make_runner(workflow, 300, seed=7), migrated_file, upgrade=True)  # the flag is ignored for a source that needs no migration
    with pytest.raises(ValueError, match="does not fit"):workflow.load_policy(make_runner(workflow, 49), migrated_file)  # perceptive into 49: never
    odd = tmp_path/"odd.pt"
    migrated.save(str(odd), infos={"schema": "delivery48-flat-v0"})
    with pytest.raises(ValueError, match="schema mismatch"):workflow.load_policy(make_runner(workflow, 300), odd)


def test_the_official_policy_is_padded_to_the_width_of_its_network_and_ignores_the_new_inputs(workflow, tmp_path):
    official = official_like(tmp_path)
    saved = torch.load(official, weights_only=True)
    converted = convert_legacy_flat(saved, docking=True, inputs=300)
    weight = converted["actor_state_dict"]["mlp.0.weight"]
    assert tuple(weight.shape) == (128, 300) and torch.equal(weight[:, :48], saved["model_state_dict"]["actor.0.weight"]) and not weight[:, 48:].any()
    assert tuple(convert_legacy_flat(saved, docking=True)["actor_state_dict"]["mlp.0.weight"].shape) == (128, 49)  # the default is unchanged
    assert tuple(convert_legacy_flat(saved, docking=False, inputs=48)["critic_state_dict"]["mlp.0.weight"].shape) == (128, 48)  # the baseline's 48
    with pytest.raises(ValueError):convert_legacy_flat(saved, docking=True, inputs=48)
    padded = make_runner(workflow, 300)
    workflow.load_policy(padded, official, True)
    assert padded.current_learning_iteration == 0
    # The teacher the learner really uses: a one-world 49-input view of the env, applied to the first 49 columns of the 300-input observation.
    env = VecEnv(300, count=16)
    view = workflow.TeacherView(env, LEGACY_ACTOR_INPUTS)
    teacher = workflow.runner_for(view)
    workflow.load_policy(teacher, official, True)
    assert tuple(teacher.alg.storage.observations.batch_size) == (32, 1)  # no second 16-world (12288 in training) rollout storage
    lean = workflow.teacher_policy(teacher.get_inference_policy("cpu"))
    obs = env.get_observations()
    assert torch.allclose(lean(obs), padded.get_inference_policy("cpu")(obs), atol=1.e-6)
    assert lean(obs).shape == (16, 12)


# ---- the CLI rules of --perception-upgrade --------------------------------------------------------------------------------------------

def stopped_run(tmp_path, name, schema, *, count=3250, **extra):
    run = tmp_path/"runs/delivery"/name;run.mkdir(parents=True)
    pt = run/f"interrupt_{count}.pt"
    torch.save({"iter": count, "infos": dict(schema=schema, pipeline=PIPELINE, counter_scope="stage", completed_updates=count, level=0, cargo_mass=8.,
        mission_distance=8., next_episode=900, master_seed=7, **extra)}, pt)
    write_json(run/"state.json", {"status": "awaiting_correction", "completed_updates": count, "level": 0, "checkpoint": str(pt)})
    return run, pt


def test_continuing_a_legacy_checkpoint_needs_the_flag_and_then_records_the_migration(workflow, tmp_path, monkeypatch, capsys):
    teacher_file(workflow, tmp_path, monkeypatch);seen = []
    recording_train(workflow, monkeypatch, seen)
    run, pt = stopped_run(tmp_path, "legacy", LEGACY_SCHEMA)
    with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, "continue", "--run", str(run))
    error = capsys.readouterr().err
    assert seen == [] and "--perception-upgrade" in error and LEGACY_SCHEMA in error  # a clear refusal, nothing started
    run_cli(workflow, monkeypatch, "continue", "--run", str(run), "--perception-upgrade")
    (args,) = seen
    migration = args["migration"]
    assert {k: v for k, v in migration.items() if k != "recorded_at"} == {"kind": "perception-upgrade", "from_schema": LEGACY_SCHEMA, "to_schema": SCHEMA,
        "from_actor_inputs": 49, "to_actor_inputs": 300, "added": ["goal_relative:4", "height_scan:247"], "init": "zero input columns, Adam exp_avg zero, exp_avg_sq row mean of the old columns",
        "progress_cap": "speed_for_level"} and migration["recorded_at"]
    # Everything a normal continue keeps is kept: the count, the episode, the seed, the mass, the distance and the source policy.
    assert (args["start_completed"], args["episode_start"], args["seed"], args["cargo_mass"], args["distance"], args["recovery_attempts"], args["level"]) == (3250, 900, 7, 8., 8., 1, 0)
    assert args["source"] == pt.resolve() and args["pretrained"] is False and args["rollback"] is None and args["perception"] is True


def test_a_perceptive_checkpoint_continues_normally_and_the_flag_is_for_legacy_only(workflow, tmp_path, monkeypatch, capsys):
    teacher_file(workflow, tmp_path, monkeypatch);seen = []
    recording_train(workflow, monkeypatch, seen)
    run, pt = stopped_run(tmp_path, "current", SCHEMA)
    run_cli(workflow, monkeypatch, "continue", "--run", str(run))  # no flag: a perceptive checkpoint loads strictly
    assert seen[0]["migration"] is None and seen[0]["start_completed"] == 3250 and seen[0]["perception"] is True
    other, _ = stopped_run(tmp_path, "current2", SCHEMA)
    with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, "continue", "--run", str(other), "--perception-upgrade")
    assert f"applies only to a {LEGACY_SCHEMA} policy" in capsys.readouterr().err and len(seen) == 1
    for mode in ("train", "evaluate", "baseline", "resume"):
        with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, mode, "--run", str(tmp_path/"runs/delivery"/f"x-{mode}"), "--perception-upgrade")
        assert "continue/correct only" in capsys.readouterr().err
    assert len(seen) == 1


def test_correct_migrates_a_legacy_rollback_policy_and_a_teacher_rollback_cannot_be_migrated(workflow, tmp_path, monkeypatch, capsys):
    teacher = teacher_file(workflow, tmp_path, monkeypatch);seen = []
    recording_train(workflow, monkeypatch, seen)
    run, failed = stopped_run(tmp_path, "failed", LEGACY_SCHEMA, count=3300)
    older = run/"model_3000.pt"
    torch.save({"iter": 3000, "infos": dict(legacy_infos(), completed_updates=3000)}, older)
    with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, "correct", "--run", str(run), "--checkpoint", str(older))
    assert "--perception-upgrade" in capsys.readouterr().err and seen == []
    again, failed = stopped_run(tmp_path, "failed2", LEGACY_SCHEMA, count=3300)
    older = again/"model_3000.pt"
    torch.save({"iter": 3000, "infos": dict(legacy_infos(), completed_updates=3000)}, older)
    run_cli(workflow, monkeypatch, "correct", "--run", str(again), "--checkpoint", str(older), "--perception-upgrade")
    (args,) = seen
    assert args["migration"]["kind"] == "perception-upgrade" and args["start_completed"] == 3300 and args["rollback"]["restored_policy_count"] == 3000
    assert args["rollback"]["kind"] == "correct-rollback" and args["source"] == older.resolve()  # the rollback and the migration are recorded side by side
    third, _ = stopped_run(tmp_path, "failed3", LEGACY_SCHEMA, count=3300)
    with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, "correct", "--run", str(third), "--checkpoint", str(teacher), "--perception-upgrade")
    assert "official teacher" in capsys.readouterr().err and len(seen) == 1


def test_an_earlier_migration_record_is_kept_beside_the_perception_upgrade(workflow, tmp_path, monkeypatch):
    teacher_file(workflow, tmp_path, monkeypatch);seen = []
    recording_train(workflow, monkeypatch, seen)
    run, _ = stopped_run(tmp_path, "mission", LEGACY_SCHEMA)
    run_cli(workflow, monkeypatch, "continue", "--run", str(run), "--mission-upgrade", "--perception-upgrade")
    migration = seen[0]["migration"]
    assert migration["kind"] == "perception-upgrade" and migration["previous"]["kind"] == "mission-contract-upgrade"  # neither record replaces the other
    run, _ = stopped_run(tmp_path, "earlier", LEGACY_SCHEMA, migration={"kind": "mission-contract-upgrade", "from_distance": 2., "to_range": [5., 8.]})
    run_cli(workflow, monkeypatch, "continue", "--run", str(run), "--perception-upgrade")
    assert seen[1]["migration"]["previous"]["kind"] == "mission-contract-upgrade"
    # A restart before the first save upgrades again: its own earlier record is replaced, not nested.
    run, _ = stopped_run(tmp_path, "again", LEGACY_SCHEMA, migration={"kind": "perception-upgrade", "previous": {"kind": "legacy-stage1"}})
    run_cli(workflow, monkeypatch, "continue", "--run", str(run), "--perception-upgrade")
    assert seen[2]["migration"]["previous"] == {"kind": "legacy-stage1"}


def test_resume_refuses_a_legacy_start_policy_before_it_consumes_the_handoff(workflow, tmp_path, monkeypatch, capsys):
    run = promoted_run(tmp_path);teacher_file(workflow, tmp_path, monkeypatch);seen = []
    recording_train(workflow, monkeypatch, seen)
    infos = torch.load(run/"interrupt_9.pt", weights_only=True)["infos"]
    torch.save({"iter": 9, "infos": {**infos, "schema": LEGACY_SCHEMA}}, run/"interrupt_9.pt")
    with pytest.raises(SystemExit):run_cli(workflow, monkeypatch, "resume", "--run", str(run))
    assert LEGACY_SCHEMA in capsys.readouterr().err and seen == []
    assert "consumed_by" not in (read_json(run/"stage-handoff.json") or {}) and unlock_level(read_json(curriculum_path(tmp_path))) == 0  # nothing was committed
    torch.save({"iter": 9, "infos": infos}, run/"interrupt_9.pt")
    (run/"stage-handoff.json").unlink()  # the refused attempt wrote one that names the legacy file's hash; the handoff is derived again
    run_cli(workflow, monkeypatch, "resume", "--run", str(run))  # the same run resumes once its policy is perceptive
    assert len(seen) == 1 and seen[0]["perception"] is True


# ---- schema readers and layout bookkeeping ----------------------------------------------------------------------------------------------

def test_readers_of_old_records_accept_both_schemas_and_nothing_else():
    assert SCHEMA == "delivery300-perceptive-v1" and LEGACY_SCHEMA == "delivery49-bellydock-v2" and SCHEMAS == (SCHEMA, LEGACY_SCHEMA)
    legacy = dict(schema=LEGACY_SCHEMA, completed_updates=3250, level=3, counter_scope="stage")
    assert stage_counter(legacy)["stage_updates"] == 3250 and stage_counter({**legacy, "schema": SCHEMA})["stage_updates"] == 3250  # a legacy run can be counted and migrated
    for bad in (None, "old", "delivery48-flat-v0"):
        with pytest.raises(ValueError):stage_counter({**legacy, "schema": bad})
    assert unlock_level({"schema": LEGACY_SCHEMA, "unlocked_level": 3, "requested_by": "user"}) == 3  # the curriculum record outlives the schema change
    assert unlock_level({"schema": SCHEMA, "unlocked_level": 3, "requested_by": "user"}) == 3 and unlock_level({"schema": "old", "unlocked_level": 3, "requested_by": "user"}) == 0
    assert (layout_of(SCHEMA), layout_of(LEGACY_SCHEMA), layout_of(None), layout_of("old")) == (OBSERVATION_LAYOUT, LEGACY_LAYOUT, LEGACY_LAYOUT, LEGACY_LAYOUT)
    assert (OBSERVATION_LAYOUT, LEGACY_LAYOUT, ACTOR_INPUTS, LEGACY_ACTOR_INPUTS) == ("perceptive-300-v1", "legacy-49", 300, 49)


def test_the_lenient_gate_still_reviews_a_sweep_of_a_legacy_policy(tmp_path):
    import hashlib
    from loadshift_q.lenient_gate import lenient_gate
    def resealed(folder, schema):
        report, review = corner_report(folder)
        checkpoint = folder/"model_500.pt"
        torch.save({"infos": {"schema": schema, "completed_updates": 500, "level": 0}}, checkpoint)  # the frozen policy, saved in that schema
        report.pop("evaluation_sha256");report.update(schema=schema, checkpoint_sha256=digest(checkpoint))
        report["evaluation_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
        review.update(checkpoint_sha256=report["checkpoint_sha256"], evaluation_sha256=report["evaluation_sha256"])
        return report, review
    for schema in SCHEMAS:  # a sweep of either layout can be reviewed and promoted on its own evidence
        report, review = resealed(tmp_path/schema, schema)
        gate = lenient_gate(report, review, tmp_path/schema, STRICT_FAILED)
        assert gate["passed"], gate["problems"] or [t["problems"] for t in gate["trials"]]
    report, review = resealed(tmp_path/"old", "delivery48-flat-v0")
    gate = lenient_gate(report, review, tmp_path/"old", STRICT_FAILED)
    assert not gate["passed"] and "not a production sweep" in gate["problems"]


def test_the_stage_gate_counts_only_episodes_of_the_layout_under_test(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    old_rows = [record(2, "full-mission", True) for _ in range(1500)]  # recorded before the field existed: legacy
    new_rows = [{**record(2, "full-mission", i % 10 != 0), "observation_layout": OBSERVATION_LAYOUT} for i in range(1200)]
    run = lineage(tmp_path, {(250, 400): old_rows, (400, 500): new_rows})
    perceptive = rule.training_rates(run, 500, 2, {V5}, {TERRAIN}, {OBSERVATION_LAYOUT})
    assert perceptive[2]["episodes"] == 1200 and perceptive["excluded_layouts"] == {LEGACY_LAYOUT: 1500} and abs(perceptive[2]["success_rate"]-.9) < 1.e-9
    assert rule.training_rates(run, 500, 2, {V5}, {TERRAIN}, {LEGACY_LAYOUT})[2]["episodes"] == 1500
    assert rule.training_rates(run, 500, 2, {V5}, {TERRAIN})[2]["episodes"] == 2700  # without a filter every layout counts, as before
    only_old = lineage(tmp_path, {(250, 500): old_rows}, name="old-only")
    report, calibration, base = sweep(tmp_path/"a", only_old, [True]*4)
    assert rule.evaluate(report, calibration, base, contracts={V5})["passed"]  # a report without a schema is legacy, like the rows
    assert rule.evaluate({**report, "schema": LEGACY_SCHEMA}, calibration, base, contracts={V5})["layouts"] == [LEGACY_LAYOUT]
    legacy_by_new_code = {**report, "schema": SCHEMA, "observation_layout": LEGACY_LAYOUT}  # a legacy policy evaluated by the current code names its layout
    assert rule.evaluate(legacy_by_new_code, calibration, base, contracts={V5})["passed"] and rule.accepted_layouts(legacy_by_new_code) == {LEGACY_LAYOUT}
    perceptive_report = {**report, "schema": SCHEMA}  # the same legacy-only history cannot certify a perceptive policy
    result = rule.evaluate(perceptive_report, calibration, base, contracts={V5})
    assert not result["passed"] and result["layouts"] == [OBSERVATION_LAYOUT] and "observation layout" in result["problems"][0] and LEGACY_LAYOUT in result["problems"][0]
    mixed = lineage(tmp_path, {(250, 500): new_rows+old_rows[:600]}, name="mixed")  # 1200 perceptive + 600 legacy, in one window
    report, calibration, base = sweep(tmp_path/"b", mixed, [True]*4)
    assert rule.evaluate({**report, "schema": SCHEMA}, calibration, base, contracts={V5})["training"][2]["episodes"] == 1200  # the legacy 600 never count
    assert rule.evaluate({**report, "schema": SCHEMA}, calibration, base, contracts={V5}, layouts={OBSERVATION_LAYOUT, LEGACY_LAYOUT})["training"][2]["episodes"] == 1800


def test_a_legacy_certificate_does_not_promote_a_perceptive_run(workflow, tmp_path):
    run = tmp_path/"runs/delivery/live";run.mkdir(parents=True)
    def checkpoint(name, schema):
        torch.save({"iter": 4, "infos": {"schema": schema}}, run/name);return run/name
    def promotion(path):
        return {"from_level": 0, "to_level": 1, "run": str(run), "certified": {"checkpoint_name": path.name, "checkpoint_sha256": digest(path), "stage_updates": 4}}
    trainer = NS(args=NS(level=0, mode="continue"), folder=run, completed=10)
    assert workflow.Trainer.promotion_problem(trainer, promotion(checkpoint("current_4.pt", SCHEMA))) is None
    assert "observation layout" in workflow.Trainer.promotion_problem(trainer, promotion(checkpoint("legacy_4.pt", LEGACY_SCHEMA)))
    opaque = run/"opaque_4.pt";opaque.write_bytes(b"not a checkpoint")
    assert workflow.Trainer.promotion_problem(trainer, promotion(opaque)) is None  # an unreadable file is not guessed at: the other checks decide
    assert workflow.saved_schema(opaque) is None and workflow.saved_schema(run/"current_4.pt") == SCHEMA


def test_evaluation_builds_each_checkpoint_in_its_own_layout(workflow, tmp_path, monkeypatch):
    import checkpoint_workflow
    monkeypatch.setattr(checkpoint_workflow, "prepare_hidden_gl", lambda: None)
    layouts = []
    def fake_trial(local, trial, checkpoint, pretrained, baseline, round_index, abort=None):
        trial.mkdir(parents=True);layouts.append((local.perception, local.level))
        return {"seed": local.seed, "recording": {"complete": True}}
    monkeypatch.setattr(workflow, "run_trial", fake_trial)
    args = NS(gui=False, level=0, seed=7, cargo_mass=8., distance=8., schedule=workflow.Schedule(), perception=True)
    def checkpoint(name, schema):
        path = tmp_path/name;torch.save({"iter": 500, "infos": dict(schema=schema, counter_scope="stage", completed_updates=500, level=0)}, path);return path
    legacy_report = workflow.evaluate(args, checkpoint("legacy.pt", LEGACY_SCHEMA), tmp_path/"evidence-legacy", completed=500)
    current_report = workflow.evaluate(args, checkpoint("current.pt", SCHEMA), tmp_path/"evidence-current", completed=500)
    teacher = official_like(tmp_path)
    baseline_report = workflow.evaluate(args, teacher, tmp_path/"evidence-baseline", pretrained=True, baseline=True, scope="baseline")
    assert [r["observation_layout"] for r in (legacy_report, current_report, baseline_report)] == [LEGACY_LAYOUT, OBSERVATION_LAYOUT, LEGACY_LAYOUT]
    assert {r["schema"] for r in (legacy_report, current_report, baseline_report)} == {SCHEMA}  # a new report is always written in the current schema
    assert [perceptive for perceptive, _ in layouts] == [False]*2+[True]*2+[False]*3  # 2 missions each for a 1-stage sweep; the baseline's 3 stay legacy
    assert workflow.perceptive(NS(perception=True)) and not workflow.perceptive(NS(perception=True), baseline=True) and not workflow.perceptive(NS())
