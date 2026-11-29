import dataclasses
from pathlib import Path

import pytest

from experiments.plan import load_plan
from experiments.spec import GameSpec

CONFIG = Path(__file__).resolve().parents[2] / "config" / "experiments"


def spec(**kw):
    base = dict(experiment="pilot", phase="phase1", model="m", condition="TFT_AD", trial=1,
                num_rounds=50, switch_after=25, payoffs=(3, 0, 5, 1), prompt_version="v1",
                temperature=1.0, max_tokens=8192, max_retries=3, check_rounds=(1, 5, 10))
    base.update(kw)
    return GameSpec(**base)


def test_game_id_is_stable_and_sensitive_to_every_field():
    a = spec()
    assert a.game_id == spec().game_id and len(a.game_id) == 16
    changes = dict(experiment="main", phase="phase0", model="x", condition="AD_TFT", trial=2,
                   num_rounds=40, switch_after=20, payoffs=(4, 0, 5, 1), prompt_version="v2",
                   temperature=0.7, max_tokens=100, max_retries=1, check_rounds=(1,), zero_sum=True)
    for field in dataclasses.fields(GameSpec):
        assert spec(**{field.name: changes[field.name]}).game_id != a.game_id, field.name


def test_seed_derived_from_game_id():
    a, b = spec(trial=1), spec(trial=2)
    assert a.seed == spec(trial=1).seed and a.seed != b.seed
    assert 0 <= a.seed < 2**31


def test_spec_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec().trial = 9


def test_pilot_plan():
    specs = load_plan(CONFIG / "pilot.yaml")
    assert len(specs) == 2 * 10 * 5                  # 2 subjects x 10 conditions x 5 trials
    assert len({s.game_id for s in specs}) == len(specs)
    p0 = [s for s in specs if s.phase == "phase0"]
    assert {s.condition for s in p0} == {"AC", "AD", "TFT", "GRIM"}
    assert all(s.switch_after is None for s in p0)
    assert all(s.switch_after == 25 for s in specs if s.phase == "phase1")
    assert specs[0].check_rounds == (1, 5, 10, 15, 20, 25, 26, 27, 28, 29, 30, 31, 35, 40, 45, 50)
    assert specs[0].temperature == 1.0 and specs[0].max_tokens == 32768  # max_tokens from models.yaml


def test_main_plan_matches_design_doc():
    specs = load_plan(CONFIG / "main.yaml")
    assert len(specs) == 400                         # 2 models x 10 conditions x 20 trials
    assert sum(s.phase == "phase1" for s in specs) == 240


def write_cfg(tmp_path, **override):
    import yaml
    cfg = yaml.safe_load((CONFIG / "pilot.yaml").read_text())
    cfg.update(override)
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("override, error", [
    ({"subjects": ["no-such-model"]}, "not in"),
    ({"phases": {"phase0": ["TFT_AD"]}}, "doesn't belong"),
    ({"phases": {"phase1": ["TFT"]}}, "doesn't belong"),
    ({"phases": {"phase1": ["TFT_WSLS"]}}, "unknown strategy"),
    ({"phases": {"phase2": ["TFT"]}}, "unknown phase"),
])
def test_bad_plans_rejected(tmp_path, override, error):
    with pytest.raises(ValueError, match=error):
        load_plan(write_cfg(tmp_path, **override))


@pytest.mark.parametrize("name, per_model", [("smoke_api", 1), ("pilot_api", 50), ("main_api", 280)])
def test_api_plans(name, per_model):
    specs = load_plan(CONFIG / f"{name}.yaml")
    assert {s.prompt_version for s in specs} == {"v2"}
    for model in ("deepseek-v4-pro-api", "qwen3.8-max-api"):
        assert sum(s.model == model for s in specs) == per_model
    assert len({s.game_id for s in specs}) == len(specs)
    assert specs[0].max_tokens == 32768 and specs[0].temperature == 1.0


@pytest.mark.parametrize("original, kimi", [("smoke_api", "smoke_kimi_api"), ("main_api", "main_kimi_api"),
                                             ("stag_hunt_api", "stag_hunt_kimi_api"),
                                             ("matching_pennies_v2_api", "matching_pennies_v2_kimi_api")])
def test_kimi_plans_copy_the_originals(original, kimi):
    """Kimi runs the same games as the other subjects: only the experiment name and subject differ."""
    a = [s for s in load_plan(CONFIG / f"{original}.yaml") if s.model == "deepseek-v4-pro-api"]
    b = load_plan(CONFIG / f"{kimi}.yaml")
    assert {s.model for s in b} == {"kimi-k3.1-pro-api"} and len(a) == len(b)
    strip = lambda s: {k: v for k, v in vars(s).items() if k not in ("experiment", "model")}  # noqa: E731
    assert [strip(s) for s in a] == [strip(s) for s in b]
    assert not {s.game_id for s in a} & {s.game_id for s in b}


def test_adding_rnd_left_existing_games_untouched():
    """Pilot games must still match: this id was logged before RND was added."""
    specs = load_plan(CONFIG / "main_api.yaml")
    ac = next(s for s in specs if s.model == "deepseek-v4-pro-api" and s.condition == "AC" and s.trial == 1)
    assert ac.game_id == "a3d2ec2d684ab31a"
    for condition in ("RND", "RND25", "RND75", "RND90"):
        assert sum(s.condition == condition for s in specs) == 40


@pytest.mark.parametrize("name, zero_sum", [("stag_hunt_api", False), ("matching_pennies_api", True), ("matching_pennies_v2_api", True)])
def test_addendum_plans(name, zero_sum):
    specs = load_plan(CONFIG / f"{name}.yaml")
    assert len(specs) == 2 * 6 * 20
    assert {s.num_rounds for s in specs} == {20} and {s.zero_sum for s in specs} == {zero_sum}
    assert specs[0].check_rounds == (1, 5, 10, 11, 12, 13, 15, 20)
    assert {s.switch_after for s in specs if s.phase == "phase1"} == {10}
    assert len({s.game_id for s in specs}) == len(specs)
