"""League training (self_play.league) : python3 -m pytest tests/test_league.py -q

(a) le pool de ligue est permanent (rien n'est éjecté, contrairement au pool FIFO) ;
(b) league.enabled=false reproduit exactement le code d'origine (épisodes identiques à
    tests/data/golden_edge_s0_original.csv, produit par le trainer AVANT l'ajout de la
    ligue) ; league.enabled=true ne change pas non plus les phases 1 et 2 ;
(c) experiments.py holdout marque correctement seen_in_training.
"""
import contextlib
import csv
import io
import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import pandas as pd
import torch as th

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sdn_edge.backends import make_backend  # noqa: E402
from sdn_edge.config import load_config  # noqa: E402
from sdn_edge.envs import AttackerEnv, DefenderEnv  # noqa: E402
from sdn_edge.game import DeceptionGame  # noqa: E402
from sdn_edge.policies import PPOAttacker  # noqa: E402
from sdn_edge.trainer import LeaguePool, Trainer, make_model  # noqa: E402

GOLDEN = ROOT / "tests" / "data" / "golden_edge_s0_original.csv"
GOLDEN_VERSIONS = ROOT / "tests" / "data" / "golden_edge_s0_original.versions.json"


def _require_golden_versions():
    """La trace de référence n'est reproductible bit à bit qu'avec les mêmes versions
    (torch, numpy, SB3…) : sur une autre installation, le test est ignoré, pas échoué."""
    import platform
    import gymnasium
    import numpy
    import pytest
    import sb3_contrib
    import stable_baselines3
    ref = json.loads(GOLDEN_VERSIONS.read_text())
    cur = dict(python=".".join(sys.version.split()[0].split(".")[:2]), torch=th.__version__,
               numpy=numpy.__version__, stable_baselines3=stable_baselines3.__version__,
               sb3_contrib=sb3_contrib.__version__, gymnasium=gymnasium.__version__,
               machine=platform.machine())
    diff = {k: (ref.get(k), cur[k]) for k in cur if ref.get(k) != cur[k]}
    if diff:
        pytest.skip(f"trace de référence produite avec d'autres versions {diff}")


def _train(run_dir, overrides, phases=(1, 2, 3), episodes=20):
    cfg = load_config("edge", ["backend.kind=sim", "training.seed=0"] + list(overrides))
    with contextlib.redirect_stdout(io.StringIO()):
        tr = Trainer(cfg, Path(run_dir), verbose=0)
        tr.run(list(phases), episodes)
    return tr


def _rows(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.pop("wall_s", None)                       # seule colonne dépendant de l'horloge
    return rows


# ---------------------------------------------------------------- (a)
def test_league_pool_never_evicts():
    pool = LeaguePool(random.Random(0))
    for i in range(20):
        pool.push(object(), f"m{i}")
    for _ in range(100):
        pool.sample()
    assert pool.tags == [f"m{i}" for i in range(20)]


def test_league_is_permanent_during_phase3(tmp_path):
    small = ["ppo.attacker.n_steps=64", "ppo.attacker.batch_size=64",
             "ppo.defender.n_steps=64", "ppo.defender.batch_size=64",
             "training.episodes_phase3=120", "self_play.league.enabled=true",
             "self_play.league.p_league=0.5"]
    tr = _train(tmp_path / "run", small, episodes=5)
    size = tr.cfg["self_play"]["pool_size"]
    # le pool FIFO a bien tourné (plus de pool_size versions), atk_v0 en est sorti…
    assert tr.attacker.updates > size + 1
    assert len(tr.atk_pool.items) == size and "atk_v0" not in [t for t, _ in tr.atk_pool.items]
    # … mais la ligue n'a rien perdu
    assert tr.league.tags == ["phase1", "phase2", "greedy", "random"]
    meta = json.loads((tmp_path / "run" / "league.json").read_text())
    assert meta["members"] == tr.league.tags and meta["applied"]
    # le snapshot de phase 2 est figé : identique au checkpoint, alors que l'attaquant a appris
    from sb3_contrib import MaskablePPO
    saved = MaskablePPO.load(tmp_path / "run" / "models" / "attacker_phase2.zip", device="cpu").policy
    snap = dict(tr.league.items)["phase2"]
    assert isinstance(snap, PPOAttacker)
    for p_saved, p_snap, p_live in zip(saved.parameters(), snap.policy.parameters(),
                                       tr.attacker.model.policy.parameters()):
        assert th.equal(p_saved, p_snap)
    assert any(not th.equal(a, b) for a, b in zip(saved.parameters(), tr.attacker.model.policy.parameters()))
    # des épisodes défenseur ont effectivement été joués contre la ligue
    ep = pd.read_csv(tmp_path / "run" / "episodes.csv")
    league_eps = ep[ep.opponent.astype(str).str.startswith("league_")]
    assert len(league_eps) > 0 and set(league_eps.learner) == {"defender"}


def test_league_phase3_only_with_init_attacker(tmp_path):
    cfg = load_config("edge", ["backend.kind=sim"])
    g = DeceptionGame(cfg, make_backend(cfg, 0), seed=0)
    ckpt = tmp_path / "atk.zip"
    make_model(AttackerEnv(g), cfg["ppo"]["attacker"], 0, "cpu").save(ckpt)
    tr = _train(tmp_path / "run", ["self_play.league.enabled=true", "training.episodes_phase3=4",
                                   f"training.init_attacker={ckpt}"], phases=(3,), episodes=4)
    assert tr.league.tags == ["phase2", "greedy", "random"]          # phase1 ignoré
    assert json.loads((tmp_path / "run" / "league.json").read_text())["missing"] == ["phase1"]


# ---------------------------------------------------------------- (b)
def test_league_disabled_reproduces_original_code(tmp_path):
    _require_golden_versions()
    golden = _rows(GOLDEN)
    tr = _train(tmp_path / "off", ["training.episodes_phase3=40"])
    assert tr.league is None and not (tmp_path / "off" / "league.json").exists()
    assert _rows(tmp_path / "off" / "episodes.csv") == golden       # phases 1, 2 ET 3


def test_league_enabled_keeps_phases_1_2_identical(tmp_path):
    # indépendant des versions : on compare deux runs faits sur la même installation
    _train(tmp_path / "off", ["training.episodes_phase3=40"])
    _train(tmp_path / "on", ["training.episodes_phase3=40", "self_play.league.enabled=true"])
    off, on = _rows(tmp_path / "off" / "episodes.csv"), _rows(tmp_path / "on" / "episodes.csv")
    for ph in ("1", "2"):
        assert [r for r in on if r["phase"] == ph] == [r for r in off if r["phase"] == ph]


# ---------------------------------------------------------------- (c)
def _fake_run(root, league):
    ov = ["backend.kind=sim"] + (["self_play.league.enabled=true"] if league else [])
    cfg = load_config("edge", ov)
    g = DeceptionGame(cfg, make_backend(cfg, 0), seed=0)
    (root / "models").mkdir(parents=True)
    for i, name in enumerate(("attacker_phase1", "attacker_phase2", "attacker_phase3")):
        make_model(AttackerEnv(g), cfg["ppo"]["attacker"], i, "cpu").save(root / "models" / name)
    make_model(DefenderEnv(g), cfg["ppo"]["defender"], 9, "cpu").save(root / "models" / "defender_phase3")
    (root / "run_meta.json").write_text(json.dumps({"config": cfg}))
    return root


def _holdout(run, extra=None):
    import experiments
    a = Namespace(run=str(run), episodes=2, backend="sim", single_agent=None, out=None,
                  extra_attackers=extra, defenders="ppo,none")
    with contextlib.redirect_stdout(io.StringIO()):
        experiments.cmd_holdout(a)
    return pd.read_csv(run / "eval" / "holdout.csv")


def test_holdout_marks_seen_in_training_with_league(tmp_path):
    other = _fake_run(tmp_path / "other_seed", league=True)
    run = _fake_run(tmp_path / "run", league=True)
    d = _holdout(run, extra=str(other / "models" / "attacker_phase3.zip"))
    assert {"seen_in_training", "attacker_key", "league_trained"} <= set(d.columns)
    seen = d[d.defender_key == "ppo"].set_index("attacker_key").seen_in_training.to_dict()
    assert seen == {"coevolved": True, "phase1": True, "phase2": True, "greedy": True, "random": True,
                    "oracle": False, "stealthy": False, "other_seed": False}
    assert d.league_trained.all()
    assert not d[d.seen_in_training].attacker.str.contains("hors pool").any()


def test_holdout_without_league_keeps_original_labels(tmp_path):
    run = _fake_run(tmp_path / "run", league=False)
    d = _holdout(run)
    seen = d[d.defender_key == "ppo"].set_index("attacker_key").seen_in_training.to_dict()
    assert seen == {"coevolved": True, "phase1": False, "phase2": False, "greedy": False,
                    "random": False, "oracle": False, "stealthy": False}
    assert set(d.attacker) == {"co-évolué (fin phase 3)", "PPO gelé fin phase 2 (hors pool)",
                               "PPO gelé fin phase 1 (hors pool)", "scripté oracle", "scripté glouton",
                               "scripté furtif", "aléatoire"}


def test_holdout_league_json_overrides_config(tmp_path):
    # phase 3 seule : phase1 absent de la ligue -> l'attaquant de phase 1 reste inconnu
    run = _fake_run(tmp_path / "run", league=True)
    (run / "league.json").write_text(json.dumps({"members": ["phase2", "greedy", "random"]}))
    d = _holdout(run)
    seen = d[d.defender_key == "ppo"].set_index("attacker_key").seen_in_training.to_dict()
    assert seen["phase1"] is False or seen["phase1"] == 0
    assert seen["phase2"]
