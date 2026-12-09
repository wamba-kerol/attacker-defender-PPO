import json
import sys
from pathlib import Path

import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sdn_edge.backends import make_backend
from sdn_edge.config import load_config
from sdn_edge.envs import AttackerEnv, DefenderEnv
from sdn_edge.game import DeceptionGame
from sdn_edge.trainer import Trainer, make_model


def test_resume_loads_both_phase3_models_and_training_state(tmp_path):
    cfg = load_config("iot", ["backend.kind=sim"])
    source = tmp_path / "source"
    models_dir = source / "models"
    models_dir.mkdir(parents=True)

    backend = make_backend(cfg, seed=cfg["training"]["seed"])
    game = DeceptionGame(cfg, backend, seed=cfg["training"]["seed"])
    saved_models = {}
    for name, env, ppo_cfg, seed in (
        ("attacker", AttackerEnv(game), cfg["ppo"]["attacker"], cfg["training"]["seed"]),
        ("defender", DefenderEnv(game), cfg["ppo"]["defender"], cfg["training"]["seed"] + 1),
    ):
        model = make_model(env, ppo_cfg, seed, "cpu")
        with th.no_grad():
            next(model.policy.parameters()).add_(0.25)
        optimizer_param = model.policy.optimizer.param_groups[0]["params"][0]
        model.policy.optimizer.state[optimizer_param] = {
            "step": th.tensor(1.0),
            "exp_avg": th.ones_like(optimizer_param),
            "exp_avg_sq": th.full_like(optimizer_param, 2.0),
        }
        model.num_timesteps = 256
        model._n_updates = 11
        model.save(models_dir / f"{name}_phase3")
        saved_models[name] = model
    backend.close()
    (source / "run_meta.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")

    trainer = Trainer(cfg, tmp_path / "continued", verbose=0, resume_from=source)
    try:
        for name, learner in (("attacker", trainer.attacker), ("defender", trainer.defender)):
            assert learner is not None
            assert learner.model.num_timesteps == 256
            assert learner.model._n_updates == 11
            for expected, actual in zip(saved_models[name].policy.parameters(),
                                        learner.model.policy.parameters()):
                assert th.equal(expected, actual)
            optimizer_param = learner.model.policy.optimizer.param_groups[0]["params"][0]
            assert th.equal(
                saved_models[name].policy.optimizer.state[
                    saved_models[name].policy.optimizer.param_groups[0]["params"][0]
                ]["exp_avg"],
                learner.model.policy.optimizer.state[optimizer_param]["exp_avg"],
            )
    finally:
        trainer.rec.close()
        trainer.backend.close()
