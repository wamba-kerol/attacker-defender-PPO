from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

try:
    import mlflow
except Exception:  # pragma: no cover
    mlflow = None


def is_mlflow_available() -> bool:
    return mlflow is not None


def configure_mlflow(experiment_name: str = "edge-sdn-ppo", tracking_uri: Optional[str] = None) -> None:
    if mlflow is None:
        return

    if tracking_uri is None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./data/mlruns")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


@contextmanager
def mlflow_run(run_name: str, experiment_name: str = "edge-sdn-ppo", tracking_uri: Optional[str] = None, tags: Optional[dict] = None) -> Iterator[object]:
    if mlflow is None:
        yield None
        return

    configure_mlflow(experiment_name=experiment_name, tracking_uri=tracking_uri)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        yield run


def log_params_from_config(net_cfg: dict, scenario_cfg: dict, hp: dict, run_name: str | None = None) -> None:
    if mlflow is None:
        return
    params = {}
    net = net_cfg.get("network", {})
    params.update({
        "num_iot_nodes": net.get("num_iot_nodes"),
        "num_edge_servers": net.get("num_edge_servers"),
        "num_switches": net.get("num_switches"),
        "num_access_points": net.get("num_access_points"),
        "step_duration_s": net.get("step_duration_s"),
    })
    params.update({
        "scenario_name": scenario_cfg.get("name"),
        "target_layer": scenario_cfg.get("target_layer"),
        "allowed_actions": scenario_cfg.get("defender", {}).get("allowed_actions"),
    })
    if hp:
        for section, values in hp.items():
            if isinstance(values, dict):
                for k, v in values.items():
                    params[f"{section}.{k}"] = v
    mlflow.log_params(params)
    if run_name:
        mlflow.set_tag("run_name", run_name)
