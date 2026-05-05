# Edge-SDN-v3 — Déception Dynamique vs Attaquant PPO Autonome

Implémentation complète du cadre formel décrit dans le rapport technique
"Déception Dynamique contre des Bots Autonomes basés sur l'Apprentissage par
Renforcement dans les Environnements Edge Computing Orchestrés par SDN".

## Architecture

```
Edge-SDN-v3/
├── agents/              # PPO attaquant, défenseur, self-play runner
├── configs/             # YAML : réseau, scénario 1 IoT, scénario 2 Edge
├── core/                # Moteur déception, MTD, table de récompenses
├── data/
│   ├── logs/            # TensorBoard / monitor (généré)
│   ├── models/          # *.zip PPO (généré)
│   └── results/         # CSV + figures PNG (généré)
├── envs/                # Environnement Gymnasium + composants
│   └── components/      # IoT, Edge, SDN controller (logiques)
├── evaluation/          # Métriques + plots
├── policies/            # Politiques rule-based (statique, adaptative)
├── tests/               # Tests basiques
├── training/            # Scripts des 3 phases + callbacks
├── main.py              # Orchestrateur
├── mininet_topo.py      # Topologie Mininet pour la démo
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Mininet et Ryu sont optionnels (utilisés pour la démo seulement). L'entraînement
se déroule en simulation pure, ce qui est rapide et stable. La passerelle
`envs/mininet_bridge.py` permet d'envoyer des commandes vers une instance
Mininet+Ryu réelle si tu veux montrer une démo en topologie émulée.

## Pipeline d'entraînement (3 phases)

```bash
# Tout enchaîner (long, ~30-60 min selon CPU) — scénario 1 IoT par défaut
python main.py

# Test rapide (~ 3-5 min)
python main.py --quick

# Scénario 2 (Edge)
python main.py --scenario edge

# Phases individuelles
python main.py --phase 1
python main.py --phase 2
python main.py --phase 3

# Régénérer uniquement les figures depuis les CSV existants
python main.py --plot-only
```

### Phases

| Phase | Description | Mode |
|-------|-------------|------|
| 1 | Attaquant PPO seul, **sans défense active** | `DEFENSE_NONE` |
| 2 | Attaquant PPO vs **défense statique** (honeypots fixes au reset) | `DEFENSE_STATIC` |
| 3 | **Self-play** : PPO attaquant ↔ PPO défenseur dynamique | `DEFENSE_DYNAMIC` |

## Démo Mininet/Ryu

Dans un terminal :

```bash
source ryu-env/bin/activate
ryu-manager ryu.app.simple_switch_13
```

Dans un autre terminal :

```bash
sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5
```

## Résultats

Tous les graphes sont produits automatiquement dans `data/results/` :

- `fig_01_ttc_evolution.png`     — Time-To-Compromise par phase
- `fig_02_rewards.png`           — Récompenses attaquant / défenseur
- `fig_03_defense_success.png`   — Taux de succès par phase
- `fig_04_deception_metrics.png` — HP captures + MTD invalidations
- `fig_05_overhead_latency.png`  — Coût défensif (ressources, latence)
- `fig_06_alerts_distribution.png` — Distribution alerte SDN
- `fig_07_metrics_radar.png`     — Profil normalisé des phases
- `fig_08_sota_comparison.png`   — Comparaison vs Tableau 8 du rapport
- `fig_09_phase_heatmap.png`     — Tableau de bord normalisé
- `fig_10_action_distribution.png` — Répartition des actions

Plus `summary_table.csv` avec les métriques agrégées.

## Mappage rapport → code

| Section / Eq. du rapport | Fichier |
|--------------------------|---------|
| §2 Architecture SDN/Edge/IoT | `envs/components/*` |
| §3.1 Scénario IoT | `configs/scenario1_iot.yaml`, `envs/edge_network_env.py` |
| §3.2 Scénario Edge | `configs/scenario2_edge.yaml`, `envs/edge_network_env.py` |
| §4 MDP individuels (Eq. 1, 2) | `envs/edge_network_env.py::_observe_*` |
| §4.4 Espaces d'action (Eq. 3, 4) | `envs/edge_network_env.py::_decode_*` |
| §5 Récompenses (Eq. 5–8) | `core/reward_table.py`, `envs/edge_network_env.py` |
| §6.2 Objectif PPO clipping (Eq. 9) | `agents/{attacker,defender}_agent.py` (SB3 PPO) |
| §6.3 Bonus d'entropie (Eq. 11) | hyperparams.yaml `ent_coef` |
| Algorithm 1 (Adaptive Defense) | `policies/defender_policy.py::AdaptiveRuleDefenderPolicy` |
| Eq. 13 Pool d'adversaires | `agents/self_play_runner.py` |

## Tests

```bash
python -m pytest tests/ -v
```
