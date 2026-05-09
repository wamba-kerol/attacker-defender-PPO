# Edge-SDN-v4 — Déception Dynamique vs Attaquant PPO Autonome

Implémentation complète du cadre formel décrit dans le rapport technique
"Déception Dynamique contre des Bots Autonomes basés sur l'Apprentissage par
Renforcement dans les Environnements Edge Computing Orchestrés par SDN".

## Architecture

```
Edge-SDN-v4/
├── agents/              # PPO attaquant, défenseur, self-play runner
├── configs/             # YAML : réseau, scénario 1 IoT, scénario 2 Edge
├── core/                # Moteur déception, MTD, table de récompenses
├── data/
│   ├── logs/            # TensorBoard / monitor (généré)
│   ├── models/          # *.zip PPO (généré)
│   └── results/         # CSV + figures PNG (généré)
├── envs/                # Environnement Gymnasium + composants
│   ├── components/      # IoT, Edge, SDN controller (logiques)
│   └── mininet_bridge.py  # Bridge Mininet/Ryu — actif pendant l'entraînement
├── evaluation/          # Métriques + plots
├── policies/            # Politiques rule-based (statique, adaptative)
├── tests/               # Tests basiques
├── training/            # Scripts des 3 phases + callbacks
├── main.py              # Orchestrateur
├── mininet_topo.py      # Topologie Mininet (lancée automatiquement si disponible)
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Mininet et Ryu sont **détectés automatiquement** au démarrage de l'entraînement.
S'ils sont présents, le réseau réel est lancé et synchronisé. S'ils sont absents,
l'entraînement continue en simulation pure — les résultats sont identiques.

Pour activer l'intégration réseau réelle :

```bash
sudo apt install mininet
pip install ryu
```

## Pipeline d'entraînement (3 phases)

```bash
# Tout enchaîner (scénario 1 IoT par défaut)
python main.py

# Test rapide (~3-5 min)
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

## Intégration Mininet / Ryu pendant l'entraînement

À chaque lancement de `main.py`, un `MininetBridge` est instancié et partagé
entre tous les environnements Gym des 3 phases. Si Mininet et `ryu-manager`
sont présents sur le système :

1. Ryu est lancé (`simple_switch_13` + `ofctl_rest`) sur le port 6633 (OpenFlow)
   et 8080 (REST).
2. La topologie Mininet (`mininet_topo.py`) est lancée en arrière-plan.
3. Chaque action défenseur réussie est synchronisée vers le réseau réel via
   des règles Flow-Mod OpenFlow (appels REST non-bloquants).

### Actions synchronisées selon le scénario

| Action | Scénario 1 (IoT) | Scénario 2 (Edge) |
|--------|-----------------|-------------------|
| Honeypot IoT | ✗ non déployé réseau | ✗ non déployé réseau |
| Honeypot Edge | — | ✓ Flow-Mod installé |
| MTD IoT | ✓ Flow-Mod installé | ✓ Flow-Mod installé |
| MTD Edge | ✓ Flow-Mod installé | ✓ Flow-Mod installé |
| Reset épisode | ✓ flush Flow-Mods | ✓ flush Flow-Mods |

> **Scénario 1 — IoT** : seul le MTD est synchronisé vers Mininet/Ryu.
> Les honeypots IoT restent une abstraction logique dans le simulateur ;
> le réseau réel ne reçoit pas de règle de redirection pour ces nœuds.

Les récompenses et métriques RL ne sont **jamais** affectées par le réseau réel :
le bridge ne réinjecte aucune donnée dans le simulateur. Les résultats sont
donc identiques avec ou sans Mininet.

## Résultats

Tous les graphes sont produits automatiquement dans `data/results/` :

- `fig_01_ttc_evolution.png`       — Time-To-Compromise par phase
- `fig_02_rewards_attacker.png`    — Récompenses attaquant
- `fig_03_rewards_defender.png`    — Récompenses défenseur
- `fig_04_defense_success.png`     — Taux de succès défensif par phase
- `fig_05_deception_metrics.png`   — Captures HP + invalidations MTD
- `fig_06_overhead_latency.png`    — Coût défensif (ressources, latence)
- `fig_07_alerts_distribution.png` — Distribution des alertes SDN
- `fig_08_metrics_radar.png`       — Profil normalisé des phases
- `fig_09_action_distribution.png` — Répartition des actions
- `fig_10_ttc_boxplot.png`         — Distribution TTC par phase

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
| §6.3 Bonus d'entropie (Eq. 11) | `hyperparams.yaml ent_coef` |
| Algorithm 1 (Adaptive Defense) | `policies/defender_policy.py` |
| Eq. 13 Pool d'adversaires | `agents/self_play_runner.py` |
| Bridge réseau réel | `envs/mininet_bridge.py` |

## Tests

```bash
python -m pytest tests/ -v
```
