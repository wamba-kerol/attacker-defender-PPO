# Déception adaptative par auto-jeu adversarial — SDN / Edge / IoT (Ryu + Mininet)


*« Adversarial Self-Play for Adaptive Cyber Deception Against Reinforcement Learning-Based
Bots in SDN-Enabled Edge Networks »* et du mémoire associé.

- **Ryu est le contrôleur SDN réel** : il maintient la table T_MTD (Eq. 1), installe les
  Flow-Mod de mutation, de leurre et d'isolation, mesure la latence de reconfiguration
  (jusqu'aux `BarrierReply`) et fournit les statistiques OpenFlow `f_flow`.
- **Mininet émule la topologie de 32 nœuds** et l'attaquant y émet de **vrais paquets**.
- **Deux agents PPO** (sb3-contrib MaskablePPO, hyperparamètres de la Table 4) s'affrontent
  dans le **même épisode du même réseau**, selon le protocole en 3 phases de l'article.
- Chaque métrique est suivie **épisode par épisode** (console, CSV, TensorBoard, MLflow,
  trace pas-à-pas, tableau de bord temps réel).

---

## 1. Ce qui a été corrigé par rapport à l'ancien code

| Ancien code | Ici |
|---|---|
| L'entraînement tournait dans une simulation Python ; Mininet/Ryu recevaient des appels « fire-and-forget » dont le résultat n'était **jamais** réinjecté (« métriques identiques à la version sans Mininet »). | Les actions défensives sont des Flow-Mod réels ; `f_flow` provient des compteurs OpenFlow ; la latence est **mesurée** ; chaque paquet de l'attaquant est vérifié (cohérence jeu/réseau = **100 %** dans nos tests). |
| `simple_switch_13` + `ofctl_rest` ; Ryu s'arrêtait (eventlet ≥ 0.31 incompatible avec Ryu 4.34, reconnexions « Multiple connections », boucles L2). | Application Ryu dédiée, pipeline à 3 tables, acheminement **proactif sans boucle**, versions épinglées (`eventlet==0.30.2`), aucun handler REST ne peut faire tomber Ryu. Mininet attend Ryu et ne le relance/arrête jamais. |
| Script `generate_synthetic_phase1_and_pad_phase2.py` Toutes les courbes viennent d'entraînements réels. |
| 100 IoT / 20 Edge, actions restreintes par scénario, baseline statique non conforme. | 32 nœuds (§5.1.3), espaces d'actions des Eq. (7) et (10), baseline ⌊NE/2⌋ honeypots + MTD périodique. |

---

## 2. Installation (Ubuntu 20.04 / 22.04 / 24.04)

```bash
# Réseau
sudo apt install mininet openvswitch-switch iproute2 iputils-ping
# Contrôleur Ryu (venv dédié Python 3.8/3.9 — Ryu 4.34 ne fonctionne pas au-delà)
./scripts/install_ryu.sh            # crée ryu-env/
# Entraînement (Python 3.10+)
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

Ubuntu 22.04/24.04 n'a pas Python 3.9 : `sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install python3.9 python3.9-venv`
(ou `uv python install 3.9` puis `PYTHON=<chemin> ./scripts/install_ryu.sh`).

Versions validées : Ryu 4.34, eventlet 0.30.2, OVS 3.3, Mininet 2.3, torch 2.x,
stable-baselines3 2.9, sb3-contrib 2.9, gymnasium 1.x. Chaque run écrit les versions
exactes et le matériel dans `run_meta.json` (Reviewer 2, Q4).

---

## 3. Lancement — trois terminaux, dans cet ordre

```bash
# Terminal 1 — Ryu (reste actif en permanence)
./scripts/start_ryu.sh

# Terminal 2 — Mininet (attend Ryu, construit la topologie, reste actif)
sudo ./scripts/start_mininet.sh            # ajouter --cli pour la console Mininet
#   ... [mininet] 8 datapaths connectés à Ryu
#   ... [mininet] trafic légitime IoT -> Edge : perte 0 %, RTT moyen 38.5 ms
#   ... [mininet] agent RPC prêt — vous pouvez lancer l'entraînement

# Vérification (facultatif, ~10 s) : vrais paquets, mutation, leurre, transparence
python3 tests/test_e2e_ryu.py

# Terminal 3 — entraînement des deux agents
python3 train.py --scenario iot  --backend ryu --seed 0
python3 train.py --scenario edge --backend ryu --seed 0
```

Le scénario 1 IoT désactive entièrement les actions et redirections honeypot; seule la
MTD reste disponible. Le
scénario 2 Edge conserve les honeypots.

Pour relancer les trois phases à partir des deux agents déjà entraînés en phase 3 (poids et état PPO),
en reprenant automatiquement la configuration du run et en enregistrant les nouveaux résultats
dans un dossier distinct. `--episodes 3000` lance 3 000 épisodes par phase, soit 9 000 au total :

```bash
python3 train.py --resume runs/scenario1_iot_ryu_s0_20261129-124533 --episodes 3000
```

Les phases 1 et 2 partent elles aussi de l'attaquant appris en phase 3 : ce n'est donc pas un
entraînement « from scratch ». Pour ne continuer que la phase 3, ajouter `--phases 3`.

Ryu et Mininet ne sont **jamais** redémarrés par l'entraînement : chaque `reset()` d'épisode
vide simplement T_MTD via l'API REST (Algorithme 1, l. 4). On peut enchaîner plusieurs runs
sur le même réseau. Si l'un des deux s'arrête, l'entraînement s'interrompt proprement en
sauvegardant les modèles (`models/*_interrupted.zip`).

> **Conteneur / VM sans module noyau OVS** : `sudo ./scripts/start_mininet.sh --datapath user`.
> En cas de résidus d'une ancienne topologie, arrêtez Ryu puis lancez `sudo mn -c` manuellement avant de redémarrer Ryu et Mininet.

**Backend simulé** (même jeu, sans réseau, ~1 000 épisodes/min) pour les 10 graines, les
ablations et la sensibilité : `python3 train.py --scenario iot --backend sim --seed 3`.

Le preset expérimental `configs/edge_high_sensitivity_experimental.yaml` entraîne le
défenseur Edge contre un attaquant gelé avec un IDS très optimiste (`p_scan=0.95`,
capture honeypot garantie, TTL de 80 s). Il peut dépasser 94 % de succès défensif, mais
ce résultat repose principalement sur le réflexe de déception et ne se compare pas aux
résultats du modèle par défaut ni aux hypothèses de l'article. Dans l'évaluation, le PPO
sans réflexe n'atteint que 11–23 % : ne pas attribuer le score du preset au PPO seul.

```bash
python3 train.py --scenario edge --backend sim --seed 0 --phases 3 \
  --config configs/edge_high_sensitivity_experimental.yaml \
  --init-attacker CHEMIN_DU_CHECKPOINT_attacker_phase2.zip
```

Pour l'expérience suivante sur le défenseur, `configs/defender_lr_2e4.yaml` conserve les
réglages de `configs/defender_vf_coef_075.yaml` et double seulement son taux d'apprentissage.
Comparez avec la même graine et le même checkpoint attaquant :
`python3 train.py --scenario iot --backend sim --seed 1 --phases 3 --episodes 6000 --config configs/defender_lr_2e4.yaml --init-attacker CHEMIN_DU_CHECKPOINT.zip`.

---

## 4. Suivre l'entraînement « à la loupe »

| Où | Quoi |
|---|---|
| Console (`-v 2`) | une ligne par épisode : TTC, brèche/tenue, R_atk, R_def, captures, invalidations, latence légitime, latence de reconfiguration, ressources, répartition scan/exploit/pivot/attente ; bilan glissant tous les 25 épisodes ; une ligne par mise à jour PPO (pertes, entropie, KL, clip fraction, variance expliquée) pour **chacun des deux agents** |
| `runs/<run>/episodes.csv` | une ligne par épisode, avec scénario, phase, numéro d'épisode et ~60 métriques (dont les mesures réseau réelles : `real_stale_hits`, `real_honeypot_hits`, `legit_loss`, `probe_consistency`, `reconfig_e2e_ms`, `reset_ms`) |
| `runs/<run>/updates_attacker.csv`, `updates_defender.csv` | chaque mise à jour PPO, avec phase et métriques d'apprentissage |
| `python3 monitor.py runs/<run>` | tableau de bord temps réel (12 panneaux) dans un autre terminal ; `--png live.png` sans écran ; `--text` dans le terminal |
| `tensorboard --logdir runs/<run>/tb` | toutes les courbes |
| `--mlflow` | mêmes métriques + hyperparamètres dans `runs/mlruns` (`mlflow ui --backend-store-uri runs/mlruns`) |
| `--trace` | `trace.jsonl` : chaque pas (actions des deux agents, alertes, nœuds compromis, leurres actifs, récompenses) |

Le délai REST du reset Ryu est configurable séparément (`backend.reset_timeout_s`, 30 s par défaut) ;
les autres requêtes utilisent `backend.request_timeout_s` (5 s par défaut).

À la fin de chaque entraînement lancé avec `train.py`, les figures et résumés sont générés
automatiquement dans `runs/<run>/figures/`. Pour les régénérer manuellement :
`python3 plots.py runs/<run>` (ou plusieurs runs → moyenne ± IC 95 %).
Pour réunir les fragments d'un run interrompu/repris, les passer dans l'ordre avec
`--combine-parts` ; les fragments doivent avoir le même scénario et la même graine.

---

|

### Choix d'interprétation (à signaler dans la révision)

1. **β (« nouvelle information »)** n'est accordé que pour une prise de pied (exploit/pivot
   réussi). Avec β sur chaque scan positif, l'attaquant apprend à balayer tout le réseau pour
   « farmer » +4 par scan au lieu d'attaquer (un attaquant aléatoire obtient alors plus de
   récompense qu'un attaquant efficace) — incompatible avec le TTC de ~10 s de la phase 1.
   Configurable : `rewards.beta_events`.
2. **Algorithme 1** : les lignes 9-13 sont exécutées *après* l'action PPO, comme réflexe
   déclenché au franchissement d'un seuil (`thresholds.mode: reflex`). La variante « masque »
   existe (`mode: mask`). Avec un masque strict, les probabilités de détection du §6.4 laissent
   passer ~28 % des tentatives quel que soit le défenseur.
3. **Redirection des flux suspects** : une source déjà capturée par un leurre (ou au-dessus de
   τ_alert) est ensuite toujours redirigée (`defense.sticky_redirect`).
4. **Observations** : a_alert est par nœud (N) et non par Edge (NE) — l'Algorithme 1 utilise
   a_alert(i) ; l'état attaquant inclut ses empreintes de leurre et ses sessions actives ;
   m_hp / m_mtd donnent la durée de vie restante (∈ [0,1]) au lieu d'un booléen ; l'historique
   h est encodé (type + cible) au lieu de w·|A| one-hot (5·325 = 1625 dimensions).
5. **Masquage d'actions** (MaskablePPO) : c'est PPO, avec les actions invalides masquées
   (exploit d'un nœud non cartographié, pivot sans session…), indispensable avec 325 actions.
6. **Budget d'entraînement** : chaque phase dure 1 000 épisodes par défaut (3 000 au total).
   PPO partant de zéro peut avoir besoin de ~2 000 épisodes pour converger en phase 3 ; pour
   prolonger l'entraînement, utiliser `--episodes 2000` ou plus. La durée des trois phases
   est surchargeable avec `--episodes N` ; sinon, `training.episodes_per_phase` règle les phases
   1-2 et `training.episodes_phase3` la phase 3. Mode d'auto-jeu `mixed` : 50 % des épisodes courant/courant, 25 %/25 %
   contre un adversaire du pool des 5 dernières versions.
7. **TTC** : temps d'épisode en secondes (durées des primitives dans
   `action_duration_s`) ; **censuré à l'horizon** (50 s en S1, 80 s en S2) quand l'attaquant
   échoue. Un TTC « ≈ 50 s » avec 98 % de succès défensif signifie surtout que l'horizon est
   atteint — à dire explicitement dans l'article.

### Calibration

Les paramètres marqués `[CAL]` dans `configs/default.yaml` (durées des primitives, incrément
d'alerte, probabilités d'exploit, de redécouverte, de capture, TTL des leurres…) ne sont pas
donnés par l'article. Ils ont été fixés pour que (a) un attaquant optimal sans défense
compromette en ~8-10 s, (b) la baseline statique soit contournable, (c) une défense
proactive simple existe ; puis **laissés inchangés** pendant les entraînements. Ils sont tous
surchargeables (`--set clé=valeur`) et balayés par `experiments.py sensitivity`.

---

## 6. Résultats obtenus ici (backend sim, 3 graines, à reproduire avec 10)

Régime établi = moyenne des 200 derniers épisodes de chaque phase, moyenne ± IC 95 % (t de
Student) entre graines. Fichiers dans `results_example/`.

| | S1 IoT ph.1 | ph.2 | ph.3 | S2 Edge ph.1 | ph.2 | ph.3 |
|---|---|---|---|---|---|---|
| TTC (s) | 12.0 ± 1.5 | 30.6 ± 3.8 | **41.1 ± 4.9** | 8.9 ± 1.4 | 17.8 ± 2.8 | **47.7 ± 18.4** |
| Succès défensif | 0.00 | 0.36 ± 0.09 | **0.67 ± 0.17** | 0.00 | 0.00 | **0.47 ± 0.35** |
| R_atk / épisode | 48.3 | 24.2 | 9.1 | 49.4 | 43.5 | 11.9 |
| Ressources Edge | 0 | 0.19 | 0.24 | 0 | 0.18 | 0.23 |
| Latence légitime (ms) | 41.0 | 42.0 | 41.7 | 41.0 | 41.7 | 41.6 |

Phase 3 vs phase 2 (t apparié par graine, n = 3) : TTC p = 0.032 (S1) / 0.024 (S2) ;
succès défensif p = 0.035 / 0.029 ; d de Cohen > 3. Wilcoxon exige ≥ 6 graines.

Évaluation hors pool (S1, graine 0, 150 épisodes par case) — succès défensif :

| défenseur \ attaquant | PPO gelé ph.1 | PPO gelé ph.2 | co-évolué | oracle | glouton | furtif | aléatoire |
|---|---|---|---|---|---|---|---|
| **PPO dynamique** | **0.89** | **0.63** | **0.70** | **0.73** | **0.79** | **0.85** | **0.98** |
| statique | 0.39 | 0.41 | 0.20 | 0.15 | 0.37 | 0.57 | 0.97 |
| MTD adaptative à seuils [8] | 0.06 | 0.09 | 0.09 | 0.11 | 0.39 | 0.45 | 0.90 |
| RHM périodique [12] | 0.02 | 0.01 | 0.01 | 0.00 | 0.23 | 0.20 | 0.85 |
| aucune | 0.00 | 0.00 | 0.00 | 0.00 | 0.42 | 0.37 | 0.73 |

Les **tendances** de l'article sont reproduites : TTC sans défense qui décroît (≈ 45 → 12 s en S1, ≈ 40 → 9 s en S2),
effondrement de la baseline statique en S2 (0.24 → 0), défense dynamique qui domine les deux
baselines, récompense attaquant poussée vers 0, latence sous 50 ms. Les **niveaux** de
l'article (0.98 / 0.97) ne sont **pas** atteints avec ce budget : à rapporter tels quels,
ou à présenter comme borne haute après entraînement plus long (`--set training.episodes_phase3=6000`).
La variance entre graines est forte en S2 (une graine sur trois converge nettement moins bien) ; la consommation de ressources est plus élevée que dans l'article (le défenseur appris utilise
beaucoup les leurres, y compris en S1).

Latence réelle mesurée sur Ryu + Mininet (8 datapaths) : reconfiguration 4-12 ms côté
contrôleur (Flow-Mod + barrier sur tous les switches), 5-14 ms de bout en bout ; reset
complet de T_MTD (384 règles) 40-160 ms.

---

## 7. Expériences pour la révision (`experiments.py`)

```bash
python3 experiments.py seeds --scenario iot --n 10 --jobs 2         # Q5 : 10 graines
python3 experiments.py stats "runs/seeds_iot/s*"                      # Q5 : IC95 %, Wilcoxon, t apparié, d de Cohen
python3 experiments.py holdout runs/seeds_iot/s0                      # Q7 + R1 : attaquants hors pool, baselines
python3 experiments.py ablation    --scenario edge --init-attacker runs/seeds_edge/s0/models/attacker_phase2.zip   # Q6
python3 experiments.py sensitivity --scenario iot  --init-attacker runs/seeds_iot/s0/models/attacker_phase2.zip    # Q3
python3 experiments.py ids runs/seeds_iot/s0                          # Q8 : faux positifs / négatifs
python3 experiments.py scaling                                         # Q10 : 32 -> 320 nœuds
python3 experiments.py latency                                         # Q9 : latence réelle (Ryu + Mininet)
```

- **R1 (comparaison à l'état de l'art)** : `holdout` évalue, contre les mêmes attaquants,
  le défenseur PPO, une MTD adaptative à seuils [8], une RHM périodique [12], la baseline
  statique et (option `--single-agent`) un PPO mono-agent entraîné contre un attaquant gelé
  (`--set self_play.mode=defender_only`), configuration des travaux [28, 40].
- **Q2 (pourquoi PPO)** : l'argumentaire de §4.4 reste valable ; le masquage d'actions est un
  argument supplémentaire (325 actions dont la plupart invalides à chaque pas).
- **Q9** : `controller_ms` = réception de la requête → BarrierReply de tous les datapaths
  (traitement contrôleur + envoi + installation) ; `e2e_ms` ajoute l'aller-retour HTTP.
- **Q10** : `scaling` mesure taille des espaces, temps d'inférence du défenseur et nombre de
  règles ; l'espace attaquant croît en N² (37 401 actions à 320 nœuds), celui du défenseur
  linéairement (305).

---

## 8. Arborescence

```
configs/            default.yaml (tout est commenté), scenario1_iot.yaml, scenario2_edge.yaml
ryu_app/            deception_controller.py   (application Ryu)
emulation/          topology.py               (Mininet + agent RPC)
sdn_edge/           topology, game, backends (sim / ryu), envs, policies, trainer, recorder, config
scripts/            install_ryu.sh, start_ryu.sh, start_mininet.sh
tests/              test_game.py (unitaire), test_e2e_ryu.py (réseau réel)
train.py  plots.py  monitor.py  experiments.py
```

Limite connue de l'environnement de développement : le noyau du conteneur utilisé pour les
tests ne fournit pas `netem`, donc les délais de liens TCLink n'y étaient pas appliqués (RTT
réels ~1 ms) ; sur une Ubuntu standard, Mininet applique les délais de `network.link_delays_ms`.
