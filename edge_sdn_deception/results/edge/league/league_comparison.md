# League training — scénario 2 (Edge), backend sim

3 graines (0, 1, 2) × {sans ligue, avec ligue}, phases 1-2 = 1000 épisodes, phase 3 = 6000 épisodes.
Évaluation : `experiments.py holdout --episodes 300 --defenders ppo`, défenseur PPO de phase 3 uniquement.
Moyenne des succès défensifs par graine ± IC 95 % (t de Student, n = 3) ; Δ = avec − sans ; test t apparié par graine.
« vu » = adversaire présent à l'entraînement du défenseur AVEC ligue (le co-évolué l'est dans les deux variantes).

## Attaquants VUS à l'entraînement (avec ligue)

| attaquant | sans ligue | avec ligue | Δ ± IC95 | t | p (apparié) |
|---|---|---|---|---|---|
| co-évolué (propre run) | 0.41 ± 0.15 | 0.52 ± 0.20 | +0.11 ± 0.27 | 1.77 | 0.219 |
| PPO gelé fin phase 1 | 0.17 ± 0.23 | 0.60 ± 0.51 | +0.44 ± 0.74 | 2.53 | 0.127 |
| PPO gelé fin phase 2 | 0.13 ± 0.01 | 0.36 ± 0.30 | +0.23 ± 0.31 | 3.16 | 0.087 |
| scripté glouton | 0.35 ± 0.04 | 0.47 ± 0.06 | +0.13 ± 0.06 | 8.69 | 0.013 |
| aléatoire | 0.79 ± 0.04 | 0.85 ± 0.02 | +0.06 ± 0.06 | 3.96 | 0.058 |

## Attaquants INCONNUS (jamais vus, dans les deux variantes)

| attaquant | sans ligue | avec ligue | Δ ± IC95 | t | p (apparié) |
|---|---|---|---|---|---|
| scripté oracle | 0.22 ± 0.09 | 0.34 ± 0.15 | +0.13 ± 0.12 | 4.60 | 0.044 |
| scripté furtif | 0.51 ± 0.05 | 0.62 ± 0.07 | +0.11 ± 0.10 | 4.71 | 0.042 |
| PPO phase 3 d'autres graines (4 par run) | 0.40 ± 0.12 | 0.51 ± 0.06 | +0.10 ± 0.18 | 2.53 | 0.127 |

8 tests : seuil de Bonferroni 0.05/8 = 0.006 — aucun ne le franchit.
Détail par graine : league_per_seed.csv ; sorties brutes : holdout/*.csv.
