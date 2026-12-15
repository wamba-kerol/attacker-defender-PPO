### 3.1 Option (b) testée : « league training » (S2, décembre 2026)

**Implémentation** (optionnelle, désactivée par défaut : `self_play.league` dans
`configs/default.yaml`). Un pool **permanent** d'attaquants (jamais éjecté, contrairement
au pool FIFO des 5 dernières versions) contient les snapshots de l'attaquant en fin de
phase 1 et de phase 2, ainsi que les attaquants scriptés `greedy` et `random`. Dans un
épisode où le défenseur apprend seul contre le pool FIFO (25 % des épisodes en mode
`mixed`), l'adversaire est remplacé, avec la probabilité `p_league = 0.25`, par un membre
de la ligue tiré au hasard. En pratique, environ 6 % des épisodes de phase 3 sont joués
contre la ligue (363, 362 et 386 sur 6000 selon la graine). Le pool réellement utilisé est
écrit dans `runs/<run>/league.json`. **Aucun** hyperparamètre PPO, paramètre [CAL]/[ART]
ou récompense n'a été modifié, et la valeur `p_league = 0.25` a été fixée avant
l'expérience, sans réglage.

**Garanties.**
- Avec `enabled: false`, l'entraînement est identique **épisode pour épisode** au code
  d'origine (test `tests/test_league.py`, contre une trace produite avant la modification).
- Avec la ligue, les phases 1 et 2 sont elles aussi identiques : les snapshots ne consomment
  pas le générateur aléatoire de torch. Les attaquants `attacker_phase2.zip` des runs avec
  et sans ligue sont identiques bit à bit, donc la comparaison est appariée.

**Séparation apprentissage / test.** `experiments.py holdout` lit la configuration du run
et marque `seen_in_training=True` le co-évolué et les membres de la ligue. Sont
**inconnus** : l'oracle, le furtif et les `attacker_phase3` d'autres graines (option
`--extra-attackers`). Pour chaque graine, on utilise les 4 attaquants de phase 3 des deux
autres graines, avec et sans ligue : ils sont les mêmes pour les deux défenseurs comparés.

**Protocole.** Backend sim, scénario edge, graines 0, 1 et 2 ; phases 1-2 de 1000
épisodes, phase 3 de 6000 épisodes. Pour chaque run, `holdout --episodes 300 --defenders
ppo`, puis `experiments.py league_compare`. Les fichiers sont dans `results/edge/league/` ;
les runs sont `runs/league_edge_ref/sS` (sans ligue) et `runs/league_edge/sS` (avec ligue).

Succès défensif du défenseur PPO : moyenne ± IC 95 % sur 3 graines, test t apparié.

| attaquant | statut (avec ligue) | sans ligue | avec ligue | Δ ± IC95 | p |
|---|---|---|---|---|---|
| co-évolué (propre run) | vu | 0.41 ± 0.15 | 0.52 ± 0.20 | +0.11 ± 0.27 | 0.22 |
| PPO gelé fin phase 1 | vu | 0.17 ± 0.23 | 0.60 ± 0.51 | +0.44 ± 0.74 | 0.13 |
| PPO gelé fin phase 2 | vu | 0.13 ± 0.01 | 0.36 ± 0.30 | +0.23 ± 0.31 | 0.09 |
| scripté glouton | vu | 0.35 ± 0.04 | 0.47 ± 0.06 | +0.13 ± 0.06 | 0.013 |
| aléatoire | vu | 0.79 ± 0.04 | 0.85 ± 0.02 | +0.06 ± 0.06 | 0.06 |
| **scripté oracle** | **inconnu** | 0.22 ± 0.09 | 0.34 ± 0.15 | +0.13 ± 0.12 | 0.044 |
| **scripté furtif** | **inconnu** | 0.51 ± 0.05 | 0.62 ± 0.07 | +0.11 ± 0.10 | 0.042 |
| **PPO phase 3, autres graines** | **inconnu** | 0.40 ± 0.12 | 0.51 ± 0.06 | +0.10 ± 0.18 | 0.13 |

**Lecture honnête.**
1. La ligue améliore le succès défensif dans les 24 comparaisons graine par graine
   (8 attaquants × 3 graines). L'effet est donc systématique, mais avec n = 3 seuls 3 tests
   sur 8 ont p < 0.05, et **aucun ne franchit le seuil de Bonferroni** (0.05 / 8 = 0.006).
   Il faut au moins 6 graines pour pouvoir le confirmer.
2. Le gain le plus fort concerne les attaquants de phases 1 et 2 (+0.44 et +0.23). Mais
   avec la ligue, ce sont des adversaires **vus** : ce gain corrige l'oubli, il ne prouve
   pas une meilleure généralisation. Ces deux colonnes ne doivent plus être présentées
   comme « hors pool » pour un défenseur entraîné avec la ligue.
3. Contre les attaquants **inconnus**, le gain est d'environ +0.10 à +0.13, positif pour
   chacune des 3 graines. Le furtif est un glouton entrecoupé d'attentes, donc proche d'un
   membre de la ligue : c'est l'indice le plus faible. Les preuves les plus fortes sont
   l'oracle et les PPO d'autres graines.
4. Le niveau absolu reste modeste : 0.34 contre l'oracle et 0.36 contre l'attaquant de
   phase 2. La ligue atténue la sur-spécialisation, elle ne la supprime pas.
5. Avec 6000 épisodes de phase 3, même **sans** ligue, le défenseur fait mieux que dans le
   §3 (graine 0, 1000 épisodes) contre les attaquants de phases 1 et 2 : 0.17 et 0.13
   contre 0.03 et 0.07. Une partie du mauvais résultat initial venait donc aussi du budget
   d'entraînement.

**Recommandation.** Adopter la ligue pour la campagne finale S2, mais en la déclarant
**avant** de lancer les 10 graines, et en rapportant dans §5.5 :
(i) le tableau séparé vus / inconnus ;
(ii) que les attaquants de phases 1 et 2 sont alors des adversaires d'entraînement ;
(iii) les p-valeurs telles quelles, sans surinterpréter un résultat à 3 graines.
Ne pas cumuler avec l'option (a) sur les mêmes attaquants.
