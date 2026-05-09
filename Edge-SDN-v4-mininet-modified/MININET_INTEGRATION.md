# Intégration Mininet / Ryu — détails techniques (v4)

## Vue d'ensemble

 Mininet et Ryu sont intégrés **directement dans la boucle
d'entraînement**. Il n'y a plus de séparation entre "mode simulation" et
"mode démo" : le même pipeline `main.py` détecte automatiquement la présence
de Mininet/Ryu et adapte son comportement.

```
main.py
  └─ MininetBridge.start()
        ├─ Mininet absent → simulation pure (résultats identiques)
        └─ Mininet présent → réseau réel lancé, Flow-Mods synchronisés
```

## Architecture du bridge

```
   PPO Defender (Python — EdgeNetworkEnv)
          │
          │  _apply_defender() → honeypot_edge / mtd_iot / mtd_edge
          ▼
   MininetBridge  (envs/mininet_bridge.py)
          │  file asynchone (2 threads démons)
          │  HTTP POST /stats/flowentry/add
          ▼
   ryu-manager  (simple_switch_13 + ofctl_rest)
          │  OpenFlow 1.3 Flow-Mod
          ▼
   OVSSwitch  (s1, s2, s3)
          │
          ▼
   Hôtes Mininet  (iot*, edge*, ap*, attacker)
```

Les appels HTTP vers Ryu sont **non-bloquants** : ils sont mis dans une file
et traités par des threads démons sans impacter la vitesse de l'entraînement.

## Ce qui est synchronisé vers Mininet/Ryu

### Scénario 1 — IoT (`configs/scenario1_iot.yaml`)

Dans ce scénario, la cible principale est la couche IoT. La stratégie défensive
principale est le **MTD (Moving Target Defense)** : les nœuds IoT mutent d'adresse
IP/port pour invalider la cartographie de l'attaquant.

| Action défenseur | Synchronisée vers Mininet | Règle Flow-Mod installée |
|------------------|--------------------------|--------------------------|
| Honeypot IoT     | **Non**                   | —                        |
| Honeypot Edge    | —                        | —                        |
| MTD IoT          | **Oui**                  | `nw_dst old_ip → new_ip`, priorité 200, timeout 120 s |
| MTD Edge         | **Oui**                  | `nw_dst old_ip → new_ip`, priorité 200, timeout 120 s |
| Reset épisode    | **Oui**                  | Flush de toutes les règles (`/stats/flowentry/clear`) |

> Les honeypots IoT restent une abstraction logique dans le simulateur Gym.
> Ils modifient les probabilités de capture dans `DeceptionEngine` mais ne
> génèrent pas de règle OpenFlow dans le réseau réel. Ce choix est cohérent
> avec le scénario 1 : la déception active repose sur la mobilité (MTD),
> pas sur les leurres passifs au niveau IoT.

### Scénario 2 — Edge (`configs/scenario2_edge.yaml`)

Dans ce scénario, la cible est la couche Edge. Le défenseur peut déployer
des honeypots sur les serveurs Edge et déclencher des MTD.

| Action défenseur | Synchronisée vers Mininet | Règle Flow-Mod installée |
|------------------|--------------------------|--------------------------|
| Honeypot IoT     | **Non**                  | —                        |
| Honeypot Edge    | **Oui**                  | `nw_dst orig_ip → honeypot_ip (10.250.x.y)`, priorité 100 |
| MTD IoT          | **Oui**                  | `nw_dst old_ip → new_ip`, priorité 200, timeout 120 s |
| MTD Edge         | **Oui**                  | `nw_dst old_ip → new_ip`, priorité 200, timeout 120 s |
| Reset épisode    | **Oui**                  | Flush de toutes les règles |

## Convention d'adressage Mininet ↔ simulateur

| Composant | IP Mininet | Convention |
|-----------|-----------|------------|
| IoT `i` | `10.30.{i//8}.{(i%8)+1}/8` | Même que `mininet_topo.py` |
| Edge `j` | `10.10.{j}.1/8` | Même que `mininet_topo.py` |
| Honeypot IoT `i` | `10.250.30.{i+1}` | Espace dédié aux leurres |
| Honeypot Edge `j` | `10.250.10.{j+1}` | Espace dédié aux leurres |
| Attaquant | `10.99.0.1/8` | Hôte `attacker` dans Mininet |

## Topologie physique
q11q      


Les APs sont des **switches OVS** (pas des hôtes Linux). Un hôte Linux
ne faisant pas de forwarding L2 par défaut, les IoT seraient isolés
si les APs étaient des hôtes — c'est le bug présent dans les versions
antérieures. Les switches core (s1/s2/s3) sont reliés en chaîne
(s1-s2-s3), sans boucle L2.

Deux passes de  sont effectuées au démarrage : la première
permet à  d'apprendre les adresses MAC via les
messages Packet-In, la seconde confirme que toutes les règles de
forwarding sont en place.

## Cycle de vie du bridge pendant l'entraînement

```
Phase 1 (train_attacker_only.py)
  bridge = MininetBridge(num_iot, num_edge)
  bridge.start()          ← Ryu + Mininet lancés si disponibles
    └─ EdgeNetworkEnv(mininet_bridge=bridge, defense_mode=DEFENSE_NONE)
         └─ reset() → bridge.on_episode_reset()   (flush Flow-Mods)
         └─ step()  → aucune synchronisation (pas de défenseur actif)
  bridge.stop()           ← arrêt Mininet + Ryu, nettoyage mn --clean

Phase 2 (train_defender_only.py)
  bridge = MininetBridge(...)
  bridge.start()
    └─ EdgeNetworkEnv(..., defense_mode=DEFENSE_STATIC, mininet_bridge=bridge)
         └─ reset() → bridge.on_episode_reset()
                    → _setup_static_defense() → honeypots fixes
                      (scénario 1 : pas de sync bridge pour les HP IoT)
  bridge.stop()

Phase 3 (train_self_play.py)
  bridge = MininetBridge(...)
  bridge.start()
    └─ SelfPlayRunner.set_bridge(bridge)
         ├─ atk_env_raw.bridge = bridge
         └─ def_env_raw.bridge = bridge
              └─ step() → _apply_defender()
                          ├─ mtd_iot  → bridge.on_mtd_iot(idx, new_ip, port)
                          ├─ mtd_edge → bridge.on_mtd_edge(idx, new_ip, port)
                          └─ honeypot_edge → bridge.on_honeypot_edge(idx)
                                             (scénario 2 uniquement)
  bridge.stop()
```

## Garantie d'identité des résultats

Le bridge est **unidirectionnel** : il envoie des commandes vers Mininet/Ryu
mais ne reçoit aucun retour. La logique de récompense, les probabilités de
détection, les états d'observation et la convergence PPO sont intégralement
calculés dans le simulateur Gym — indépendamment du réseau réel.

Les métriques finales (TTC, taux de succès défensif, courbes de récompense)
sont donc **identiques** que Mininet soit présent ou non.

## Mapping cohérence rapport ↔ implémentation

| Section du rapport | Simulation (Gym) | Réseau réel (Mininet/Ryu) |
|--------------------|-----------------|--------------------------|
| §2.2 Packet-In | `SDNController.update_flow_stats` | trafic OVS → Ryu |
| §2.2 Flow-Mod | `SDNController.iot_table / edge_table` | `MininetBridge._push_mtd_rule` |
| §3.1.3 Transparence MTD | `SDNController.push_iot_mutation` | `MininetBridge.on_mtd_iot` |
| §3.2.3 Sinkhole | `SDNController.push_sinkhole` | non synchronisé (scénarios 1 & 2) |
| Honeypot scénario 2 | `DeceptionEngine.deploy_honeypot_edge` | `MininetBridge.on_honeypot_edge` |

## Limitations

- Le sinkhole OpenFlow (`push_sinkhole`) n'est pas synchronisé vers Mininet :
  il s'agit d'une isolation logique dans le simulateur, sans équivalent direct
  dans les scénarios 1 et 2.
- Les honeypots IoT (scénario 1) n'ont pas de représentation dans le réseau
  réel : c'est intentionnel (voir section Scénario 1 ci-dessus).
- La détection d'attaque en temps réel nécessiterait un IDS (Suricata/Snort)
  en complément, hors périmètre de ce projet.
