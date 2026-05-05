# Intégration Mininet / Ryu — détails techniques

## Vue d'ensemble

Le projet est conçu pour fonctionner en deux modes :

1. **Simulation pure** (mode par défaut, utilisé pour l'entraînement)
   - Le `EdgeNetworkEnv` simule entièrement la dynamique réseau, les alertes
     SDN, les mutations MTD et les honeypots ;
   - L'entraînement PPO converge en quelques minutes/dizaines de minutes ;
   - Aucune dépendance Mininet/Ryu requise.

2. **Bridge Mininet** (démo)
   - Topologie Mininet réelle pilotée par Ryu (`ryu.app.simple_switch_13` ou
     une app personnalisée) ;
   - `envs/mininet_bridge.py` traduit les actions du défenseur en `Flow-Mod`
     OpenFlow envoyés via l'API REST de Ryu (`ryu.app.ofctl_rest`).

## Architecture du bridge

```
   PPO Defender (Python)
          │
          ▼
   MininetBridge.apply_iot_mtd(...)
          │  HTTP POST /stats/flowentry/add
          ▼
   ryu-manager ryu.app.ofctl_rest
          │  OpenFlow 1.3 Flow-Mod
          ▼
   OVSSwitch (s1, s2, s3)
          │
          ▼
   Hôtes Mininet (iot*, edge*, ap*)
```

## Pourquoi simuler plutôt qu'entraîner sur Mininet ?

L'entraînement PPO requiert ~150-200k pas par phase. Chaque pas nécessite :
1. Mise à jour des stats de flux ;
2. Injection éventuelle de paquets (scan/exploit) ;
3. Calcul de la récompense.

Sur Mininet, chaque pas prend ~50-200 ms (vs ~0.5 ms en simulation). Pour
l'équivalent de 200k pas, on passe de 100 secondes à plusieurs jours.

L'usage standard est donc :
- **Entraînement** : simulation pure, toutes les invariants du rapport
  (transparence du SDN, header rewriting, table de correspondance) sont
  émulées fidèlement par `SDNController`.
- **Démo / validation** : Mininet+Ryu, on rejoue les politiques apprises
  pour visualiser le trafic réel et confirmer le comportement.

## Tester le bridge

```bash
# Terminal 1 : Ryu avec ofctl_rest pour API REST
source ryu-env/bin/activate
ryu-manager ryu.app.ofctl_rest ryu.app.simple_switch_13

# Terminal 2 : Mininet
sudo python3 mininet_topo.py

# Terminal 3 : démo de mutation MTD
python3 example_mininet_integration.py
```

## Mapping cohérence rapport ↔ implémentation

- Section 2.2 : `Packet-In` → `SDNController.update_flow_stats`
- Section 2.2 : `Flow-Mod` → `FlowRulesManager.push_rule` (logique)
                            → `MininetBridge.apply_*_mtd` (réel)
- Invariant transparence (3.1.3) : `SDNController.iot_table`,
  `SDNController.edge_table` (correspondance virtuel↔réel)
- Sinkhole OpenFlow (3.2.3) : `SDNController.push_sinkhole`

## Limitations connues

- L'API REST de Ryu ne couvre pas tous les cas (en particulier la mutation
  d'IP nécessite `nw_src` / `nw_dst` rewrite via `set_field`).
- La détection d'attaque réelle nécessite un IDS (suricata/snort) en plus,
  non inclus pour rester focalisé sur la déception.
