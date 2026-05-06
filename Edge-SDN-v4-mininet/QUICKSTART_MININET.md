# Quickstart Mininet + Ryu (v4)

Depuis la v4, il n'est plus nécessaire de lancer Ryu et Mininet manuellement
avant l'entraînement. Le pipeline les détecte et les lance automatiquement.

## Prérequis

```bash
sudo apt install mininet
pip install ryu
```

## Lancer l'entraînement (avec intégration réseau réelle)

```bash
python main.py
```

Au démarrage, tu verras :

```
[MininetBridge] ✓ Mininet et Ryu détectés — lancement du réseau réel.
[MininetBridge] Ryu : ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest ...
[MininetBridge] Ryu PID=12345
[MininetBridge] Mininet : sudo python3 mininet_topo.py --iot 12 --edge 3 ...
[MininetBridge] Mininet PID=12346
[MininetBridge] DPID principal : 0x0000000000000001
[MininetBridge] ✓ Bridge opérationnel — 12 IoT / 3 Edge / 5 AP
```

Sans Mininet installé, l'entraînement continue normalement en simulation pure :

```
[MininetBridge] ⚠  Mininet ou ryu-manager introuvable.
                   Entraînement en SIMULATION PURE.
```

## Architecture de la topologie

Les points d'accès (ap1..ap5) sont des **switches OVS**, pas des hôtes Linux.
Cela garantit le forwarding L2 entre les IoT et le reste du réseau.
Les switches core (s1, s2, s3) sont reliés en maillage complet (s1-s2, s2-s3, s1-s3).

## Ce qui se passe pendant l'entraînement (scénario 1 IoT)

Chaque fois que le défenseur PPO déclenche une action MTD, une règle
Flow-Mod est envoyée automatiquement vers Ryu (non-bloquant) :

```
[MininetBridge] ✓ MTD iot[2]  10.30.0.3 → 10.30.0.5:1234
[MininetBridge] ✓ MTD edge[0] 10.10.0.1 → 10.10.0.9:8443
[MininetBridge] Flow-Mods réinitialisés (reset épisode)
```

> **Scénario 1** : seul le MTD (IoT et Edge) est synchronisé vers le réseau
> réel. Les honeypots IoT ne génèrent pas de règle OpenFlow dans ce scénario.

## Lancer la topologie manuellement (optionnel)

Si tu veux inspecter le réseau en dehors de l'entraînement :

```bash
# Terminal 1 : Ryu
ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest

# Terminal 2 : Mininet
sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5

# Dans le shell Mininet :
mininet> pingall
mininet> exit
```

## Vérifier les règles Flow-Mod installées

Pendant ou après un entraînement, tu peux interroger l'API REST de Ryu :

```bash
# Lister les switches connectés
curl http://127.0.0.1:8080/stats/switches

# Lister les Flow-Mods du switch 1 (DPID = 1)
curl http://127.0.0.1:8080/stats/flow/1
```

## Mode test rapide

```bash
python main.py --quick
```

Utilise 8 000 pas par phase au lieu de 150 000-200 000. Idéal pour vérifier
que le bridge fonctionne sans attendre la convergence complète.
