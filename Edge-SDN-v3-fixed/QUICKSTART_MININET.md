# Quickstart Mininet + Ryu

## 1. Démarrer Ryu (terminal 1)

```bash
source ryu-env/bin/activate
ryu-manager ryu.app.simple_switch_13
```

Tu dois voir :
```
loading app ryu.app.simple_switch_13
loading app ryu.controller.ofp_handler
instantiating app ryu.app.simple_switch_13 of SimpleSwitch13
instantiating app ryu.controller.ofp_handler of OFPHandler
```

## 2. Lancer la topologie (terminal 2)

```bash
cd Edge-SDN-v3
sudo python3 mininet_topo.py --iot 12 --edge 3 --ap 5
```

Dans le shell Mininet :
```
mininet> pingall
mininet> exit
```

## 3. Lancer l'entraînement (terminal 3)

```bash
cd Edge-SDN-v3
python main.py --quick     # test rapide
python main.py             # entraînement complet
```

L'entraînement tourne en simulation indépendamment de Mininet. La passerelle
Mininet est seulement utilisée pour la démo visuelle des actions du défenseur.
