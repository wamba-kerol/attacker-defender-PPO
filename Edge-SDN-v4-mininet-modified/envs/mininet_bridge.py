"""
MininetBridge v3 — Intégration OBLIGATOIRE de Mininet + Ryu pendant l'entraînement.

Règle stricte :
  • L'entraînement NE DÉMARRE PAS si Mininet et Ryu ne sont pas en cours
    d'exécution au moment de l'appel à start().
  • La détection est basée sur l'état réel des processus et des ports réseau,
    PAS seulement sur la présence des binaires dans le PATH.
  • Si Mininet ET Ryu sont lancés → l'entraînement démarre et toutes les
    actions (MTD, honeypot) sont synchronisées vers le réseau réel via
    l'API REST de Ryu (ofctl_rest:8080).
  • Les appels réseau sont NON-BLOQUANTS (thread démon) → l'entraînement
    n'est pas ralenti.
  • Le feedback Mininet n'est PAS réinjecté dans les rewards → métriques
    d'entraînement IDENTIQUES à la version sans Mininet.

Critères de détection "Ryu actif" :
  1. Le processus ryu-manager est vivant (psutil ou /proc).
  2. Le port REST (8080 par défaut) répond à GET /stats/switches.

Critères de détection "Mininet actif" :
  1. Le processus python3 exécutant mininet_topo.py est vivant (psutil ou /proc),
     OU un switch OVS est présent (ovs-vsctl list bridge non vide).

En cas de détection échouée, une RuntimeError est levée avec un message
d'aide précis indiquant les commandes à exécuter.

Usage (appelé automatiquement par EdgeNetworkEnv) :
    bridge = MininetBridge(num_iot=12, num_edge=3)
    bridge.start()   # lève RuntimeError si Mininet/Ryu ne sont pas lancés
    bridge.on_honeypot_iot(4)
    bridge.on_mtd_iot(2, '10.30.0.5', 1234)
    bridge.stop()
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error
from pathlib import Path
from queue import Queue
from typing import Optional

RYU_REST_HOST  = "127.0.0.1"
RYU_REST_PORT  = 8080
OPENFLOW_PORT  = 6633
STARTUP_WAIT_S = 5
QUEUE_WORKERS  = 2

# ── Délai max (secondes) pour tenter de joindre le port REST de Ryu ──
RYU_CONNECT_TIMEOUT_S = 3


# ══════════════════════════════════════════════════════════════════════
#  Fonctions de détection des processus
# ══════════════════════════════════════════════════════════════════════

def _port_listening(host: str, port: int, timeout: float = 1.0) -> bool:
    """Retourne True si le port TCP est ouvert et accepte des connexions."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _ryu_rest_responding(host: str, port: int, timeout: float = RYU_CONNECT_TIMEOUT_S) -> bool:
    """
    Retourne True si l'API REST de Ryu répond à GET /stats/switches.
    C'est la preuve que ryu-manager est pleinement opérationnel.
    """
    url = f"http://{host}:{port}/stats/switches"
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            # /stats/switches renvoie une liste (éventuellement vide si pas de switch)
            return isinstance(data, list)
    except Exception:
        return False


def _process_running_by_name(name: str) -> bool:
    """
    Vérifie si au moins un processus dont le nom de commande contient `name`
    est en cours d'exécution. Utilise psutil si disponible, sinon /proc.
    """
    # Tentative avec psutil (plus fiable)
    try:
        import psutil
        for proc in psutil.process_iter(["name", "cmdline"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if name in cmdline:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return False
    except ImportError:
        pass

    # Fallback : parcours de /proc (Linux uniquement)
    try:
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            try:
                cmdline_bytes = (pid_dir / "cmdline").read_bytes()
                cmdline = cmdline_bytes.replace(b"\x00", b" ").decode(errors="replace")
                if name in cmdline:
                    return True
            except (PermissionError, FileNotFoundError):
                pass
    except Exception:
        pass

    return False


def _ovs_bridges_present() -> bool:
    """
    Retourne True si Open vSwitch signale au moins un bridge (switch Mininet).
    Requiert ovs-vsctl installé et accessible.
    """
    if not shutil.which("ovs-vsctl"):
        return False
    try:
        result = subprocess.run(
            ["ovs-vsctl", "list-br"],
            capture_output=True, timeout=3
        )
        output = result.stdout.decode(errors="replace").strip()
        return bool(output)  # non-vide = au moins un bridge
    except Exception:
        return False


def _check_ryu_running(host: str, port: int) -> bool:
    """
    Ryu est considéré actif si :
      - ryu-manager figure dans la liste des processus, ET
      - l'API REST répond correctement sur host:port.
    Les deux conditions sont requises pour éviter les faux positifs
    (processus en cours de démarrage ou zombie).
    """
    proc_ok = _process_running_by_name("ryu-manager")
    rest_ok  = _ryu_rest_responding(host, port)
    return proc_ok and rest_ok


def _check_mininet_running(topo_path: str) -> bool:
    """
    Mininet est considéré actif si :
      - le script de topologie (mininet_topo.py) tourne comme processus Python, OU
      - OVS signale au moins un bridge (switch créé par Mininet).
    Une seule condition suffit.
    """
    topo_name = Path(topo_path).name   # ex. "mininet_topo.py"
    proc_ok   = _process_running_by_name(topo_name)
    ovs_ok    = _ovs_bridges_present()
    return proc_ok or ovs_ok


# ══════════════════════════════════════════════════════════════════════
#  MininetBridge
# ══════════════════════════════════════════════════════════════════════

class MininetBridge:
    """
    Pont entre l'environnement RL et le réseau Mininet/Ryu.
    Thread-safe, non-bloquant pour l'entraînement.

    IMPORTANT : start() lève une RuntimeError si Mininet ou Ryu
    ne sont pas détectés comme actifs. Il n'y a plus de mode
    "simulation pure" silencieux — l'absence des services est une
    erreur explicite qui arrête l'entraînement.
    """

    def __init__(self,
                 num_iot: int = 100,
                 num_edge: int = 20,
                 num_ap: int = 10,
                 topo_path: str = "mininet_topo.py",
                 ryu_rest_host: str = RYU_REST_HOST,
                 ryu_rest_port: int = RYU_REST_PORT,
                 openflow_port: int = OPENFLOW_PORT):
        """
        Paramètres
        ----------
        num_iot, num_edge, num_ap : taille de la topologie (informationnel).
        topo_path : chemin du script Mininet — utilisé pour détecter le processus.
        ryu_rest_host / ryu_rest_port : adresse de l'API REST de Ryu.
        openflow_port : port OpenFlow (informationnel, pour les logs).

        Note : le paramètre ``require_mininet`` de la version précédente
        est supprimé — la présence de Mininet+Ryu est toujours obligatoire.
        """
        self.num_iot   = num_iot
        self.num_edge  = num_edge
        self.num_ap    = num_ap
        self.topo_path = topo_path
        self.rest_host = ryu_rest_host
        self.rest_port = ryu_rest_port
        self.of_port   = openflow_port

        self._active  = False
        self._queue: Queue = Queue()
        self._workers: list = []
        self._dpid: Optional[int] = None
        self._rules_pushed = 0
        self._lock = threading.Lock()
        self._rest_backoff_s = 0.5
        self._rest_backoff_until: dict[str, float] = {}
        self._flow_flush_disabled = True

    # ── propriétés publiques ───────────────────────────────────────────
    @property
    def active(self) -> bool:
        return self._active

    # ── cycle de vie ──────────────────────────────────────────────────

    def start(self) -> None:
        """
        Vérifie que Mininet et Ryu sont en cours d'exécution, puis
        initialise le bridge (workers, DPID).

        Lève
        ----
        RuntimeError
            Si Mininet ou Ryu (ou les deux) ne sont pas détectés actifs.
            Le message d'erreur indique précisément ce qui manque et les
            commandes à exécuter pour corriger la situation.
        """
        ryu_ok      = _check_ryu_running(self.rest_host, self.rest_port)
        mininet_ok  = _check_mininet_running(self.topo_path)

        if not ryu_ok or not mininet_ok:
            self._raise_not_running(ryu_ok=ryu_ok, mininet_ok=mininet_ok)

        # ── Les deux services sont actifs ──────────────────────────────
        print("[MininetBridge] ✓ Ryu et Mininet détectés — connexion au réseau réel.")

        self._dpid = self._fetch_first_dpid()
        if self._dpid is None:
            print(
                "[MininetBridge] ⚠ DPID non récupérable via /stats/switches. "
                "Flow-Mods désactivés pour cette session (entraînement non bloqué)."
            )
        else:
            print(f"[MininetBridge] DPID principal : {self._dpid:#018x}")

        self._start_workers()
        self._active = True
        print(
            f"[MininetBridge] ✓ Bridge opérationnel — "
            f"{self.num_iot} IoT / {self.num_edge} Edge / {self.num_ap} AP"
        )

    def stop(self) -> None:
        """Arrête les workers. Ne touche pas aux processus Mininet/Ryu."""
        if not self._active:
            return
        for _ in self._workers:
            self._queue.put(None)
        for w in self._workers:
            w.join(timeout=3)
        self._workers.clear()
        self._active = False
        print(f"[MininetBridge] Arrêté. Flow-Mods envoyés : {self._rules_pushed}")

    # ── actions synchronisées (appelées depuis EdgeNetworkEnv) ────────

    def on_honeypot_iot(self, idx: int) -> None:
        self._enqueue(self._push_honeypot_rule, "iot", idx)

    def on_honeypot_edge(self, idx: int) -> None:
        self._enqueue(self._push_honeypot_rule, "edge", idx)

    def on_mtd_iot(self, idx: int, new_ip: str, new_port: int) -> None:
        self._enqueue(self._push_mtd_rule, "iot", idx, new_ip, new_port)

    def on_mtd_edge(self, idx: int, new_ip: str, new_port: int) -> None:
        self._enqueue(self._push_mtd_rule, "edge", idx, new_ip, new_port)

    def on_episode_reset(self) -> None:
        if self._active and self._dpid is not None:
            if self._flow_flush_disabled:
                print("[MininetBridge] reset d'épisode : purge des flows désactivée pour éviter la saturation Ryu")
            return

    # ── workers asynchrones ────────────────────────────────────────────

    def _start_workers(self) -> None:
        for i in range(QUEUE_WORKERS):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"mn-bridge-{i}",
                daemon=True
            )
            t.start()
            self._workers.append(t)

    def _worker_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                break
            fn, args = task
            try:
                fn(*args)
            except Exception as e:
                print(f"[MininetBridge][worker] {e}")
            finally:
                self._queue.task_done()

    def _enqueue(self, fn, *args) -> None:
        if not self._active:
            return
        self._queue.put((fn, args))

    # ── REST vers Ryu ─────────────────────────────────────────────────

    def _rest_request_allowed(self, path: str) -> bool:
        now = time.monotonic()
        with self._lock:
            deadline = self._rest_backoff_until.get(path)
            if deadline and now < deadline:
                return False
            return True

    def _mark_rest_backoff(self, path: str) -> None:
        with self._lock:
            self._rest_backoff_until[path] = time.monotonic() + self._rest_backoff_s

    def _ryu_get(self, path: str) -> Optional[object]:
        if not self._rest_request_allowed(path):
            return None
        url = f"http://{self.rest_host}:{self.rest_port}{path}"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as res:
                payload = res.read()
                if not payload:
                    return None
                return json.loads(payload)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionResetError, BrokenPipeError, OSError):
            self._mark_rest_backoff(path)
            return None
        except Exception:
            self._mark_rest_backoff(path)
            return None

    def _ryu_post(self, path: str, data: dict) -> bool:
        if not self._rest_request_allowed(path):
            return False
        url = f"http://{self.rest_host}:{self.rest_port}{path}"
        body = json.dumps(data).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=2) as _:
                return True
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionResetError, BrokenPipeError, OSError):
            self._mark_rest_backoff(path)
            return False
        except Exception:
            self._mark_rest_backoff(path)
            return False

    def _ryu_delete(self, path: str, data: dict) -> bool:
        if not self._rest_request_allowed(path):
            return False
        url = f"http://{self.rest_host}:{self.rest_port}{path}"
        body = json.dumps(data).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="DELETE"
        )
        try:
            with urllib.request.urlopen(req, timeout=2) as _:
                return True
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionResetError, BrokenPipeError, OSError):
            self._mark_rest_backoff(path)
            return False
        except Exception:
            self._mark_rest_backoff(path)
            return False

    def _fetch_first_dpid(self) -> Optional[int]:
        result = self._ryu_get("/stats/switches")
        if isinstance(result, list) and result:
            return int(result[0])
        return None

    # ── Flow-Mods ─────────────────────────────────────────────────────

    def _iot_ip(self, idx: int) -> str:
        return f"10.30.{idx // 8}.{(idx % 8) + 1}"

    def _edge_ip(self, idx: int) -> str:
        return f"10.10.{idx}.1"

    def _push_honeypot_rule(self, layer: str, idx: int) -> None:
        if self._dpid is None:
            return
        orig_ip  = self._iot_ip(idx) if layer == "iot" else self._edge_ip(idx)
        layer_id = 30 if layer == "iot" else 10
        hp_ip    = f"10.250.{layer_id}.{idx + 1}"
        flow = {
            "dpid": self._dpid,
            "priority": 100,
            "match": {"dl_type": 0x0800, "nw_dst": orig_ip},
            "actions": [
                {"type": "SET_FIELD", "field": "ipv4_dst", "value": hp_ip},
                {"type": "OUTPUT", "port": "NORMAL"},
            ],
        }
        ok = self._ryu_post("/stats/flowentry/add", flow)
        if ok:
            with self._lock:
                self._rules_pushed += 1
            print(f"[MininetBridge] ✓ Honeypot {layer}[{idx}] {orig_ip} → {hp_ip}")
        else:
            print(f"[MininetBridge] ⚠ Honeypot {layer}[{idx}] : REST KO")

    def _push_mtd_rule(self, layer: str, idx: int,
                       new_ip: str, new_port: int) -> None:
        if self._dpid is None:
            return
        old_ip = self._iot_ip(idx) if layer == "iot" else self._edge_ip(idx)
        flow = {
            "dpid": self._dpid,
            "priority": 200,
            "match": {"dl_type": 0x0800, "nw_dst": old_ip},
            "actions": [
                {"type": "SET_FIELD", "field": "ipv4_dst", "value": new_ip},
                {"type": "OUTPUT", "port": "NORMAL"},
            ],
            "hard_timeout": 120,
        }
        ok = self._ryu_post("/stats/flowentry/add", flow)
        if ok:
            with self._lock:
                self._rules_pushed += 1
            print(f"[MininetBridge] ✓ MTD {layer}[{idx}] {old_ip} → {new_ip}:{new_port}")
        else:
            print(f"[MininetBridge] ⚠ MTD {layer}[{idx}] : REST KO")

    def _flush_flows(self) -> None:
        """Purge des flows custom désactivée : elle provoquait trop de trafic REST vers Ryu."""
        print("[MininetBridge] purge des flows désactivée : pas de requête REST envoyée")

    # ── message d'erreur ──────────────────────────────────────────────

    def _raise_not_running(self, ryu_ok: bool, mininet_ok: bool) -> None:
        """
        Construit et lève une RuntimeError détaillée indiquant ce qui
        manque et comment corriger la situation.
        """
        missing = []
        instructions = []

        if not ryu_ok:
            missing.append("Ryu (ryu-manager)")
            instructions.append(
                "  # Terminal 1 — lancer Ryu :\n"
                "  ryu-manager ryu.app.simple_switch_13 ryu.app.ofctl_rest "
                f"--ofp-tcp-listen-port {self.of_port} "
                f"--wsapi-port {self.rest_port}"
            )

        if not mininet_ok:
            missing.append("Mininet (mininet_topo.py)")
            instructions.append(
                "  # Terminal 2 — lancer Mininet (APRÈS Ryu) :\n"
                f"  sudo python3 {self.topo_path} "
                f"--iot {self.num_iot} --edge {self.num_edge} --ap {self.num_ap} "
                f"--controller-port {self.of_port}"
            )

        sep  = "\n" + "─" * 68
        body = (
            f"{sep}\n"
            f"[MininetBridge] ERREUR : entraînement annulé.\n\n"
            f"  Service(s) manquant(s) : {', '.join(missing)}\n\n"
            f"  L'entraînement nécessite que Mininet ET Ryu soient\n"
            f"  en cours d'exécution avant de démarrer.\n\n"
            f"  Commandes à exécuter :\n\n"
            + "\n\n".join(instructions) +
            f"\n\n"
            f"  Vérifications effectuées :\n"
            f"    • Ryu   — processus ryu-manager actif + REST {self.rest_host}:{self.rest_port} "
            f"répond : {'✓' if ryu_ok else '✗'}\n"
            f"    • Mininet — processus {Path(self.topo_path).name} actif "
            f"ou bridge OVS présent           : {'✓' if mininet_ok else '✗'}\n"
            f"  Vous pouvez aussi utiliser le script fourni :\n"
            f"    bash launch_ryu_mininet.sh\n"
            f"{sep}"
        )
        raise RuntimeError(body)

    def __repr__(self) -> str:
        status = "ACTIF" if self._active else "INACTIF"
        return (
            f"MininetBridge(status={status}, "
            f"iot={self.num_iot}, edge={self.num_edge}, "
            f"rules_pushed={self._rules_pushed})"
        )
