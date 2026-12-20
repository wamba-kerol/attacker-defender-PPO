"""
Network backends.

SimBackend        — analytical model: flow statistics correlated with the action
                    type (§6.4), latency = link delays + rule cost.
RyuMininetBackend — the real network: every defensive action becomes Flow-Mods
                    installed by the Ryu application (latency measured with
                    OFPBarrierRequest/Reply), the f_flow statistics are the real
                    OpenFlow counters, and attacker actions send real packets
                    from Mininet's `attacker` host.
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

import numpy as np


class BackendError(RuntimeError):
    pass


class SimBackend:
    name = "sim"

    def __init__(self, cfg: Dict[str, Any], seed: int = 0):
        self.cfg = cfg
        self.lm = cfg["latency_model"]
        self.rng = np.random.default_rng(seed + 1000)
        self.noise = float(cfg["detection"].get("flow_noise", 0.15))

    def _n_rules(self, game) -> int:
        base = 2 * game.N * game.Ndp
        hp = 2 * int(game.hp_active_vec().sum()) * game.Ndp
        stale = int(game.mtd_active_vec().sum()) * game.Ndp
        return base + hp + stale

    def reset(self, game) -> Dict[str, Any]:
        n = 2 * game.N * game.Ndp
        return {"latency": {"controller_ms": self.lm["controller_base_ms"] + self.lm["per_flowmod_ms"] * n * 0.05}}

    def _reconf(self, game, n_flowmods: int) -> Dict[str, float]:
        ms = self.lm["controller_base_ms"] + self.lm["per_flowmod_ms"] * n_flowmods \
            + abs(self.rng.normal(0, self.lm["jitter_ms"] * 0.3))
        return {"controller_ms": ms, "e2e_ms": ms + 1.0}

    def mtd(self, game, node: int, old_vip: str, new_vip: str) -> Dict[str, float]:
        return self._reconf(game, 4 * game.Ndp)

    def honeypot(self, game, node: int, ttl: float) -> Dict[str, float]:
        return self._reconf(game, 2 * game.Ndp)

    def probe(self, game, node: int, vip: str, expected: bool):
        return None

    def flow_features(self, game) -> np.ndarray:
        """f_flow per datapath: (incoming rate, outgoing rate, active flows, source entropy)."""
        Ndp = game.Ndp
        out = np.zeros((Ndp, 4), dtype=np.float32)
        act = game.activity
        base = 0.5
        load = act.sum(axis=1)
        out[:, 0] = base + 0.6 * load + self.rng.normal(0, self.noise, Ndp)
        out[:, 1] = base + 0.5 * load + self.rng.normal(0, self.noise, Ndp)
        out[:, 2] = 0.4 + 0.3 * act[:, 0] + 0.5 * act[:, 1] + 0.4 * act[:, 2] + self.rng.normal(0, self.noise, Ndp)
        out[:, 3] = 0.8 - 0.25 * np.tanh(load) + self.rng.normal(0, self.noise * 0.5, Ndp)
        return np.clip(out, 0.0, 3.0)

    def dataplane_latency(self, game) -> float:
        rtt = float(np.mean(game.base_rtt))
        return rtt + self.lm["per_rule_dataplane_ms"] * self._n_rules(game) / game.Ndp \
            + abs(self.rng.normal(0, self.lm["jitter_ms"]))

    def legit_check(self, game):
        return None

    def close(self):
        pass


class RyuMininetBackend:
    """Client of the Ryu controller (REST) and of the Mininet script's RPC agent.

    Never starts or stops Ryu or Mininet: it only connects to them.
    Ryu and Mininet therefore stay up across episodes, phases and runs.
    """
    name = "ryu"

    def __init__(self, cfg: Dict[str, Any], seed: int = 0, verbose: bool = True):
        self.cfg = cfg
        b = cfg["backend"]
        self.rest = b["ryu_rest"].rstrip("/")
        host, port = b["mininet_rpc"].split(":")
        self.rpc_addr = (host, int(port))
        self.timeout = float(b.get("request_timeout_s", 15.0))
        self.reset_timeout = float(b.get("reset_timeout_s", 30.0))
        self.probe_traffic = bool(b.get("probe_traffic", True))
        self.probe_timeout = float(b.get("probe_timeout_s", 0.25))
        self.legit_every = int(b.get("legit_check_every", 10))
        self.verbose = verbose
        self._sock: Optional[socket.socket] = None
        self._sock_file = None
        self._last_stats: Optional[Dict[str, Any]] = None
        self._prev_counters: Dict[str, float] = {}
        self._step = 0

    def _http(self, method: str, path: str, body: Optional[Dict[str, Any]] = None,
              timeout: Optional[float] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.rest + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise BackendError(f"Ryu {method} {path} -> HTTP {e.code}: {e.read()[:300]!r}")
        except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
            raise BackendError(f"Ryu unreachable ({self.rest}{path}): {e}")

    def _rpc(self, cmd: str, **kw) -> Dict[str, Any]:
        for attempt in range(2):
            try:
                if self._sock is None:
                    self._sock = socket.create_connection(self.rpc_addr, timeout=self.timeout + 5)
                    self._sock_file = self._sock.makefile("rwb")
                msg = json.dumps(dict(cmd=cmd, **kw)).encode() + b"\n"
                self._sock_file.write(msg)
                self._sock_file.flush()
                line = self._sock_file.readline()
                if not line:
                    raise ConnectionError("RPC connection closed")
                return json.loads(line)
            except (OSError, ConnectionError, ValueError) as e:
                self._close_rpc()
                if attempt == 1:
                    raise BackendError(f"Mininet RPC agent unreachable {self.rpc_addr}: {e}")
        return {}

    def _close_rpc(self):
        try:
            if self._sock is not None:
                self._sock.close()
        except OSError:
            pass
        self._sock = None
        self._sock_file = None

    def check(self, game) -> Dict[str, Any]:
        """Check that Ryu and Mininet are running and describe the same topology."""
        h = self._http("GET", "/deception/health")
        info = self._rpc("info")
        sig = game.spec.signature()
        if info.get("signature") != sig:
            raise BackendError("The Mininet topology does not match the training configuration "
                               "(restart mininet/topology.py with the same sizes).")
        expected = {d["dpid"] for d in game.spec.datapaths}
        connected = set(h.get("datapaths", []))
        missing = expected - connected
        if missing:
            raise BackendError(f"Datapaths not connected to Ryu: {sorted(missing)}")
        if not h.get("wiring_loaded"):
            raise BackendError("Ryu has not received the wiring (the Mininet script sends it at start-up).")
        return dict(ryu=h, mininet=info)

    def reset(self, game) -> Dict[str, Any]:
        nodes = [dict(id=n["id"], real_ip=n["ip"], mac=n["mac"], vip=game.vips[n["id"]])
                 for n in game.spec.nodes]
        hps = ({str(h["edge_node"]): dict(ip=h["ip"], mac=h["mac"])
                for h in game.spec.honeypots} if "honeypot" in game.levers else {})
        t0 = time.perf_counter()
        r = self._http("POST", "/deception/reset", dict(nodes=nodes, honeypots=hps),
                       timeout=self.reset_timeout)
        e2e = (time.perf_counter() - t0) * 1000.0
        self._prev_counters = {}
        self._step = 0
        if self.probe_traffic:
            self._rpc("flush_arp")
        return {"latency": {"controller_ms": r.get("controller_ms", float("nan")), "e2e_ms": e2e}}

    def mtd(self, game, node: int, old_vip: str, new_vip: str) -> Dict[str, float]:
        t0 = time.perf_counter()
        r = self._http("POST", "/deception/mtd", dict(node=node, old_vip=old_vip, new_vip=new_vip))
        return {"controller_ms": r.get("controller_ms", float("nan")),
                "e2e_ms": (time.perf_counter() - t0) * 1000.0}

    def honeypot(self, game, node: int, ttl: float) -> Dict[str, float]:
        t0 = time.perf_counter()
        r = self._http("POST", "/deception/honeypot", dict(node=node, ttl=int(round(ttl))))
        return {"controller_ms": r.get("controller_ms", float("nan")),
                "e2e_ms": (time.perf_counter() - t0) * 1000.0}

    def probe(self, game, node: int, vip: str, expected: bool):
        if not self.probe_traffic:
            return None
        r = self._rpc("probe", dst=vip, timeout=self.probe_timeout)
        return bool(r.get("reachable", False))

    def flow_features(self, game) -> np.ndarray:
        st = self._http("GET", "/deception/stats")
        self._last_stats = st
        out = np.zeros((game.Ndp, 4), dtype=np.float32)
        idx = game.spec.dpid_index
        for dpid_s, f in st.get("datapaths", {}).items():
            k = idx.get(int(dpid_s))
            if k is None:
                continue
            out[k, 0] = np.log1p(f.get("rx_Bps", 0.0) / 1000.0)
            out[k, 1] = np.log1p(f.get("tx_Bps", 0.0) / 1000.0)
            out[k, 2] = f.get("active_sources", 0.0) / 10.0
            out[k, 3] = f.get("src_entropy", 0.0)
        c = st.get("counters", {})
        for key, attr in (("stale_hits", "real_stale_hits"), ("honeypot_hits", "real_honeypot_hits")):
            cur = float(c.get(key, 0.0))
            prev = self._prev_counters.get(key, cur)
            if cur > prev:
                setattr(game.stats, attr, getattr(game.stats, attr) + int(cur - prev))
            self._prev_counters[key] = cur
        return out

    def dataplane_latency(self, game):
        return None

    def legit_check(self, game):
        self._step += 1
        if self.legit_every <= 0 or self._step % self.legit_every != 0:
            return None
        r = self._rpc("legit", pairs=4)
        if r.get("rtt_ms") is not None:
            game.stats.latency_ms.append(float(r["rtt_ms"]))
        return r

    def close(self):
        self._close_rpc()


def make_backend(cfg: Dict[str, Any], seed: int = 0):
    kind = cfg["backend"]["kind"]
    if kind == "sim":
        return SimBackend(cfg, seed)
    if kind == "ryu":
        return RyuMininetBackend(cfg, seed)
    raise ValueError(f"unknown backend: {kind}")
