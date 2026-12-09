"""Tests unitaires des délais HTTP du backend Ryu."""
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sdn_edge.backends import RyuMininetBackend  # noqa: E402


def test_reset_uses_its_own_http_timeout():
    cfg = {
        "backend": {
            "ryu_rest": "http://127.0.0.1:8080",
            "mininet_rpc": "127.0.0.1:9091",
            "request_timeout_s": 5.0,
            "reset_timeout_s": 30.0,
            "probe_traffic": False,
        }
    }
    backend = RyuMininetBackend(cfg)
    backend._http = Mock(return_value={"controller_ms": 100.0})

    class Spec:
        nodes = [{"id": 0, "ip": "10.0.0.1", "mac": "00:00:00:00:00:01"}]
        honeypots = [{"edge_node": 0, "ip": "10.0.3.1", "mac": "00:00:00:00:03:01"}]

    class Game:
        spec = Spec()
        vips = ["10.200.0.1"]
        levers = {"mtd"}

    backend.reset(Game())

    assert backend._http.call_args.kwargs["timeout"] == 30.0
    assert backend._http.call_args.args[2]["honeypots"] == {}
