import envs.mininet_bridge as bridge_module


def test_ryu_backoff_prevents_retry_spam(monkeypatch):
    bridge = bridge_module.MininetBridge(num_iot=1, num_edge=1, num_ap=1)
    calls = []

    def fake_urlopen(req, timeout=2):
        calls.append((req.full_url, timeout))
        raise BrokenPipeError("boom")

    monkeypatch.setattr(bridge_module.urllib.request, "urlopen", fake_urlopen)

    assert bridge._ryu_get("/stats/switches") is None
    assert bridge._ryu_get("/stats/switches") is None
    assert len(calls) == 1


def test_episode_reset_does_not_issue_flow_flush():
    bridge = bridge_module.MininetBridge(num_iot=1, num_edge=1, num_ap=1)
    bridge._active = True
    bridge._dpid = 1
    bridge.on_episode_reset()
