from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from kilid.bridge import BuiltinSignallingTranscriptBackend
from kilid.router import KinomeRouter
from kilid.server import create_app
from kilid.store import build_demo_human_sites


def test_kinome_router_deterministic_5_intents() -> None:
    router = KinomeRouter(use_ollama=False)
    sites = build_demo_human_sites()

    d_cal = router.route("Calibrate PRKN_S65 for singleton kinase rescue", sites=sites)
    assert d_cal.intent == "calibrate_site"
    assert d_cal.arguments["site_id"] == "PRKN_S65"

    d_grd = router.route("Ground TFEB_S142 in thyroid tumor cells", sites=sites)
    assert d_grd.intent == "ground_site"
    assert d_grd.arguments["site_id"] == "TFEB_S142"
    assert d_grd.arguments["preset"] == "thyroid_tumor_mapk_high"

    d_diff = router.route("Compare target tumor vs healthy bystander signalling selectivity", sites=sites)
    assert d_diff.intent == "diff_context"

    d_byp = router.route("Audit Palbociclib bypass resistance on RB1_S807", sites=sites)
    assert d_byp.intent == "audit_bypass"
    assert d_byp.arguments["site_id"] == "RB1_S807"
    assert d_byp.arguments["inhibitors"] == ["palbociclib"]

    d_br = router.route("Run multi-scale derman bridge on TFEB_S142 with Trametinib", sites=sites)
    assert d_br.intent == "run_bridge"
    assert d_br.arguments["site_id"] == "TFEB_S142"
    assert d_br.arguments["primary"] == "trametinib"


def test_server_zero_cdn_ui_and_end_to_end_api(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    app = create_app(
        workspace_dir=ws,
        tx_backend=BuiltinSignallingTranscriptBackend(),
        use_ollama_router=False,
    )
    client = TestClient(app)

    # Zero-CDN air-gap UI verification
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "kilid" in html_resp.text
    assert "https://" not in html_resp.text
    assert "http://" not in html_resp.text

    # Health & Catalog
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["store"]["n_sites"] == 6

    cat = client.get("/api/catalog").json()
    assert len(cat["sites"]) == 6
    assert len(cat["inhibitors"]) == 8

    # End-to-end REST workflows
    cal = client.post("/api/calibrate", json={"site_id": "PRKN_S65"}).json()
    assert cal["verdict"] == "SINGLETON_RESCUE"
    assert cal["daftar_run_id"] is not None

    grd = client.post("/api/ground", json={"site_id": "TFEB_S142", "preset": "thyroid_tumor_mapk_high"}).json()
    assert grd["grounded_top_kinase"] == "MAPK1"

    diff = client.post("/api/diff-context", json={}).json()
    assert diff["n_tumor_selective"] >= 5

    byp = client.post("/api/audit-bypass", json={"site_id": "RB1_S807", "inhibitors": ["palbociclib"]}).json()
    assert byp["bypass_risk"] == "HIGH_BYPASS_RISK"

    combo = client.post("/api/plan-combo", json={"site_id": "RB1_S807", "primary": "palbociclib"}).json()
    assert combo["candidates"][0]["regimen_id"] == "palbociclib__plus__dinaciclib"

    br = client.post("/api/bridge", json={"site_id": "RB1_S807", "primary": "palbociclib"}).json()
    assert br["results"][0]["regimen_id"] == "palbociclib__plus__tagtociclib"

    ask = client.post("/api/ask", json={"query": "Calibrate PRKN_S65 for singleton rescue"}).json()
    assert ask["decision"]["intent"] == "calibrate_site"
    assert ask["artifact_type"] == "calibration"

    # Saved artifact retrieval & path-traversal guard
    fetched = client.get(f"/api/artifacts/bridges/{br['bridge_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["bridge_id"] == br["bridge_id"]

    bad_kind = client.get("/api/artifacts/invalid/foo")
    assert bad_kind.status_code == 400

    bad_id = client.get("/api/artifacts/bridges/..%2Fsecret")
    assert bad_id.status_code in (400, 404)
    

def test_router_validates_and_falls_back_on_malformed_functiongemma_args(
    monkeypatch,
) -> None:
    import httpx

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            # Simulates FunctionGemma putting a site_id with leading space into 'primary'
            return {
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "run_bridge",
                                "arguments": {"site_id": " RB1_S807", "primary": " RB1_S807"},
                            }
                        }
                    ]
                }
            }

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    router = KinomeRouter(use_ollama=True)
    decision = router.route(
        "Run multi-scale bridge on RB1_S807 with Palbociclib",
        sites=build_demo_human_sites(),
    )
    assert decision.router_backend == "deterministic_offline"
    assert decision.fallback_reason is not None
    assert "validation failed" in decision.fallback_reason.lower()
    assert decision.intent == "run_bridge"
    assert decision.arguments["site_id"] == "RB1_S807"
    assert decision.arguments["primary"] == "palbociclib"