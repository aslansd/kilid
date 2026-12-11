from __future__ import annotations

import json
from pathlib import Path

from kilid.bridge import (
    BuiltinSignallingTranscriptBackend,
    MultiScaleBridge,
    export_derman_compound_library,
    resolve_transcript_backend,
)
from kilid.bypass import BypassAuditor
from kilid.context import build_demo_cell_contexts
from kilid.inhibitors import build_demo_inhibitor_library, resolve_inhibitors
from kilid.store import KinomeStore


def test_multiscale_bridge_tfeb_ranks_concordant_dual_blockade_and_logs_daftar(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    contexts = build_demo_cell_contexts()
    tram = resolve_inhibitors(["trametinib"])[0]

    bridge = MultiScaleBridge(
        workspace_dir=ws,
        sites=store.list_sites(),
        transcript_backend=BuiltinSignallingTranscriptBackend(),
    )
    rep = bridge.run_bridge(
        site_id="TFEB_S142",
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        primary_inhibitor=tram,
        top_k=8,
        save=True,
    )

    assert rep.daftar_run_id is not None
    assert (ws / "bridges" / f"{rep.bridge_id}.json").exists()
    assert (ws / "bridges" / f"{rep.bridge_id}.md").exists()
    assert rep.objective.name == "antigen_sensitization"
    assert len(rep.pareto_regimen_ids) >= 1

    by_id = {r.regimen_id: r for r in rep.results}
    # Trametinib + Ulixertinib achieves concordant multi-scale antigen sensitization with low toxicity
    tram_ulix = by_id["trametinib__plus__ulixertinib"]
    assert tram_ulix.multi_scale_verdict == "CONCORDANT_MULTI_SCALE"
    assert tram_ulix.concordance_score == 1.0
    assert tram_ulix.tx_bystander_toxicity == 0.0
    # Single-agent Trametinib on TFEB_S142 is flagged as UPSTREAM_BYPASS_LIMITED
    tram_only = by_id["trametinib"]
    assert tram_only.multi_scale_verdict == "UPSTREAM_BYPASS_LIMITED"


def test_multiscale_bridge_rb1_surfaces_tagtociclib_vs_dinaciclib_safety_tradeoff(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    contexts = build_demo_cell_contexts()
    palbo = resolve_inhibitors(["palbociclib"])[0]

    bridge = MultiScaleBridge(
        workspace_dir=ws,
        sites=store.list_sites(),
        transcript_backend=BuiltinSignallingTranscriptBackend(),
    )
    rep = bridge.run_bridge(
        site_id="RB1_S807",
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        primary_inhibitor=palbo,
        top_k=8,
        save=True,
    )

    by_id = {r.regimen_id: r for r in rep.results}
    tagto = by_id["palbociclib__plus__tagtociclib"]
    dina = by_id["palbociclib__plus__dinaciclib"]

    # Selective CDK4/6 + CDK2 (Tagtociclib) beats pan-CDK (Dinaciclib) on bystander safety and joint TWI
    assert tagto.multi_scale_verdict == "CONCORDANT_MULTI_SCALE"
    assert dina.multi_scale_verdict == "TOXICITY_CONFLICT"
    assert tagto.tx_bystander_toxicity < dina.tx_bystander_toxicity - 0.5
    assert tagto.joint_twi > dina.joint_twi


def test_export_derman_library_and_backend_resolution(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    contexts = build_demo_cell_contexts()
    lib = build_demo_inhibitor_library()
    tram = resolve_inhibitors(["trametinib"], lib)[0]

    auditor = BypassAuditor(workspace_dir=ws, sites=store.list_sites())
    plan = auditor.plan_combinations(
        site_id="TFEB_S142",
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        library=lib,
        primary_inhibitor=tram,
        save=False,
    )
    out_json = export_derman_compound_library(plan, lib, ws / "derman_lib.json", top_n=4)
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 4
    assert data[0]["perturbation"]["items"][0]["smiles"] is not None

    backend = resolve_transcript_backend("builtin", workspace_dir=ws)
    assert backend.backend_id == "kilid-builtin-effector-v1"