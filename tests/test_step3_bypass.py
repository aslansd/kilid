from __future__ import annotations

from pathlib import Path

from kilid.bypass import BypassAuditor
from kilid.context import build_demo_cell_contexts
from kilid.inhibitors import (
    build_demo_inhibitor_library,
    load_inhibitor_library,
    resolve_inhibitors,
)
from kilid.store import KinomeStore


def test_palbociclib_bypass_on_rb1_and_cdk2_combination_closure(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    tumor = build_demo_cell_contexts()["thyroid_tumor_mapk_high"]
    auditor = BypassAuditor(workspace_dir=ws, sites=store.list_sites())

    # Single-agent Palbociclib (CDK4/6) leaves CDK2 and CDK1 active -> HIGH_BYPASS_RISK
    palbo = resolve_inhibitors(["palbociclib"])
    rep_single = auditor.audit_inhibitor(site_id="RB1_S807", cell=tumor, inhibitors=palbo)
    assert rep_single.bypass_risk == "HIGH_BYPASS_RISK"
    assert rep_single.daftar_run_id is not None
    assert (ws / "bypass" / f"{rep_single.bypass_id}.md").exists()
    escape_genes = [h.kinase_gene for h in rep_single.escape_kinases]
    assert "CDK2" in escape_genes
    assert "CDK1" in escape_genes

    # Co-targeting with Dinaciclib (CDK1/2/5) sharply increases suppression and drops residual flux
    combo = resolve_inhibitors(["palbociclib", "dinaciclib"])
    rep_combo = auditor.audit_inhibitor(site_id="RB1_S807", cell=tumor, inhibitors=combo)
    assert rep_combo.suppression_fraction > rep_single.suppression_fraction + 0.35
    assert rep_combo.post_inhibition_flux < 0.30
    assert rep_combo.bypass_risk != "HIGH_BYPASS_RISK"


def test_trametinib_1hop_cascade_propagation_and_mtor_cross_family_bypass(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    tumor = build_demo_cell_contexts()["thyroid_tumor_mapk_high"]
    auditor = BypassAuditor(workspace_dir=ws, sites=store.list_sites())
    tram = resolve_inhibitors(["trametinib"])

    # Without cascade propagation, Trametinib (MAP2K1/2) does not directly bind TFEB_S142 kinases
    rep_no_casc = auditor.audit_inhibitor(
        site_id="TFEB_S142", cell=tumor, inhibitors=tram, cascade_propagation=False, save=False
    )
    assert rep_no_casc.bypass_risk == "INEFFECTIVE_NO_TARGET"

    # With 1-hop cascade propagation (MAP2K1/2 -> MAPK1_T185 => MAPK1/3), Trametinib attenuates ERK1/2
    # while flagging cross-family MTOR as the primary compensatory escape kinase
    rep_casc = auditor.audit_inhibitor(
        site_id="TFEB_S142", cell=tumor, inhibitors=tram, cascade_propagation=True, save=True
    )
    
    assert "MAPK1" in rep_casc.cascade_attenuated_kinases
    assert "MAPK3" in rep_casc.cascade_attenuated_kinases
    assert rep_casc.suppression_fraction > rep_no_casc.suppression_fraction
    assert rep_casc.suppression_fraction > 0.10
    assert rep_casc.bypass_risk == "HIGH_BYPASS_RISK"
    assert rep_casc.escape_kinases[0].kinase_gene == "MTOR"
    assert rep_casc.escape_kinases[0].is_cross_family is True


def test_paired_combo_planner_and_custom_csv_inhibitor_loader(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    contexts = build_demo_cell_contexts()
    auditor = BypassAuditor(workspace_dir=ws, sites=store.list_sites())

    palbo = resolve_inhibitors(["palbociclib"])[0]
    plan = auditor.plan_combinations(
        site_id="RB1_S807",
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        library=build_demo_inhibitor_library(),
        primary_inhibitor=palbo,
        save=True,
    )
    assert plan.daftar_run_id is not None
    assert (ws / "bypass" / f"{plan.combo_id}.md").exists()
    assert len(plan.pareto_regimen_ids) >= 1
    assert plan.candidates[0].regimen_id == "palbociclib__plus__dinaciclib"
    assert plan.candidates[0].combination_gain > 0.35

    csv_path = tmp_path / "custom_inhibitors.csv"
    csv_path.write_text(
        "inhibitor_id,name,mechanism_class,concentration,targets\n"
        "custom_dual,DualMEKMTOR,Dual inhibitor,0.5 uM,MAP2K1:0.90;MAP2K2:0.90;MTOR:0.85\n",
        encoding="utf-8",
    )
    loaded = load_inhibitor_library(csv_path)
    assert len(loaded) == 1
    assert loaded[0].target_inhibition["MTOR"] == 0.85