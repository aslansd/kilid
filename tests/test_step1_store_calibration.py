from __future__ import annotations

from pathlib import Path

from kilid.calibration import calibrate_site, classify_trust_tier
from kilid.schema import CalibrationVerdict, Species, TrustTier
from kilid.store import KinomeStore


def test_human_etd_trust_tier_cutoffs() -> None:
    assert classify_trust_tier(3.10, Species.HUMAN) == TrustTier.VERY_HIGH
    assert classify_trust_tier(2.40, Species.HUMAN) == TrustTier.HIGH
    assert classify_trust_tier(1.90, Species.HUMAN) == TrustTier.MEDIUM
    assert classify_trust_tier(1.40, Species.HUMAN) == TrustTier.LOW
    assert classify_trust_tier(0.72, Species.HUMAN) == TrustTier.VERY_LOW_ABSTAIN


def test_store_and_2d_joint_calibration_rescues_pink1_and_abstains_noise(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    n_loaded = store.load_demo_panel()
    assert n_loaded == 6
    # Idempotent reload
    assert store.load_demo_panel() == 6
    assert store.summary().n_sites == 6

    # 1. Very High trust paralogue-rich site -> DIRECT_CANDIDATE + redundancy warning
    myc = store.get_site("MYC_S62")
    assert myc is not None
    rep_myc = calibrate_site(myc, workspace_dir=ws, save=True)
    assert rep_myc.verdict == CalibrationVerdict.DIRECT_CANDIDATE
    assert rep_myc.top_kinase == "MAPK1"
    assert rep_myc.effective_kinase_count > 4.5
    assert any("redundancy" in w.lower() for w in rep_myc.warnings)
    assert rep_myc.daftar_run_id is not None
    assert (ws / "calibrations" / f"{rep_myc.calibration_id}.md").exists()

    # 2. PINK1 on Parkin S65 -> Very Low ETD@10 but rescued as SINGLETON_RESCUE
    prkn = store.get_site("PRKN_S65")
    assert prkn is not None
    rep_prkn = calibrate_site(prkn, workspace_dir=ws, save=True)
    assert rep_prkn.trust_tier == TrustTier.VERY_LOW_ABSTAIN
    assert rep_prkn.is_singleton_rescue is True
    assert rep_prkn.abstain_recommended is False
    assert rep_prkn.verdict == CalibrationVerdict.SINGLETON_RESCUE
    assert rep_prkn.enrichment_vs_background > 50.0

    # 3. Genuine noisy MS site -> ABSTAIN_NOISE
    noise = store.get_site("UNANN_S112")
    assert noise is not None
    rep_noise = calibrate_site(noise, workspace_dir=ws, save=True)
    assert rep_noise.verdict == CalibrationVerdict.ABSTAIN_NOISE
    assert rep_noise.abstain_recommended is True
    assert rep_noise.is_singleton_rescue is False


def test_csv_afk_ingestion(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    csv_path = tmp_path / "afk_sample.csv"
    csv_path.write_text(
        "site_id,substrate_gene,substrate_uniprot,residue,position,species,etd_at_10,kinase_gene,kinase_family,probability,rank,compartments,kinase_compartments\n"
        "STAT1_S727,STAT1,P42224,S,727,homo_sapiens,2.85,CDK8,CDK,0.62,1,nucleus;cytoplasm,nucleus\n"
        "STAT1_S727,STAT1,P42224,S,727,homo_sapiens,2.85,MAPK14,MAPK,0.44,2,nucleus;cytoplasm,nucleus;cytoplasm\n",
        encoding="utf-8",
    )
    store = KinomeStore(workspace_dir=ws)
    assert store.ingest_file(csv_path) == 1
    rec = store.get_site("STAT1_S727")
    assert rec is not None
    assert len(rec.candidates) == 2
    assert rec.candidates[0].kinase_gene == "CDK8"
    assert "nucleus" in rec.compartments