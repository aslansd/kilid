from __future__ import annotations

from pathlib import Path

import numpy as np

from kilid.context import (
    build_demo_cell_contexts,
    compare_paired_contexts,
    ground_site_in_context,
    pseudobulk_context_from_matrix,
)
from kilid.schema import CellContextProfile, KinasePrediction, PhosphoSiteRecord
from kilid.store import KinomeStore


def test_pseudobulk_matrix_computes_log1p_and_detection_fraction() -> None:
    counts = np.array(
        [
            [0.0, 20.0, 80.0],
            [0.0, 0.0, 100.0],
        ],
        dtype=np.float64,
    )
    prof = pseudobulk_context_from_matrix(
        counts=counts,
        gene_names=["pink1", "mapk1", "myc"],
        cell_id="cluster-1",
        cell_type="test_tumor",
    )
    assert prof.n_cells == 2
    assert prof.detection_fraction["PINK1"] == 0.0
    assert prof.detection_fraction["MAPK1"] == 0.5
    assert prof.detection_fraction["MYC"] == 1.0
    assert prof.expression["MYC"] > prof.expression["MAPK1"] > prof.expression["PINK1"] == 0.0


def test_context_grounding_reranks_unexpressed_and_compartment_mismatched_kinases(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    site = PhosphoSiteRecord(
        site_id="TEST_S100",
        substrate_gene="SUBX",
        substrate_uniprot="P99999",
        residue="S",
        position=100,
        etd_at_10=2.90,
        compartments=["mitochondria"],
        candidates=[
            KinasePrediction(
                kinase_gene="KIN_OFF",
                kinase_family="FAM1",
                probability=0.80,
                rank=1,
                compartments=["mitochondria"],
            ),
            KinasePrediction(
                kinase_gene="KIN_WRONG_LOC",
                kinase_family="FAM1",
                probability=0.75,
                rank=2,
                compartments=["nucleus"],
            ),
            KinasePrediction(
                kinase_gene="KIN_TRUE",
                kinase_family="FAM2",
                probability=0.60,
                rank=3,
                compartments=["mitochondria"],
            ),
        ],
    )
    cell = CellContextProfile(
        cell_id="c-mito",
        cell_type="Mito Active Cell",
        expression={"SUBX": 3.0, "KIN_OFF": 0.0, "KIN_WRONG_LOC": 3.2, "KIN_TRUE": 3.1},
        detection_fraction={"SUBX": 0.9, "KIN_OFF": 0.0, "KIN_WRONG_LOC": 0.9, "KIN_TRUE": 0.9},
    )
    rep = ground_site_in_context(site=site, cell=cell, workspace_dir=ws, save=True)
    assert rep.raw_top_kinase == "KIN_OFF"
    assert rep.grounded_top_kinase == "KIN_TRUE"
    assert rep.top_kinase_changed is True
    assert rep.daftar_run_id is not None
    assert (ws / "groundings" / f"{rep.grounding_id}.md").exists()

    by_kin = {e.kinase_gene: e for e in rep.edges}
    assert by_kin["KIN_OFF"].status == "KINASE_UNEXPRESSED"
    assert by_kin["KIN_WRONG_LOC"].status == "COMPARTMENT_MISMATCH"
    assert by_kin["KIN_TRUE"].status == "ACTIVE_IN_CONTEXT"
    assert by_kin["KIN_TRUE"].rank_shift == 2


def test_paired_grounding_separates_tumor_selective_drivers_from_bystander_and_noise(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    store = KinomeStore(workspace_dir=ws)
    store.load_demo_panel()
    contexts = build_demo_cell_contexts()

    rep = compare_paired_contexts(
        sites=store.list_sites(),
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        workspace_dir=ws,
        save=True,
    )
    assert rep.daftar_run_id is not None
    assert rep.n_tumor_selective >= 5
    assert rep.n_abstained_sites == 1
    assert (ws / "groundings" / f"{rep.diff_id}.md").exists()

    by_edge = {(e.kinase_gene, e.site_id): e for e in rep.edges}
    # MAPK/MEK/CDK4 drivers should be tumor-selective
    assert by_edge[("MAP2K1", "MAPK1_T185")].clinical_role == "TUMOR_SELECTIVE_DRIVER"
    assert by_edge[("CDK4", "RB1_S807")].clinical_role == "TUMOR_SELECTIVE_DRIVER"
    assert by_edge[("MAPK1", "MYC_S62")].clinical_role == "TUMOR_SELECTIVE_DRIVER"
    # mTOR on TFEB_S142 is active in both tumor and healthy bystander -> shared risk
    assert by_edge[("MTOR", "TFEB_S142")].clinical_role == "SHARED_HOUSEKEEPING_RISK"
    # PINK1 -> PRKN_S65 is restricted to healthy mitochondria in this comparison
    assert by_edge[("PINK1", "PRKN_S65")].clinical_role == "BYSTANDER_RESTRICTED"
    # Noisy site stays abstained
    assert by_edge[("CSNK2A1", "UNANN_S112")].clinical_role == "ABSTAINED_SITE"