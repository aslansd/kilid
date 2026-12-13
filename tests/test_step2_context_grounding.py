from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from kilid.aliases import (
    HUMAN_AFK_LEGACY_ALIASES,
    canonicalize_kinase_symbol,
    load_alias_map,
)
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


def test_hgnc_legacy_aliases_embl_ebi_columns_and_custom_mouse_map(tmp_path: Path) -> None:
    """Verify all 8/372 human HGNC legacy symbols, EMBL-EBI column names, custom alias maps & DB migration."""
    expected_8 = {
        "ADRBK1": ("P25098", "GRK2"),
        "ADRBK2": ("P35626", "GRK3"),
        "PAK7": ("Q9P286", "PAK5"),
        "PRPF4B": ("Q13523", "PRP4K"),
        "ADCK3": ("Q8NI60", "COQ8A"),
        "ADCK4": ("Q96D53", "COQ8B"),
        "GSG2": ("Q8TF76", "HASPIN"),
        "ICK": ("Q9UPZ9", "CILK1"),
    }
    assert set(HUMAN_AFK_LEGACY_ALIASES) == set(expected_8)
    for legacy, (acc, primary) in expected_8.items():
        assert canonicalize_kinase_symbol(legacy) == primary
        assert canonicalize_kinase_symbol("", uniprot_accession=acc) == primary

    # Simulate pre-v0.1.1 SQLite DB missing site_topology and raw_kinase_name columns
    ws = tmp_path / "ws_legacy_db"
    ws.mkdir()
    legacy_db = ws / "kinome.db"
    with sqlite3.connect(str(legacy_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE sites (
                site_id TEXT PRIMARY KEY,
                substrate_gene TEXT NOT NULL,
                substrate_uniprot TEXT NOT NULL,
                residue TEXT NOT NULL,
                position INTEGER NOT NULL,
                species TEXT NOT NULL,
                etd_at_10 REAL NOT NULL,
                background_median_prob REAL NOT NULL,
                plddt REAL,
                compartments_json TEXT NOT NULL,
                pathway TEXT NOT NULL,
                source TEXT NOT NULL
            );
            CREATE TABLE predictions (
                site_id TEXT NOT NULL,
                kinase_gene TEXT NOT NULL,
                kinase_uniprot TEXT NOT NULL,
                kinase_family TEXT NOT NULL,
                probability REAL NOT NULL,
                rank INTEGER NOT NULL,
                compartments_json TEXT NOT NULL,
                PRIMARY KEY (site_id, kinase_gene)
            );
            """
        )

    store = KinomeStore(workspace_dir=ws)
    # Ingest EMBL-EBI native column names (kinase_name, kinase_accession, topological_domain)
    afk_csv = tmp_path / "afk_mouse_and_human.csv"
    afk_csv.write_text(
        "site_id,substrate_gene,substrate_accession,residue,position,species,etd_at_10,"
        "kinase_name,kinase_accession,kinase_family,probability,rank,compartments,kinase_compartments,topological_domain\n"
        "ITGA6_S1050_MM,Itga6,Q61739,S,1050,mus_musculus,2.60,PKCa,P20444,AGC,0.68,1,plasma_membrane;cytoplasm,cytoplasm;plasma_membrane,Cytoplasmic (1038-1091)\n"
        "ITGA6_S1050_MM,Itga6,Q61739,S,1050,mus_musculus,2.60,GPRK6,O70293,AGC,0.31,2,plasma_membrane;cytoplasm,cytoplasm;plasma_membrane,Cytoplasmic (1038-1091)\n",
        encoding="utf-8",
    )
    alias_csv = tmp_path / "mouse_kinbase_aliases.csv"
    alias_csv.write_text(
        "alias,kinase_accession,gene_primary\n"
        "PKCa,P20444,PRKCA\n"
        "GPRK6,O70293,GRK6\n",
        encoding="utf-8",
    )
    custom_map = load_alias_map(alias_csv)
    assert store.ingest_file(afk_csv, alias_map=custom_map) == 1

    rec = store.get_site("ITGA6_S1050_MM")
    assert rec is not None
    assert rec.site_topology == "cytoplasmic"
    assert [c.kinase_gene for c in rec.candidates] == ["PRKCA", "GRK6"]
    assert rec.candidates[0].raw_kinase_name == "PKCa"


def test_ednrb_melanocyte_grk1_pruning_and_adrbk1_grk2_rescue(tmp_path: Path) -> None:
    """Human melanocyte EDNRB (P24530): prune retina-restricted GRK1 and rescue ADRBK1->GRK2."""
    ws = tmp_path / "ws_ednrb"
    store = KinomeStore(workspace_dir=ws)
    afk_csv = tmp_path / "ednrb_afk.csv"
    afk_csv.write_text(
        "site_id,substrate_gene,substrate_accession,residue,position,species,etd_at_10,"
        "kinase_name,kinase_accession,kinase_family,probability,rank,compartments,kinase_compartments,topological_domain\n"
        "EDNRB_S421,EDNRB,P24530,S,421,homo_sapiens,2.95,GRK1,Q15835,AGC,0.63,1,plasma_membrane;cytoplasm,plasma_membrane;cytoplasm,Cytoplasmic\n"
        "EDNRB_S421,EDNRB,P24530,S,421,homo_sapiens,2.95,ADRBK1,P25098,AGC,0.58,2,plasma_membrane;cytoplasm,plasma_membrane;cytoplasm,Cytoplasmic\n"
        "EDNRB_S421,EDNRB,P24530,S,421,homo_sapiens,2.95,GRK5,P34947,AGC,0.52,3,plasma_membrane;cytoplasm,plasma_membrane;cytoplasm,Cytoplasmic\n"
        "EDNRB_S421,EDNRB,P24530,S,421,homo_sapiens,2.95,GRK6,P43250,AGC,0.48,4,plasma_membrane;cytoplasm,plasma_membrane;cytoplasm,Cytoplasmic\n",
        encoding="utf-8",
    )
    assert store.ingest_file(afk_csv) == 1
    site = store.get_site("EDNRB_S421")
    assert site is not None
    # ADRBK1 (P25098) canonicalized to GRK2 while preserving raw_kinase_name
    by_cand = {c.kinase_gene: c for c in site.candidates}
    assert "GRK2" in by_cand
    assert by_cand["GRK2"].raw_kinase_name == "ADRBK1"

    melanocyte = CellContextProfile(
        cell_id="human-skin-melanocyte",
        cell_type="Human Epidermal Melanocyte (GRCh38)",
        tissue="skin",
        role="target",
        n_cells=320,
        expression={"EDNRB": 3.40, "GRK1": 0.0, "GRK2": 2.85, "GRK5": 2.40, "GRK6": 2.25},
        detection_fraction={"EDNRB": 0.90, "GRK1": 0.0, "GRK2": 0.82, "GRK5": 0.74, "GRK6": 0.70},
    )
    rep = ground_site_in_context(site=site, cell=melanocyte, workspace_dir=ws, save=True)
    assert rep.raw_top_kinase == "GRK1"
    assert rep.grounded_top_kinase == "GRK2"
    assert rep.top_kinase_changed is True

    by_edge = {e.kinase_gene: e for e in rep.edges}
    assert by_edge["GRK1"].status == "KINASE_UNEXPRESSED"
    assert by_edge["GRK1"].feasibility_score == 0.0
    assert by_edge["GRK2"].status == "ACTIVE_IN_CONTEXT"
    assert by_edge["GRK5"].status == "ACTIVE_IN_CONTEXT"
    assert by_edge["GRK6"].status == "ACTIVE_IN_CONTEXT"


def test_itga6_t592_extracellular_topology_guard_vs_cytoplasmic_tail(tmp_path: Path) -> None:
    """Human ITGA6 (P23229) 592T sits in Extracellular (24-1050): cytosolic PRKCA must be blocked."""
    ws = tmp_path / "ws_itga6"
    keratinocyte = CellContextProfile(
        cell_id="human-keratinocyte",
        cell_type="Human Basal Keratinocyte",
        tissue="skin",
        role="target",
        n_cells=400,
        expression={"ITGA6": 3.60, "PRKCA": 3.10, "FAM20C": 2.10},
        detection_fraction={"ITGA6": 0.92, "PRKCA": 0.85, "FAM20C": 0.60},
    )

    # 1. Human ITGA6 T592: Extracellular topological domain (24-1050)
    # Both ITGA6 and PRKCA carry "plasma_membrane" -> compartment overlap alone would NOT catch this!
    ext_site = PhosphoSiteRecord(
        site_id="ITGA6_T592",
        substrate_gene="ITGA6",
        substrate_uniprot="P23229",
        residue="T",
        position=592,
        etd_at_10=2.88,
        compartments=["plasma_membrane"],
        site_topology="extracellular",
        pathway="integrin_adhesion",
        candidates=[
            KinasePrediction(
                kinase_gene="PRKCA",
                kinase_uniprot="P17252",
                kinase_family="AGC",
                probability=0.72,
                rank=1,
                compartments=["cytoplasm", "plasma_membrane"],
            ),
            KinasePrediction(
                kinase_gene="FAM20C",
                kinase_uniprot="Q8IXL6",
                kinase_family="FAM20",
                probability=0.45,
                rank=2,
                compartments=["extracellular", "golgi_lumen", "plasma_membrane"],
            ),
        ],
    )
    rep_ext = ground_site_in_context(site=ext_site, cell=keratinocyte, workspace_dir=ws, save=True)
    by_ext = {e.kinase_gene: e for e in rep_ext.edges}
    assert by_ext["PRKCA"].topology_accessible is False
    assert by_ext["PRKCA"].status == "TOPOLOGY_INACCESSIBLE"
    assert by_ext["PRKCA"].feasibility_score == 0.0
    assert by_ext["FAM20C"].topology_accessible is True
    assert by_ext["FAM20C"].status == "ACTIVE_IN_CONTEXT"
    assert rep_ext.grounded_top_kinase == "FAM20C"
    assert any("extracellular" in w.lower() for w in rep_ext.warnings)

    # 2. Cytoplasmic-tail site (e.g. human 1077-1130 or mouse 1050S inside 1038-1091): PRKCA is valid
    cyto_site = ext_site.model_copy(
        update={"site_id": "ITGA6_S1095", "residue": "S", "position": 1095, "site_topology": "cytoplasmic"}
    )
    rep_cyto = ground_site_in_context(site=cyto_site, cell=keratinocyte, workspace_dir=ws, save=False)
    by_cyto = {e.kinase_gene: e for e in rep_cyto.edges}
    assert by_cyto["PRKCA"].topology_accessible is True
    assert by_cyto["PRKCA"].status == "ACTIVE_IN_CONTEXT"
    assert rep_cyto.grounded_top_kinase == "PRKCA"


def test_bidirectional_alias_lookup_in_grounding_without_reingest() -> None:
    """In-memory PhosphoSiteRecord with legacy ADRBK1 still resolves against GRCh38 GRK2 expression."""
    site = PhosphoSiteRecord(
        site_id="ADRB2_S355",
        substrate_gene="ADRB2",
        substrate_uniprot="P07550",
        residue="S",
        position=355,
        etd_at_10=2.80,
        compartments=["plasma_membrane", "cytoplasm"],
        site_topology="cytoplasmic",
        candidates=[
            KinasePrediction(
                kinase_gene="ADRBK1",
                kinase_uniprot="P25098",
                kinase_family="AGC",
                probability=0.66,
                rank=1,
                compartments=["cytoplasm", "plasma_membrane"],
            )
        ],
    )
    cell_grch38 = CellContextProfile(
        cell_id="grch38-cell",
        cell_type="GRCh38 Cell",
        expression={"ADRB2": 3.0, "GRK2": 2.9},
        detection_fraction={"ADRB2": 0.9, "GRK2": 0.85},
    )
    rep = ground_site_in_context(site=site, cell=cell_grch38, save=False)
    assert rep.edges[0].kinase_gene == "GRK2"
    assert rep.edges[0].status == "ACTIVE_IN_CONTEXT"
    assert rep.edges[0].kinase_expr == 2.9
