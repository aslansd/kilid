from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Literal

import daftar
import numpy as np

from kilid.aliases import (
    EXTRACELLULAR_COMPARTMENT_TAGS,
    EXTRACELLULAR_KINASES,
    canonicalize_kinase_symbol,
    lookup_expression_with_aliases,
    normalize_site_topology,
)
from kilid.calibration import calibrate_site, compute_top_k_entropy
from kilid.schema import (
    CalibrationVerdict,
    CellContextProfile,
    DifferentialEdgeSummary,
    GroundedKinaseEdge,
    PairedGroundingReport,
    PhosphoSiteRecord,
    SiteGroundingReport,
    SiteTopology,
)
from kilid.store import normalize_symbol


def pseudobulk_context_from_matrix(
    counts: np.ndarray,
    gene_names: list[str],
    cell_id: str,
    cell_type: str,
    tissue: str = "unknown",
    role: Literal["target", "bystander", "control"] = "target",
    target_sum: float = 1e4,
    already_log1p: bool = False,
) -> CellContextProfile:
    """Convert a 1D or 2D (cells x genes) matrix into pseudobulk log1p + detection fractions."""
    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        mat = arr.reshape(1, -1)
    elif arr.ndim == 2:
        if arr.shape[0] == 0:
            raise ValueError("Cannot pseudobulk an empty cell matrix.")
        mat = arr
    else:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")

    if mat.shape[1] != len(gene_names):
        raise ValueError(
            f"Gene count mismatch: matrix has {mat.shape[1]} cols vs {len(gene_names)} names."
        )

    mat = np.maximum(mat, 0.0)
    n_cells = int(mat.shape[0])
    det_fracs = np.mean(mat > 0.0, axis=0)

    if already_log1p:
        pooled = np.mean(mat, axis=0)
    else:
        summed = np.sum(mat, axis=0)
        total = float(np.sum(summed))
        if total > 0.0:
            summed = (summed / total) * target_sum
        pooled = np.log1p(summed)

    expression: dict[str, float] = {}
    detection: dict[str, float] = {}
    for raw_g, val, df in zip(gene_names, pooled, det_fracs, strict=True):
        g = normalize_symbol(raw_g)
        if not g:
            continue
        v_r = round(float(val), 6)
        d_r = round(float(df), 4)
        if g in expression:
            expression[g] = max(expression[g], v_r)
            detection[g] = max(detection[g], d_r)
        else:
            expression[g] = v_r
            detection[g] = d_r

    return CellContextProfile(
        cell_id=cell_id,
        cell_type=cell_type,
        tissue=tissue,
        role=role,
        n_cells=n_cells,
        expression=expression,
        detection_fraction=detection,
    )


def inspect_h5ad_groups(
    h5ad_path: Path,
    cell_type_col: str = "cell_type",
) -> dict[str, Any]:
    """Inspect cell types and dimensions of a local single-cell .h5ad file."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            "anndata is required to inspect .h5ad files. Install with: uv sync --extra anndata"
        ) from exc

    adata = ad.read_h5ad(str(h5ad_path), backed="r")
    try:
        obs_cols = list(adata.obs.columns)
        counts: dict[str, int] = {}
        if cell_type_col in adata.obs.columns:
            vc = adata.obs[cell_type_col].astype(str).value_counts()
            counts = {str(k): int(v) for k, v in vc.items()}
        return {
            "path": str(h5ad_path),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "obs_columns": obs_cols,
            "cell_type_col": cell_type_col,
            "cell_type_counts": counts,
        }
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


def load_cell_context_from_h5ad(
    h5ad_path: Path,
    cell_type_value: str,
    cell_type_col: str = "cell_type",
    role: Literal["target", "bystander", "control"] = "target",
    tissue: str = "h5ad_cohort",
    layer: str | None = None,
    gene_symbol_col: str | None = None,
    already_log1p: bool = False,
) -> CellContextProfile:
    """Pseudobulk cells matching obs[cell_type_col] == cell_type_value into a CellContextProfile."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            "anndata is required to load .h5ad files. Install with: uv sync --extra anndata"
        ) from exc

    adata = ad.read_h5ad(str(h5ad_path))
    if cell_type_col not in adata.obs.columns:
        raise ValueError(
            f"Column {cell_type_col!r} not found in {h5ad_path.name}: {list(adata.obs.columns)}"
        )

    mask = adata.obs[cell_type_col].astype(str).to_numpy() == str(cell_type_value)
    if not np.any(mask):
        avail = sorted(adata.obs[cell_type_col].astype(str).unique().tolist())
        raise ValueError(
            f"Cell type {cell_type_value!r} not found in {cell_type_col!r}. Available: {avail[:12]}"
        )

    sub = adata[mask]
    mat = sub.layers[layer] if (layer is not None and layer in sub.layers) else sub.X
    dense = np.asarray(mat.toarray() if hasattr(mat, "toarray") else mat, dtype=np.float64)
    gene_names = (
        [str(g) for g in sub.var[gene_symbol_col].tolist()]
        if (gene_symbol_col and gene_symbol_col in sub.var.columns)
        else [str(g) for g in sub.var_names.tolist()]
    )
    safe_id = f"{h5ad_path.stem}:{cell_type_value}".replace(" ", "_").lower()
    return pseudobulk_context_from_matrix(
        counts=dense,
        gene_names=gene_names,
        cell_id=safe_id,
        cell_type=cell_type_value,
        tissue=tissue,
        role=role,
        already_log1p=already_log1p,
    )


def load_cell_context_json(path: Path) -> CellContextProfile:
    """Load a CellContextProfile JSON file and normalize gene symbols."""
    prof = CellContextProfile.model_validate_json(path.read_text(encoding="utf-8"))
    norm_expr = {normalize_symbol(k): float(v) for k, v in prof.expression.items()}
    norm_det = {normalize_symbol(k): float(v) for k, v in prof.detection_fraction.items()}
    return prof.model_copy(update={"expression": norm_expr, "detection_fraction": norm_det})


def build_demo_cell_contexts() -> dict[str, CellContextProfile]:
    """Built-in paired Target tumor, Healthy bystander, and Mitostress neuron scRNA-seq contexts."""
    tumor_expr = {
        "MYC": 3.95,
        "TFEB": 2.40,
        "RB1": 2.85,
        "MAPK1": 3.45,
        "MAPK3": 3.10,
        "MAP2K1": 3.25,
        "MAP2K2": 2.95,
        "MAP2K5": 0.45,
        "MAP2K4": 0.60,
        "MAP2K6": 0.30,
        "MAP2K7": 0.35,
        "CDK4": 3.50,
        "CDK6": 0.25,
        "CDK2": 2.90,
        "CDK1": 2.65,
        "CDK5": 0.20,
        "MTOR": 2.55,
        "GSK3B": 1.65,
        "MAPK8": 1.15,
        "MAPK14": 1.40,
        "AKT1": 2.20,
        "PINK1": 0.12,
        "PRKN": 0.05,
        "TBK1": 1.25,
        "ULK1": 0.80,
        "LRRK2": 0.05,
        "CSNK1A1": 2.10,
        "CSNK2A1": 2.40,
        "PRKACA": 1.50,
        "C1ORF99": 0.15,
    }
    tumor_det = {g: (0.85 if v >= 2.0 else (0.45 if v >= 0.5 else 0.08)) for g, v in tumor_expr.items()}

    bystander_expr = {
        "MYC": 0.55,
        "TFEB": 1.65,
        "RB1": 1.80,
        "MAPK1": 1.35,
        "MAPK3": 1.15,
        "MAP2K1": 0.70,
        "MAP2K2": 0.65,
        "MAP2K5": 0.30,
        "MAP2K4": 0.45,
        "MAP2K6": 0.40,
        "MAP2K7": 0.35,
        "CDK4": 0.45,
        "CDK6": 0.35,
        "CDK2": 0.30,
        "CDK1": 0.15,
        "CDK5": 0.60,
        "MTOR": 2.65,
        "GSK3B": 2.30,
        "MAPK8": 0.90,
        "MAPK14": 2.10,
        "AKT1": 1.85,
        "PINK1": 2.90,
        "PRKN": 2.55,
        "TBK1": 1.40,
        "ULK1": 1.80,
        "LRRK2": 0.75,
        "CSNK1A1": 2.05,
        "CSNK2A1": 2.20,
        "PRKACA": 1.75,
        "C1ORF99": 0.10,
    }
    bystander_det = {g: (0.80 if v >= 2.0 else (0.40 if v >= 0.5 else 0.10)) for g, v in bystander_expr.items()}

    neuron_expr = {
        **bystander_expr,
        "PINK1": 3.65,
        "PRKN": 3.40,
        "CDK5": 3.30,
        "LRRK2": 2.10,
        "CDK4": 0.15,
        "CDK1": 0.05,
        "MYC": 0.25,
    }
    neuron_det = {g: (0.90 if v >= 2.5 else (0.50 if v >= 0.7 else 0.08)) for g, v in neuron_expr.items()}

    return {
        "thyroid_tumor_mapk_high": CellContextProfile(
            cell_id="demo-thyroid-tumor-mapk-high",
            cell_type="Anaplastic Thyroid Carcinoma (BRAF/MAPK-high)",
            tissue="thyroid",
            role="target",
            n_cells=250,
            expression=tumor_expr,
            detection_fraction=tumor_det,
        ),
        "healthy_bystander_epithelium": CellContextProfile(
            cell_id="demo-healthy-bystander",
            cell_type="Healthy Thyroid & Adjacent Epithelium",
            tissue="thyroid_adjacent",
            role="bystander",
            n_cells=250,
            expression=bystander_expr,
            detection_fraction=bystander_det,
        ),
        "dopaminergic_neuron_mitostress": CellContextProfile(
            cell_id="demo-da-neuron-mitostress",
            cell_type="Midbrain Dopaminergic Neuron (Mitostress)",
            tissue="substantia_nigra",
            role="control",
            n_cells=180,
            expression=neuron_expr,
            detection_fraction=neuron_det,
        ),
    }


def _expression_gate(expr: float, det_frac: float, half_sat: float = 1.0) -> float:
    if expr <= 0.0:
        return 0.0
    sat = expr / (expr + max(half_sat, 1e-6))
    det_weight = 0.5 + 0.5 * min(1.0, max(0.0, det_frac))
    return float(sat * det_weight)


def _compartment_gate(
    substrate_compartments: list[str],
    kinase_compartments: list[str],
    mismatch_penalty: float = 0.15,
    unknown_prior: float = 0.70,
) -> tuple[float, list[str]]:
    sub_set = {c.strip().lower() for c in substrate_compartments if c.strip()}
    kin_set = {c.strip().lower() for c in kinase_compartments if c.strip()}
    if not sub_set or not kin_set:
        return unknown_prior, []
    shared = sorted(sub_set & kin_set)
    if not shared:
        return mismatch_penalty, []
    overlap_frac = len(shared) / min(len(sub_set), len(kin_set))
    return round(0.75 + 0.25 * overlap_frac, 4), shared


def _topology_gate(
    site_topology: SiteTopology,
    kinase_gene: str,
    kinase_compartments: list[str],
) -> tuple[bool, float]:
    """Enforce residue-level membrane/domain accessibility (e.g. extracellular vs. cytosolic kinases).

    Returns (is_accessible, multiplier). Intracellular kinases cannot phosphorylate
    extracellular, secretory-lumen, or buried transmembrane residues even when both
    proteins share a broad 'plasma_membrane' compartment annotation.
    """
    topo = normalize_site_topology(site_topology)
    if topo in ("unknown", "cytoplasmic", "nuclear", "mitochondrial"):
        return True, 1.0
    if topo == "transmembrane":
        return False, 0.0
    # topo in ("extracellular", "lumenal")
    k_norm = normalize_symbol(kinase_gene)
    k_comps = {c.strip().lower() for c in kinase_compartments if c.strip()}
    if k_norm in EXTRACELLULAR_KINASES or bool(k_comps & EXTRACELLULAR_COMPARTMENT_TAGS):
        return True, 1.0
    return False, 0.0


def ground_site_in_context(
    site: PhosphoSiteRecord,
    cell: CellContextProfile,
    workspace_dir: Path | None = None,
    half_sat: float = 1.0,
    min_expr_threshold: float = 0.20,
    active_feasibility_threshold: float = 0.12,
    mismatch_penalty: float = 0.15,
    alias_map: dict[str, str] | None = None,
    save: bool = True,
) -> SiteGroundingReport:
    """Re-rank a phosphosite's AFK kinases using scRNA-seq co-expression, compartments & topology."""
    cal = calibrate_site(site=site, workspace_dir=None, save=False)
    ordered_raw = sorted(site.candidates, key=lambda c: (c.rank, -c.probability, c.kinase_gene))
    raw_top = (
        canonicalize_kinase_symbol(
            ordered_raw[0].kinase_gene,
            uniprot_accession=ordered_raw[0].kinase_uniprot,
            custom_aliases=alias_map,
        )
        if ordered_raw
        else "NONE"
    )

    site_topo = normalize_site_topology(site.site_topology)
    sub_gene = normalize_symbol(site.substrate_gene)
    sub_expr, sub_det, _ = lookup_expression_with_aliases(
        sub_gene,
        cell.expression,
        cell.detection_fraction,
        uniprot_accession=site.substrate_uniprot,
        custom_aliases=alias_map,
    )
    sub_gate = _expression_gate(sub_expr, sub_det, half_sat=half_sat)

    scored: list[tuple[float, dict[str, Any]]] = []
    for cand in ordered_raw:
        k_gene = canonicalize_kinase_symbol(
            cand.kinase_gene,
            uniprot_accession=cand.kinase_uniprot,
            custom_aliases=alias_map,
        )
        k_expr, k_det, _ = lookup_expression_with_aliases(
            k_gene,
            cell.expression,
            cell.detection_fraction,
            uniprot_accession=cand.kinase_uniprot,
            custom_aliases=alias_map,
        )
        k_gate = _expression_gate(k_expr, k_det, half_sat=half_sat)
        expr_factor = math.sqrt(k_gate * sub_gate)
        comp_factor, shared = _compartment_gate(
            site.compartments, cand.compartments, mismatch_penalty=mismatch_penalty
        )
        topo_ok, topo_factor = _topology_gate(site_topo, k_gene, cand.compartments)
        feas = float(cand.probability) * expr_factor * comp_factor * topo_factor

        if not topo_ok:
            status = "TOPOLOGY_INACCESSIBLE"
        elif sub_expr < min_expr_threshold:
            status = "SUBSTRATE_UNEXPRESSED"
        elif k_expr < min_expr_threshold:
            status = "KINASE_UNEXPRESSED"
        elif site.compartments and cand.compartments and not shared:
            status = "COMPARTMENT_MISMATCH"
        elif feas >= active_feasibility_threshold:
            status = "ACTIVE_IN_CONTEXT"
        else:
            status = "WEAK_EXPRESSION"

        scored.append(
            (
                feas,
                {
                    "kinase_gene": k_gene,
                    "kinase_family": cand.kinase_family,
                    "raw_afk_probability": round(float(cand.probability), 4),
                    "raw_rank": cand.rank,
                    "kinase_expr": round(k_expr, 4),
                    "substrate_expr": round(sub_expr, 4),
                    "kinase_detection_frac": round(k_det, 4),
                    "substrate_detection_frac": round(sub_det, 4),
                    "expression_factor": round(expr_factor, 4),
                    "compartment_factor": round(comp_factor, 4),
                    "shared_compartments": shared,
                    "topology_accessible": topo_ok,
                    "feasibility_score": round(feas, 4),
                    "status": status,
                },
            )
        )

    scored.sort(key=lambda pair: (-pair[0], pair[1]["raw_rank"], pair[1]["kinase_gene"]))
    edges: list[GroundedKinaseEdge] = []
    for g_rank, (_feas, item) in enumerate(scored, start=1):
        edges.append(
            GroundedKinaseEdge(
                grounded_rank=g_rank,
                rank_shift=int(item["raw_rank"]) - g_rank,
                **item,
            )
        )

    grd_top = edges[0].kinase_gene if edges else "NONE"
    active_count = sum(1 for e in edges if e.status == "ACTIVE_IN_CONTEXT")
    grd_h, grd_neff = compute_top_k_entropy([e.feasibility_score for e in edges], top_k=10)

    warnings: list[str] = []
    if cal.abstain_recommended:
        warnings.append(
            f"Site {site.site_id} failed 2D AFK calibration (ABSTAIN_NOISE); context scores are informational only."
        )
    if sub_expr < min_expr_threshold:
        warnings.append(
            f"Substrate {sub_gene} is effectively unexpressed in {cell.cell_type} (expr={sub_expr:.2f})."
        )
    topo_blocked = [e.kinase_gene for e in edges if e.status == "TOPOLOGY_INACCESSIBLE"]
    if topo_blocked:
        warnings.append(
            f"Site {site.site_id} lies in a '{site_topo}' topological domain; blocked physically "
            f"inaccessible intracellular kinase(s): {', '.join(topo_blocked[:5])}."
        )
    if raw_top != grd_top and edges:
        warnings.append(
            f"Context grounding changed top kinase from {raw_top} -> {grd_top} in {cell.cell_type}."
        )
    mismatches = [e.kinase_gene for e in edges[:5] if e.status == "COMPARTMENT_MISMATCH"]
    if mismatches:
        warnings.append(
            f"Subcellular compartment mismatch for top candidate(s): {', '.join(mismatches)}."
        )

    topo_suffix = f"|{site_topo}" if site_topo != "unknown" else ""
    digest = hashlib.sha256(
        f"{site.site_id}|{cell.cell_id}|{half_sat}|{mismatch_penalty}{topo_suffix}".encode()
    ).hexdigest()[:10]
    grounding_id = f"grd-{digest}"

    params = {
        "grounding_id": grounding_id,
        "site_id": site.site_id,
        "site_topology": site_topo,
        "cell_id": cell.cell_id,
        "cell_role": cell.role,
        "half_sat": half_sat,
        "mismatch_penalty": mismatch_penalty,
    }
    run_id: str | None = None
    if save:
        with daftar.track("kilid.ground.site", params=params, seed=0) as run:
            run.log_result("raw_top_kinase", raw_top)
            run.log_result("grounded_top_kinase", grd_top)
            run.log_result("top_kinase_changed", raw_top != grd_top)
            run.log_result("active_kinase_count", active_count)
            run.log_result("topology_blocked_count", len(topo_blocked))
            run.log_result("grounded_n_eff", grd_neff)
            raw_id = getattr(run, "run_id", None) or getattr(run, "id", None)
            run_id = str(raw_id) if raw_id else None

    report = SiteGroundingReport(
        grounding_id=grounding_id,
        site_id=site.site_id,
        substrate_gene=site.substrate_gene,
        pathway=site.pathway,
        site_topology=site_topo,
        cell_id=cell.cell_id,
        cell_type=cell.cell_type,
        cell_role=cell.role,
        trust_tier=cal.trust_tier,
        calibration_verdict=cal.verdict,
        raw_top_kinase=raw_top,
        grounded_top_kinase=grd_top,
        top_kinase_changed=(raw_top != grd_top),
        active_kinase_count=active_count,
        grounded_shannon_entropy=grd_h,
        grounded_n_eff=grd_neff,
        edges=edges,
        warnings=warnings,
        daftar_run_id=str(run_id) if run_id else None,
    )
    if save and workspace_dir is not None:
        report.save(workspace_dir)
    return report


def compare_paired_contexts(
    sites: list[PhosphoSiteRecord],
    target_cell: CellContextProfile,
    bystander_cell: CellContextProfile,
    workspace_dir: Path | None = None,
    active_threshold: float = 0.12,
    selective_delta_min: float = 0.08,
    selective_ratio_min: float = 1.6,
    save: bool = True,
) -> PairedGroundingReport:
    """Compare context-grounded kinase wiring across Target vs. Healthy Bystander profiles."""
    if not sites:
        raise ValueError("At least one PhosphoSiteRecord is required for paired grounding.")

    digest = hashlib.sha256(
        f"{target_cell.cell_id}|{bystander_cell.cell_id}|"
        f"{','.join(sorted(s.site_id for s in sites))}|"
        f"{active_threshold}|{selective_delta_min}".encode()
    ).hexdigest()[:10]
    diff_id = f"diff-{digest}"

    params = {
        "diff_id": diff_id,
        "target_cell_id": target_cell.cell_id,
        "bystander_cell_id": bystander_cell.cell_id,
        "n_sites": len(sites),
        "active_threshold": active_threshold,
        "selective_delta_min": selective_delta_min,
    }

    with daftar.track("kilid.ground.paired", params=params, seed=0) as run:
        diff_edges: list[DifferentialEdgeSummary] = []
        n_abstained_sites = 0

        for site in sites:
            rep_t = ground_site_in_context(
                site=site, cell=target_cell, workspace_dir=None, save=False
            )
            rep_b = ground_site_in_context(
                site=site, cell=bystander_cell, workspace_dir=None, save=False
            )
            is_abstained = rep_t.calibration_verdict == CalibrationVerdict.ABSTAIN_NOISE
            if is_abstained:
                n_abstained_sites += 1

            b_map = {e.kinase_gene: e for e in rep_b.edges}
            for te in rep_t.edges:
                be = b_map[te.kinase_gene]
                delta = te.feasibility_score - be.feasibility_score
                ratio = (te.feasibility_score + 0.01) / (be.feasibility_score + 0.01)

                if is_abstained:
                    role = "ABSTAINED_SITE"
                elif (
                    te.feasibility_score >= active_threshold
                    and delta >= selective_delta_min
                    and ratio >= selective_ratio_min
                ):
                    role = "TUMOR_SELECTIVE_DRIVER"
                elif (
                    te.feasibility_score >= active_threshold
                    and be.feasibility_score >= active_threshold
                ):
                    role = "SHARED_HOUSEKEEPING_RISK"
                elif be.feasibility_score >= active_threshold and te.feasibility_score < active_threshold:
                    role = "BYSTANDER_RESTRICTED"
                else:
                    role = "INACTIVE_BOTH"

                diff_edges.append(
                    DifferentialEdgeSummary(
                        site_id=site.site_id,
                        substrate_gene=site.substrate_gene,
                        pathway=site.pathway,
                        kinase_gene=te.kinase_gene,
                        kinase_family=te.kinase_family,
                        trust_tier=rep_t.trust_tier,
                        calibration_verdict=rep_t.calibration_verdict,
                        raw_afk_probability=te.raw_afk_probability,
                        target_feasibility=te.feasibility_score,
                        bystander_feasibility=be.feasibility_score,
                        selectivity_delta=round(delta, 4),
                        selectivity_ratio=round(ratio, 3),
                        target_status=te.status,
                        bystander_status=be.status,
                        clinical_role=role,  # type: ignore[arg-type]
                    )
                )

        role_priority = {
            "TUMOR_SELECTIVE_DRIVER": 0,
            "SHARED_HOUSEKEEPING_RISK": 1,
            "BYSTANDER_RESTRICTED": 2,
            "INACTIVE_BOTH": 3,
            "ABSTAINED_SITE": 4,
        }
        diff_edges.sort(
            key=lambda e: (
                role_priority[e.clinical_role],
                -e.selectivity_delta,
                -e.target_feasibility,
                e.site_id,
                e.kinase_gene,
            )
        )

        n_tumor_sel = sum(1 for e in diff_edges if e.clinical_role == "TUMOR_SELECTIVE_DRIVER")
        n_shared = sum(1 for e in diff_edges if e.clinical_role == "SHARED_HOUSEKEEPING_RISK")

        run.log_result("n_edges_evaluated", len(diff_edges))
        run.log_result("n_tumor_selective", n_tumor_sel)
        run.log_result("n_shared_risk", n_shared)
        run.log_result("n_abstained_sites", n_abstained_sites)
        run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

    report = PairedGroundingReport(
        diff_id=diff_id,
        target_cell_id=target_cell.cell_id,
        target_cell_type=target_cell.cell_type,
        bystander_cell_id=bystander_cell.cell_id,
        bystander_cell_type=bystander_cell.cell_type,
        n_sites_evaluated=len(sites),
        n_edges_evaluated=len(diff_edges),
        n_tumor_selective=n_tumor_sel,
        n_shared_risk=n_shared,
        n_abstained_sites=n_abstained_sites,
        edges=diff_edges,
        daftar_run_id=str(run_id) if run_id else None,
    )
    if save and workspace_dir is not None:
        report.save(workspace_dir)
    return report