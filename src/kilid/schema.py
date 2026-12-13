from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class Species(StrEnum):
    HUMAN = "homo_sapiens"
    MOUSE = "mus_musculus"
    FLY = "drosophila_melanogaster"
    WORM = "caenorhabditis_elegans"
    BUDDING_YEAST = "saccharomyces_cerevisiae"
    FISSION_YEAST = "schizosaccharomyces_pombe"


class TrustTier(StrEnum):
    VERY_HIGH = "VERY_HIGH"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    VERY_LOW_ABSTAIN = "VERY_LOW_ABSTAIN"


class CalibrationVerdict(StrEnum):
    DIRECT_CANDIDATE = "DIRECT_CANDIDATE"
    FAMILY_SHORTLIST = "FAMILY_SHORTLIST"
    SINGLETON_RESCUE = "SINGLETON_RESCUE"
    BROAD_HYPOTHESIS = "BROAD_HYPOTHESIS"
    ABSTAIN_NOISE = "ABSTAIN_NOISE"


SiteTopology = Literal[
    "cytoplasmic",
    "nuclear",
    "mitochondrial",
    "extracellular",
    "transmembrane",
    "lumenal",
    "unknown",
]


class KinasePrediction(BaseModel):
    """Single AlphaFold Kinome pairwise kinase -> phosphosite prediction."""

    kinase_gene: str = Field(..., min_length=1)
    raw_kinase_name: str = ""
    kinase_uniprot: str = ""
    kinase_family: str = "unknown"
    probability: float = Field(..., ge=0.0, le=1.0)
    rank: int = Field(..., ge=1)
    compartments: list[str] = Field(default_factory=list)


class PhosphoSiteRecord(BaseModel):
    """Canonical phosphosite entry with AlphaFold Kinome ranked candidates & ETD@10."""

    site_id: str = Field(..., min_length=1)
    substrate_gene: str = Field(..., min_length=1)
    substrate_uniprot: str = ""
    residue: Literal["S", "T", "Y"] = "S"
    position: int = Field(..., ge=1)
    species: Species = Species.HUMAN
    etd_at_10: float = Field(..., ge=0.0)
    background_median_prob: float = Field(default=0.008, gt=0.0)
    plddt: float | None = Field(default=None, ge=0.0, le=100.0)
    compartments: list[str] = Field(default_factory=list)
    site_topology: SiteTopology = "unknown"
    pathway: str = "unannotated"
    source: str = "curated_demo"
    candidates: list[KinasePrediction] = Field(default_factory=list)


class SiteCalibrationReport(BaseModel):
    """2D Joint Calibration (ETD@10 + P_max / Singleton Rescue) report logged in daftar."""

    calibration_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str
    substrate_gene: str
    substrate_uniprot: str
    residue_position: str
    species: Species
    etd_at_10: float
    trust_tier: TrustTier
    top_kinase: str
    top_kinase_family: str
    top_probability: float
    second_probability: float
    dominance_ratio: float
    enrichment_vs_background: float
    top10_shannon_entropy: float
    effective_kinase_count: float
    is_singleton_rescue: bool
    abstain_recommended: bool
    verdict: CalibrationVerdict
    rationale: str
    warnings: list[str] = Field(default_factory=list)
    top_candidates: list[KinasePrediction] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid 2D Joint Kinome Calibration ({self.calibration_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Phosphosite:** `{self.site_id}` ({self.substrate_gene} {self.residue_position}, UniProt `{self.substrate_uniprot or 'N/A'}`)",
            f"- **Species:** `{self.species.value}`",
            f"- **Site Trust (ETD@10):** `{self.etd_at_10:.3f}` (**{self.trust_tier.value}**)",
            f"- **2D Verdict:** **{self.verdict.value}** (Singleton Rescue={self.is_singleton_rescue}, Abstain={self.abstain_recommended})",
            f"- **Top Kinase:** `{self.top_kinase}` ({self.top_kinase_family}) | $P_1 = {self.top_probability:.3f}$ | Enrichment = `{self.enrichment_vs_background:.1f}x` | Dominance $P_1/P_2$ = `{self.dominance_ratio:.2f}x`",
            f"- **Redundancy Diagnostics:** Top-10 Entropy = `{self.top10_shannon_entropy:.3f}` | Effective Kinases ($N_{{\\text{{eff}}}}$) = `{self.effective_kinase_count:.2f}`",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            f"**Rationale:** {self.rationale}",
            "",
            "## Top Ranked Candidate Kinases",
            "",
            "| Rank | Kinase | Family | $P(k, s)$ | Compartments |",
            "| ---: | :--- | :--- | ---: | :--- |",
        ]
        for c in self.top_candidates[:10]:
            comps = ", ".join(c.compartments) if c.compartments else "unspecified"
            lines.append(
                f"| {c.rank} | {c.kinase_gene} | {c.kinase_family} | {c.probability:.4f} | {comps} |"
            )
        if self.warnings:
            lines.extend(["", "## Calibration Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "calibrations"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.calibration_id}.json"
        md_path = out_dir / f"{self.calibration_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class StoreSummary(BaseModel):
    """Summary of the local SQLite AlphaFold Kinome store."""

    db_path: str
    n_sites: int
    n_predictions: int
    species_counts: dict[str, int] = Field(default_factory=dict)
    trust_tier_counts: dict[str, int] = Field(default_factory=dict)
    

class CellContextProfile(BaseModel):
    """Pseudobulk log1p expression + per-gene cell detection fraction for one cell cluster."""

    cell_id: str = Field(..., min_length=1)
    cell_type: str = Field(..., min_length=1)
    tissue: str = "unknown"
    role: Literal["target", "bystander", "control"] = "target"
    n_cells: int = Field(default=1, ge=1)
    expression: dict[str, float] = Field(default_factory=dict)
    detection_fraction: dict[str, float] = Field(default_factory=dict)


class GroundedKinaseEdge(BaseModel):
    """Context-grounded feasibility for one kinase -> phosphosite edge in a cell state."""

    kinase_gene: str
    kinase_family: str
    raw_afk_probability: float
    raw_rank: int
    grounded_rank: int
    rank_shift: int
    kinase_expr: float
    substrate_expr: float
    kinase_detection_frac: float
    substrate_detection_frac: float
    expression_factor: float
    compartment_factor: float
    shared_compartments: list[str] = Field(default_factory=list)
    topology_accessible: bool = True
    feasibility_score: float
    status: Literal[
        "ACTIVE_IN_CONTEXT",
        "TOPOLOGY_INACCESSIBLE",
        "COMPARTMENT_MISMATCH",
        "KINASE_UNEXPRESSED",
        "SUBSTRATE_UNEXPRESSED",
        "WEAK_EXPRESSION",
    ]


class SiteGroundingReport(BaseModel):
    """Single-cell context re-ranking for one phosphosite logged in daftar."""

    grounding_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str
    substrate_gene: str
    pathway: str
    site_topology: SiteTopology = "unknown"
    cell_id: str
    cell_type: str
    cell_role: Literal["target", "bystander", "control"]
    trust_tier: TrustTier
    calibration_verdict: CalibrationVerdict
    raw_top_kinase: str
    grounded_top_kinase: str
    top_kinase_changed: bool
    active_kinase_count: int
    grounded_shannon_entropy: float
    grounded_n_eff: float
    edges: list[GroundedKinaseEdge] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid Context-Grounded Signalling ({self.grounding_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Phosphosite:** `{self.site_id}` ({self.substrate_gene}, pathway=`{self.pathway}`, topology=`{self.site_topology}`)",
            f"- **Cell Context:** {self.cell_type} (`{self.cell_id}`, role=`{self.cell_role}`)",
            f"- **2D Calibration:** `{self.trust_tier.value}` / **{self.calibration_verdict.value}**",
            f"- **Top Kinase Shift:** `{self.raw_top_kinase}` (AFK raw) -> `{self.grounded_top_kinase}` (grounded; changed={self.top_kinase_changed})",
            f"- **Grounded Multiplicity:** Active Kinases={self.active_kinase_count} | $N_{{\\text{{eff}}}}$={self.grounded_n_eff:.2f} | Entropy={self.grounded_shannon_entropy:.3f}",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "| Grd. Rank | Raw Rank | Kinase | AFK $P$ | Expr. Gate | Comp. Gate | Feasibility | Status |",
            "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        for e in self.edges[:10]:
            lines.append(
                f"| {e.grounded_rank} | {e.raw_rank} | {e.kinase_gene} | "
                f"{e.raw_afk_probability:.3f} | {e.expression_factor:.3f} | "
                f"{e.compartment_factor:.2f} | **{e.feasibility_score:.3f}** | {e.status} |"
            )
        if self.warnings:
            lines.extend(["", "## Context Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "groundings"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.grounding_id}.json"
        md_path = out_dir / f"{self.grounding_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class DifferentialEdgeSummary(BaseModel):
    """Target vs. Healthy Bystander selectivity comparison for one kinase -> site edge."""

    site_id: str
    substrate_gene: str
    pathway: str
    kinase_gene: str
    kinase_family: str
    trust_tier: TrustTier
    calibration_verdict: CalibrationVerdict
    raw_afk_probability: float
    target_feasibility: float
    bystander_feasibility: float
    selectivity_delta: float
    selectivity_ratio: float
    target_status: str
    bystander_status: str
    clinical_role: Literal[
        "TUMOR_SELECTIVE_DRIVER",
        "SHARED_HOUSEKEEPING_RISK",
        "BYSTANDER_RESTRICTED",
        "INACTIVE_BOTH",
        "ABSTAINED_SITE",
    ]


class PairedGroundingReport(BaseModel):
    """Cohort-wide Target vs. Healthy Bystander signalling selectivity report."""

    diff_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    target_cell_id: str
    target_cell_type: str
    bystander_cell_id: str
    bystander_cell_type: str
    n_sites_evaluated: int
    n_edges_evaluated: int
    n_tumor_selective: int
    n_shared_risk: int
    n_abstained_sites: int
    edges: list[DifferentialEdgeSummary] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid Paired Target vs. Healthy-Bystander Signalling Diff ({self.diff_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Target Context:** {self.target_cell_type} (`{self.target_cell_id}`)",
            f"- **Healthy Bystander:** {self.bystander_cell_type} (`{self.bystander_cell_id}`)",
            f"- **Summary:** {self.n_sites_evaluated} sites | {self.n_tumor_selective} tumor-selective edges | {self.n_shared_risk} shared housekeeping risks | {self.n_abstained_sites} abstained site(s)",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "| Rank | Edge (Kinase -> Site) | Pathway | AFK $P$ | Target $F_T$ | Bystander $F_B$ | $\\Delta F$ | Role |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        for idx, e in enumerate(self.edges[:15], start=1):
            lines.append(
                f"| {idx} | {e.kinase_gene} -> {e.site_id} | {e.pathway} | "
                f"{e.raw_afk_probability:.3f} | {e.target_feasibility:.3f} | "
                f"{e.bystander_feasibility:.3f} | **{e.selectivity_delta:+.3f}** | {e.clinical_role} |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "groundings"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.diff_id}.json"
        md_path = out_dir / f"{self.diff_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    
    
class InhibitorSpec(BaseModel):
    """Kinase inhibitor specification with fractional target inhibition in [0, 1]."""

    inhibitor_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    mechanism_class: str = "kinase_inhibitor"
    concentration: str = "0.5 uM"
    smiles: str | None = None
    target_inhibition: dict[str, float] = Field(default_factory=dict)


class EscapeKinaseHit(BaseModel):
    """Uninhibited kinase capable of rescuing phosphorylation at a target site."""

    kinase_gene: str
    kinase_family: str
    baseline_feasibility: float
    post_inhibition_feasibility: float
    effective_inhibition: float
    marginal_rescue_flux: float
    is_cross_family: bool


class BypassAuditReport(BaseModel):
    """Single-site bypass-resistance and paralogue degeneracy audit logged in daftar."""

    bypass_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str
    substrate_gene: str
    pathway: str
    cell_id: str
    cell_type: str
    inhibitor_ids: list[str]
    inhibitor_label: str
    cascade_propagation: bool
    baseline_flux: float
    post_inhibition_flux: float
    suppression_fraction: float
    direct_targets_hit: list[str] = Field(default_factory=list)
    cascade_attenuated_kinases: dict[str, float] = Field(default_factory=dict)
    escape_kinases: list[EscapeKinaseHit] = Field(default_factory=list)
    bypass_risk: Literal[
        "HIGH_BYPASS_RISK",
        "MODERATE_BYPASS_RISK",
        "LOW_BYPASS_RISK",
        "INEFFECTIVE_NO_TARGET",
    ]
    warnings: list[str] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid Bypass-Resistance Audit ({self.bypass_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Phosphosite:** `{self.site_id}` ({self.substrate_gene}, pathway=`{self.pathway}`)",
            f"- **Cell Context:** {self.cell_type} (`{self.cell_id}`)",
            f"- **Regimen:** {self.inhibitor_label} (cascade={self.cascade_propagation})",
            f"- **Flux Suppression:** $\\Phi_0 = {self.baseline_flux:.3f} \\to \\Phi_{{\\text{{post}}}} = {self.post_inhibition_flux:.3f}$ (**{self.suppression_fraction * 100:.1f}% suppressed**)",
            f"- **Bypass Risk Verdict:** **{self.bypass_risk}**",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
        ]
        if self.cascade_attenuated_kinases:
            att = ", ".join(f"{k}={v * 100:.0f}%" for k, v in self.cascade_attenuated_kinases.items())
            lines.append(f"- **1-Hop Cascade Attenuation:** {att}")
            lines.append("")
        if self.escape_kinases:
            lines.extend(
                [
                    "## Compensatory Escape Kinases",
                    "",
                    "| Kinase | Family | Base $F$ | Post $F$ | Inhib. | Marginal Rescue | Cross-Family |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
                ]
            )
            for e in self.escape_kinases:
                lines.append(
                    f"| {e.kinase_gene} | {e.kinase_family} | {e.baseline_feasibility:.3f} | "
                    f"**{e.post_inhibition_feasibility:.3f}** | {e.effective_inhibition * 100:.0f}% | "
                    f"+{e.marginal_rescue_flux:.3f} | {'YES' if e.is_cross_family else 'no'} |"
                )
        if self.warnings:
            lines.extend(["", "## Bypass Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "bypass"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.bypass_id}.json"
        md_path = out_dir / f"{self.bypass_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path


class CombinationRescueCandidate(BaseModel):
    """Evaluated single or dual-inhibitor regimen on paired Target vs. Bystander contexts."""

    regimen_id: str
    inhibitor_ids: list[str]
    regimen_label: str
    target_suppression: float
    target_residual_flux: float
    bystander_collateral: float
    combination_gain: float
    signalling_twi: float
    n_escape_kinases: int
    top_escape_kinase: str | None = None
    bypass_risk: str
    is_pareto_optimal: bool = False


class CombinationPlanReport(BaseModel):
    """Ranked single & dual-inhibitor bypass-closure plan across Target vs. Bystander."""

    combo_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str
    substrate_gene: str
    target_cell_id: str
    target_cell_type: str
    bystander_cell_id: str
    bystander_cell_type: str
    primary_inhibitor_id: str | None = None
    bystander_penalty_weight: float = 1.0
    n_regimens_evaluated: int
    pareto_regimen_ids: list[str] = Field(default_factory=list)
    candidates: list[CombinationRescueCandidate] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid Bypass-Closure Combination Plan ({self.combo_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Target Site:** `{self.site_id}` ({self.substrate_gene})",
            f"- **Target Context:** {self.target_cell_type} (`{self.target_cell_id}`)",
            f"- **Healthy Bystander:** {self.bystander_cell_type} (`{self.bystander_cell_id}`)",
            f"- **Pareto Frontier:** {', '.join(self.pareto_regimen_ids)}",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "| Rank | Regimen | Target Suppr. | Resid. Flux | Byst. Collat. | Combo Gain | Sig. TWI | Escapes | Risk | Pareto |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
        ]
        for idx, c in enumerate(self.candidates[:15], start=1):
            lines.append(
                f"| {idx} | {c.regimen_label} | {c.target_suppression * 100:.1f}% | "
                f"{c.target_residual_flux:.3f} | {c.bystander_collateral * 100:.1f}% | "
                f"{c.combination_gain * 100:+.1f}% | **{c.signalling_twi:+.3f}** | "
                f"{c.n_escape_kinases} | {c.bypass_risk} | {'YES' if c.is_pareto_optimal else ''} |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "bypass"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.combo_id}.json"
        md_path = out_dir / f"{self.combo_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    
    
class TranscriptionalObjective(BaseModel):
    """Downstream transcriptional program expected when a phosphosite is suppressed."""

    name: str = "site_effector_program"
    site_id: str
    polarity: Literal[
        "suppress_site_activates_program",
        "suppress_site_represses_program",
    ] = "suppress_site_activates_program"
    expected_up_genes: list[str] = Field(default_factory=list)
    expected_down_genes: list[str] = Field(default_factory=list)
    bystander_avoid_up_genes: list[str] = Field(
        default_factory=lambda: ["GPNMB", "DDIT3", "ATF4", "HMOX1"]
    )
    bystander_avoid_down_genes: list[str] = Field(
        default_factory=lambda: ["MYH7", "TNNT2", "BCL2"]
    )
    bystander_penalty_weight: float = Field(default=1.0, ge=0.0)


class TranscriptionalShiftResult(BaseModel):
    """Downstream transcriptional evaluation from derman (CellGemma-E4B) or builtin simulator."""

    backend_id: str
    regimen_label: str
    target_efficacy: float
    bystander_toxicity: float
    transcript_twi: float
    target_lfc: dict[str, float] = Field(default_factory=dict)
    bystander_lfc: dict[str, float] = Field(default_factory=dict)
    escape_genes_triggered: list[str] = Field(default_factory=list)
    derman_prediction_ids: list[str] = Field(default_factory=list)


class MultiScaleRegimenResult(BaseModel):
    """Joint upstream signalling + downstream transcriptional evaluation for one regimen."""

    regimen_id: str
    inhibitor_ids: list[str]
    regimen_label: str
    sig_target_suppression: float
    sig_bystander_collateral: float
    sig_twi: float
    bypass_risk: str
    n_escape_kinases: int
    top_escape_kinase: str | None = None
    tx_target_efficacy: float
    tx_bystander_toxicity: float
    tx_twi: float
    tx_escape_genes: list[str] = Field(default_factory=list)
    concordance_score: float
    joint_efficacy: float
    joint_collateral: float
    joint_twi: float
    multi_scale_verdict: Literal[
        "CONCORDANT_MULTI_SCALE",
        "UPSTREAM_BYPASS_LIMITED",
        "TOXICITY_CONFLICT",
        "TRANSCRIPTIONAL_DISCORDANT",
        "WEAK_OR_INACTIVE",
    ]
    is_pareto_optimal: bool = False
    target_lfc_summary: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class MultiScaleBridgeReport(BaseModel):
    """Saved signalling-to-transcription bridge report logged in daftar."""

    bridge_id: str
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    site_id: str
    substrate_gene: str
    pathway: str
    target_cell_id: str
    target_cell_type: str
    bystander_cell_id: str
    bystander_cell_type: str
    transcript_backend: str
    primary_inhibitor_id: str | None = None
    objective: TranscriptionalObjective
    n_regimens_evaluated: int
    pareto_regimen_ids: list[str] = Field(default_factory=list)
    results: list[MultiScaleRegimenResult] = Field(default_factory=list)
    daftar_run_id: str | None = None

    def to_markdown(self) -> str:
        lines = [
            f"# kilid Multi-Scale Signalling-to-Transcription Bridge ({self.bridge_id})",
            "",
            f"- **Timestamp (UTC):** {self.created_utc}",
            f"- **Upstream Phosphosite:** `{self.site_id}` ({self.substrate_gene}, pathway=`{self.pathway}`)",
            f"- **Target Context:** {self.target_cell_type} (`{self.target_cell_id}`)",
            f"- **Healthy Bystander:** {self.bystander_cell_type} (`{self.bystander_cell_id}`)",
            f"- **Transcriptional Backend:** `{self.transcript_backend}`",
            f"- **Downstream Objective:** `{self.objective.name}` — UP={self.objective.expected_up_genes}, DOWN={self.objective.expected_down_genes}",
            f"- **Multi-Scale Pareto Frontier:** {', '.join(self.pareto_regimen_ids)}",
            f"- **daftar Run ID:** `{self.daftar_run_id}`",
            "",
            "| Rank | Regimen | Sig. Suppr. | Sig. TWI | Tx. Eff. | Tx. Tox. | Tx. TWI | Concord. | Joint TWI | Verdict | Pareto |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
        ]
        for idx, r in enumerate(self.results[:15], start=1):
            lines.append(
                f"| {idx} | {r.regimen_label} | {r.sig_target_suppression * 100:.1f}% | "
                f"{r.sig_twi:+.3f} | {r.tx_target_efficacy:+.3f} | {r.tx_bystander_toxicity:.3f} | "
                f"{r.tx_twi:+.3f} | {r.concordance_score * 100:.0f}% | "
                f"**{r.joint_twi:+.3f}** | {r.multi_scale_verdict} | "
                f"{'YES' if r.is_pareto_optimal else ''} |"
            )
        lines.append("")
        return "\n".join(lines)

    def save(self, workspace_dir: Path) -> tuple[Path, Path]:
        out_dir = workspace_dir / "bridges"
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.bridge_id}.json"
        md_path = out_dir / f"{self.bridge_id}.md"
        json_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path
    
    
class KinomeRouteDecision(BaseModel):
    """Structured tool-routing decision from FunctionGemma/Ollama or the deterministic router."""

    query: str
    intent: Literal[
        "calibrate_site",
        "ground_site",
        "diff_context",
        "audit_bypass",
        "run_bridge",
    ]
    arguments: dict[str, object] = Field(default_factory=dict)
    router_backend: str = "deterministic_offline"
    fallback_reason: str | None = None
    explanation: str


class KinomeQueryResponse(BaseModel):
    """End-to-end result of routing and executing a natural-language kinome query."""

    decision: KinomeRouteDecision
    artifact_type: Literal["calibration", "grounding", "diff", "bypass", "bridge"]
    artifact_id: str
    daftar_run_id: str | None = None
    summary: str
    result: dict[str, object] = Field(default_factory=dict)


class WorkspaceArtifactItem(BaseModel):
    """Compact index entry for a saved JSON artifact in kilid_workspace."""

    kind: Literal["calibrations", "groundings", "bypass", "bridges"]
    artifact_id: str
    created_utc: str = ""
    label: str = ""
    daftar_run_id: str | None = None