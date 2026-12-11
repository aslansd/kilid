from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from pathlib import Path

import daftar
import numpy as np

from kilid.bypass import BypassAuditor
from kilid.inhibitors import build_demo_inhibitor_library
from kilid.schema import (
    CellContextProfile,
    CombinationPlanReport,
    InhibitorSpec,
    MultiScaleBridgeReport,
    MultiScaleRegimenResult,
    PhosphoSiteRecord,
    TranscriptionalObjective,
    TranscriptionalShiftResult,
)
from kilid.store import normalize_symbol

_TX_ESCAPE_MARKERS: tuple[str, ...] = ("CD274", "ABCB1", "BCL2", "DDIT3", "ATF4", "VIM", "VEGFA")


def default_objective_for_site(
    site: PhosphoSiteRecord,
    bystander_penalty_weight: float = 1.0,
) -> TranscriptionalObjective:
    """Map an upstream phosphosite to its expected downstream transcriptional effector program."""
    sid = normalize_symbol(site.site_id)
    if sid in ("TFEB_S142", "MAPK1_T185"):
        return TranscriptionalObjective(
            name="antigen_sensitization",
            site_id=sid,
            polarity="suppress_site_activates_program",
            expected_up_genes=["GPNMB", "HLA-A", "B2M"],
            expected_down_genes=["MYC", "MKI67"],
            bystander_avoid_up_genes=["GPNMB", "DDIT3", "ATF4", "HMOX1"],
            bystander_avoid_down_genes=["MYH7", "TNNT2", "BCL2"],
            bystander_penalty_weight=bystander_penalty_weight,
        )
    if sid == "MYC_S62":
        return TranscriptionalObjective(
            name="myc_destabilization",
            site_id=sid,
            polarity="suppress_site_represses_program",
            expected_up_genes=["CDKN1A"],
            expected_down_genes=["MYC", "CCND1", "MKI67", "CDK4"],
            bystander_avoid_up_genes=["DDIT3", "ATF4", "HMOX1"],
            bystander_avoid_down_genes=["MYH7", "TNNT2", "BCL2"],
            bystander_penalty_weight=bystander_penalty_weight,
        )
    if sid == "RB1_S807":
        return TranscriptionalObjective(
            name="rb1_e2f_arrest",
            site_id=sid,
            polarity="suppress_site_represses_program",
            expected_up_genes=["CDKN1A"],
            expected_down_genes=["MKI67", "CCND1", "CDK2", "MYC"],
            bystander_avoid_up_genes=["DDIT3", "ATF4", "HMOX1"],
            bystander_avoid_down_genes=["MYH7", "TNNT2", "BCL2"],
            bystander_penalty_weight=bystander_penalty_weight,
        )
    return TranscriptionalObjective(
        name=f"{site.substrate_gene.lower()}_downstream",
        site_id=sid,
        polarity="suppress_site_represses_program",
        expected_up_genes=["CDKN1A"],
        expected_down_genes=["MYC", "MKI67"],
        bystander_avoid_up_genes=["DDIT3", "ATF4", "HMOX1"],
        bystander_avoid_down_genes=["MYH7", "TNNT2", "BCL2"],
        bystander_penalty_weight=bystander_penalty_weight,
    )


def score_tx_efficacy(lfc_map: dict[str, float], objective: TranscriptionalObjective) -> float:
    parts: list[float] = []
    for g in objective.expected_up_genes:
        parts.append(float(lfc_map.get(normalize_symbol(g), 0.0)))
    for g in objective.expected_down_genes:
        parts.append(-float(lfc_map.get(normalize_symbol(g), 0.0)))
    return float(np.mean(parts)) if parts else 0.0


def score_tx_bystander_toxicity(
    lfc_map: dict[str, float],
    objective: TranscriptionalObjective,
) -> float:
    penalties: list[float] = []
    for g in objective.bystander_avoid_up_genes:
        penalties.append(max(0.0, float(lfc_map.get(normalize_symbol(g), 0.0))))
    for g in objective.bystander_avoid_down_genes:
        penalties.append(max(0.0, -float(lfc_map.get(normalize_symbol(g), 0.0))))
    return float(np.mean(penalties)) if penalties else 0.0


def compute_mechanistic_concordance(
    target_lfc: dict[str, float],
    objective: TranscriptionalObjective,
    min_abs_lfc: float = 0.25,
) -> float:
    """Fraction of expected downstream effector genes shifting in the mechanistically expected direction."""
    checks: list[bool] = []
    for g in objective.expected_up_genes:
        val = float(target_lfc.get(normalize_symbol(g), 0.0))
        checks.append(val >= min_abs_lfc)
    for g in objective.expected_down_genes:
        val = float(target_lfc.get(normalize_symbol(g), 0.0))
        checks.append(val <= -min_abs_lfc)
    if not checks:
        return 0.5
    return round(sum(1 for ok in checks if ok) / len(checks), 4)


class TranscriptionalBackend(ABC):
    """Unified downstream transcriptional perturbation interface (derman or builtin)."""

    backend_id: str

    @abstractmethod
    def evaluate_regimen(
        self,
        inhibitors: list[InhibitorSpec],
        site: PhosphoSiteRecord,
        sig_target_suppression: float,
        sig_bystander_collateral: float,
        target_cell: CellContextProfile,
        bystander_cell: CellContextProfile,
        objective: TranscriptionalObjective,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> TranscriptionalShiftResult:
        """Predict paired Target vs. Healthy-Bystander transcriptional shifts for a regimen."""


class BuiltinSignallingTranscriptBackend(TranscriptionalBackend):
    """Zero-dependency pharmacology-grounded transcriptional effector simulator."""

    def __init__(self) -> None:
        self.backend_id = "kilid-builtin-effector-v1"

    def evaluate_regimen(
        self,
        inhibitors: list[InhibitorSpec],
        site: PhosphoSiteRecord,
        sig_target_suppression: float,
        sig_bystander_collateral: float,
        target_cell: CellContextProfile,
        bystander_cell: CellContextProfile,
        objective: TranscriptionalObjective,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> TranscriptionalShiftResult:
        _ = (target_cell, bystander_cell, temperature, max_new_tokens, seed)
        ids = {i.inhibitor_id.lower() for i in inhibitors}
        targets = {
            normalize_symbol(k)
            for i in inhibitors
            for k, v in i.target_inhibition.items()
            if v >= 0.3
        }

        target_lfc: dict[str, float] = {}
        bystander_lfc: dict[str, float] = {}

        # Scale expected effector program by actual upstream phosphosite suppression
        sup_scale = max(0.0, min(1.0, float(sig_target_suppression)))
        base_amp = 2.8 * sup_scale

        for g in objective.expected_up_genes:
            target_lfc[normalize_symbol(g)] = round(base_amp, 4)
        for g in objective.expected_down_genes:
            target_lfc[normalize_symbol(g)] = round(-0.9 * base_amp, 4)

        # Pathway-specific pharmacology adjustments
        has_mek_erk = bool(targets & {"MAP2K1", "MAP2K2", "MAPK1", "MAPK3"})
        has_mtor = "MTOR" in targets
        has_cdk46 = bool(targets & {"CDK4", "CDK6"})
        has_cdk2 = "CDK2" in targets
        is_pan_cdk = "dinaciclib" in ids or ({"CDK1", "CDK2", "CDK5"}.issubset(targets))

        if has_mek_erk:
            target_lfc["GPNMB"] = round(target_lfc.get("GPNMB", 0.0) + 1.45, 4)
            target_lfc["HLA-A"] = round(target_lfc.get("HLA-A", 0.0) + 1.05, 4)
            target_lfc["B2M"] = round(target_lfc.get("B2M", 0.0) + 0.85, 4)
            target_lfc["MYC"] = round(target_lfc.get("MYC", 0.0) - 1.10, 4)
            target_lfc["MKI67"] = round(target_lfc.get("MKI67", 0.0) - 0.80, 4)
            # Selective MEK/ERK spares healthy bystander stress guardrails
            bystander_lfc["CDKN1A"] = 0.45

        if has_mtor:
            # mTORC1 blockade boosts TFEB nuclear translocation, but induces modest bystander UPR/stress
            target_lfc["GPNMB"] = round(target_lfc.get("GPNMB", 0.0) + 0.90, 4)
            target_lfc["MYC"] = round(target_lfc.get("MYC", 0.0) - 0.55, 4)
            bystander_lfc["DDIT3"] = round(bystander_lfc.get("DDIT3", 0.0) + 0.95, 4)
            bystander_lfc["ATF4"] = round(bystander_lfc.get("ATF4", 0.0) + 0.80, 4)
            bystander_lfc["GPNMB"] = round(bystander_lfc.get("GPNMB", 0.0) + 0.65, 4)

        if has_cdk46:
            target_lfc["CDKN1A"] = round(target_lfc.get("CDKN1A", 0.0) + 0.65, 4)
            target_lfc["MKI67"] = round(target_lfc.get("MKI67", 0.0) - 0.70, 4)
            target_lfc["CCND1"] = round(target_lfc.get("CCND1", 0.0) - 0.50, 4)

        if has_cdk2 and not is_pan_cdk:
            # Selective CDK2 inhibitor (e.g. Tagtociclib) deepens E2F arrest with low bystander stress
            target_lfc["MKI67"] = round(target_lfc.get("MKI67", 0.0) - 0.95, 4)
            target_lfc["CCND1"] = round(target_lfc.get("CCND1", 0.0) - 0.80, 4)
            target_lfc["CDK2"] = round(target_lfc.get("CDK2", 0.0) - 0.85, 4)
            bystander_lfc["DDIT3"] = round(bystander_lfc.get("DDIT3", 0.0) + 0.25, 4)

        if is_pan_cdk:
            # Pan-CDK1/2/5/9 (Dinaciclib) drives potent arrest but strong healthy-tissue stress & BCL2 drop
            target_lfc["MKI67"] = round(target_lfc.get("MKI67", 0.0) - 1.35, 4)
            target_lfc["CCND1"] = round(target_lfc.get("CCND1", 0.0) - 1.15, 4)
            target_lfc["MYC"] = round(target_lfc.get("MYC", 0.0) - 1.10, 4)
            target_lfc["DDIT3"] = round(target_lfc.get("DDIT3", 0.0) + 1.25, 4)
            bystander_lfc["DDIT3"] = round(bystander_lfc.get("DDIT3", 0.0) + 2.10, 4)
            bystander_lfc["ATF4"] = round(bystander_lfc.get("ATF4", 0.0) + 1.85, 4)
            bystander_lfc["HMOX1"] = round(bystander_lfc.get("HMOX1", 0.0) + 1.35, 4)
            bystander_lfc["BCL2"] = round(bystander_lfc.get("BCL2", 0.0) - 1.95, 4)
            bystander_lfc["MYH7"] = round(bystander_lfc.get("MYH7", 0.0) - 1.10, 4)

        # Mild bystander stress proportional to collateral signalling suppression
        if sig_bystander_collateral > 0.25 and "DDIT3" not in bystander_lfc:
            bystander_lfc["DDIT3"] = round(0.8 * sig_bystander_collateral, 4)

        # Compensatory transcriptional escape on dual-pathway stress
        if has_mek_erk and has_mtor:
            target_lfc["ATF4"] = round(target_lfc.get("ATF4", 0.0) + 0.85, 4)

        eff = score_tx_efficacy(target_lfc, objective)
        tox = score_tx_bystander_toxicity(bystander_lfc, objective)
        tx_twi = eff - objective.bystander_penalty_weight * tox
        escapes = [g for g in _TX_ESCAPE_MARKERS if float(target_lfc.get(g, 0.0)) >= 0.75]

        return TranscriptionalShiftResult(
            backend_id=self.backend_id,
            regimen_label=" + ".join(i.name for i in inhibitors),
            target_efficacy=round(eff, 4),
            bystander_toxicity=round(tox, 4),
            transcript_twi=round(tx_twi, 4),
            target_lfc=target_lfc,
            bystander_lfc=bystander_lfc,
            escape_genes_triggered=escapes,
            derman_prediction_ids=[],
        )


class DermanTranscriptBackend(TranscriptionalBackend):
    """Live bridge invoking derman-cell PerturbationEngine (mock or Ollama CellGemma-E4B Q6_K)."""

    def __init__(
        self,
        workspace_dir: Path,
        derman_backend: str = "mock",
        ollama_model: str = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
        ollama_host: str = "http://127.0.0.1:11434",
        decoder_dir: Path | None = None,
    ) -> None:
        try:
            from derman.backend import (
                DeterministicMockCellGemma,
                OllamaCellGemmaBackend,
            )
            from derman.decoder import ExpressionDecoder
            from derman.engine import PerturbationEngine
        except ImportError as exc:
            raise ImportError(
                "derman-cell is required for DermanTranscriptBackend. "
                "Install with: uv sync --extra derman"
            ) from exc

        if derman_backend == "ollama":
            runner = OllamaCellGemmaBackend(model_name=ollama_model, host=ollama_host)
        elif derman_backend == "mock":
            runner = DeterministicMockCellGemma()
        else:
            raise ValueError(f"Unsupported derman_backend: {derman_backend!r} (use mock | ollama)")

        decoder = (
            ExpressionDecoder.from_directory(decoder_dir)
            if decoder_dir is not None
            else ExpressionDecoder.analytic()
        )
        self._engine = PerturbationEngine(
            workspace_dir=workspace_dir / "derman_bridge_cache",
            backend=runner,
            decoder=decoder,
        )
        self.backend_id = f"derman/{runner.model_id}"

    def _to_derman_profile(self, cell: CellContextProfile):  # type: ignore[no-untyped-def]
        from derman.preprocessing import build_demo_profiles, rank_expressed_genes
        from derman.schema import CellProfile

        # Merge with derman's rich gene-expression baseline so downstream antigen/housekeeping genes exist
        demos = build_demo_profiles()
        base_key = (
            "healthy_bystander_epithelium"
            if cell.role == "bystander"
            else "thyroid_tumor_low_gpnmb"
        )
        merged_expr = dict(demos[base_key].expression)
        merged_expr.update({normalize_symbol(k): float(v) for k, v in cell.expression.items()})
        return CellProfile(
            cell_id=cell.cell_id,
            cell_type=cell.cell_type,
            tissue=cell.tissue,
            role=cell.role,
            n_cells_pseudobulked=cell.n_cells,
            expression=merged_expr,
            top_genes=rank_expressed_genes(merged_expr),
        )

    def evaluate_regimen(
        self,
        inhibitors: list[InhibitorSpec],
        site: PhosphoSiteRecord,
        sig_target_suppression: float,
        sig_bystander_collateral: float,
        target_cell: CellContextProfile,
        bystander_cell: CellContextProfile,
        objective: TranscriptionalObjective,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
    ) -> TranscriptionalShiftResult:
        _ = (site, sig_target_suppression, sig_bystander_collateral)
        from derman.schema import PerturbationItem, PerturbationKind, PerturbationSpec

        spec = PerturbationSpec(
            items=[
                PerturbationItem(
                    kind=PerturbationKind.SMALL_MOLECULE,
                    name=inh.name,
                    smiles=inh.smiles,
                    concentration=inh.concentration,
                )
                for inh in inhibitors
            ]
        )
        t_prof = self._to_derman_profile(target_cell)
        b_prof = self._to_derman_profile(bystander_cell)

        t_pred = self._engine.predict(
            cell=t_prof,
            perturbation=spec,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            save=False,
        )
        b_pred = self._engine.predict(
            cell=b_prof,
            perturbation=spec,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            seed=seed,
            save=False,
        )

        eff = score_tx_efficacy(t_pred.lfc_vs_baseline, objective)
        tox = score_tx_bystander_toxicity(b_pred.lfc_vs_baseline, objective)
        tx_twi = eff - objective.bystander_penalty_weight * tox
        escapes = [
            g for g in _TX_ESCAPE_MARKERS if float(t_pred.lfc_vs_baseline.get(g, 0.0)) >= 0.75
        ]

        return TranscriptionalShiftResult(
            backend_id=self.backend_id,
            regimen_label=spec.label,
            target_efficacy=round(eff, 4),
            bystander_toxicity=round(tox, 4),
            transcript_twi=round(tx_twi, 4),
            target_lfc=t_pred.lfc_vs_baseline,
            bystander_lfc=b_pred.lfc_vs_baseline,
            escape_genes_triggered=escapes,
            derman_prediction_ids=[t_pred.prediction_id, b_pred.prediction_id],
        )


def resolve_transcript_backend(
    name: str,
    workspace_dir: Path,
    ollama_model: str = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: str = "http://127.0.0.1:11434",
    decoder_dir: Path | None = None,
) -> TranscriptionalBackend:
    """Resolve transcriptional backend: builtin | auto | derman-mock | derman-ollama."""
    key = name.strip().lower()
    if key == "builtin":
        return BuiltinSignallingTranscriptBackend()
    if key == "derman-mock":
        return DermanTranscriptBackend(
            workspace_dir=workspace_dir, derman_backend="mock", decoder_dir=decoder_dir
        )
    if key == "derman-ollama":
        return DermanTranscriptBackend(
            workspace_dir=workspace_dir,
            derman_backend="ollama",
            ollama_model=ollama_model,
            ollama_host=ollama_host,
            decoder_dir=decoder_dir,
        )
    if key == "auto":
        try:
            return DermanTranscriptBackend(
                workspace_dir=workspace_dir, derman_backend="mock", decoder_dir=decoder_dir
            )
        except ImportError:
            return BuiltinSignallingTranscriptBackend()
    raise ValueError(
        f"Unknown transcript backend {name!r} (use builtin | auto | derman-mock | derman-ollama)"
    )


def _identify_multiscale_pareto(results: list[MultiScaleRegimenResult]) -> set[str]:
    pareto: set[str] = set()
    for cand in results:
        dominated = False
        for other in results:
            if other.regimen_id == cand.regimen_id:
                continue
            ge_eff = other.joint_efficacy >= cand.joint_efficacy - 1e-9
            le_col = other.joint_collateral <= cand.joint_collateral + 1e-9
            strictly = (
                other.joint_efficacy > cand.joint_efficacy + 1e-9
                or other.joint_collateral < cand.joint_collateral - 1e-9
            )
            if ge_eff and le_col and strictly:
                dominated = True
                break
        if not dominated:
            pareto.add(cand.regimen_id)
    return pareto


class MultiScaleBridge:
    """Closed-loop signalling-to-transcription bridge uniting AlphaFold Kinome & derman."""

    def __init__(
        self,
        workspace_dir: Path,
        sites: list[PhosphoSiteRecord],
        transcript_backend: TranscriptionalBackend | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.sites = sites
        self._by_id = {normalize_symbol(s.site_id): s for s in sites}
        self.tx_backend = (
            transcript_backend
            if transcript_backend is not None
            else BuiltinSignallingTranscriptBackend()
        )
        self._bypass_auditor = BypassAuditor(workspace_dir=workspace_dir, sites=sites)

    def run_bridge(
        self,
        site_id: str,
        target_cell: CellContextProfile,
        bystander_cell: CellContextProfile,
        library: list[InhibitorSpec] | None = None,
        primary_inhibitor: InhibitorSpec | None = None,
        objective: TranscriptionalObjective | None = None,
        top_k: int = 8,
        bystander_penalty_weight: float = 1.0,
        cascade_propagation: bool = True,
        temperature: float = 0.7,
        max_new_tokens: int = 384,
        seed: int = 0,
        save: bool = True,
    ) -> MultiScaleBridgeReport:
        sid = normalize_symbol(site_id)
        if sid not in self._by_id:
            raise KeyError(f"Site {site_id!r} not found in loaded kinome store.")
        site = self._by_id[sid]

        active_lib = library if library is not None else build_demo_inhibitor_library()
        inh_by_id = {i.inhibitor_id: i for i in active_lib}
        if primary_inhibitor is not None:
            inh_by_id[primary_inhibitor.inhibitor_id] = primary_inhibitor

        obj = (
            objective
            if objective is not None
            else default_objective_for_site(site, bystander_penalty_weight=bystander_penalty_weight)
        )

        # Stage 1: Rank upstream signalling regimens via BypassAuditor
        combo_plan = self._bypass_auditor.plan_combinations(
            site_id=site.site_id,
            target_cell=target_cell,
            bystander_cell=bystander_cell,
            library=active_lib,
            primary_inhibitor=primary_inhibitor,
            bystander_penalty_weight=bystander_penalty_weight,
            cascade_propagation=cascade_propagation,
            save=False,
        )
        shortlist = combo_plan.candidates[: max(1, top_k)]

        digest = hashlib.sha256(
            f"{site.site_id}|{target_cell.cell_id}|{bystander_cell.cell_id}|"
            f"{self.tx_backend.backend_id}|"
            f"{primary_inhibitor.inhibitor_id if primary_inhibitor else 'all'}|"
            f"{top_k}|{bystander_penalty_weight}|{seed}".encode()
        ).hexdigest()[:10]
        bridge_id = f"bridge-{digest}"

        params = {
            "bridge_id": bridge_id,
            "site_id": site.site_id,
            "target_cell_id": target_cell.cell_id,
            "bystander_cell_id": bystander_cell.cell_id,
            "transcript_backend": self.tx_backend.backend_id,
            "primary_inhibitor": primary_inhibitor.inhibitor_id if primary_inhibitor else None,
            "top_k": len(shortlist),
            "bystander_penalty_weight": bystander_penalty_weight,
            "cascade_propagation": cascade_propagation,
        }

        tracked_genes = [*obj.expected_up_genes, *obj.expected_down_genes]

        with daftar.track("kilid.bridge.multiscale", params=params, seed=seed) as run:
            raw_results: list[MultiScaleRegimenResult] = []
            for cand in shortlist:
                reg_inhs = [inh_by_id[iid] for iid in cand.inhibitor_ids if iid in inh_by_id]
                tx_res = self.tx_backend.evaluate_regimen(
                    inhibitors=reg_inhs,
                    site=site,
                    sig_target_suppression=cand.target_suppression,
                    sig_bystander_collateral=cand.bystander_collateral,
                    target_cell=target_cell,
                    bystander_cell=bystander_cell,
                    objective=obj,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                )
                 
                concord = compute_mechanistic_concordance(tx_res.target_lfc, obj)
                joint_eff = round(
                    0.5 * cand.target_suppression
                    + 0.5 * max(0.0, math.tanh(tx_res.target_efficacy / 2.5)),
                    4,
                )
                joint_col = round(
                    0.5 * cand.bystander_collateral
                    + 0.5 * min(1.0, tx_res.bystander_toxicity / 2.5),
                    4,
                )
                escape_penalty = 0.05 * len(tx_res.escape_genes_triggered)
                joint_twi = round(
                    joint_eff
                    - bystander_penalty_weight * joint_col
                    + 0.10 * (2.0 * concord - 1.0)
                    - escape_penalty,
                    4,
                )

                notes: list[str] = []
                if tx_res.bystander_toxicity >= 1.0 or cand.bystander_collateral >= 0.55:
                    verdict = "TOXICITY_CONFLICT"
                    notes.append(
                        f"Healthy-bystander toxicity conflict (TxTox={tx_res.bystander_toxicity:.2f}, "
                        f"SigCollat={cand.bystander_collateral * 100:.0f}%)."
                    )
                elif cand.bypass_risk == "INEFFECTIVE_NO_TARGET":
                    verdict = "WEAK_OR_INACTIVE"
                    notes.append("No upstream kinase coverage at target phosphosite.")
                elif cand.target_suppression < 0.20:
                    verdict = "UPSTREAM_BYPASS_LIMITED"
                    notes.append(
                        f"Upstream suppression is only {cand.target_suppression * 100:.1f}% "
                        f"(escape: {cand.top_escape_kinase or 'none'}); transcriptional signal may not be durable."
                    )
                elif concord < 0.50 or tx_res.transcript_twi <= 0.0:
                    verdict = "TRANSCRIPTIONAL_DISCORDANT"
                    notes.append(
                        f"Upstream suppression ({cand.target_suppression * 100:.1f}%) did not yield "
                        f"concordant downstream transcriptional shift (concordance={concord * 100:.0f}%)."
                    )
                else:
                    verdict = "CONCORDANT_MULTI_SCALE"

                if tx_res.escape_genes_triggered:
                    notes.append(
                        f"Downstream escape markers induced: {', '.join(tx_res.escape_genes_triggered)}."
                    )

                lfc_sub = {
                    g: round(float(tx_res.target_lfc.get(normalize_symbol(g), 0.0)), 3)
                    for g in tracked_genes
                }

                raw_results.append(
                    MultiScaleRegimenResult(
                        regimen_id=cand.regimen_id,
                        inhibitor_ids=cand.inhibitor_ids,
                        regimen_label=cand.regimen_label,
                        sig_target_suppression=cand.target_suppression,
                        sig_bystander_collateral=cand.bystander_collateral,
                        sig_twi=cand.signalling_twi,
                        bypass_risk=cand.bypass_risk,
                        n_escape_kinases=cand.n_escape_kinases,
                        top_escape_kinase=cand.top_escape_kinase,
                        tx_target_efficacy=tx_res.target_efficacy,
                        tx_bystander_toxicity=tx_res.bystander_toxicity,
                        tx_twi=tx_res.transcript_twi,
                        tx_escape_genes=tx_res.escape_genes_triggered,
                        concordance_score=concord,
                        joint_efficacy=joint_eff,
                        joint_collateral=joint_col,
                        joint_twi=joint_twi,
                        multi_scale_verdict=verdict,  # type: ignore[arg-type]
                        target_lfc_summary=lfc_sub,
                        notes=notes,
                    )
                )

            pareto_ids = _identify_multiscale_pareto(raw_results)
            ranked = sorted(
                [
                    r.model_copy(update={"is_pareto_optimal": r.regimen_id in pareto_ids})
                    for r in raw_results
                ],
                key=lambda r: (-r.joint_twi, r.joint_collateral, r.regimen_id),
            )
            pareto_ordered = [r.regimen_id for r in ranked if r.is_pareto_optimal]

            run.log_result("top_regimen", ranked[0].regimen_id)
            run.log_result("top_joint_twi", ranked[0].joint_twi)
            run.log_result("top_verdict", ranked[0].multi_scale_verdict)
            run.log_result("n_pareto", len(pareto_ordered))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = MultiScaleBridgeReport(
            bridge_id=bridge_id,
            site_id=site.site_id,
            substrate_gene=site.substrate_gene,
            pathway=site.pathway,
            target_cell_id=target_cell.cell_id,
            target_cell_type=target_cell.cell_type,
            bystander_cell_id=bystander_cell.cell_id,
            bystander_cell_type=bystander_cell.cell_type,
            transcript_backend=self.tx_backend.backend_id,
            primary_inhibitor_id=primary_inhibitor.inhibitor_id if primary_inhibitor else None,
            objective=obj,
            n_regimens_evaluated=len(ranked),
            pareto_regimen_ids=pareto_ordered,
            results=ranked,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report


def export_derman_compound_library(
    combo_plan: CombinationPlanReport,
    library: list[InhibitorSpec],
    out_path: Path,
    top_n: int = 8,
) -> Path:
    """Export top kilid bypass-closure regimens into a derman-cell JSON compound library."""
    by_id = {i.inhibitor_id: i for i in library}
    entries: list[dict[str, object]] = []
    for cand in combo_plan.candidates[:top_n]:
        items: list[dict[str, object]] = []
        for iid in cand.inhibitor_ids:
            inh = by_id.get(iid)
            if inh is None:
                continue
            items.append(
                {
                    "kind": "small_molecule",
                    "name": inh.name,
                    "smiles": inh.smiles,
                    "concentration": inh.concentration,
                }
            )
        if not items:
            continue
        entries.append(
            {
                "candidate_id": cand.regimen_id,
                "mechanism_class": f"kilid_bypass_closure ({combo_plan.site_id}, sig_twi={cand.signalling_twi:+.3f})",
                "perturbation": {"items": items},
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return out_path