from __future__ import annotations

import hashlib
import math
from pathlib import Path

import daftar
import numpy as np

from kilid.schema import (
    CalibrationVerdict,
    PhosphoSiteRecord,
    SiteCalibrationReport,
    Species,
    TrustTier,
)

# Official EMBL-EBI AlphaFold Database human ETD@10 Trust Tier cutoffs.
# Non-human species scale proportionally to their active kinome size unless overridden.
HUMAN_ETD_CUTOFFS: tuple[float, float, float, float] = (2.75, 2.25, 1.75, 1.25)

_SPECIES_KINOME_SCALE: dict[Species, float] = {
    Species.HUMAN: 1.00,
    Species.MOUSE: 0.98,
    Species.FLY: 0.65,
    Species.WORM: 0.68,
    Species.BUDDING_YEAST: 0.48,
    Species.FISSION_YEAST: 0.45,
}


def classify_trust_tier(
    etd_at_10: float,
    species: Species = Species.HUMAN,
) -> TrustTier:
    """Map site-level ETD@10 score into the 5 AlphaFold Kinome Trust Tiers."""
    scale = _SPECIES_KINOME_SCALE.get(species, 1.0)
    t5, t4, t3, t2 = (c * scale for c in HUMAN_ETD_CUTOFFS)
    if etd_at_10 >= t5:
        return TrustTier.VERY_HIGH
    if etd_at_10 >= t4:
        return TrustTier.HIGH
    if etd_at_10 >= t3:
        return TrustTier.MEDIUM
    if etd_at_10 >= t2:
        return TrustTier.LOW
    return TrustTier.VERY_LOW_ABSTAIN


def compute_top_k_entropy(
    probabilities: list[float],
    top_k: int = 10,
) -> tuple[float, float]:
    """Return (normalized Shannon entropy in [0, 1], effective kinase count N_eff = exp(H))."""
    top = [max(0.0, float(p)) for p in probabilities[:top_k] if p > 0.0]
    if len(top) <= 1:
        return 0.0, float(len(top))
    arr = np.array(top, dtype=np.float64)
    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0, 0.0
    probs = arr / total
    raw_h = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    norm_h = raw_h / math.log(len(probs))
    n_eff = math.exp(raw_h)
    return round(norm_h, 4), round(n_eff, 4)


def calibrate_site(
    site: PhosphoSiteRecord,
    workspace_dir: Path | None = None,
    singleton_min_prob: float = 0.28,
    singleton_min_enrichment: float = 25.0,
    singleton_min_dominance: float = 2.5,
    save: bool = True,
) -> SiteCalibrationReport:
    """Run 2D Joint Calibration over (ETD@10, P_max, dominance, enrichment, entropy)."""
    ordered = sorted(site.candidates, key=lambda c: (c.rank, -c.probability, c.kinase_gene))
    tier = classify_trust_tier(site.etd_at_10, species=site.species)

    if not ordered:
        top_k_name = "NONE"
        top_k_fam = "none"
        p1 = 0.0
        p2 = 0.0
    else:
        top_k_name = ordered[0].kinase_gene
        top_k_fam = ordered[0].kinase_family
        p1 = float(ordered[0].probability)
        p2 = float(ordered[1].probability) if len(ordered) >= 2 else 0.0

    bg = max(1e-6, float(site.background_median_prob))
    enrichment = p1 / bg
    dominance = p1 / max(p2, 1e-4) if p1 > 0.0 else 0.0
    norm_h, n_eff = compute_top_k_entropy([c.probability for c in ordered], top_k=10)

    is_singleton_rescue = (
        tier in (TrustTier.LOW, TrustTier.VERY_LOW_ABSTAIN)
        and p1 >= singleton_min_prob
        and enrichment >= singleton_min_enrichment
        and dominance >= singleton_min_dominance
    )

    warnings: list[str] = []
    abstain = False

    if tier == TrustTier.VERY_HIGH:
        verdict = CalibrationVerdict.DIRECT_CANDIDATE
        rationale = (
            f"Very High site trust (ETD@10={site.etd_at_10:.2f}); true kinase typically lies "
            f"within top 1-3 ({top_k_name}, P1={p1:.3f}, N_eff={n_eff:.2f})."
        )
    elif tier == TrustTier.HIGH:
        verdict = CalibrationVerdict.FAMILY_SHORTLIST
        rationale = (
            f"High site trust (ETD@10={site.etd_at_10:.2f}); top 5-10 candidates reliably capture "
            f"the active kinase or subfamily led by {top_k_name} (P1={p1:.3f})."
        )
    elif is_singleton_rescue:
        verdict = CalibrationVerdict.SINGLETON_RESCUE
        rationale = (
            f"Rescued singleton kinase despite {tier.value} ETD@10={site.etd_at_10:.2f}: "
            f"{top_k_name} shows standout P1={p1:.3f} ({enrichment:.1f}x background, "
            f"{dominance:.1f}x over #2), consistent with a narrow-specificity kinase lacking paralogues."
        )
        warnings.append(
            f"Low ETD@10 ({site.etd_at_10:.2f}) rescued via standout singleton probability "
            f"({top_k_name} P1={p1:.3f}); verify cellular co-expression and compartment before assaying."
        )
    elif tier == TrustTier.MEDIUM:
        verdict = CalibrationVerdict.BROAD_HYPOTHESIS
        rationale = (
            f"Medium site trust (ETD@10={site.etd_at_10:.2f}); use top-ranked families "
            f"around {top_k_name} (P1={p1:.3f}) for hypothesis generation alongside expression filters."
        )
    elif tier == TrustTier.LOW:
        verdict = CalibrationVerdict.BROAD_HYPOTHESIS
        rationale = (
            f"Low site trust (ETD@10={site.etd_at_10:.2f}) without a standout singleton peak "
            f"(P1={p1:.3f}); narrow only with tissue/scRNA-seq grounding."
        )
        warnings.append(
            f"Low site trust tier (ETD@10={site.etd_at_10:.2f}) and modest top probability (P1={p1:.3f})."
        )
    else:
        verdict = CalibrationVerdict.ABSTAIN_NOISE
        abstain = True
        rationale = (
            f"Abstain recommended: Very Low site trust (ETD@10={site.etd_at_10:.2f}) with flat "
            f"kinase probabilities (P1={p1:.3f}, enrichment={enrichment:.1f}x); consistent with "
            "low-confidence prediction or noisy mass-spectrometry localization artifact."
        )
        warnings.append(
            f"ABSTAIN: Very Low ETD@10 ({site.etd_at_10:.2f}) with no standout single kinase (P1={p1:.3f})."
        )

    if n_eff >= 4.5 and not abstain:
        warnings.append(
            f"High paralogue redundancy (N_eff={n_eff:.2f}, entropy={norm_h:.2f}): "
            "single-kinase inhibition carries elevated bypass-resistance risk."
        )
    if site.plddt is not None and site.plddt < 50.0:
        warnings.append(
            f"Site resides in low-pLDDT disordered region (pLDDT={site.plddt:.1f}); "
            "common for bona fide phosphosites, but verify distal docking context."
        )

    digest = hashlib.sha256(
        f"{site.site_id}|{site.etd_at_10:.4f}|{top_k_name}|{p1:.4f}|"
        f"{singleton_min_prob}|{singleton_min_enrichment}".encode()
    ).hexdigest()[:10]
    cal_id = f"cal-{digest}"

    params = {
        "calibration_id": cal_id,
        "site_id": site.site_id,
        "species": site.species.value,
        "etd_at_10": site.etd_at_10,
        "top_kinase": top_k_name,
        "top_probability": p1,
        "singleton_min_prob": singleton_min_prob,
        "singleton_min_enrichment": singleton_min_enrichment,
    }
    
    run_id: str | None = None
    if save:
        with daftar.track("kilid.calibrate.site", params=params, seed=0) as run:
            run.log_result("trust_tier", tier.value)
            run.log_result("verdict", verdict.value)
            run.log_result("is_singleton_rescue", is_singleton_rescue)
            run.log_result("abstain_recommended", abstain)
            run.log_result("effective_kinase_count", round(n_eff, 4))
            raw_id = getattr(run, "run_id", None) or getattr(run, "id", None)
            run_id = str(raw_id) if raw_id else None

    report = SiteCalibrationReport(
        calibration_id=cal_id,
        site_id=site.site_id,
        substrate_gene=site.substrate_gene,
        substrate_uniprot=site.substrate_uniprot,
        residue_position=f"{site.residue}{site.position}",
        species=site.species,
        etd_at_10=round(site.etd_at_10, 4),
        trust_tier=tier,
        top_kinase=top_k_name,
        top_kinase_family=top_k_fam,
        top_probability=round(p1, 4),
        second_probability=round(p2, 4),
        dominance_ratio=round(dominance, 3),
        enrichment_vs_background=round(enrichment, 2),
        top10_shannon_entropy=norm_h,
        effective_kinase_count=n_eff,
        is_singleton_rescue=is_singleton_rescue,
        abstain_recommended=abstain,
        verdict=verdict,
        rationale=rationale,
        warnings=warnings,
        top_candidates=ordered[:10],
        daftar_run_id=str(run_id) if run_id else None,
    )
    if save and workspace_dir is not None:
        report.save(workspace_dir)
    return report