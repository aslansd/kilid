from __future__ import annotations

import hashlib
from pathlib import Path

import daftar

from kilid.context import ground_site_in_context
from kilid.inhibitors import build_demo_inhibitor_library
from kilid.schema import (
    BypassAuditReport,
    CellContextProfile,
    CombinationPlanReport,
    CombinationRescueCandidate,
    EscapeKinaseHit,
    InhibitorSpec,
    PhosphoSiteRecord,
    SiteGroundingReport,
)
from kilid.store import normalize_symbol

# Paralogue group sharing an activation-loop cascade (e.g., MAP2K1/2 -> MAPK1_T185 also governs MAPK3)
_CASCADE_PARALOGUE_GROUPS: dict[str, tuple[str, ...]] = {
    "MAPK1": ("MAPK1", "MAPK3"),
    "MAPK3": ("MAPK1", "MAPK3"),
}


def combine_target_inhibitions(inhibitors: list[InhibitorSpec]) -> dict[str, float]:
    """Combine multiple inhibitors via Bliss independence: 1 - prod(1 - eta_k)."""
    surviving: dict[str, float] = {}
    for inh in inhibitors:
        for raw_k, eta in inh.target_inhibition.items():
            k = normalize_symbol(raw_k)
            clamped = max(0.0, min(1.0, float(eta)))
            surviving[k] = surviving.get(k, 1.0) * (1.0 - clamped)
    return {k: round(1.0 - surv, 4) for k, surv in surviving.items()}


def _noisy_or_flux(feasibilities: list[float]) -> float:
    prod_inactive = 1.0
    for f in feasibilities:
        clamped = max(0.0, min(1.0, float(f)))
        prod_inactive *= 1.0 - clamped
    return float(1.0 - prod_inactive)


def _compute_cascade_attenuation(
    all_sites: list[PhosphoSiteRecord],
    cell: CellContextProfile,
    direct_eta: dict[str, float],
    cascade_coupling: float = 0.85,
) -> dict[str, float]:
    """Propagate 1-hop inhibition from upstream kinases to downstream substrate kinases."""
    attenuated: dict[str, float] = {}
    for site in all_sites:
        sub_gene = normalize_symbol(site.substrate_gene)
        # Check if this substrate is itself a kinase present in any site's candidate list
        grd = ground_site_in_context(site=site, cell=cell, workspace_dir=None, save=False)
        hits = [e for e in grd.edges if e.kinase_gene in direct_eta and e.feasibility_score > 0.0]
        if not hits:
            continue
        base_flux = _noisy_or_flux([e.feasibility_score for e in grd.edges])
        if base_flux <= 1e-6:
            continue
        post_flux = _noisy_or_flux(
            [(1.0 - direct_eta.get(e.kinase_gene, 0.0)) * e.feasibility_score for e in grd.edges]
        )
        suppression = max(0.0, (base_flux - post_flux) / base_flux)
        casc_eta = round(min(0.95, cascade_coupling * suppression), 4)
        if casc_eta > 0.05:
            for member in _CASCADE_PARALOGUE_GROUPS.get(sub_gene, (sub_gene,)):
                attenuated[member] = max(attenuated.get(member, 0.0), casc_eta)
    return attenuated


def _merge_direct_and_cascade(
    direct_eta: dict[str, float],
    cascade_eta: dict[str, float],
) -> dict[str, float]:
    all_keys = set(direct_eta) | set(cascade_eta)
    merged: dict[str, float] = {}
    for k in all_keys:
        e_d = direct_eta.get(k, 0.0)
        e_c = cascade_eta.get(k, 0.0)
        merged[k] = round(1.0 - (1.0 - e_d) * (1.0 - e_c), 4)
    return merged


def _evaluate_site_under_eta(
    grounded: SiteGroundingReport,
    effective_eta: dict[str, float],
    direct_eta: dict[str, float],
    escape_feasibility_threshold: float = 0.12,
) -> tuple[float, float, float, list[str], list[EscapeKinaseHit], str]:
    base_list = [e.feasibility_score for e in grounded.edges]
    base_flux = _noisy_or_flux(base_list)

    post_map: dict[str, float] = {}
    direct_hits: list[str] = []
    hit_families: set[str] = set()
    for e in grounded.edges:
        eta = effective_eta.get(e.kinase_gene, 0.0)
        post_map[e.kinase_gene] = (1.0 - eta) * e.feasibility_score
        if e.kinase_gene in direct_eta and e.feasibility_score >= 0.05:
            direct_hits.append(e.kinase_gene)
            hit_families.add(e.kinase_family)
        elif eta > 0.05 and e.feasibility_score >= 0.05:
            hit_families.add(e.kinase_family)

    post_list = [post_map[e.kinase_gene] for e in grounded.edges]
    post_flux = _noisy_or_flux(post_list)
    suppression = (base_flux - post_flux) / max(base_flux, 1e-6) if base_flux > 1e-6 else 0.0

    # Score compensatory escape kinases and their marginal rescue flux
    escapes: list[EscapeKinaseHit] = []
    for idx, e in enumerate(grounded.edges):
        p_feas = post_map[e.kinase_gene]
        if p_feas < escape_feasibility_threshold:
            continue
        without_this = [post_list[j] for j in range(len(post_list)) if j != idx]
        flux_without = _noisy_or_flux(without_this)
        marginal = max(0.0, post_flux - flux_without)
        is_cross = bool(hit_families) and (e.kinase_family not in hit_families)
        escapes.append(
            EscapeKinaseHit(
                kinase_gene=e.kinase_gene,
                kinase_family=e.kinase_family,
                baseline_feasibility=round(e.feasibility_score, 4),
                post_inhibition_feasibility=round(p_feas, 4),
                effective_inhibition=round(effective_eta.get(e.kinase_gene, 0.0), 4),
                marginal_rescue_flux=round(marginal, 4),
                is_cross_family=is_cross,
            )
        )
    escapes.sort(key=lambda h: (-h.post_inhibition_feasibility, -h.marginal_rescue_flux, h.kinase_gene))

    any_coverage = any(
        effective_eta.get(e.kinase_gene, 0.0) > 0.05 and e.feasibility_score >= 0.05
        for e in grounded.edges
    )
    if not any_coverage:
        risk = "INEFFECTIVE_NO_TARGET"
    elif (post_flux >= 0.45 or suppression < 0.35) and escapes:
        risk = "HIGH_BYPASS_RISK"
    elif post_flux >= 0.25 or suppression < 0.60:
        risk = "MODERATE_BYPASS_RISK"
    else:
        risk = "LOW_BYPASS_RISK"

    return (
        round(base_flux, 4),
        round(post_flux, 4),
        round(suppression, 4),
        direct_hits,
        escapes,
        risk,
    )


def _identify_combo_pareto(candidates: list[CombinationRescueCandidate]) -> set[str]:
    pareto: set[str] = set()
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other.regimen_id == cand.regimen_id:
                continue
            ge_sup = other.target_suppression >= cand.target_suppression - 1e-9
            le_col = other.bystander_collateral <= cand.bystander_collateral + 1e-9
            strictly = (
                other.target_suppression > cand.target_suppression + 1e-9
                or other.bystander_collateral < cand.bystander_collateral - 1e-9
            )
            if ge_sup and le_col and strictly:
                dominated = True
                break
        if not dominated:
            pareto.add(cand.regimen_id)
    return pareto


class BypassAuditor:
    """Audits kinase-inhibitor bypass resistance and plans dual-target rescue combinations."""

    def __init__(
        self,
        workspace_dir: Path,
        sites: list[PhosphoSiteRecord],
    ) -> None:
        self.workspace_dir = workspace_dir
        self.sites = sites
        self._by_id = {normalize_symbol(s.site_id): s for s in sites}

    def _get_site(self, site_id: str) -> PhosphoSiteRecord:
        sid = normalize_symbol(site_id)
        if sid not in self._by_id:
            raise KeyError(f"Site {site_id!r} not found in loaded kinome store.")
        return self._by_id[sid]

    def audit_inhibitor(
        self,
        site_id: str,
        cell: CellContextProfile,
        inhibitors: list[InhibitorSpec],
        cascade_propagation: bool = True,
        save: bool = True,
    ) -> BypassAuditReport:
        if not inhibitors:
            raise ValueError("At least one InhibitorSpec is required for bypass auditing.")

        site = self._get_site(site_id)
        grd = ground_site_in_context(site=site, cell=cell, workspace_dir=None, save=False)
        direct_eta = combine_target_inhibitions(inhibitors)
        cascade_eta = (
            _compute_cascade_attenuation(self.sites, cell, direct_eta)
            if cascade_propagation
            else {}
        )
        eff_eta = _merge_direct_and_cascade(direct_eta, cascade_eta)

        base_flux, post_flux, suppression, direct_hits, escapes, risk = _evaluate_site_under_eta(
            grounded=grd,
            effective_eta=eff_eta,
            direct_eta=direct_eta,
        )

        inh_ids = [i.inhibitor_id for i in inhibitors]
        inh_label = " + ".join(f"{i.name} ({i.concentration})" for i in inhibitors)

        warnings: list[str] = []
        if risk == "INEFFECTIVE_NO_TARGET":
            warnings.append(
                f"{inh_label} has no direct or 1-hop cascade coverage on active kinases at {site.site_id}."
            )
        elif risk in ("HIGH_BYPASS_RISK", "MODERATE_BYPASS_RISK") and escapes:
            top_esc = ", ".join(
                f"{h.kinase_gene} (F={h.post_inhibition_feasibility:.2f})" for h in escapes[:3]
            )
            warnings.append(
                f"Residual phosphorylation flux remains {post_flux:.2f} ({suppression * 100:.1f}% suppressed); "
                f"primary compensatory bypass kinase(s): {top_esc}."
            )
            cross = [h.kinase_gene for h in escapes if h.is_cross_family]
            if cross:
                warnings.append(
                    f"Cross-family bypass detected ({', '.join(cross[:3])}): requires orthogonal dual-target blockade."
                )

        digest = hashlib.sha256(
            f"{site.site_id}|{cell.cell_id}|{'+'.join(sorted(inh_ids))}|{cascade_propagation}".encode()
        ).hexdigest()[:10]
        bypass_id = f"byp-{digest}"

        params = {
            "bypass_id": bypass_id,
            "site_id": site.site_id,
            "cell_id": cell.cell_id,
            "inhibitors": inh_ids,
            "cascade_propagation": cascade_propagation,
        }
        with daftar.track("kilid.bypass.audit", params=params, seed=0) as run:
            run.log_result("baseline_flux", base_flux)
            run.log_result("post_inhibition_flux", post_flux)
            run.log_result("suppression_fraction", suppression)
            run.log_result("bypass_risk", risk)
            run.log_result("n_escape_kinases", len(escapes))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = BypassAuditReport(
            bypass_id=bypass_id,
            site_id=site.site_id,
            substrate_gene=site.substrate_gene,
            pathway=site.pathway,
            cell_id=cell.cell_id,
            cell_type=cell.cell_type,
            inhibitor_ids=inh_ids,
            inhibitor_label=inh_label,
            cascade_propagation=cascade_propagation,
            baseline_flux=base_flux,
            post_inhibition_flux=post_flux,
            suppression_fraction=suppression,
            direct_targets_hit=direct_hits,
            cascade_attenuated_kinases=cascade_eta,
            escape_kinases=escapes,
            bypass_risk=risk,  # type: ignore[arg-type]
            warnings=warnings,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report

    def plan_combinations(
        self,
        site_id: str,
        target_cell: CellContextProfile,
        bystander_cell: CellContextProfile,
        library: list[InhibitorSpec] | None = None,
        primary_inhibitor: InhibitorSpec | None = None,
        bystander_penalty_weight: float = 1.0,
        cascade_propagation: bool = True,
        save: bool = True,
    ) -> CombinationPlanReport:
        """Rank single and dual-inhibitor regimens closing bypass routes with minimal bystander suppression."""
        active_lib = library if library is not None else build_demo_inhibitor_library()
        if not active_lib:
            raise ValueError("At least one InhibitorSpec is required for combination planning.")

        site = self._get_site(site_id)
        target_grd = ground_site_in_context(site=site, cell=target_cell, workspace_dir=None, save=False)
        bystander_grd = ground_site_in_context(
            site=site, cell=bystander_cell, workspace_dir=None, save=False
        )

        # Build candidate single and pair regimens
        regimens: list[list[InhibitorSpec]] = []
        if primary_inhibitor is not None:
            regimens.append([primary_inhibitor])
            for partner in active_lib:
                if partner.inhibitor_id != primary_inhibitor.inhibitor_id:
                    regimens.append([primary_inhibitor, partner])
        else:
            for inh in active_lib:
                regimens.append([inh])
            for i in range(len(active_lib)):
                for j in range(i + 1, len(active_lib)):
                    regimens.append([active_lib[i], active_lib[j]])

        # Precompute single-agent target suppression for synergy/combination gain
        single_sup: dict[str, float] = {}
        all_singles = {inh.inhibitor_id: inh for inh in active_lib}
        if primary_inhibitor is not None:
            all_singles[primary_inhibitor.inhibitor_id] = primary_inhibitor

        for iid, inh in all_singles.items():
            d_eta = combine_target_inhibitions([inh])
            c_eta = (
                _compute_cascade_attenuation(self.sites, target_cell, d_eta)
                if cascade_propagation
                else {}
            )
            eff = _merge_direct_and_cascade(d_eta, c_eta)
            _, _, sup, _, _, _ = _evaluate_site_under_eta(target_grd, eff, d_eta)
            single_sup[iid] = sup

        digest = hashlib.sha256(
            f"{site.site_id}|{target_cell.cell_id}|{bystander_cell.cell_id}|"
            f"{primary_inhibitor.inhibitor_id if primary_inhibitor else 'all'}|"
            f"{bystander_penalty_weight}|{cascade_propagation}".encode()
        ).hexdigest()[:10]
        combo_id = f"combo-{digest}"

        params = {
            "combo_id": combo_id,
            "site_id": site.site_id,
            "target_cell_id": target_cell.cell_id,
            "bystander_cell_id": bystander_cell.cell_id,
            "primary_inhibitor": primary_inhibitor.inhibitor_id if primary_inhibitor else None,
            "n_regimens": len(regimens),
            "bystander_penalty_weight": bystander_penalty_weight,
        }

        with daftar.track("kilid.bypass.plan_combo", params=params, seed=0) as run:
            raw_cands: list[CombinationRescueCandidate] = []
            for reg in regimens:
                d_eta = combine_target_inhibitions(reg)
                t_casc = (
                    _compute_cascade_attenuation(self.sites, target_cell, d_eta)
                    if cascade_propagation
                    else {}
                )
                b_casc = (
                    _compute_cascade_attenuation(self.sites, bystander_cell, d_eta)
                    if cascade_propagation
                    else {}
                )
                t_eff = _merge_direct_and_cascade(d_eta, t_casc)
                b_eff = _merge_direct_and_cascade(d_eta, b_casc)

                _, t_post, t_sup, _, t_escapes, t_risk = _evaluate_site_under_eta(
                    target_grd, t_eff, d_eta
                )
                b_base, _, b_sup, _, _, _ = _evaluate_site_under_eta(bystander_grd, b_eff, d_eta)
                # Weight bystander collateral by baseline activity in healthy tissue so silent bystander sites incur 0 penalty
                b_collat = round(b_sup * b_base, 4)
                twi = round(t_sup - bystander_penalty_weight * b_collat, 4)

                if len(reg) == 1:
                    gain = 0.0
                else:
                    best_single = max(single_sup[i.inhibitor_id] for i in reg)
                    gain = round(t_sup - best_single, 4)

                reg_id = "__plus__".join(i.inhibitor_id for i in reg)
                reg_label = " + ".join(i.name for i in reg)
                raw_cands.append(
                    CombinationRescueCandidate(
                        regimen_id=reg_id,
                        inhibitor_ids=[i.inhibitor_id for i in reg],
                        regimen_label=reg_label,
                        target_suppression=t_sup,
                        target_residual_flux=t_post,
                        bystander_collateral=b_collat,
                        combination_gain=gain,
                        signalling_twi=twi,
                        n_escape_kinases=len(t_escapes),
                        top_escape_kinase=t_escapes[0].kinase_gene if t_escapes else None,
                        bypass_risk=t_risk,
                    )
                )

            pareto_ids = _identify_combo_pareto(raw_cands)
            ranked = sorted(
                [
                    c.model_copy(update={"is_pareto_optimal": c.regimen_id in pareto_ids})
                    for c in raw_cands
                ],
                key=lambda c: (-c.signalling_twi, -c.target_suppression, c.bystander_collateral, c.regimen_id),
            )
            pareto_ordered = [c.regimen_id for c in ranked if c.is_pareto_optimal]

            run.log_result("top_regimen", ranked[0].regimen_id)
            run.log_result("top_signalling_twi", ranked[0].signalling_twi)
            run.log_result("n_pareto", len(pareto_ordered))
            run_id = getattr(run, "run_id", None) or getattr(run, "id", None)

        report = CombinationPlanReport(
            combo_id=combo_id,
            site_id=site.site_id,
            substrate_gene=site.substrate_gene,
            target_cell_id=target_cell.cell_id,
            target_cell_type=target_cell.cell_type,
            bystander_cell_id=bystander_cell.cell_id,
            bystander_cell_type=bystander_cell.cell_type,
            primary_inhibitor_id=primary_inhibitor.inhibitor_id if primary_inhibitor else None,
            bystander_penalty_weight=bystander_penalty_weight,
            n_regimens_evaluated=len(ranked),
            pareto_regimen_ids=pareto_ordered,
            candidates=ranked,
            daftar_run_id=str(run_id) if run_id else None,
        )
        if save:
            report.save(self.workspace_dir)
        return report