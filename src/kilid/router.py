from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kilid.bridge import MultiScaleBridge, TranscriptionalBackend
from kilid.bypass import BypassAuditor
from kilid.calibration import calibrate_site
from kilid.context import (
    build_demo_cell_contexts,
    compare_paired_contexts,
    ground_site_in_context,
)
from kilid.inhibitors import build_demo_inhibitor_library, resolve_inhibitors
from kilid.schema import (
    InhibitorSpec,
    KinomeQueryResponse,
    KinomeRouteDecision,
    PhosphoSiteRecord,
)
from kilid.store import KinomeStore

ALLOWED_INTENTS = frozenset(
    {
        "calibrate_site",
        "ground_site",
        "diff_context",
        "audit_bypass",
        "run_bridge",
    }
)

_PRESET_ENUM = [
    "thyroid_tumor_mapk_high",
    "healthy_bystander_epithelium",
    "dopaminergic_neuron_mitostress",
]

_SYSTEM_ROUTER_PROMPT = (
    "You are the kilid AlphaFold Kinome lab router. Convert the researcher's request into "
    "exactly one tool call from the provided declarations using ONLY exact enum values. "
    "Never put a phosphosite ID into an inhibitor field and never fabricate biological predictions."
)

_SITE_ALIASES: dict[str, str] = {
    "parkin": "PRKN_S65",
    "pink1": "PRKN_S65",
    "prkn": "PRKN_S65",
    "tfeb": "TFEB_S142",
    "gpnmb": "TFEB_S142",
    "rb1": "RB1_S807",
    "myc": "MYC_S62",
    "mapk1": "MAPK1_T185",
    "erk": "MAPK1_T185",
    "unann": "UNANN_S112",
    "c1orf99": "UNANN_S112",
}


def build_tool_declarations(
    sites: list[PhosphoSiteRecord] | None = None,
    library: list[InhibitorSpec] | None = None,
) -> list[dict[str, Any]]:
    """Build Ollama tool schemas with live site_id and inhibitor_id enum constraints."""
    site_ids = [s.site_id for s in sites] if sites else []
    inh_ids = [i.inhibitor_id for i in (library or build_demo_inhibitor_library())]

    site_prop: dict[str, Any] = {
        "type": "string",
        "description": "Exact phosphosite ID (e.g. TFEB_S142, RB1_S807, PRKN_S65).",
    }
    if site_ids:
        site_prop["enum"] = site_ids

    inh_prop: dict[str, Any] = {
        "type": "string",
        "description": "Exact kinase inhibitor ID (never a phosphosite ID).",
    }
    if inh_ids:
        inh_prop["enum"] = inh_ids

    return [
        {
            "type": "function",
            "function": {
                "name": "calibrate_site",
                "description": "Run 2D Joint Calibration (ETD@10 + singleton rescue + redundancy) on a phosphosite.",
                "parameters": {
                    "type": "object",
                    "properties": {"site_id": dict(site_prop)},
                    "required": ["site_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ground_site",
                "description": "Re-rank a phosphosite's AlphaFold Kinome candidates using local single-cell co-expression and compartment overlap.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "site_id": dict(site_prop),
                        "preset": {"type": "string", "enum": _PRESET_ENUM},
                    },
                    "required": ["site_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "diff_context",
                "description": "Compare context-grounded kinase wiring across Target vs. Healthy Bystander single-cell profiles.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_preset": {"type": "string", "enum": _PRESET_ENUM},
                        "bystander_preset": {"type": "string", "enum": _PRESET_ENUM},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "audit_bypass",
                "description": "Simulate single or dual kinase inhibition on a phosphosite to flag compensatory paralogue escape routes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "site_id": dict(site_prop),
                        "inhibitors": {"type": "array", "items": dict(inh_prop)},
                        "preset": {"type": "string", "enum": _PRESET_ENUM},
                        "cascade": {"type": "boolean"},
                    },
                    "required": ["site_id", "inhibitors"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_bridge",
                "description": "Run the closed-loop signalling-to-transcription multi-scale bridge (kilid + derman/CellGemma) for a phosphosite.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "site_id": dict(site_prop),
                        "primary": dict(inh_prop),
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 12},
                    },
                    "required": ["site_id"],
                },
            },
        },
    ]


TOOL_DECLARATIONS: list[dict[str, Any]] = build_tool_declarations()


def _extract_site_id(query: str, sites: list[PhosphoSiteRecord]) -> str:
    q_low = query.lower()
    for site in sites:
        if site.site_id.lower() in q_low:
            return site.site_id
    for alias, sid in _SITE_ALIASES.items():
        if alias in q_low:
            return sid
    for site in sites:
        if site.substrate_gene.lower() in q_low:
            return site.site_id
    return sites[0].site_id if sites else "TFEB_S142"


def _extract_inhibitors(query: str, library: list[InhibitorSpec]) -> list[str]:
    q_low = query.lower()
    hits: list[tuple[int, str]] = []
    for inh in library:
        terms = [inh.inhibitor_id.lower(), inh.name.lower()]
        if inh.inhibitor_id == "tagtociclib":
            terms.append("pf-07104091")
        positions = [q_low.find(t) for t in terms if q_low.find(t) != -1]
        if positions:
            hits.append((min(positions), inh.inhibitor_id))
    hits.sort(key=lambda pair: pair[0])
    return [iid for _pos, iid in hits]


def _extract_preset(query: str) -> str:
    q_low = query.lower()
    if any(tok in q_low for tok in ("neuron", "dopamin", "mito", "pink1", "parkin")):
        return "dopaminergic_neuron_mitostress"
    if any(tok in q_low for tok in ("bystander", "healthy", "normal")):
        return "healthy_bystander_epithelium"
    return "thyroid_tumor_mapk_high"


def _clean_tool_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    """Strip SentencePiece leading/trailing whitespace from Ollama tool arguments."""
    cleaned: dict[str, Any] = {}
    for k, v in raw_args.items():
        if isinstance(v, str):
            cleaned[k] = v.strip()
        elif isinstance(v, list):
            cleaned[k] = [x.strip() if isinstance(x, str) else x for x in v]
        else:
            cleaned[k] = v
    return cleaned


def _validate_and_normalize_args(
    fn_name: str,
    args: dict[str, Any],
    sites: list[PhosphoSiteRecord],
    library: list[InhibitorSpec],
) -> tuple[dict[str, Any], str | None]:
    """Validate LLM-emitted arguments against live sites, inhibitors, and presets."""
    out = dict(args)
    site_lookup = {s.site_id.lower(): s.site_id for s in sites}
    inh_lookup: dict[str, str] = {}
    for inh in library:
        inh_lookup[inh.inhibitor_id.lower()] = inh.inhibitor_id
        inh_lookup[inh.name.lower()] = inh.inhibitor_id
    valid_presets = set(_PRESET_ENUM)

    if fn_name in ("calibrate_site", "ground_site", "audit_bypass", "run_bridge"):
        raw_sid = str(out.get("site_id", "")).strip()
        if not raw_sid or raw_sid.lower() not in site_lookup:
            return out, f"Invalid site_id from router: {raw_sid!r}."
        out["site_id"] = site_lookup[raw_sid.lower()]

    if fn_name == "audit_bypass":
        raw_inhs = out.get("inhibitors")
        if isinstance(raw_inhs, str):
            raw_list = [x.strip() for x in raw_inhs.split(",") if x.strip()]
        elif isinstance(raw_inhs, list):
            raw_list = [str(x).strip() for x in raw_inhs if str(x).strip()]
        else:
            raw_list = []
        if not raw_list:
            return out, "Missing inhibitors for audit_bypass."
        norm_inhs: list[str] = []
        for item in raw_list:
            if item.lower() not in inh_lookup:
                return out, f"Unknown inhibitor from router: {item!r}."
            norm_inhs.append(inh_lookup[item.lower()])
        out["inhibitors"] = norm_inhs

    if fn_name == "run_bridge" and out.get("primary") not in (None, ""):
        raw_prim = str(out["primary"]).strip()
        if raw_prim.lower() not in inh_lookup:
            return out, f"Invalid primary inhibitor from router: {raw_prim!r}."
        out["primary"] = inh_lookup[raw_prim.lower()]

    for pkey in ("preset", "target_preset", "bystander_preset"):
        if out.get(pkey) not in (None, ""):
            pval = str(out[pkey]).strip()
            if pval not in valid_presets:
                return out, f"Unknown preset from router: {pval!r}."
            out[pkey] = pval

    return out, None


def _deterministic_route(
    query: str,
    sites: list[PhosphoSiteRecord],
    library: list[InhibitorSpec],
    fallback_reason: str | None = None,
) -> KinomeRouteDecision:
    q_low = query.lower()
    site_id = _extract_site_id(query, sites)
    inhs = _extract_inhibitors(query, library)

    if any(
        k in q_low
        for k in (
            "bridge",
            "multi-scale",
            "multiscale",
            "derman",
            "transcript",
            "combo",
            "combination",
            "plan",
            "sensitiz",
            "sensitis",
        )
    ):
        primary = inhs[0] if inhs else ("palbociclib" if site_id == "RB1_S807" else "trametinib")
        return KinomeRouteDecision(
            query=query,
            intent="run_bridge",
            arguments={"site_id": site_id, "primary": primary, "top_k": 8},
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Running multi-scale signalling-to-transcription bridge for {site_id} (primary={primary}).",
        )

    if any(
        k in q_low
        for k in ("bypass", "escape", "resistan", "inhibit", "block", "paralogue", "paralog")
    ) or inhs:
        chosen = inhs if inhs else (["palbociclib"] if site_id == "RB1_S807" else ["trametinib"])
        preset = _extract_preset(query)
        return KinomeRouteDecision(
            query=query,
            intent="audit_bypass",
            arguments={
                "site_id": site_id,
                "inhibitors": chosen,
                "preset": preset,
                "cascade": "no cascade" not in q_low,
            },
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Auditing bypass resistance for {', '.join(chosen)} on {site_id} ({preset}).",
        )

    if any(k in q_low for k in ("diff", "compare", "selectiv", "paired")) or (
        "bystander" in q_low and any(k in q_low for k in ("target", "tumor", "vs", "versus"))
    ):
        return KinomeRouteDecision(
            query=query,
            intent="diff_context",
            arguments={
                "target_preset": "thyroid_tumor_mapk_high",
                "bystander_preset": "healthy_bystander_epithelium",
            },
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation="Comparing Target tumor vs. Healthy bystander context-grounded kinome wiring.",
        )

    if any(k in q_low for k in ("calibrat", "singleton", "abstain", "trust", "etd", "noise")):
        return KinomeRouteDecision(
            query=query,
            intent="calibrate_site",
            arguments={"site_id": site_id},
            router_backend="deterministic_offline",
            fallback_reason=fallback_reason,
            explanation=f"Running 2D Joint Calibration (ETD@10 + singleton rescue) on {site_id}.",
        )

    preset = _extract_preset(query)
    return KinomeRouteDecision(
        query=query,
        intent="ground_site",
        arguments={"site_id": site_id, "preset": preset},
        router_backend="deterministic_offline",
        fallback_reason=fallback_reason,
        explanation=f"Grounding {site_id} AlphaFold Kinome candidates in {preset}.",
    )


class KinomeRouter:
    """Natural-language kinome router backed by optional local FunctionGemma/Ollama + offline fallback."""

    def __init__(
        self,
        use_ollama: bool = False,
        ollama_model: str = "functiongemma",
        ollama_host: str = "http://127.0.0.1:11434",
        timeout_s: float = 30.0,
    ) -> None:
        self.use_ollama = use_ollama
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host.rstrip("/")
        self.timeout_s = timeout_s

    def route(
        self,
        query: str,
        sites: list[PhosphoSiteRecord],
        library: list[InhibitorSpec] | None = None,
    ) -> KinomeRouteDecision:
        active_lib = library if library is not None else build_demo_inhibitor_library()
        if not self.use_ollama:
            return _deterministic_route(query, sites, active_lib)

        try:
            import httpx

            payload = {
                "model": self.ollama_model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_ROUTER_PROMPT},
                    {"role": "user", "content": query},
                ],
                "tools": build_tool_declarations(sites=sites, library=active_lib),
                "stream": False,
                "options": {"temperature": 0.0},
            }
            resp = httpx.post(
                f"{self.ollama_host}/api/chat",
                json=payload,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            tool_calls = data.get("message", {}).get("tool_calls") or []
            if not tool_calls:
                return _deterministic_route(
                    query,
                    sites,
                    active_lib,
                    fallback_reason=f"Ollama model '{self.ollama_model}' returned no tool_calls.",
                )
            fn = tool_calls[0].get("function", {})
            fn_name = str(fn.get("name", "")).strip()
            raw_args = fn.get("arguments", {})
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            cleaned = _clean_tool_args(parsed)

            if fn_name not in ALLOWED_INTENTS:
                return _deterministic_route(
                    query,
                    sites,
                    active_lib,
                    fallback_reason=f"Unsupported tool from router: {fn_name!r}.",
                )

            norm_args, err = _validate_and_normalize_args(fn_name, cleaned, sites, active_lib)
            if err is not None:
                return _deterministic_route(
                    query,
                    sites,
                    active_lib,
                    fallback_reason=f"Ollama router argument validation failed ({err}); used offline router.",
                )

            return KinomeRouteDecision(
                query=query,
                intent=fn_name,  # type: ignore[arg-type]
                arguments=norm_args,
                router_backend=f"ollama/{self.ollama_model}",
                explanation=f"Routed via {self.ollama_model} -> {fn_name}({norm_args}).",
            )
        except Exception as exc:
            return _deterministic_route(
                query,
                sites,
                active_lib,
                fallback_reason=f"Ollama router unavailable ({exc.__class__.__name__}); used offline router.",
            )

    def route_and_execute(
        self,
        query: str,
        workspace_dir: Path,
        store: KinomeStore,
        tx_backend: TranscriptionalBackend | None = None,
    ) -> KinomeQueryResponse:
        sites = store.list_sites()
        if not sites:
            store.load_demo_panel()
            sites = store.list_sites()
        library = build_demo_inhibitor_library()
        contexts = build_demo_cell_contexts()
        decision = self.route(query=query, sites=sites, library=library)
        args = decision.arguments

        if decision.intent == "calibrate_site":
            sid = str(args.get("site_id", sites[0].site_id))
            site = store.get_site(sid) or sites[0]
            rep = calibrate_site(site=site, workspace_dir=workspace_dir, save=True)
            return KinomeQueryResponse(
                decision=decision,
                artifact_type="calibration",
                artifact_id=rep.calibration_id,
                daftar_run_id=rep.daftar_run_id,
                summary=f"{rep.site_id}: {rep.verdict.value} (ETD@10={rep.etd_at_10:.2f}, top={rep.top_kinase} P1={rep.top_probability:.3f}, N_eff={rep.effective_kinase_count:.2f}).",
                result=rep.model_dump(mode="json"),
            )

        if decision.intent == "ground_site":
            sid = str(args.get("site_id", sites[0].site_id))
            preset = str(args.get("preset", "thyroid_tumor_mapk_high"))
            site = store.get_site(sid) or sites[0]
            cell = contexts.get(preset, contexts["thyroid_tumor_mapk_high"])
            rep = ground_site_in_context(site=site, cell=cell, workspace_dir=workspace_dir, save=True)
            return KinomeQueryResponse(
                decision=decision,
                artifact_type="grounding",
                artifact_id=rep.grounding_id,
                daftar_run_id=rep.daftar_run_id,
                summary=f"{rep.site_id} in {rep.cell_type}: top={rep.grounded_top_kinase}, active={rep.active_kinase_count}, N_eff={rep.grounded_n_eff:.2f}.",
                result=rep.model_dump(mode="json"),
            )

        if decision.intent == "diff_context":
            t_key = str(args.get("target_preset", "thyroid_tumor_mapk_high"))
            b_key = str(args.get("bystander_preset", "healthy_bystander_epithelium"))
            rep = compare_paired_contexts(
                sites=sites,
                target_cell=contexts.get(t_key, contexts["thyroid_tumor_mapk_high"]),
                bystander_cell=contexts.get(b_key, contexts["healthy_bystander_epithelium"]),
                workspace_dir=workspace_dir,
                save=True,
            )
            return KinomeQueryResponse(
                decision=decision,
                artifact_type="diff",
                artifact_id=rep.diff_id,
                daftar_run_id=rep.daftar_run_id,
                summary=f"Paired diff across {rep.n_sites_evaluated} sites: {rep.n_tumor_selective} tumor-selective drivers, {rep.n_shared_risk} shared risks, {rep.n_abstained_sites} abstained.",
                result=rep.model_dump(mode="json"),
            )

        if decision.intent == "audit_bypass":
            sid = str(args.get("site_id", "RB1_S807"))
            raw_inhs = args.get("inhibitors", ["palbociclib"])
            inh_names = [str(x) for x in raw_inhs] if isinstance(raw_inhs, list) else [str(raw_inhs)]
            preset = str(args.get("preset", "thyroid_tumor_mapk_high"))
            cascade = bool(args.get("cascade", True))
            chosen = resolve_inhibitors(inh_names, library)
            auditor = BypassAuditor(workspace_dir=workspace_dir, sites=sites)
            rep = auditor.audit_inhibitor(
                site_id=sid,
                cell=contexts.get(preset, contexts["thyroid_tumor_mapk_high"]),
                inhibitors=chosen,
                cascade_propagation=cascade,
                save=True,
            )
            top_esc = rep.escape_kinases[0].kinase_gene if rep.escape_kinases else "none"
            return KinomeQueryResponse(
                decision=decision,
                artifact_type="bypass",
                artifact_id=rep.bypass_id,
                daftar_run_id=rep.daftar_run_id,
                summary=f"{rep.inhibitor_label} on {rep.site_id}: {rep.suppression_fraction * 100:.1f}% suppressed, {rep.bypass_risk} (top escape: {top_esc}).",
                result=rep.model_dump(mode="json"),
            )

        sid = str(args.get("site_id", "TFEB_S142"))
        prim_name = args.get("primary")
        prim_spec = resolve_inhibitors([str(prim_name)], library)[0] if prim_name else None
        top_k = max(1, min(12, int(args.get("top_k", 8))))
        bridge = MultiScaleBridge(
            workspace_dir=workspace_dir, sites=sites, transcript_backend=tx_backend
        )
        rep = bridge.run_bridge(
            site_id=sid,
            target_cell=contexts["thyroid_tumor_mapk_high"],
            bystander_cell=contexts["healthy_bystander_epithelium"],
            library=library,
            primary_inhibitor=prim_spec,
            top_k=top_k,
            save=True,
        )
        top = rep.results[0]
        return KinomeQueryResponse(
            decision=decision,
            artifact_type="bridge",
            artifact_id=rep.bridge_id,
            daftar_run_id=rep.daftar_run_id,
            summary=f"Best multi-scale regimen for {rep.site_id}: {top.regimen_label} (JointTWI={top.joint_twi:+.3f}, Verdict={top.multi_scale_verdict}).",
            result=rep.model_dump(mode="json"),
        )