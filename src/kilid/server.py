from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from kilid import __version__
from kilid.bridge import (
    BuiltinSignallingTranscriptBackend,
    MultiScaleBridge,
    TranscriptionalBackend,
)
from kilid.bypass import BypassAuditor
from kilid.calibration import calibrate_site, classify_trust_tier
from kilid.context import (
    build_demo_cell_contexts,
    compare_paired_contexts,
    ground_site_in_context,
)
from kilid.inhibitors import build_demo_inhibitor_library, resolve_inhibitors
from kilid.router import KinomeRouter
from kilid.schema import WorkspaceArtifactItem
from kilid.store import KinomeStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ARTIFACT_KINDS = ("calibrations", "groundings", "bypass", "bridges")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class CalibrateRequest(BaseModel):
    site_id: str = "PRKN_S65"


class GroundRequest(BaseModel):
    site_id: str = "TFEB_S142"
    preset: str = "thyroid_tumor_mapk_high"


class DiffContextRequest(BaseModel):
    target_preset: str = "thyroid_tumor_mapk_high"
    bystander_preset: str = "healthy_bystander_epithelium"


class AuditBypassRequest(BaseModel):
    site_id: str = "RB1_S807"
    inhibitors: list[str] = Field(default_factory=lambda: ["palbociclib"])
    preset: str = "thyroid_tumor_mapk_high"
    cascade: bool = True


class PlanComboRequest(BaseModel):
    site_id: str = "RB1_S807"
    primary: str | None = "palbociclib"
    target_preset: str = "thyroid_tumor_mapk_high"
    bystander_preset: str = "healthy_bystander_epithelium"
    penalty_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    cascade: bool = True


class BridgeRequest(BaseModel):
    site_id: str = "TFEB_S142"
    primary: str | None = "trametinib"
    target_preset: str = "thyroid_tumor_mapk_high"
    bystander_preset: str = "healthy_bystander_epithelium"
    top_k: int = Field(default=8, ge=1, le=16)
    penalty_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    cascade: bool = True


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2)
    use_ollama_router: bool | None = None


def _list_artifacts(workspace_dir: Path) -> list[WorkspaceArtifactItem]:
    items: list[WorkspaceArtifactItem] = []
    for kind in _ARTIFACT_KINDS:
        folder = workspace_dir / kind
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:25]:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            label = ""
            if kind == "calibrations":
                label = f"{raw.get('site_id', '')}: {raw.get('verdict', '')}"
            elif kind == "groundings":
                if "diff_id" in raw:
                    label = f"Paired diff ({raw.get('n_tumor_selective', 0)} selective)"
                else:
                    label = f"{raw.get('site_id', '')} -> {raw.get('grounded_top_kinase', '')}"
            elif kind == "bypass":
                if "combo_id" in raw:
                    label = f"{raw.get('site_id', '')} combo ({raw.get('n_regimens_evaluated', 0)} reg)"
                else:
                    label = f"{raw.get('site_id', '')}: {raw.get('bypass_risk', '')}"
            elif kind == "bridges":
                label = f"{raw.get('site_id', '')} ({raw.get('transcript_backend', '')})"

            items.append(
                WorkspaceArtifactItem(
                    kind=kind,  # type: ignore[arg-type]
                    artifact_id=path.stem,
                    created_utc=str(raw.get("created_utc", "")),
                    label=label,
                    daftar_run_id=raw.get("daftar_run_id"),
                )
            )
    items.sort(key=lambda it: it.created_utc, reverse=True)
    return items[:40]


def create_app(
    workspace_dir: Path = Path("./kilid_workspace"),
    tx_backend: TranscriptionalBackend | None = None,
    use_ollama_router: bool = False,
    router_model: str = "functiongemma",
    ollama_host: str = "http://127.0.0.1:11434",
) -> FastAPI:
    """Create the zero-CDN localhost FastAPI workstation app for kilid."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    store = KinomeStore(workspace_dir=workspace_dir)
    if store.summary().n_sites == 0:
        store.load_demo_panel()

    active_tx = (
        tx_backend if tx_backend is not None else BuiltinSignallingTranscriptBackend()
    )

    app = FastAPI(
        title="kilid — AlphaFold Kinome Context & Bypass-Resistance Workstation",
        version=__version__,
        description="2D singleton-rescue calibration, single-cell context grounding, bypass auditing, and derman bridge.",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Bundled UI index.html not found.")
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "store": store.summary().model_dump(mode="json"),
            "transcript_backend": active_tx.backend_id,
            "workspace_dir": str(workspace_dir.resolve()),
            "router_default_ollama": use_ollama_router,
            "router_model": router_model,
        }

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        sites = store.list_sites()
        contexts = build_demo_cell_contexts()
        inhibitors = build_demo_inhibitor_library()
        return {
            "sites": [
                {
                    "site_id": s.site_id,
                    "substrate_gene": s.substrate_gene,
                    "substrate_uniprot": s.substrate_uniprot,
                    "pathway": s.pathway,
                    "etd_at_10": s.etd_at_10,
                    "trust_tier": classify_trust_tier(s.etd_at_10, s.species).value,
                    "top_kinase": s.candidates[0].kinase_gene if s.candidates else "-",
                    "n_candidates": len(s.candidates),
                }
                for s in sites
            ],
            "presets": [
                {
                    "key": key,
                    "cell_id": prof.cell_id,
                    "cell_type": prof.cell_type,
                    "role": prof.role,
                    "n_genes": len(prof.expression),
                }
                for key, prof in contexts.items()
            ],
            "inhibitors": [i.model_dump(mode="json") for i in inhibitors],
            "artifacts": [a.model_dump(mode="json") for a in _list_artifacts(workspace_dir)],
        }

    @app.get("/api/artifacts/{kind}/{artifact_id}")
    def get_artifact(kind: str, artifact_id: str) -> dict[str, Any]:
        if kind not in _ARTIFACT_KINDS:
            raise HTTPException(status_code=400, detail=f"Invalid artifact kind: {kind}")
        if not _SAFE_ID_RE.match(artifact_id) or ".." in artifact_id:
            raise HTTPException(status_code=400, detail="Invalid artifact_id.")
        path = workspace_dir / kind / f"{artifact_id}.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Artifact {kind}/{artifact_id} not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/calibrate")
    def run_calibrate(req: CalibrateRequest) -> dict[str, Any]:
        site = store.get_site(req.site_id)
        if site is None:
            raise HTTPException(status_code=404, detail=f"Site not found: {req.site_id}")
        rep = calibrate_site(site=site, workspace_dir=workspace_dir, save=True)
        return rep.model_dump(mode="json")

    @app.post("/api/ground")
    def run_ground(req: GroundRequest) -> dict[str, Any]:
        site = store.get_site(req.site_id)
        if site is None:
            raise HTTPException(status_code=404, detail=f"Site not found: {req.site_id}")
        contexts = build_demo_cell_contexts()
        if req.preset not in contexts:
            raise HTTPException(status_code=400, detail=f"Unknown preset: {req.preset}")
        rep = ground_site_in_context(
            site=site, cell=contexts[req.preset], workspace_dir=workspace_dir, save=True
        )
        return rep.model_dump(mode="json")

    @app.post("/api/diff-context")
    def run_diff_context(req: DiffContextRequest) -> dict[str, Any]:
        contexts = build_demo_cell_contexts()
        if req.target_preset not in contexts or req.bystander_preset not in contexts:
            raise HTTPException(status_code=400, detail="Unknown cell context preset.")
        rep = compare_paired_contexts(
            sites=store.list_sites(),
            target_cell=contexts[req.target_preset],
            bystander_cell=contexts[req.bystander_preset],
            workspace_dir=workspace_dir,
            save=True,
        )
        return rep.model_dump(mode="json")

    @app.post("/api/audit-bypass")
    def run_audit_bypass(req: AuditBypassRequest) -> dict[str, Any]:
        contexts = build_demo_cell_contexts()
        if req.preset not in contexts:
            raise HTTPException(status_code=400, detail=f"Unknown preset: {req.preset}")
        try:
            chosen = resolve_inhibitors(req.inhibitors)
            auditor = BypassAuditor(workspace_dir=workspace_dir, sites=store.list_sites())
            rep = auditor.audit_inhibitor(
                site_id=req.site_id,
                cell=contexts[req.preset],
                inhibitors=chosen,
                cascade_propagation=req.cascade,
                save=True,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return rep.model_dump(mode="json")

    @app.post("/api/plan-combo")
    def run_plan_combo(req: PlanComboRequest) -> dict[str, Any]:
        contexts = build_demo_cell_contexts()
        if req.target_preset not in contexts or req.bystander_preset not in contexts:
            raise HTTPException(status_code=400, detail="Unknown cell context preset.")
        try:
            lib = build_demo_inhibitor_library()
            prim = resolve_inhibitors([req.primary], lib)[0] if req.primary else None
            auditor = BypassAuditor(workspace_dir=workspace_dir, sites=store.list_sites())
            rep = auditor.plan_combinations(
                site_id=req.site_id,
                target_cell=contexts[req.target_preset],
                bystander_cell=contexts[req.bystander_preset],
                library=lib,
                primary_inhibitor=prim,
                bystander_penalty_weight=req.penalty_weight,
                cascade_propagation=req.cascade,
                save=True,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return rep.model_dump(mode="json")

    @app.post("/api/bridge")
    def run_bridge(req: BridgeRequest) -> dict[str, Any]:
        contexts = build_demo_cell_contexts()
        if req.target_preset not in contexts or req.bystander_preset not in contexts:
            raise HTTPException(status_code=400, detail="Unknown cell context preset.")
        try:
            lib = build_demo_inhibitor_library()
            prim = resolve_inhibitors([req.primary], lib)[0] if req.primary else None
            bridge = MultiScaleBridge(
                workspace_dir=workspace_dir,
                sites=store.list_sites(),
                transcript_backend=active_tx,
            )
            rep = bridge.run_bridge(
                site_id=req.site_id,
                target_cell=contexts[req.target_preset],
                bystander_cell=contexts[req.bystander_preset],
                library=lib,
                primary_inhibitor=prim,
                top_k=req.top_k,
                bystander_penalty_weight=req.penalty_weight,
                cascade_propagation=req.cascade,
                save=True,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return rep.model_dump(mode="json")

    @app.post("/api/ask")
    def ask_kinome_router(req: AskRequest) -> dict[str, Any]:
        use_ollama = use_ollama_router if req.use_ollama_router is None else req.use_ollama_router
        router = KinomeRouter(
            use_ollama=use_ollama,
            ollama_model=router_model,
            ollama_host=ollama_host,
        )
        resp = router.route_and_execute(
            query=req.query,
            workspace_dir=workspace_dir,
            store=store,
            tx_backend=active_tx,
        )
        return resp.model_dump(mode="json")

    return app