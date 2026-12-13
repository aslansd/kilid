from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kilid.afdb_client import fetch_afdb_metadata
from kilid.aliases import load_alias_map
from kilid.bridge import (
    MultiScaleBridge,
    export_derman_compound_library,
    resolve_transcript_backend,
)
from kilid.bypass import BypassAuditor
from kilid.calibration import calibrate_site, classify_trust_tier
from kilid.context import (
    build_demo_cell_contexts,
    compare_paired_contexts,
    ground_site_in_context,
    inspect_h5ad_groups,
    load_cell_context_from_h5ad,
    load_cell_context_json,
)
from kilid.inhibitors import (
    build_demo_inhibitor_library,
    load_inhibitor_library,
    resolve_inhibitors,
)
from kilid.router import KinomeRouter
from kilid.schema import CellContextProfile
from kilid.store import KinomeStore

app = typer.Typer(
    help="kilid -- On-device AlphaFold Kinome context-grounding & bypass-resistance workstation"
)
console = Console()
DEFAULT_WORKSPACE = Path("./kilid_workspace")


@app.command()
def init_demo(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Populate the local SQLite store with the curated 6-site human AlphaFold Kinome panel."""
    store = KinomeStore(workspace_dir=workspace)
    n = store.load_demo_panel()
    summary = store.summary()
    console.print(
        Panel(
            f"[bold]Loaded sites:[/bold] {n} | [bold]Total kinase pairs:[/bold] {summary.n_predictions}\n"
            f"[bold]Store:[/bold] {summary.db_path}\n"
            f"[bold]Trust tiers:[/bold] {summary.trust_tier_counts}",
            title="kilid Demo Kinome Store Ready",
        )
    )


@app.command()
def ingest_afk(
    file_path: Annotated[Path, typer.Argument(help="Local AFK .csv, .tsv, .jsonl, or .parquet file")],
    alias_map_file: Annotated[
        Path | None,
        typer.Option(
            "--alias-map",
            help="Optional CSV/TSV/JSON alias or UniProt-accession -> gene_primary table (e.g. mouse KinBase names)",
        ),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Ingest a local AlphaFold Kinome table into the SQLite workspace store."""
    store = KinomeStore(workspace_dir=workspace)
    custom_aliases = load_alias_map(alias_map_file) if alias_map_file else None
    n = store.ingest_file(file_path, alias_map=custom_aliases)
    console.print(f"[green]Ingested {n} phosphosites[/green] from [cyan]{file_path}[/cyan].")


@app.command()
def fetch_afdb(
    uniprot_id: Annotated[str, typer.Argument(help="UniProt accession (e.g. P01106, P19484, O60260)")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Online provisioning: fetch and cache EMBL-EBI AlphaFold DB metadata for a UniProt entry."""
    meta = fetch_afdb_metadata(uniprot_id=uniprot_id, cache_dir=workspace / "afdb_cache")
    console.print(
        Panel(
            f"[bold]Entry:[/bold] {meta['entry_id']} | [bold]Gene:[/bold] {meta['gene']}\n"
            f"[bold]Organism:[/bold] {meta['organism']} | [bold]Version:[/bold] v{meta['latest_version']}\n"
            f"[bold]CIF URL:[/bold] {meta['cif_url']}",
            title=f"EMBL-EBI AlphaFold DB: {meta['uniprot_accession']}",
        )
    )


@app.command()
def inspect(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """List all phosphosites stored in the local kilid workspace with Trust Tiers."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        console.print("[yellow]No sites in workspace. Run: kilid init-demo[/yellow]")
        raise typer.Exit(code=0)

    tbl = Table(title=f"kilid Local AlphaFold Kinome Store ({len(sites)} sites)")
    tbl.add_column("Site ID", style="bold cyan")
    tbl.add_column("UniProt")
    tbl.add_column("Pathway")
    tbl.add_column("ETD@10", justify="right")
    tbl.add_column("Trust Tier")
    tbl.add_column("Top Kinase", style="green")
    tbl.add_column("P1", justify="right")

    for s in sites:
        tier = classify_trust_tier(s.etd_at_10, s.species)
        top = s.candidates[0] if s.candidates else None
        tbl.add_row(
            s.site_id,
            s.substrate_uniprot,
            s.pathway,
            f"{s.etd_at_10:.2f}",
            tier.value,
            top.kinase_gene if top else "-",
            f"{top.probability:.3f}" if top else "-",
        )
    console.print(tbl)


@app.command()
def calibrate(
    site_id: Annotated[str | None, typer.Option("--site", "-s", help="Specific site_id (omit for all)")] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Run 2D Joint Calibration (ETD@10 + Singleton Rescue + Redundancy) and log to daftar."""
    store = KinomeStore(workspace_dir=workspace)
    if site_id:
        rec = store.get_site(site_id)
        if rec is None:
            console.print(f"[red]Site {site_id!r} not found. Run 'kilid init-demo' first.[/red]")
            raise typer.Exit(code=2)
        targets = [rec]
    else:
        targets = store.list_sites()
        if not targets:
            store.load_demo_panel()
            targets = store.list_sites()

    tbl = Table(title="kilid 2D Joint Calibration Scorecard (ETD@10 + Singleton Rescue)")
    tbl.add_column("Site ID", style="bold cyan")
    tbl.add_column("ETD@10", justify="right")
    tbl.add_column("Trust Tier")
    tbl.add_column("Top Kinase", style="green")
    tbl.add_column("P1", justify="right")
    tbl.add_column("Enrich.", justify="right")
    tbl.add_column("N_eff", justify="right")
    tbl.add_column("2D Verdict", style="bold yellow")
    tbl.add_column("daftar")

    for s in targets:
        rep = calibrate_site(site=s, workspace_dir=workspace, save=True)
        tbl.add_row(
            rep.site_id,
            f"{rep.etd_at_10:.2f}",
            rep.trust_tier.value,
            rep.top_kinase,
            f"{rep.top_probability:.3f}",
            f"{rep.enrichment_vs_background:.1f}x",
            f"{rep.effective_kinase_count:.2f}",
            rep.verdict.value,
            str(rep.daftar_run_id or "-"),
        )
    console.print(tbl)
    
    
def _resolve_context(
    preset: str,
    context_file: Path | None,
    h5ad_path: Path | None,
    cell_type_col: str,
    group: str | None,
    role: str,
) -> CellContextProfile:
    if h5ad_path is not None:
        if not group:
            console.print("[red]Provide --group (or --target-group/--bystander-group) with --h5ad.[/red]")
            raise typer.Exit(code=2)
        return load_cell_context_from_h5ad(
            h5ad_path=h5ad_path,
            cell_type_value=group,
            cell_type_col=cell_type_col,
            role=role,  # type: ignore[arg-type]
        )
    if context_file is not None:
        return load_cell_context_json(context_file)
    demos = build_demo_cell_contexts()
    if preset not in demos:
        console.print(f"[red]Unknown preset {preset!r}. Available: {', '.join(sorted(demos))}[/red]")
        raise typer.Exit(code=2)
    return demos[preset]


@app.command()
def inspect_h5ad(
    h5ad_path: Annotated[Path, typer.Argument(help="Local single-cell .h5ad dataset")],
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
) -> None:
    """Inspect cell types and dimensions of a local .h5ad single-cell cohort."""
    info = inspect_h5ad_groups(h5ad_path=h5ad_path, cell_type_col=cell_type_col)
    console.print(
        Panel(
            f"[bold]File:[/bold] {info['path']}\n"
            f"[bold]Cells:[/bold] {info['n_obs']} | [bold]Genes:[/bold] {info['n_vars']}\n"
            f"[bold]obs columns:[/bold] {', '.join(info['obs_columns'][:12])}",
            title="kilid AnnData (.h5ad) Cohort Inspector",
        )
    )
    if info["cell_type_counts"]:
        tbl = Table(title=f"Cell Types in obs[{cell_type_col!r}]")
        tbl.add_column("Cell Type", style="cyan")
        tbl.add_column("Cells", justify="right")
        for ct, cnt in info["cell_type_counts"].items():
            tbl.add_row(ct, str(cnt))
        console.print(tbl)


@app.command()
def ground(
    site_id: Annotated[str, typer.Option("--site", "-s", help="Phosphosite ID (e.g. TFEB_S142, PRKN_S65)")] = "TFEB_S142",
    preset: Annotated[str, typer.Option("--preset")] = "thyroid_tumor_mapk_high",
    context_file: Annotated[Path | None, typer.Option("--context-file")] = None,
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    group: Annotated[str | None, typer.Option("--group")] = None,
    alias_map_file: Annotated[
        Path | None,
        typer.Option("--alias-map", help="Optional CSV/TSV/JSON alias -> gene_primary override map"),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Re-rank a phosphosite's AFK kinases using local scRNA-seq co-expression, compartments & topology."""
    store = KinomeStore(workspace_dir=workspace)
    if store.summary().n_sites == 0:
        store.load_demo_panel()
    site = store.get_site(site_id)
    if site is None:
        console.print(f"[red]Site {site_id!r} not found in local store.[/red]")
        raise typer.Exit(code=2)

    cell = _resolve_context(preset, context_file, h5ad_path, cell_type_col, group, role="target")
    custom_aliases = load_alias_map(alias_map_file) if alias_map_file else None
    rep = ground_site_in_context(
        site=site, cell=cell, workspace_dir=workspace, alias_map=custom_aliases, save=True
    )

    console.print(
        Panel(
            f"[bold]Site:[/bold] {rep.site_id} ({rep.substrate_gene}) | [bold]Cell:[/bold] {rep.cell_type}\n"
            f"[bold]Calibration:[/bold] {rep.trust_tier.value} / {rep.calibration_verdict.value}\n"
            f"[bold]Top Kinase:[/bold] {rep.raw_top_kinase} (raw) -> [green]{rep.grounded_top_kinase}[/green] (grounded) | "
            f"[bold]Active:[/bold] {rep.active_kinase_count} | [bold]N_eff:[/bold] {rep.grounded_n_eff:.2f} | "
            f"[bold]daftar:[/bold] {rep.daftar_run_id}",
            title=f"kilid Context-Grounded Signalling: {rep.grounding_id}",
        )
    )

    tbl = Table(title=f"Grounded Kinase Ranking for {rep.site_id}")
    tbl.add_column("Grd#", justify="right")
    tbl.add_column("Raw#", justify="right")
    tbl.add_column("Kinase", style="bold cyan")
    tbl.add_column("AFK P", justify="right")
    tbl.add_column("ExprGate", justify="right")
    tbl.add_column("CompGate", justify="right")
    tbl.add_column("Feasibility", justify="right", style="bold green")
    tbl.add_column("Status")
    for e in rep.edges:
        tbl.add_row(
            str(e.grounded_rank),
            str(e.raw_rank),
            e.kinase_gene,
            f"{e.raw_afk_probability:.3f}",
            f"{e.expression_factor:.3f}",
            f"{e.compartment_factor:.2f}",
            f"{e.feasibility_score:.3f}",
            e.status,
        )
    console.print(tbl)


@app.command()
def diff_context(
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_mapk_high",
    bystander_preset: Annotated[str, typer.Option("--bystander-preset")] = "healthy_bystander_epithelium",
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    target_group: Annotated[str | None, typer.Option("--target-group")] = None,
    bystander_group: Annotated[str | None, typer.Option("--bystander-group")] = None,
    top_n: Annotated[int, typer.Option("--top-n", "-n")] = 15,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Compare Target vs. Healthy-Bystander context-grounded kinase wiring across all sites."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        store.load_demo_panel()
        sites = store.list_sites()

    target_cell = _resolve_context(
        target_preset, None, h5ad_path, cell_type_col, target_group, role="target"
    )
    bystander_cell = _resolve_context(
        bystander_preset, None, h5ad_path, cell_type_col, bystander_group, role="bystander"
    )
    rep = compare_paired_contexts(
        sites=sites,
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        workspace_dir=workspace,
        save=True,
    )

    console.print(
        Panel(
            f"[bold]Target:[/bold] {rep.target_cell_type}\n"
            f"[bold]Bystander:[/bold] {rep.bystander_cell_type}\n"
            f"[bold]Tumor-Selective Drivers:[/bold] {rep.n_tumor_selective} | "
            f"[bold]Shared Housekeeping Risks:[/bold] {rep.n_shared_risk} | "
            f"[bold]Abstained Sites:[/bold] {rep.n_abstained_sites} | "
            f"[bold]daftar:[/bold] {rep.daftar_run_id}",
            title=f"kilid Paired Signalling Selectivity Diff: {rep.diff_id}",
        )
    )

    tbl = Table(title="Top Target vs. Healthy-Bystander Signalling Edges")
    tbl.add_column("#", justify="right")
    tbl.add_column("Edge (Kinase -> Site)", style="bold cyan")
    tbl.add_column("AFK P", justify="right")
    tbl.add_column("Target F", justify="right", style="green")
    tbl.add_column("Byst. F", justify="right", style="red")
    tbl.add_column("Delta F", justify="right", style="bold yellow")
    tbl.add_column("Clinical Role")
    for idx, e in enumerate(rep.edges[:top_n], start=1):
        tbl.add_row(
            str(idx),
            f"{e.kinase_gene} -> {e.site_id}",
            f"{e.raw_afk_probability:.3f}",
            f"{e.target_feasibility:.3f}",
            f"{e.bystander_feasibility:.3f}",
            f"{e.selectivity_delta:+.3f}",
            e.clinical_role,
        )
    console.print(tbl)
    
    
@app.command()
def list_inhibitors(
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
) -> None:
    """List available kinase inhibitors and their target inhibition profiles."""
    lib = load_inhibitor_library(library_file) if library_file else build_demo_inhibitor_library()
    tbl = Table(title=f"kilid Kinase Inhibitor Library ({len(lib)} compounds)")
    tbl.add_column("ID", style="bold cyan")
    tbl.add_column("Name")
    tbl.add_column("Mechanism Class")
    tbl.add_column("Targets (Occupancy)")
    for inh in lib:
        t_str = ", ".join(f"{k}:{v:.2f}" for k, v in inh.target_inhibition.items())
        tbl.add_row(inh.inhibitor_id, inh.name, inh.mechanism_class, t_str)
    console.print(tbl)


@app.command()
def audit_bypass(
    site_id: Annotated[str, typer.Option("--site", "-s")] = "RB1_S807",
    inhibitors: Annotated[
        str, typer.Option("--inhibitors", "-i", help="Comma-separated inhibitor IDs (e.g. palbociclib or trametinib,everolimus)")
    ] = "palbociclib",
    preset: Annotated[str, typer.Option("--preset")] = "thyroid_tumor_mapk_high",
    context_file: Annotated[Path | None, typer.Option("--context-file")] = None,
    h5ad_path: Annotated[Path | None, typer.Option("--h5ad")] = None,
    cell_type_col: Annotated[str, typer.Option("--cell-type-col")] = "cell_type",
    group: Annotated[str | None, typer.Option("--group")] = None,
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
    cascade: Annotated[bool, typer.Option("--cascade/--no-cascade")] = True,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Simulate kinase inhibition on a site and flag compensatory paralogue escape routes."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        store.load_demo_panel()
        sites = store.list_sites()

    lib = load_inhibitor_library(library_file) if library_file else build_demo_inhibitor_library()
    chosen = resolve_inhibitors([x.strip() for x in inhibitors.split(",") if x.strip()], lib)
    cell = _resolve_context(preset, context_file, h5ad_path, cell_type_col, group, role="target")

    auditor = BypassAuditor(workspace_dir=workspace, sites=sites)
    rep = auditor.audit_inhibitor(
        site_id=site_id,
        cell=cell,
        inhibitors=chosen,
        cascade_propagation=cascade,
        save=True,
    )

    risk_color = {
        "LOW_BYPASS_RISK": "green",
        "MODERATE_BYPASS_RISK": "yellow",
        "HIGH_BYPASS_RISK": "red",
        "INEFFECTIVE_NO_TARGET": "red",
    }[rep.bypass_risk]

    console.print(
        Panel(
            f"[bold]Site:[/bold] {rep.site_id} ({rep.substrate_gene}) | [bold]Cell:[/bold] {rep.cell_type}\n"
            f"[bold]Regimen:[/bold] {rep.inhibitor_label} | [bold]Cascade:[/bold] {rep.cascade_propagation}\n"
            f"[bold]Flux:[/bold] {rep.baseline_flux:.3f} -> {rep.post_inhibition_flux:.3f} "
            f"([bold]{rep.suppression_fraction * 100:.1f}% suppressed[/bold]) | "
            f"[bold]Verdict:[/bold] [{risk_color}]{rep.bypass_risk}[/{risk_color}]\n"
            f"[bold]daftar:[/bold] {rep.daftar_run_id}",
            title=f"kilid Bypass-Resistance Audit: {rep.bypass_id}",
        )
    )

    if rep.escape_kinases:
        tbl = Table(title="Compensatory Escape Kinases Maintaining Phosphorylation")
        tbl.add_column("Kinase", style="bold red")
        tbl.add_column("Family")
        tbl.add_column("Base F", justify="right")
        tbl.add_column("Post F", justify="right")
        tbl.add_column("Inhib.", justify="right")
        tbl.add_column("Marginal Rescue", justify="right")
        tbl.add_column("Cross-Fam", justify="center")
        for h in rep.escape_kinases:
            tbl.add_row(
                h.kinase_gene,
                h.kinase_family,
                f"{h.baseline_feasibility:.3f}",
                f"{h.post_inhibition_feasibility:.3f}",
                f"{h.effective_inhibition * 100:.0f}%",
                f"+{h.marginal_rescue_flux:.3f}",
                "YES" if h.is_cross_family else "no",
            )
        console.print(tbl)

    if rep.warnings:
        for w in rep.warnings:
            console.print(f"  [yellow]- {w}[/yellow]")


@app.command()
def plan_combo(
    site_id: Annotated[str, typer.Option("--site", "-s")] = "TFEB_S142",
    primary: Annotated[
        str | None, typer.Option("--primary", "-p", help="Optional fixed primary inhibitor ID")
    ] = None,
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_mapk_high",
    bystander_preset: Annotated[str, typer.Option("--bystander-preset")] = "healthy_bystander_epithelium",
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
    penalty_weight: Annotated[float, typer.Option("--penalty-weight")] = 1.0,
    cascade: Annotated[bool, typer.Option("--cascade/--no-cascade")] = True,
    top_n: Annotated[int, typer.Option("--top-n", "-n")] = 10,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Rank single & dual-target inhibitor combinations closing bypass resistance across Target vs. Bystander."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        store.load_demo_panel()
        sites = store.list_sites()

    lib = load_inhibitor_library(library_file) if library_file else build_demo_inhibitor_library()
    prim_spec = resolve_inhibitors([primary], lib)[0] if primary else None
    target_cell = _resolve_context(target_preset, None, None, "cell_type", None, role="target")
    bystander_cell = _resolve_context(bystander_preset, None, None, "cell_type", None, role="bystander")

    auditor = BypassAuditor(workspace_dir=workspace, sites=sites)
    rep = auditor.plan_combinations(
        site_id=site_id,
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        library=lib,
        primary_inhibitor=prim_spec,
        bystander_penalty_weight=penalty_weight,
        cascade_propagation=cascade,
        save=True,
    )

    console.print(
        Panel(
            f"[bold]Target Site:[/bold] {rep.site_id} ({rep.substrate_gene}) | "
            f"[bold]Evaluated:[/bold] {rep.n_regimens_evaluated} regimens\n"
            f"[bold]Pareto Frontier:[/bold] {', '.join(rep.pareto_regimen_ids)}\n"
            f"[bold]daftar:[/bold] {rep.daftar_run_id}",
            title=f"kilid Bypass-Closure Combination Plan: {rep.combo_id}",
        )
    )

    tbl = Table(title=f"Top Bypass-Closure Regimens for {rep.site_id}")
    tbl.add_column("#", justify="right")
    tbl.add_column("Regimen", style="bold cyan")
    tbl.add_column("Tgt Suppr.", justify="right", style="green")
    tbl.add_column("Resid.", justify="right")
    tbl.add_column("Byst. Coll.", justify="right", style="red")
    tbl.add_column("Gain", justify="right")
    tbl.add_column("Sig. TWI", justify="right", style="bold yellow")
    tbl.add_column("Esc.", justify="right")
    tbl.add_column("Pareto", justify="center")
    for idx, c in enumerate(rep.candidates[:top_n], start=1):
        tbl.add_row(
            str(idx),
            c.regimen_label,
            f"{c.target_suppression * 100:.1f}%",
            f"{c.target_residual_flux:.3f}",
            f"{c.bystander_collateral * 100:.1f}%",
            f"{c.combination_gain * 100:+.1f}%",
            f"{c.signalling_twi:+.3f}",
            str(c.n_escape_kinases),
            "[bold green]*[/bold green]" if c.is_pareto_optimal else "",
        )
    console.print(tbl)
    
    
@app.command()
def bridge(
    site_id: Annotated[str, typer.Option("--site", "-s")] = "TFEB_S142",
    primary: Annotated[str | None, typer.Option("--primary", "-p")] = None,
    target_preset: Annotated[str, typer.Option("--target-preset")] = "thyroid_tumor_mapk_high",
    bystander_preset: Annotated[str, typer.Option("--bystander-preset")] = "healthy_bystander_epithelium",
    transcript_backend: Annotated[
        str,
        typer.Option("--transcript-backend", help="builtin | auto | derman-mock | derman-ollama"),
    ] = "builtin",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    library_file: Annotated[Path | None, typer.Option("--library")] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 8,
    penalty_weight: Annotated[float, typer.Option("--penalty-weight")] = 1.0,
    cascade: Annotated[bool, typer.Option("--cascade/--no-cascade")] = True,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Run closed-loop signalling-to-transcription bridge (kilid + derman/CellGemma-E4B)."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        store.load_demo_panel()
        sites = store.list_sites()

    lib = load_inhibitor_library(library_file) if library_file else build_demo_inhibitor_library()
    prim_spec = resolve_inhibitors([primary], lib)[0] if primary else None
    target_cell = _resolve_context(target_preset, None, None, "cell_type", None, role="target")
    bystander_cell = _resolve_context(bystander_preset, None, None, "cell_type", None, role="bystander")

    tx_backend = resolve_transcript_backend(
        name=transcript_backend,
        workspace_dir=workspace,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
        decoder_dir=decoder_dir,
    )
    runner = MultiScaleBridge(workspace_dir=workspace, sites=sites, transcript_backend=tx_backend)
    rep = runner.run_bridge(
        site_id=site_id,
        target_cell=target_cell,
        bystander_cell=bystander_cell,
        library=lib,
        primary_inhibitor=prim_spec,
        top_k=top_k,
        bystander_penalty_weight=penalty_weight,
        cascade_propagation=cascade,
        save=True,
    )

    console.print(
        Panel(
            f"[bold]Site:[/bold] {rep.site_id} ({rep.substrate_gene}) | "
            f"[bold]Tx Backend:[/bold] {rep.transcript_backend}\n"
            f"[bold]Downstream Objective:[/bold] {rep.objective.name} "
            f"(UP={rep.objective.expected_up_genes}, DOWN={rep.objective.expected_down_genes})\n"
            f"[bold]Multi-Scale Pareto:[/bold] {', '.join(rep.pareto_regimen_ids)}\n"
            f"[bold]daftar:[/bold] {rep.daftar_run_id}",
            title=f"kilid Multi-Scale Bridge Report: {rep.bridge_id}",
        )
    )

    tbl = Table(title=f"Signalling -> Transcription Multi-Scale Ranking ({rep.site_id})")
    tbl.add_column("#", justify="right")
    tbl.add_column("Regimen", style="bold cyan")
    tbl.add_column("SigSup", justify="right")
    tbl.add_column("SigTWI", justify="right")
    tbl.add_column("TxEff", justify="right", style="green")
    tbl.add_column("TxTox", justify="right", style="red")
    tbl.add_column("Conc", justify="right")
    tbl.add_column("JointTWI", justify="right", style="bold yellow")
    tbl.add_column("Verdict")
    tbl.add_column("Par", justify="center")
    for idx, r in enumerate(rep.results, start=1):
        tbl.add_row(
            str(idx),
            r.regimen_label,
            f"{r.sig_target_suppression * 100:.1f}%",
            f"{r.sig_twi:+.3f}",
            f"{r.tx_target_efficacy:+.2f}",
            f"{r.tx_bystander_toxicity:.2f}",
            f"{r.concordance_score * 100:.0f}%",
            f"{r.joint_twi:+.3f}",
            r.multi_scale_verdict,
            "[bold green]*[/bold green]" if r.is_pareto_optimal else "",
        )
    console.print(tbl)


@app.command()
def export_derman_library(
    site_id: Annotated[str, typer.Option("--site", "-s")] = "TFEB_S142",
    primary: Annotated[str | None, typer.Option("--primary", "-p")] = "trametinib",
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("kilid_workspace/derman_compounds.json"),
    top_n: Annotated[int, typer.Option("--top-n", "-n")] = 6,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Export top kilid bypass-closure regimens into a derman-cell JSON compound library."""
    store = KinomeStore(workspace_dir=workspace)
    sites = store.list_sites()
    if not sites:
        store.load_demo_panel()
        sites = store.list_sites()

    lib = build_demo_inhibitor_library()
    prim_spec = resolve_inhibitors([primary], lib)[0] if primary else None
    contexts = build_demo_cell_contexts()
    auditor = BypassAuditor(workspace_dir=workspace, sites=sites)
    plan = auditor.plan_combinations(
        site_id=site_id,
        target_cell=contexts["thyroid_tumor_mapk_high"],
        bystander_cell=contexts["healthy_bystander_epithelium"],
        library=lib,
        primary_inhibitor=prim_spec,
        save=False,
    )
    saved = export_derman_compound_library(plan, lib, out_path=out, top_n=top_n)
    console.print(
        f"[green]Exported {min(top_n, len(plan.candidates))} derman-compatible regimens[/green] "
        f"to [cyan]{saved}[/cyan]."
    )
    

@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="Natural-language kinome signalling or bypass query")],
    use_ollama_router: Annotated[
        bool, typer.Option("--use-ollama-router/--offline-router")
    ] = False,
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    transcript_backend: Annotated[
        str, typer.Option("--transcript-backend", help="builtin | auto | derman-mock | derman-ollama")
    ] = "builtin",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Route a natural-language kinome query via FunctionGemma/offline router and execute it."""
    store = KinomeStore(workspace_dir=workspace)
    tx_backend = resolve_transcript_backend(
        name=transcript_backend, workspace_dir=workspace, ollama_host=ollama_host
    )
    router = KinomeRouter(
        use_ollama=use_ollama_router,
        ollama_model=router_model,
        ollama_host=ollama_host,
    )
    resp = router.route_and_execute(
        query=query, workspace_dir=workspace, store=store, tx_backend=tx_backend
    )
    fb = f"\n[yellow]Fallback:[/yellow] {resp.decision.fallback_reason}" if resp.decision.fallback_reason else ""
    console.print(
        Panel(
            f"[bold]Router:[/bold] {resp.decision.router_backend} -> [cyan]{resp.decision.intent}[/cyan]\n"
            f"[bold]Args:[/bold] {resp.decision.arguments}\n"
            f"[bold]Summary:[/bold] {resp.summary}\n"
            f"[bold]Artifact:[/bold] {resp.artifact_type}/{resp.artifact_id} | "
            f"[bold]daftar:[/bold] {resp.daftar_run_id}{fb}",
            title="kilid Kinome Lab Router Execution",
        )
    )


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p")] = 8775,
    transcript_backend: Annotated[
        str, typer.Option("--transcript-backend", help="builtin | auto | derman-mock | derman-ollama")
    ] = "builtin",
    ollama_model: Annotated[
        str, typer.Option("--ollama-model")
    ] = "hf.co/galinilin/cellgemma-e4b-GGUF:Q6_K",
    ollama_host: Annotated[str, typer.Option("--ollama-host")] = "http://127.0.0.1:11434",
    decoder_dir: Annotated[Path | None, typer.Option("--decoder-dir")] = None,
    use_ollama_router: Annotated[
        bool, typer.Option("--use-ollama-router/--offline-router")
    ] = False,
    router_model: Annotated[str, typer.Option("--router-model")] = "functiongemma",
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = DEFAULT_WORKSPACE,
) -> None:
    """Launch the zero-CDN localhost FastAPI workstation UI."""
    try:
        import uvicorn

        from kilid.server import create_app
    except ImportError as exc:
        console.print(
            "[red]FastAPI/uvicorn not installed.[/red] Run: [cyan]uv sync --extra api[/cyan]"
        )
        raise typer.Exit(code=2) from exc

    tx_backend = resolve_transcript_backend(
        name=transcript_backend,
        workspace_dir=workspace,
        ollama_model=ollama_model,
        ollama_host=ollama_host,
        decoder_dir=decoder_dir,
    )
    fastapi_app = create_app(
        workspace_dir=workspace,
        tx_backend=tx_backend,
        use_ollama_router=use_ollama_router,
        router_model=router_model,
        ollama_host=ollama_host,
    )
    console.print(
        f"[bold green]kilid workstation listening at[/bold green] "
        f"[cyan]http://{host}:{port}[/cyan] (tx_backend={tx_backend.backend_id})"
    )
    uvicorn.run(fastapi_app, host=host, port=port)