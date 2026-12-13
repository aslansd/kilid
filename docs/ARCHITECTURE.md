# kilid Architecture (Steps 1–5)

`kilid` (`kilid-kinome`) is a modular, on-device **AlphaFold Kinome** context-grounding, 2D calibration, bypass-resistance auditing, and multi-scale signalling-to-transcription workstation. Optional heavy dependencies (`anndata`, `h5py`, `scipy`, `pyarrow`, `derman-cell`, `fastapi`, `uvicorn`, `httpx`) are lazy-imported inside I/O, bridge, and server adapters so the core SQLite kinome store, 2D calibration engine, context grounder, Noisy-OR bypass auditor, CLI, and `daftar` provenance layer stay lightweight and fast to test.

## 1. Module Layout

```text
kilid/
├── pyproject.toml                       # Modular extras: [anndata], [parquet], [derman], [api], [ollama], [all], [dev]
├── Dockerfile                           # Offline-capable container image serving the zero-CDN UI on port 8775
├── .dockerignore
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── src/kilid/
│   ├── __init__.py                      # Package version (0.1.1)
│   ├── aliases.py                       # HGNC 8/372 AFK legacy alias canonicalization, custom alias maps & topology normalization
│   ├── schema.py                        # Pydantic contracts for Steps 1–5 (sites, calibration, grounding, bypass, bridge, router)
│   ├── store.py                         # Embedded SQLite KinomeStore, CSV/TSV/JSONL/Parquet ingestion & 6-site demo human panel
│   ├── afdb_client.py                   # Optional EMBL-EBI AlphaFold DB metadata client with local JSON cache
│   ├── calibration.py                   # 2D Joint Calibration engine (ETD@10 trust tiers, singleton rescue, Shannon entropy)
│   ├── context.py                       # .h5ad / matrix pseudobulk, co-expression & compartment gating, paired Target vs. Bystander diff
│   ├── inhibitors.py                    # Curated oncology kinase-inhibitor panel (with SMILES) & CSV/JSON library loader
│   ├── bypass.py                        # BypassAuditor: Noisy-OR flux, 1-hop cascade propagation, escape attribution & Bliss combos
│   ├── bridge.py                        # MultiScaleBridge: builtin effector & lazy derman-cell (CellGemma-E4B) bridge + library export
│   ├── router.py                        # KinomeRouter: optional local FunctionGemma/Ollama router with deterministic 5-intent fallback
│   ├── server.py                        # Localhost FastAPI server (11 HTTP routes, path-traversal guards, catalog & artifact browser)
│   ├── static/
│   │   └── index.html                   # Zero-CDN 5-tab interactive workbench UI (HTML/CSS/inline SVG/JS)
│   └── cli.py                           # Typer CLI: init-demo, ingest-afk, fetch-afdb, inspect, calibrate, inspect-h5ad, ground, diff-context, list-inhibitors, audit-bypass, plan-combo, bridge, export-derman-library, ask, serve
└── tests/
    ├── test_step1_store_calibration.py  # Human ETD@10 cutoffs, PINK1 singleton rescue, noise abstention & CSV ingestion
    ├── test_step2_context_grounding.py  # Pseudobulk detection fractions, compartment/expression re-ranking & paired selectivity
    ├── test_step3_bypass.py             # Palbociclib CDK2/1 bypass, Trametinib 1-hop cascade + MTOR bypass & combo planning
    ├── test_step4_bridge.py             # Multi-scale TFEB & RB1 safety tradeoffs, concordance scoring & derman export
    └── test_step5_server_ui.py          # Deterministic 5-intent routing, zero-CDN HTML check & end-to-end FastAPI/traversal tests
```

## 2. Local Kinome Store & 2D Joint Calibration (Step 1)

### 2.1 Embedded SQLite Store (`src/kilid/store.py`)

`KinomeStore` persists normalized `PhosphoSiteRecord` metadata (`sites` table) and ranked `KinasePrediction` edges (`predictions` table) inside `kilid_workspace/kinome.db` with idempotent upserts tracked under `kilid.store.upsert_sites`. Flat exports from AlphaFold Kinome (`.csv`, `.tsv`, `.jsonl`, `.parquet`) ingest directly into the same schema.

### 2.2 2D Joint Calibration Engine (`src/kilid/calibration.py`)

Site-level Expected True Discoveries (`ETD@10`) map onto the five AlphaFold Kinome Trust Tiers using official human cutoffs (`2.75`, `2.25`, `1.75`, `1.25`), scaled proportionally for non-human model species. Because `ETD@10` sums support across top-10 candidates, narrow-specificity singleton kinases lacking paralogues can fall into `LOW` or `VERY_LOW_ABSTAIN` tiers despite high pairwise confidence.

For ordered top-10 candidate probabilities $p_1 \ge p_2 \ge \dots \ge p_K$ and background median $p_{\text{bg}}$, `calibrate_site()` computes background enrichment $E_1$, top-1 dominance $D_{12}$, normalized Shannon entropy $H_{\text{norm}}$, and effective kinase multiplicity $N_{\text{eff}}$:

$$
E_1 = \frac{p_1}{p_{\text{bg}}}, \qquad D_{12} = \frac{p_1}{\max(p_2, 10^{-4})}
$$

$$
q_i = \frac{p_i}{\sum_{j=1}^{K} p_j}, \qquad H = -\sum_{i=1}^{K} q_i \ln q_i, \qquad H_{\text{norm}} = \frac{H}{\ln K}, \qquad N_{\text{eff}} = \exp(H)
$$

A site in `LOW` or `VERY_LOW_ABSTAIN` is rescued as `SINGLETON_RESCUE` when $p_1 \ge 0.28$, $E_1 \ge 25.0$, and $D_{12} \ge 2.5$; otherwise `VERY_LOW_ABSTAIN` sites return `ABSTAIN_NOISE` to guard against noisy mass-spectrometry localization artifacts.

## 3. Single-Cell Context Grounding & Paired Selectivity (Step 2)

`src/kilid/context.py` projects static 3D AlphaFold Kinome probabilities $P_{\text{AFK}}(k, s)$ onto a specific single-cell cluster $c$ (`CellContextProfile`, loaded from `.h5ad` via `anndata`, JSON, or built-in presets) characterized by pseudobulk $\log(1+x)$ expression $x_g$ and cell detection fraction $d_g \in [0, 1]$:

$$
g(x, d) = \frac{x}{x + \kappa} \cdot (0.5 + 0.5 d), \qquad E(k, s \mid c) = \sqrt{g(x_k, d_k) \cdot g(x_s, d_s)}
$$

with half-saturation $\kappa = 1.0$. Subcellular compartment gating $L(k, s)$ assigns $0.75 + 0.25 \cdot \lvert C_k \cap C_s \rvert / \min(\lvert C_k \rvert, \lvert C_s \rvert)$ when compartments overlap, a mismatch penalty $0.15$ when annotated compartments are disjoint, and a neutral prior $0.70$ when annotations are absent. In `v0.1.1`, Step 2 additionally performs bidirectional HGNC legacy-alias canonicalization (`ADRBK1`→`GRK2`, `ADRBK2`→`GRK3`, `PAK7`→`PAK5`, `PRPF4B`→`PRP4K`, `ADCK3`→`COQ8A`, `ADCK4`→`COQ8B`, `GSG2`→`HASPIN`, `ICK`→`CILK1`, plus optional `--alias-map` tables for mouse KinBase shorthand names) before `.h5ad` expression lookup, and enforces a residue-level topological accessibility gate $T(k, s) \in \{0, 1\}$ (`TOPOLOGY_INACCESSIBLE` when an intracellular kinase targets an `extracellular`, `lumenal`, or `transmembrane` residue while sparing bona fide secretory/ectokinases such as `FAM20C` or `PKDCC`). Context-grounded feasibility is:

$$
F(k, s \mid c) = P_{\text{AFK}}(k, s) \cdot E(k, s \mid c) \cdot L(k, s) \cdot T(k, s)
$$

`compare_paired_contexts()` evaluates every site across paired **Target ($T$)** and **Healthy Bystander ($B$)** clusters using selectivity delta $\Delta F = F_T - F_B$ and ratio $(F_T + 0.01)/(F_B + 0.01)$, classifying edges into `TUMOR_SELECTIVE_DRIVER`, `SHARED_HOUSEKEEPING_RISK`, `BYSTANDER_RESTRICTED`, `INACTIVE_BOTH`, or `ABSTAINED_SITE`.

## 4. Bypass-Resistance & Paralogue Degeneracy Auditor (Step 3)

`BypassAuditor` (`src/kilid/bypass.py`) combines fractional target occupancies $\eta_k(I) \in [0, 1]$ across multi-drug regimens via Bliss independence:

$$
\eta_k^{\text{direct}}(I) = 1 - \prod_{m \in I} \bigl(1 - \eta_k^{(m)}\bigr)
$$

When 1-hop cascade propagation is enabled, suppression of an upstream substrate kinase $u$ (e.g., `MAP2K1/2` inhibiting `MAPK1_T185`) propagates attenuation $\eta_u^{\text{casc}} = \min(0.95, 0.85 \cdot \text{Suppression}(u))$ onto $u$ and its co-regulated paralogues (`MAPK1`/`MAPK3`), merged with direct inhibition via Bliss independence.

Site phosphorylation flux before and after inhibition follows a context-grounded Noisy-OR model:

$$
\Phi_0(s \mid c) = 1 - \prod_{k \in \mathcal{K}(s)} \bigl(1 - F(k, s \mid c)\bigr)
$$

$$
\Phi_{\text{post}}(s \mid c, I) = 1 - \prod_{k \in \mathcal{K}(s)} \Bigl(1 - \bigl(1 - \eta_k^{\text{eff}}(I)\bigr) F(k, s \mid c)\Bigr)
$$

$$
\text{Suppression}(s \mid c, I) = \frac{\Phi_0(s \mid c) - \Phi_{\text{post}}(s \mid c, I)}{\max(\Phi_0(s \mid c), 10^{-6})}
$$

For each surviving active kinase $k$ with post-inhibition feasibility $F_{\text{post}}(k) \ge 0.12$, marginal rescue flux is computed by leave-one-out Noisy-OR ablation $\Phi_{\text{post}} - \Phi_{\text{post}}^{(-k)}$, flagging both same-family paralogues and cross-family escape kinases. `plan_combinations()` scores single and pairwise regimens by Signalling Therapeutic Window Index:

$$
C_{\text{sig}}(s, I) = \text{Suppression}(s \mid B, I) \cdot \Phi_0(s \mid B), \qquad \text{SigTWI} = \text{Suppression}(s \mid T, I) - w_{\text{tox}} \cdot C_{\text{sig}}(s, I)
$$

## 5. Closed-Loop Signalling-to-Transcription Bridge (Step 4)

`MultiScaleBridge` (`src/kilid/bridge.py`) takes top upstream bypass-closure regimens from Step 3 and evaluates their paired Target vs. Healthy-Bystander transcriptional shifts through either:

#### Mode 1: `BuiltinSignallingTranscriptBackend`

Zero-dependency pharmacology-grounded effector simulator coupling upstream site suppression to expected downstream TF/effector gene programs (`antigen_sensitization`, `myc_destabilization`, `rb1_e2f_arrest`).

#### Mode 2: `DermanTranscriptBackend`

Lazy-imports `derman` (`derman-cell`) to run `PerturbationEngine` with either `DeterministicMockCellGemma` (`derman-mock`) or live quantized `CellGemma-E4B Q6_K` over loopback Ollama (`derman-ollama`).

Each regimen is scored on mechanistic directional concordance $\text{Conc} \in [0, 1]$, normalized joint efficacy $J_{\text{eff}}$, normalized joint collateral $J_{\text{col}}$, and multi-scale Joint TWI:

$$
J_{\text{eff}} = 0.5 \cdot \text{Suppression}_T + 0.5 \cdot \max\left(0, \tanh\left(\frac{\text{TxEff}}{2.5}\right)\right)
$$

$$
J_{\text{col}} = 0.5 \cdot C_{\text{sig}} + 0.5 \cdot \min\left(1, \frac{\text{TxTox}}{2.5}\right)
$$

$$
\text{JointTWI} = J_{\text{eff}} - w_{\text{tox}} \cdot J_{\text{col}} + 0.10 \cdot (2 \cdot \text{Conc} - 1) - 0.05 \cdot N_{\text{tx\_escape}}
$$

`export_derman_compound_library()` serializes top `kilid` regimens (with canonical SMILES) directly into `derman`-compatible JSON compound libraries.

## 6. Lab Router, Zero-CDN FastAPI Workbench & Packaging (Step 5)

### 6.1 FunctionGemma / Deterministic Lab Router (`src/kilid/router.py`)

`KinomeRouter` maps natural-language biology requests onto five validated schemas (`calibrate_site`, `ground_site`, `diff_context`, `audit_bypass`, `run_bridge`) via optional local loopback Ollama (`functiongemma`, `temperature=0.0`) with deterministic offline fallback.

### 6.2 Localhost FastAPI Server (`src/kilid/server.py`)

| Method & Route | Backing Engine | Purpose |
| :--- | :--- | :--- |
| `GET /` | Static asset loader | Serves bundled zero-CDN `src/kilid/static/index.html` |
| `GET /api/health` | Runtime & store | Liveness probe returning version, store counts, and active transcript backend |
| `GET /api/catalog` | Store & loaders | Lists sites, cell presets, kinase inhibitors, and saved workspace artifacts |
| `GET /api/artifacts/{kind}/{artifact_id}` | Workspace reader | Fetches saved JSON bundles with strict regex path-traversal guard |
| `POST /api/calibrate` | `calibrate_site` | Runs 2D Joint Calibration (ETD@10 + singleton rescue + redundancy) |
| `POST /api/ground` | `ground_site_in_context` | Re-ranks AFK candidates in a single-cell context |
| `POST /api/diff-context` | `compare_paired_contexts` | Runs paired Target vs. Healthy-Bystander selectivity diff |
| `POST /api/audit-bypass` | `BypassAuditor.audit_inhibitor` | Simulates single/dual kinase inhibition and compensatory escape |
| `POST /api/plan-combo` | `BypassAuditor.plan_combinations` | Ranks dual-target bypass-closure combinations & Pareto frontier |
| `POST /api/bridge` | `MultiScaleBridge.run_bridge` | Runs closed-loop signalling-to-transcription multi-scale evaluation |
| `POST /api/ask` | `KinomeRouter` | Routes and executes natural-language kinome queries |

## 7. Provenance & Workspace Layout

Every CLI command and Web UI experiment wraps execution in `daftar.track(...)` and persists reproducible artifacts under `kilid_workspace/`:

```text
kilid_workspace/
├── kinome.db            # kilid.store.upsert_sites       -> Embedded SQLite AFK store
├── afdb_cache/          # Cached EMBL-EBI AFDB metadata  -> afdb_<uniprot>.json
├── calibrations/        # kilid.calibrate.site           -> cal-<hash>.{json,md}
├── groundings/          # kilid.ground.{site,paired}     -> {grd,diff}-<hash>.{json,md}
├── bypass/              # kilid.bypass.{audit,plan_combo}-> {byp,combo}-<hash>.{json,md}
└── bridges/             # kilid.bridge.multiscale        -> bridge-<hash>.{json,md}
```