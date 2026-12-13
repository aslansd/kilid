# kilid

**kilid** (Persian: **کلید** · Azerbaijani: **kilid** · Turkish: **kilit** — *key, lock, molecular switch*) is an on-device **AlphaFold Kinome** context-grounding, 2D singleton-rescue calibration, bypass-resistance auditing, and multi-scale signalling-to-transcription workstation bridged to **`derman` (CellGemma-E4B)** and backed by immutable **`daftar`** cryptographic provenance.

AlphaFold Kinome releases more than 150 million precomputed 3D kinase-to-phosphosite predictions across six species, eliminating the need to run AlphaFold 3 locally. However, 3D biochemical compatibility alone does not establish whether a kinase and substrate coexist in a target cell type, whether a low `ETD@10` trust score hides a genuine narrow-specificity singleton kinase (such as `PINK1` on `PRKN_S65`), or whether paralogue degeneracy will rescue phosphorylation under single-agent drug inhibition. **`kilid`** solves all four gaps offline on a 16 GB Apple Silicon laptop.

> **Research Use Only & Licensing:** `kilid` (`kilid-kinome`) source code is licensed under Apache-2.0. Precomputed AlphaFold Kinome predictions from EMBL-EBI are licensed under CC-BY-NC for non-commercial research. Not intended for clinical diagnosis or patient treatment decisions.

---

## Core Capabilities (Steps 1–5)

| Step | Status | Capability |
| :--- | :--- | :--- |
| **1. Local AFK Store & 2D Joint Calibration** | **Implemented** | Embedded SQLite store (`kilid_workspace/kinome.db`) ingesting CSV/TSV/JSONL/Parquet AFK tables, optional EMBL-EBI AlphaFold DB metadata fetcher (`/api/prediction/{uniprot}`), official 5-tier human `ETD@10` cutoffs, and **2D Joint Calibration** separating `DIRECT_CANDIDATE`, `SINGLETON_RESCUE`, and `ABSTAIN_NOISE`. |
| **2. Single-Cell Context Grounding (`.h5ad`)** | **Implemented** | Pseudobulk $\log(1+x)$ + detection-fraction ingestion from local `.h5ad` cohorts (`anndata`) or JSON/demo profiles, automatic HGNC legacy alias canonicalization (8/372 human AFK `prev_symbol`s + custom `--alias-map`), subcellular compartment + residue-level topology gating (`TOPOLOGY_INACCESSIBLE`), single-site re-ranking, and paired **Target vs. Healthy-Bystander** selectivity diffing (`TUMOR_SELECTIVE_DRIVER`, `SHARED_HOUSEKEEPING_RISK`, `BYSTANDER_RESTRICTED`, `ABSTAINED_SITE`). |
| **3. Bypass-Resistance & Paralogue Auditor** | **Implemented** | Context-grounded **Noisy-OR** phosphorylation flux modelling with **1-hop upstream activation-loop cascade propagation** (`MAP2K1/2 -> MAPK1_T185 => MAPK1/3`), marginal rescue-flux attribution for compensatory paralogues and cross-family escape kinases, and paired dual-target Bliss combination planning. |
| **4. Multi-Scale Bridge (`derman` / CellGemma-E4B)** | **Implemented** | Connects upstream phosphosite suppression directly to downstream transcriptional therapeutic windows via a zero-dependency effector simulator or live `derman-cell` (`mock` / Ollama `CellGemma-E4B Q6_K`), scoring mechanistic concordance, Joint TWI, multi-scale Pareto frontiers, and exporting `derman`-compatible compound libraries. |
| **5. Zero-CDN FastAPI UI & FunctionGemma Router** | **Implemented** | Localhost (`127.0.0.1:8775`) FastAPI server (`kilid serve`), self-contained zero-CDN 5-tab HTML/CSS/SVG workbench (Pareto scatter plot, calibration gauges, escape tables, `daftar` artifact browser), optional local **FunctionGemma / Ollama** natural-language tool router (`kilid ask` with deterministic offline fallback), and Docker containerization. |

---

## Installation

`kilid` (`kilid-kinome`) keeps optional runtimes isolated in extras so the core SQLite store, 2D calibration engine, context grounder, bypass auditor, multi-scale bridge, CLI, and `daftar` provenance layer install cleanly with minimal dependencies:

```bash
# Core CLI + FastAPI zero-CDN UI + dev tests
uv sync --extra dev --extra api

# Add .h5ad single-cell ingestion + Parquet AFK tables
uv sync --extra dev --extra api --extra anndata --extra parquet

# Add live derman-cell (CellGemma-E4B) transcriptional bridge
uv sync --extra dev --extra api --extra derman
```

Available extras: `anndata`, `parquet`, `derman`, `api`, `ollama`, `all`, `dev`.

---

## Quickstart

```bash
# Verify lint and full 5-step test suite
uv run --no-sync ruff check src tests
uv run --no-sync pytest -v

# Step 1: Load curated 6-site human panel, inspect, and run 2D Joint Calibration
uv run --no-sync kilid init-demo
uv run --no-sync kilid inspect
uv run --no-sync kilid calibrate
uv run --no-sync kilid fetch-afdb P19484

# Step 2: Single-cell context grounding & paired Target vs. Healthy-Bystander selectivity
uv run --no-sync kilid ground --site TFEB_S142 --preset thyroid_tumor_mapk_high
uv run --no-sync kilid ground --site PRKN_S65 --preset dopaminergic_neuron_mitostress
uv run --no-sync kilid diff-context

# Step 3: Single-agent bypass audits & dual-target bypass-closure planning
uv run --no-sync kilid list-inhibitors
uv run --no-sync kilid audit-bypass --site RB1_S807 --inhibitors palbociclib
uv run --no-sync kilid audit-bypass --site TFEB_S142 --inhibitors trametinib
uv run --no-sync kilid plan-combo --site RB1_S807 --primary palbociclib
uv run --no-sync kilid plan-combo --site TFEB_S142 --primary trametinib

# Step 4: Multi-scale signalling-to-transcription bridge & derman export
uv run --no-sync kilid bridge --site TFEB_S142 --primary trametinib
uv run --no-sync kilid bridge --site RB1_S807 --primary palbociclib
uv run --no-sync kilid export-derman-library --site TFEB_S142 --primary trametinib

# Optional live derman-cell / CellGemma-E4B bridge (requires --extra derman)
uv run --no-sync kilid bridge --site TFEB_S142 --primary trametinib --transcript-backend derman-mock
uv run --no-sync kilid bridge --site TFEB_S142 --primary trametinib --transcript-backend derman-ollama

# Step 5: Natural-language router (offline deterministic or --use-ollama-router) & zero-CDN UI
uv run --no-sync kilid ask "Calibrate PRKN_S65 for singleton kinase rescue"
uv run --no-sync kilid ask "Audit Palbociclib bypass resistance on RB1_S807"
uv run --no-sync kilid serve --port 8775

# Inspect immutable scientific provenance
uv run --no-sync daftar list
```

### Packaging & Docker

```bash
uv build
docker build -t kilid:latest .
docker run --rm -p 8775:8775 \
  -v "$(pwd)/kilid_workspace:/app/kilid_workspace" \
  kilid:latest
```

---

## Verified Local Benchmarks (Apple Silicon M1, 16 GB)

### Step 1: 2D Joint Calibration Scorecard

| Site ID | UniProt | ETD@10 | Trust Tier | Top Kinase | $P_1$ | Enrichment | $N_{\text{eff}}$ | 2D Verdict |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `RB1_S807` | `P06400` | 3.55 | `VERY_HIGH` | `CDK4` | 0.740 | 82.2x | 5.73 | `DIRECT_CANDIDATE` |
| `MYC_S62` | `P01106` | 3.42 | `VERY_HIGH` | `MAPK1` | 0.680 | 75.6x | 7.37 | `DIRECT_CANDIDATE` |
| `TFEB_S142` | `P19484` | 2.98 | `VERY_HIGH` | `MAPK1` | 0.710 | 88.8x | 6.10 | `DIRECT_CANDIDATE` |
| `MAPK1_T185` | `P28482` | 2.48 | `HIGH` | `MAP2K1` | 0.840 | 120.0x | 4.54 | `FAMILY_SHORTLIST` |
| `PRKN_S65` | `O60260` | 0.72 | `VERY_LOW_ABSTAIN` | `PINK1` | 0.340 | 61.8x | 3.05 | **`SINGLETON_RESCUE`** |
| `UNANN_S112` | `Q8N6V9` | 0.41 | `VERY_LOW_ABSTAIN` | `CSNK2A1` | 0.060 | 5.0x | 3.94 | **`ABSTAIN_NOISE`** |

### Step 3: Compensatory Bypass-Resistance Audits (Tumor Context)

| Site & Regimen | Flux ($\Phi_0 \to \Phi_{\text{post}}$) | Suppressed | Verdict | Primary Escape Kinases |
| :--- | :--- | ---: | :--- | :--- |
| `RB1_S807` · Palbociclib | $0.894 \to 0.745$ | 16.7% | `HIGH_BYPASS_RISK` | `CDK2` ($F=0.432$), `CDK1` ($F=0.373$), `MAPK14` (cross-family) |
| `TFEB_S142` · Trametinib (1-hop cascade) | $0.903 \to 0.786$ | 12.9% | `HIGH_BYPASS_RISK` | `MTOR` (cross-family, $F=0.382$), `MAPK1`/`MAPK3` (56% attenuated) |

### Step 4: Multi-Scale Signalling-to-Transcription Bridge (`RB1_S807` & `TFEB_S142`)

| Site & Regimen | Sig. Suppr. | Sig. TWI | Tx. Eff. | Tx. Tox. | Concord. | Joint TWI | Multi-Scale Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `RB1_S807` · **Palbociclib + Tagtociclib** | 44.6% | +0.164 | +2.04 | 0.04 | 100% | **+0.510** | **`CONCORDANT_MULTI_SCALE`** |
| `RB1_S807` · Palbociclib + Dinaciclib | 72.8% | +0.293 | +2.97 | 1.39 | 100% | +0.333 | `TOXICITY_CONFLICT` |
| `TFEB_S142` · **Trametinib + Ulixertinib** | 25.5% | +0.049 | +1.74 | 0.00 | 100% | **+0.425** | **`CONCORDANT_MULTI_SCALE`** |
| `TFEB_S142` · Trametinib (single agent) | 12.9% | +0.020 | +1.40 | 0.00 | 100% | +0.363 | `UPSTREAM_BYPASS_LIMITED` |
| `TFEB_S142` · Trametinib + Everolimus | 26.1% | +0.015 | +2.04 | 0.34 | 100% | +0.325 | `CONCORDANT_MULTI_SCALE` |
| `TFEB_S142` · Trametinib + Dinaciclib | 14.7% | +0.029 | +2.08 | 1.19 | 100% | +0.166 | `TOXICITY_CONFLICT` |

---

## Architecture & Provenance

Every `kilid` CLI command and Web UI action logs an immutable `daftar` run (`kilid.store.upsert_sites`, `kilid.calibrate.site`, `kilid.ground.site`, `kilid.ground.paired`, `kilid.bypass.audit`, `kilid.bypass.plan_combo`, `kilid.bridge.multiscale`) and saves dual JSON + Markdown reports under `kilid_workspace/`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for mathematical definitions, module contracts, and REST API specs.

## License

Apache-2.0