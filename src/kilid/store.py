from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import daftar

from kilid.aliases import (
    canonicalize_kinase_symbol,
    normalize_site_topology,
)
from kilid.calibration import classify_trust_tier
from kilid.schema import (
    KinasePrediction,
    PhosphoSiteRecord,
    Species,
    StoreSummary,
)


def normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper()


def build_demo_human_sites() -> list[PhosphoSiteRecord]:
    """Curated human AFK demo panel spanning Very High, High, Singleton Rescue, and Abstain regimes."""
    return [
        PhosphoSiteRecord(
            site_id="MYC_S62",
            substrate_gene="MYC",
            substrate_uniprot="P01106",
            residue="S",
            position=62,
            species=Species.HUMAN,
            etd_at_10=3.42,
            background_median_prob=0.009,
            plddt=44.5,
            compartments=["nucleus"],
            pathway="MAPK_MYC_proliferation",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="MAPK1", kinase_uniprot="P28482", kinase_family="MAPK", probability=0.68, rank=1, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="MAPK3", kinase_uniprot="P27361", kinase_family="MAPK", probability=0.64, rank=2, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="CDK2", kinase_uniprot="P24941", kinase_family="CDK", probability=0.51, rank=3, compartments=["nucleus"]),
                KinasePrediction(kinase_gene="CDK1", kinase_uniprot="P06493", kinase_family="CDK", probability=0.46, rank=4, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="MAPK8", kinase_uniprot="P45983", kinase_family="MAPK", probability=0.39, rank=5, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="MAPK14", kinase_uniprot="Q16539", kinase_family="MAPK", probability=0.34, rank=6, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="GSK3B", kinase_uniprot="P49841", kinase_family="GSK", probability=0.22, rank=7, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="CDK4", kinase_uniprot="P11802", kinase_family="CDK", probability=0.18, rank=8, compartments=["nucleus"]),
            ],
        ),
        PhosphoSiteRecord(
            site_id="TFEB_S142",
            substrate_gene="TFEB",
            substrate_uniprot="P19484",
            residue="S",
            position=142,
            species=Species.HUMAN,
            etd_at_10=2.98,
            background_median_prob=0.008,
            plddt=48.2,
            compartments=["cytoplasm", "lysosome", "nucleus"],
            pathway="MAPK_TFEB_GPNMB_axis",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="MAPK1", kinase_uniprot="P28482", kinase_family="MAPK", probability=0.71, rank=1, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="MAPK3", kinase_uniprot="P27361", kinase_family="MAPK", probability=0.66, rank=2, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="MTOR", kinase_uniprot="P42345", kinase_family="PIKK", probability=0.58, rank=3, compartments=["lysosome", "cytoplasm"]),
                KinasePrediction(kinase_gene="GSK3B", kinase_uniprot="P49841", kinase_family="GSK", probability=0.33, rank=4, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="CDK4", kinase_uniprot="P11802", kinase_family="CDK", probability=0.26, rank=5, compartments=["nucleus"]),
                KinasePrediction(kinase_gene="MAPK14", kinase_uniprot="Q16539", kinase_family="MAPK", probability=0.22, rank=6, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="AKT1", kinase_uniprot="P31749", kinase_family="AGC", probability=0.14, rank=7, compartments=["cytoplasm", "plasma_membrane"]),
            ],
        ),
        PhosphoSiteRecord(
            site_id="MAPK1_T185",
            substrate_gene="MAPK1",
            substrate_uniprot="P28482",
            residue="T",
            position=185,
            species=Species.HUMAN,
            etd_at_10=2.48,
            background_median_prob=0.007,
            plddt=86.4,
            compartments=["cytoplasm", "nucleus"],
            pathway="RAF_MEK_ERK_cascade",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="MAP2K1", kinase_uniprot="Q02750", kinase_family="STE7", probability=0.84, rank=1, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="MAP2K2", kinase_uniprot="P36507", kinase_family="STE7", probability=0.81, rank=2, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="MAP2K5", kinase_uniprot="Q13163", kinase_family="STE7", probability=0.29, rank=3, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="MAP2K7", kinase_uniprot="O14733", kinase_family="STE7", probability=0.19, rank=4, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="MAP2K4", kinase_uniprot="P45985", kinase_family="STE7", probability=0.16, rank=5, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="MAP2K6", kinase_uniprot="P52564", kinase_family="STE7", probability=0.11, rank=6, compartments=["cytoplasm", "nucleus"]),
            ],
        ),
        PhosphoSiteRecord(
            site_id="PRKN_S65",
            substrate_gene="PRKN",
            substrate_uniprot="O60260",
            residue="S",
            position=65,
            species=Species.HUMAN,
            etd_at_10=0.72,
            background_median_prob=0.0055,
            plddt=82.1,
            compartments=["mitochondria", "cytoplasm"],
            pathway="PINK1_Parkin_mitophagy",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="PINK1", kinase_uniprot="Q9BXM7", kinase_family="PINK1_singleton", probability=0.34, rank=1, compartments=["mitochondria"]),
                KinasePrediction(kinase_gene="TBK1", kinase_uniprot="Q9UHD2", kinase_family="IKK", probability=0.06, rank=2, compartments=["cytoplasm", "mitochondria"]),
                KinasePrediction(kinase_gene="ULK1", kinase_uniprot="O75385", kinase_family="ULK", probability=0.05, rank=3, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="LRRK2", kinase_uniprot="Q5S007", kinase_family="TKL", probability=0.04, rank=4, compartments=["cytoplasm", "mitochondria"]),
                KinasePrediction(kinase_gene="CSNK1A1", kinase_uniprot="P48729", kinase_family="CK1", probability=0.03, rank=5, compartments=["cytoplasm", "nucleus"]),
            ],
        ),
        PhosphoSiteRecord(
            site_id="RB1_S807",
            substrate_gene="RB1",
            substrate_uniprot="P06400",
            residue="S",
            position=807,
            species=Species.HUMAN,
            etd_at_10=3.55,
            background_median_prob=0.009,
            plddt=41.0,
            compartments=["nucleus"],
            pathway="CDK_RB1_cell_cycle",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="CDK4", kinase_uniprot="P11802", kinase_family="CDK", probability=0.74, rank=1, compartments=["nucleus"]),
                KinasePrediction(kinase_gene="CDK6", kinase_uniprot="Q00534", kinase_family="CDK", probability=0.70, rank=2, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="CDK2", kinase_uniprot="P24941", kinase_family="CDK", probability=0.63, rank=3, compartments=["nucleus"]),
                KinasePrediction(kinase_gene="CDK1", kinase_uniprot="P06493", kinase_family="CDK", probability=0.55, rank=4, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="CDK5", kinase_uniprot="Q00535", kinase_family="CDK", probability=0.41, rank=5, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="MAPK14", kinase_uniprot="Q16539", kinase_family="MAPK", probability=0.28, rank=6, compartments=["nucleus", "cytoplasm"]),
            ],
        ),
        PhosphoSiteRecord(
            site_id="UNANN_S112",
            substrate_gene="C1ORF99",
            substrate_uniprot="Q8N6V9",
            residue="S",
            position=112,
            species=Species.HUMAN,
            etd_at_10=0.41,
            background_median_prob=0.012,
            plddt=36.5,
            compartments=["cytoplasm"],
            pathway="unannotated",
            source="curated_demo",
            candidates=[
                KinasePrediction(kinase_gene="CSNK2A1", kinase_uniprot="P68400", kinase_family="CK2", probability=0.06, rank=1, compartments=["nucleus", "cytoplasm"]),
                KinasePrediction(kinase_gene="PRKACA", kinase_uniprot="P17612", kinase_family="AGC", probability=0.05, rank=2, compartments=["cytoplasm"]),
                KinasePrediction(kinase_gene="MAPK1", kinase_uniprot="P28482", kinase_family="MAPK", probability=0.04, rank=3, compartments=["cytoplasm", "nucleus"]),
                KinasePrediction(kinase_gene="CDK2", kinase_uniprot="P24941", kinase_family="CDK", probability=0.04, rank=4, compartments=["nucleus"]),
            ],
        ),
    ]


class KinomeStore:
    """Local, air-gapped SQLite store for AlphaFold Kinome predictions."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.workspace_dir / "kinome.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sites (
                    site_id TEXT PRIMARY KEY,
                    substrate_gene TEXT NOT NULL,
                    substrate_uniprot TEXT NOT NULL,
                    residue TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    species TEXT NOT NULL,
                    etd_at_10 REAL NOT NULL,
                    background_median_prob REAL NOT NULL,
                    plddt REAL,
                    compartments_json TEXT NOT NULL,
                    site_topology TEXT NOT NULL DEFAULT 'unknown',
                    pathway TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    site_id TEXT NOT NULL,
                    kinase_gene TEXT NOT NULL,
                    raw_kinase_name TEXT NOT NULL DEFAULT '',
                    kinase_uniprot TEXT NOT NULL,
                    kinase_family TEXT NOT NULL,
                    probability REAL NOT NULL,
                    rank INTEGER NOT NULL,
                    compartments_json TEXT NOT NULL,
                    PRIMARY KEY (site_id, kinase_gene),
                    FOREIGN KEY (site_id) REFERENCES sites(site_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_sites_gene ON sites(substrate_gene);
                CREATE INDEX IF NOT EXISTS idx_preds_kinase ON predictions(kinase_gene);
                """
            )
            # Idempotent migration for pre-v0.1.1 SQLite workspaces
            site_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(sites)").fetchall()}
            if "site_topology" not in site_cols:
                conn.execute(
                    "ALTER TABLE sites ADD COLUMN site_topology TEXT NOT NULL DEFAULT 'unknown'"
                )
            pred_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(predictions)").fetchall()
            }
            if "raw_kinase_name" not in pred_cols:
                conn.execute(
                    "ALTER TABLE predictions ADD COLUMN raw_kinase_name TEXT NOT NULL DEFAULT ''"
                )

    def upsert_sites(self, sites: list[PhosphoSiteRecord], source_label: str = "direct") -> int:
        """Idempotently upsert PhosphoSiteRecords and log provenance in daftar."""
        params = {
            "db_path": str(self.db_path),
            "source_label": source_label,
            "n_sites": len(sites),
        }
        with daftar.track("kilid.store.upsert_sites", params=params, seed=0) as run:
            with self._connect() as conn:
                for site in sites:
                    sid = normalize_symbol(site.site_id)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO sites (
                            site_id, substrate_gene, substrate_uniprot, residue, position,
                            species, etd_at_10, background_median_prob, plddt,
                            compartments_json, site_topology, pathway, source
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            normalize_symbol(site.substrate_gene),
                            site.substrate_uniprot.strip().upper(),
                            site.residue,
                            int(site.position),
                            site.species.value,
                            float(site.etd_at_10),
                            float(site.background_median_prob),
                            site.plddt,
                            json.dumps(site.compartments),
                            normalize_site_topology(site.site_topology),
                            site.pathway,
                            site.source,
                        ),
                    )
                    conn.execute("DELETE FROM predictions WHERE site_id = ?", (sid,))
                    ordered = sorted(
                        site.candidates,
                        key=lambda c: (-c.probability, c.rank, c.kinase_gene),
                    )
                    seen_kinases: set[str] = set()
                    rank_idx = 0
                    for cand in ordered:
                        k_gene = normalize_symbol(cand.kinase_gene)
                        if k_gene in seen_kinases:
                            continue
                        seen_kinases.add(k_gene)
                        rank_idx += 1
                        conn.execute(
                            """
                            INSERT INTO predictions (
                                site_id, kinase_gene, raw_kinase_name, kinase_uniprot,
                                kinase_family, probability, rank, compartments_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sid,
                                k_gene,
                                cand.raw_kinase_name.strip(),
                                cand.kinase_uniprot.strip().upper(),
                                cand.kinase_family,
                                float(cand.probability),
                                rank_idx,
                                json.dumps(cand.compartments),
                            ),                    
                        )
            run.log_result("n_sites_upserted", len(sites))
        return len(sites)

    def load_demo_panel(self) -> int:
        return self.upsert_sites(build_demo_human_sites(), source_label="curated_demo_human")

    def ingest_file(
        self,
        path: Path,
        alias_map: dict[str, str] | None = None,
    ) -> int:
        """Ingest local AFK predictions from CSV, TSV, JSONL, or Parquet into SQLite.

        Automatically canonicalizes known EMBL-EBI human legacy HGNC prev_symbols
        (ADRBK1->GRK2, ADRBK2->GRK3, PAK7->PAK5, PRPF4B->PRP4K, ADCK3->COQ8A,
        ADCK4->COQ8B, GSG2->HASPIN, ICK->CILK1) and optional custom alias/accession maps.
        """
        if not path.exists():
            raise FileNotFoundError(f"AFK file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            sites: list[PhosphoSiteRecord] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = PhosphoSiteRecord.model_validate_json(line)
                norm_cands: list[KinasePrediction] = []
                for c in rec.candidates:
                    canon = canonicalize_kinase_symbol(
                        c.kinase_gene,
                        uniprot_accession=c.kinase_uniprot,
                        custom_aliases=alias_map,
                    )
                    raw_name = c.raw_kinase_name or (
                        c.kinase_gene if canon != normalize_symbol(c.kinase_gene) else ""
                    )
                    norm_cands.append(
                        c.model_copy(update={"kinase_gene": canon, "raw_kinase_name": raw_name})
                    )
                sites.append(rec.model_copy(update={"candidates": norm_cands}))
            return self.upsert_sites(sites, source_label=path.name)

        if suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError(
                    "pyarrow is required to read Parquet files. Install with: uv sync --extra parquet"
                ) from exc
            rows = pq.read_table(str(path)).to_pylist()
        elif suffix in (".csv", ".tsv"):
            delim = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter=delim))
        else:
            raise ValueError(
                f"Unsupported AFK file format: {suffix} (use .csv, .tsv, .jsonl, .parquet)"
            )

        grouped: dict[str, dict[str, object]] = {}
        cands_by_site: dict[str, list[KinasePrediction]] = defaultdict(list)

        for row in rows:
            sub_gene = normalize_symbol(str(row.get("substrate_gene") or row.get("gene") or ""))
            residue = str(row.get("residue") or "S").strip().upper()[:1]
            position = int(row.get("position") or 1)
            sid = normalize_symbol(
                str(row.get("site_id") or f"{sub_gene}_{residue}{position}")
            )
            if sid not in grouped:
                raw_comps = str(row.get("substrate_compartments") or row.get("compartments") or "")
                comps = [c.strip() for c in raw_comps.split(";") if c.strip()]
                raw_plddt = row.get("plddt")
                raw_topo = str(
                    row.get("site_topology")
                    or row.get("topology")
                    or row.get("topological_domain")
                    or ""
                )
                grouped[sid] = {
                    "site_id": sid,
                    "substrate_gene": sub_gene or sid.split("_")[0],
                    "substrate_uniprot": str(
                        row.get("substrate_uniprot")
                        or row.get("substrate_accession")
                        or row.get("uniprot_id")
                        or ""
                    ),
                    "residue": residue if residue in ("S", "T", "Y") else "S",
                    "position": position,
                    "species": Species(str(row.get("species") or Species.HUMAN.value).lower()),
                    "etd_at_10": float(row.get("etd_at_10") or row.get("site_trust") or 0.0),
                    "background_median_prob": float(row.get("background_median_prob") or 0.008),
                    "plddt": float(raw_plddt) if raw_plddt not in (None, "") else None,
                    "compartments": comps,
                    "site_topology": normalize_site_topology(raw_topo),
                    "pathway": str(row.get("pathway") or "unannotated"),
                    "source": path.name,
                }
            raw_k = str(
                row.get("kinase_gene") or row.get("kinase_name") or row.get("kinase") or ""
            ).strip()
            k_uniprot = str(
                row.get("kinase_uniprot") or row.get("kinase_accession") or ""
            ).strip().upper()
            if raw_k or k_uniprot:
                k_gene = canonicalize_kinase_symbol(
                    raw_k,
                    uniprot_accession=k_uniprot,
                    custom_aliases=alias_map,
                )
                if not k_gene:
                    continue
                k_comps_raw = str(row.get("kinase_compartments") or "")
                k_comps = [c.strip() for c in k_comps_raw.split(";") if c.strip()]
                cands_by_site[sid].append(
                    KinasePrediction(
                        kinase_gene=k_gene,
                        raw_kinase_name=raw_k if normalize_symbol(raw_k) != k_gene else "",
                        kinase_uniprot=k_uniprot,
                        kinase_family=str(row.get("kinase_family") or "unknown"),
                        probability=float(row.get("probability") or row.get("prob") or 0.0),
                        rank=int(row.get("rank") or 1),
                        compartments=k_comps,
                    )
                )

        records = [
            PhosphoSiteRecord(**meta, candidates=cands_by_site[sid])  # type: ignore[arg-type]
            for sid, meta in grouped.items()
        ]
        return self.upsert_sites(records, source_label=path.name)

    def get_site(self, site_id: str) -> PhosphoSiteRecord | None:
        sid = normalize_symbol(site_id)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sites WHERE site_id = ?", (sid,)).fetchone()
            if row is None:
                return None
            pred_rows = conn.execute(
                "SELECT * FROM predictions WHERE site_id = ? ORDER BY rank ASC", (sid,)
            ).fetchall()

        cands = [
            KinasePrediction(
                kinase_gene=str(r["kinase_gene"]),
                raw_kinase_name=str(dict(r).get("raw_kinase_name", "")),
                kinase_uniprot=str(r["kinase_uniprot"]),
                kinase_family=str(r["kinase_family"]),
                probability=float(r["probability"]),
                rank=int(r["rank"]),
                compartments=json.loads(str(r["compartments_json"])),
            )
            for r in pred_rows
        ]
        raw_topo = str(dict(row).get("site_topology", "unknown"))
        return PhosphoSiteRecord(
            site_id=str(row["site_id"]),
            substrate_gene=str(row["substrate_gene"]),
            substrate_uniprot=str(row["substrate_uniprot"]),
            residue=row["residue"],
            position=int(row["position"]),
            species=Species(str(row["species"])),
            etd_at_10=float(row["etd_at_10"]),
            background_median_prob=float(row["background_median_prob"]),
            plddt=float(row["plddt"]) if row["plddt"] is not None else None,
            compartments=json.loads(str(row["compartments_json"])),
            site_topology=normalize_site_topology(raw_topo),
            pathway=str(row["pathway"]),
            source=str(row["source"]),
            candidates=cands,
        )

    def list_sites(self, species: Species | None = None) -> list[PhosphoSiteRecord]:
        with self._connect() as conn:
            if species is not None:
                rows = conn.execute(
                    "SELECT site_id FROM sites WHERE species = ? ORDER BY etd_at_10 DESC, site_id ASC",
                    (species.value,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT site_id FROM sites ORDER BY etd_at_10 DESC, site_id ASC"
                ).fetchall()
        out: list[PhosphoSiteRecord] = []
        for r in rows:
            rec = self.get_site(str(r["site_id"]))
            if rec is not None:
                out.append(rec)
        return out

    def summary(self) -> StoreSummary:
        sites = self.list_sites()
        species_counts: dict[str, int] = defaultdict(int)
        tier_counts: dict[str, int] = defaultdict(int)
        n_preds = 0
        for s in sites:
            species_counts[s.species.value] += 1
            tier_counts[classify_trust_tier(s.etd_at_10, s.species).value] += 1
            n_preds += len(s.candidates)
        return StoreSummary(
            db_path=str(self.db_path),
            n_sites=len(sites),
            n_predictions=n_preds,
            species_counts=dict(species_counts),
            trust_tier_counts=dict(tier_counts),
        )