from __future__ import annotations

import csv
import json
from pathlib import Path

from kilid.schema import SiteTopology

# Verified 8/372 human kinases where EMBL-EBI AlphaFold Kinome emits older HGNC prev_symbols
# rather than current GRCh38 primary gene symbols (prev_symbol -> current HGNC symbol).
HUMAN_AFK_LEGACY_ALIASES: dict[str, str] = {
    "ADRBK1": "GRK2",
    "ADRBK2": "GRK3",
    "PAK7": "PAK5",
    "PRPF4B": "PRP4K",
    "ADCK3": "COQ8A",
    "ADCK4": "COQ8B",
    "GSG2": "HASPIN",
    "ICK": "CILK1",
}

# UniProtKB accession -> current GRCh38 primary symbol for the 8 legacy-named human AFK kinases.
HUMAN_UNIPROT_TO_PRIMARY: dict[str, str] = {
    "P25098": "GRK2",
    "P35626": "GRK3",
    "Q9P286": "PAK5",
    "Q13523": "PRP4K",
    "Q8NI60": "COQ8A",
    "Q96D53": "COQ8B",
    "Q8TF76": "HASPIN",
    "Q9UPZ9": "CILK1",
}

CANONICAL_TO_LEGACY_ALIASES: dict[str, tuple[str, ...]] = {
    canonical: (legacy,) for legacy, canonical in HUMAN_AFK_LEGACY_ALIASES.items()
}

# Human secretory-pathway / extracellular kinases capable of phosphorylating extracellular
# or secretory-lumen residues (e.g., FAM20C, PKDCC/VLK, FJX1, POMK).
EXTRACELLULAR_KINASES: frozenset[str] = frozenset(
    {
        "FAM20C",
        "PKDCC",
        "VLK",
        "FJX1",
        "POMK",
    }
)

EXTRACELLULAR_COMPARTMENT_TAGS: frozenset[str] = frozenset(
    {
        "extracellular",
        "secreted",
        "lumen",
        "er_lumen",
        "golgi_lumen",
        "secretory_pathway",
    }
)


def normalize_gene_key(symbol: str) -> str:
    return symbol.strip().upper()


def load_alias_map(path: Path) -> dict[str, str]:
    """Load custom alias or UniProt-accession -> gene_primary mapping from CSV, TSV, or JSON.

    Supports:
      - JSON dict: {"PKCa": "Prkca", "P25098": "GRK2"}
      - CSV/TSV with columns: (alias | kinase_name | kinase_accession | uniprot) and
        (canonical | gene_primary | primary_symbol | gene | target)
    """
    if not path.exists():
        raise FileNotFoundError(f"Alias map file not found: {path}")

    suffix = path.suffix.lower()
    mapping: dict[str, str] = {}

    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                nk = normalize_gene_key(str(k))
                nv = normalize_gene_key(str(v))
                if nk and nv:
                    mapping[nk] = nv
            return mapping
        if isinstance(raw, list):
            rows = raw
        else:
            raise ValueError("JSON alias map must be an object or list of row objects.")
    elif suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
    else:
        raise ValueError(f"Unsupported alias map format: {suffix} (use .csv, .tsv, or .json)")

    for row in rows:
        if not isinstance(row, dict):
            continue
        target = normalize_gene_key(
            str(
                row.get("canonical")
                or row.get("gene_primary")
                or row.get("primary_symbol")
                or row.get("gene")
                or row.get("target")
                or ""
            )
        )
        if not target:
            continue
        for src_col in ("alias", "prev_symbol", "kinase_name", "kinase_accession", "uniprot"):
            raw_src = str(row.get(src_col) or "").strip()
            if raw_src:
                mapping[normalize_gene_key(raw_src)] = target

    return mapping


def canonicalize_kinase_symbol(
    symbol: str,
    uniprot_accession: str = "",
    custom_aliases: dict[str, str] | None = None,
) -> str:
    """Resolve an AFK kinase symbol / UniProt accession to its current primary gene symbol."""
    norm_sym = normalize_gene_key(symbol)
    norm_acc = normalize_gene_key(uniprot_accession)

    if custom_aliases:
        norm_custom = {
            normalize_gene_key(k): normalize_gene_key(v) for k, v in custom_aliases.items()
        }
        if norm_acc and norm_acc in norm_custom:
            return norm_custom[norm_acc]
        if norm_sym and norm_sym in norm_custom:
            return norm_custom[norm_sym]

    if norm_acc and norm_acc in HUMAN_UNIPROT_TO_PRIMARY:
        return HUMAN_UNIPROT_TO_PRIMARY[norm_acc]
    if norm_sym in HUMAN_AFK_LEGACY_ALIASES:
        return HUMAN_AFK_LEGACY_ALIASES[norm_sym]
    return norm_sym


def lookup_expression_with_aliases(
    gene: str,
    expression: dict[str, float],
    detection_fraction: dict[str, float],
    uniprot_accession: str = "",
    custom_aliases: dict[str, str] | None = None,
) -> tuple[float, float, str | None]:
    """Bidirectionally resolve expression & detection fraction across primary and legacy symbols."""
    norm_gene = normalize_gene_key(gene)
    canonical = canonicalize_kinase_symbol(
        norm_gene, uniprot_accession=uniprot_accession, custom_aliases=custom_aliases
    )

    candidates: list[str] = []
    for key in (canonical, norm_gene):
        if key and key not in candidates:
            candidates.append(key)

    for legacy in CANONICAL_TO_LEGACY_ALIASES.get(canonical, ()):
        if legacy not in candidates:
            candidates.append(legacy)

    if custom_aliases:
        for alias_k, target_v in custom_aliases.items():
            nk = normalize_gene_key(alias_k)
            nv = normalize_gene_key(target_v)
            if nv == canonical and nk not in candidates:
                candidates.append(nk)

    for key in candidates:
        if key in expression:
            expr = float(expression[key])
            det = float(detection_fraction.get(key, 1.0 if expr > 0.0 else 0.0))
            return expr, det, key

    return 0.0, 0.0, None


def normalize_site_topology(raw: str | None) -> SiteTopology:
    """Normalize UniProtKB topological domain annotations into canonical SiteTopology literals."""
    if not raw:
        return "unknown"
    text = raw.strip().lower()
    if not text or text in ("unknown", "none", "na", "n/a"):
        return "unknown"
    if "extracellular" in text or "ectodomain" in text or "secreted" in text:
        return "extracellular"
    if "lumen" in text or "luminal" in text:
        return "lumenal"
    if "transmembrane" in text or "helical" in text or "intramembrane" in text:
        return "transmembrane"
    if "cytoplasm" in text or "cytosol" in text or "intracellular" in text:
        return "cytoplasmic"
    if "nuclear" in text or "nucleus" in text or "nucleoplasm" in text:
        return "nuclear"
    if "mitochondr" in text:
        return "mitochondrial"
    return "unknown"
