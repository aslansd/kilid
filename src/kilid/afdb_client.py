from __future__ import annotations

import json
from pathlib import Path
from typing import Any

AFDB_PREDICTION_API = "https://alphafold.ebi.ac.uk/api/prediction"


def fetch_afdb_metadata(
    uniprot_id: str,
    cache_dir: Path,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Fetch and cache AlphaFold DB entry metadata (versions, pLDDT/PAE URLs) by UniProt ID."""
    acc = uniprot_id.strip().upper()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_path = cache_dir / f"afdb_{acc}.json"
    if cached_path.exists():
        return json.loads(cached_path.read_text(encoding="utf-8"))

    try:
        import httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required to query EMBL-EBI AlphaFold DB. Install with: uv sync --extra api"
        ) from exc

    resp = httpx.get(f"{AFDB_PREDICTION_API}/{acc}", timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()
    entry = payload[0] if isinstance(payload, list) and payload else payload
    if not isinstance(entry, dict):
        raise ValueError(f"Unexpected AlphaFold DB response for {acc}")

    record = {
        "uniprot_accession": acc,
        "entry_id": entry.get("entryId", ""),
        "gene": entry.get("gene", ""),
        "organism": entry.get("organismScientificName", ""),
        "latest_version": entry.get("latestVersion"),
        "cif_url": entry.get("cifUrl", ""),
        "plddt_doc_url": entry.get("plddtDocUrl", ""),
        "pae_doc_url": entry.get("paeDocUrl", ""),
    }
    cached_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record