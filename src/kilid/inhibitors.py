from __future__ import annotations

import csv
import json
from pathlib import Path

from kilid.schema import InhibitorSpec
from kilid.store import normalize_symbol


def build_demo_inhibitor_library() -> list[InhibitorSpec]:
    """Curated kinase-inhibitor panel spanning MEK, ERK, CDK4/6, CDK2, mTOR, and p38/JNK."""
    return [
        InhibitorSpec(
            inhibitor_id="trametinib",
            name="Trametinib",
            mechanism_class="MEK1/2 allosteric inhibitor",
            concentration="0.5 uM",
            smiles="CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
            target_inhibition={"MAP2K1": 0.94, "MAP2K2": 0.92},
        ),
        InhibitorSpec(
            inhibitor_id="selumetinib",
            name="Selumetinib",
            mechanism_class="MEK1/2 allosteric inhibitor",
            concentration="1.0 uM",
            smiles="CN1C=NC2=C1C=C(C(=C2F)NC3=C(C=C(C=C3)Br)Cl)C(=O)NOCCO",
            target_inhibition={"MAP2K1": 0.86, "MAP2K2": 0.84},
        ),
        InhibitorSpec(
            inhibitor_id="ulixertinib",
            name="Ulixertinib",
            mechanism_class="ERK1/2 ATP-competitive inhibitor",
            concentration="0.5 uM",
            smiles="CC(C)NC(=O)C1=C(C=C(N1)C2=NC(=NC=C2Cl)NC3=CC(=CC=C3)Cl)C(CO)C4=CC=CC=C4",
            target_inhibition={"MAPK1": 0.92, "MAPK3": 0.90},
        ),
        InhibitorSpec(
            inhibitor_id="palbociclib",
            name="Palbociclib",
            mechanism_class="CDK4/6 selective inhibitor",
            concentration="0.5 uM",
            smiles="CC1=C(C(=O)N(C2=NC(=NC=C12)NC3=NC=C(C=C3)N4CCNCC4)C5CCCC5)C(=O)C",
            target_inhibition={"CDK4": 0.92, "CDK6": 0.90},
        ),
        InhibitorSpec(
            inhibitor_id="tagtociclib",
            name="PF-07104091 (Tagtociclib)",
            mechanism_class="CDK2 selective inhibitor",
            concentration="0.5 uM",
            smiles="CC(C)(C)C1=CC(=NN1)NC2=NC=C(C(=N2)NC3CCCC3)C#N",
            target_inhibition={"CDK2": 0.91, "CDK1": 0.28},
        ),
        InhibitorSpec(
            inhibitor_id="dinaciclib",
            name="Dinaciclib",
            mechanism_class="Pan-CDK1/2/5/9 inhibitor",
            concentration="0.1 uM",
            smiles="CCC1=C2N=C(N(C2=CC(=N1)N3CCCC3CCO)C)NC4=CC=[N+](C=C4)[O-]",
            target_inhibition={"CDK2": 0.94, "CDK1": 0.92, "CDK5": 0.88, "CDK4": 0.35},
        ),
        InhibitorSpec(
            inhibitor_id="everolimus",
            name="Everolimus",
            mechanism_class="mTORC1 allosteric inhibitor",
            concentration="0.1 uM",
            smiles="COC1CC(CCC1OCCO)CC(C)C2CC(=O)C(C=C(C(C(C(=O)C(C(C(=CC(C(=O)CC(OC(=O)C3CCCCN3C(=O)C(=O)C1(O2)O)C(C)CC4CCC(C(C4)OC)OCCO)C)C)O)OC)C)C)C)C",
            target_inhibition={"MTOR": 0.90},
        ),
        InhibitorSpec(
            inhibitor_id="losmapimod",
            name="Losmapimod",
            mechanism_class="p38 MAPK (MAPK14) inhibitor",
            concentration="1.0 uM",
            smiles="CC1=C(C=C(C=C1)C(=O)NC2CC2)C3=CC(=NC=C3)NC4=CC=C(C=C4)F",
            target_inhibition={"MAPK14": 0.88, "MAPK8": 0.25},
        ),
    ]


def load_inhibitor_library(path: Path) -> list[InhibitorSpec]:
    """Load custom kinase inhibitors from JSON or CSV (inhibitor_id,name,targets[,smiles,concentration])."""
    if not path.exists():
        raise FileNotFoundError(f"Inhibitor library not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: list[InhibitorSpec] = []
        for item in raw:
            spec = InhibitorSpec.model_validate(item)
            norm_t = {normalize_symbol(k): float(v) for k, v in spec.target_inhibition.items()}
            out.append(spec.model_copy(update={"target_inhibition": norm_t}))
        return out

    if suffix == ".csv":
        out = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                name = (row.get("name") or "").strip()
                if not name:
                    continue
                iid = (row.get("inhibitor_id") or name.lower().replace(" ", "_")).strip()
                targets: dict[str, float] = {}
                raw_targets = (row.get("targets") or row.get("target_inhibition") or "").strip()
                for entry in raw_targets.split(";"):
                    if not entry.strip():
                        continue
                    if ":" in entry:
                        k, v = entry.split(":", 1)
                        targets[normalize_symbol(k)] = max(0.0, min(1.0, float(v)))
                    else:
                        targets[normalize_symbol(entry)] = 0.90
                out.append(
                    InhibitorSpec(
                        inhibitor_id=iid or f"inh_{idx + 1}",
                        name=name,
                        mechanism_class=(row.get("mechanism_class") or "custom_inhibitor").strip(),
                        concentration=(row.get("concentration") or "0.5 uM").strip(),
                        smiles=(row.get("smiles") or "").strip() or None,
                        target_inhibition=targets,
                    )
                )
        return out

    raise ValueError(f"Unsupported inhibitor library format: {suffix} (expected .csv or .json)")


def resolve_inhibitors(
    names_or_ids: list[str],
    library: list[InhibitorSpec] | None = None,
) -> list[InhibitorSpec]:
    """Resolve inhibitor names/IDs against a library."""
    active = library if library is not None else build_demo_inhibitor_library()
    by_key: dict[str, InhibitorSpec] = {}
    for spec in active:
        by_key[spec.inhibitor_id.lower()] = spec
        by_key[spec.name.lower()] = spec

    resolved: list[InhibitorSpec] = []
    for raw in names_or_ids:
        key = raw.strip().lower()
        if key not in by_key:
            avail = ", ".join(s.inhibitor_id for s in active)
            raise ValueError(f"Unknown inhibitor {raw!r}. Available: {avail}")
        resolved.append(by_key[key])
    return resolved