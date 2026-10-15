"""Create a provenance inventory of Colab/Google Drive references.

This is deliberately a reference inventory, not a Drive lister: it never
claims that a remote path exists unless the notebook saved execution output
supports that claim. It does not mount Drive or execute notebooks.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "outputs" / "satellite_documentation"
DRIVE_RE = re.compile(r"(?:/content/drive[^\s'\"`),;]+|/content/drive|[A-Za-z]:[\\/][^\s'\"`),;]+)")


def clean(value: str) -> str:
    return value.rstrip(".,;:)]}")


def cells_text(cell):
    bits = [cell.get("source", "")]
    for output in cell.get("outputs", []):
        if output.get("output_type") == "stream":
            bits.append("".join(output.get("text", [])))
        elif output.get("output_type") == "error":
            bits.append(f"{output.get('ename')}: {output.get('evalue')}")
        elif output.get("output_type") in {"execute_result", "display_data"}:
            data = output.get("data", {})
            for key in ("text/plain", "text/html"):
                if key in data:
                    value = data[key]
                    bits.append("".join(value) if isinstance(value, list) else str(value))
    return "\n".join(bits)


def main():
    records = []
    for path in sorted(NOTEBOOKS.rglob("*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        refs = {}
        for index, cell in enumerate(nb.cells):
            text = cells_text(cell)
            for match in DRIVE_RE.findall(text):
                value = clean(match)
                if "/content/drive" not in value.lower():
                    continue
                rec = refs.setdefault(value, {"path": value, "source_cells": [], "output_cells": [], "execution_counts": []})
                if cell.get("source") and index not in rec["source_cells"]:
                    rec["source_cells"].append(index)
                if cell.get("outputs") and index not in rec["output_cells"]:
                    rec["output_cells"].append(index)
                if cell.get("execution_count") is not None and cell.get("execution_count") not in rec["execution_counts"]:
                    rec["execution_counts"].append(cell.get("execution_count"))
        if refs:
            records.append({
                "notebook": str(path.relative_to(ROOT)).replace("\\", "/"),
                "notebook_has_any_saved_execution_evidence": any(c.get("execution_count") is not None or c.get("outputs") for c in nb.cells),
                "drive_references": list(refs.values()),
            })
    payload = {
        "access_status": "No Google Drive API, mount, or remote filesystem access was used; this is a notebook-provenance inventory only.",
        "records": records,
        "interpretation": {
            "execution_supported": "A path with output_cells is supported by saved notebook output showing that cell ran or emitted output; this still does not prove current remote persistence.",
            "referenced_only": "A path with source_cells but no output_cells is only a code/markdown reference.",
            "recovery_required": "Remote artifacts must be recovered or mounted by the user before content-level verification, checksums, shapes, and exact checkpoint loading can be performed.",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "colab_drive_artifact_inventory.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'colab_drive_artifact_inventory.json'}")
    print(f"notebooks with Drive references: {len(records)}")


if __name__ == "__main__":
    main()
