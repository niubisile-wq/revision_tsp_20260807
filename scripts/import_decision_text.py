from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import the exact Applied Sciences decision text for submission disclosure."
    )
    parser.add_argument("source", type=Path, help="Plain-text file containing the verbatim decision.")
    parser.add_argument("--project", type=Path, default=ROOT)
    args = parser.parse_args()
    source = args.source.resolve()
    project = args.project.resolve()
    if not source.exists():
        raise SystemExit(f"source file does not exist: {source}")
    text = source.read_text(encoding="utf-8-sig")
    normalized = text.replace("\r\n", "\n").strip()
    if "DECISION_TEXT_PLACEHOLDER" in normalized or normalized.startswith("Paste the complete"):
        raise SystemExit("decision text is still the placeholder template")
    if len(normalized) < 200:
        raise SystemExit("decision text is too short to be a complete verbatim decision")
    lowered = normalized.lower()
    missing = [term for term in ("applied sciences", "decision") if term not in lowered]
    if missing:
        raise SystemExit(f"decision text is missing expected terms: {', '.join(missing)}")
    manuscript = project / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    destination = manuscript / "applied_sciences_decision_verbatim.txt"
    destination.write_text(normalized + "\n", encoding="utf-8")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    metadata = {
        "source": str(source),
        "destination": str(destination),
        "sha256": digest,
        "characters": len(normalized),
    }
    with (manuscript / "applied_sciences_decision_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
