from __future__ import annotations

import csv
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "references" / "sensors_oa_comparison_pdfs_20260811"
PDF_DIR = OUT_DIR / "pdfs"

PAPERS = [
    ("23", "10", "4919", "Direction-of-Arrival Estimation Method Based on Neural Network with Temporal Structure for Underwater Acoustic Vector Sensor Array", "core neural/acoustic DOA"),
    ("14", "3", "4384", "Design of Small MEMS Microphone Array Systems for Direction Finding of Outdoors Moving Vehicles", "MEMS microphone array DOA"),
    ("24", "1", "68", "A Survey of Sound Source Localization and Detection Methods and Their Applications", "field survey/background"),
    ("24", "10", "2971", "Improving the Accuracy of Direction of Arrival Estimation with Multiple Signal Inputs Using Deep Learning", "DOA accuracy improvement"),
    ("24", "7", "2344", "A Reduced Complexity Acoustic-Based 3D DoA Estimation with Zero Cyclic Sum", "3D acoustic DOA"),
    ("14", "2", "1918", "SoundCompass: A Distributed MEMS Microphone Array-Based Sensor for Sound Source Localization", "distributed MEMS SSL"),
    ("12", "10", "13781", "Source Localization with Acoustic Sensor Arrays Using Generative Model Based Fitting with Sparse Constraints", "acoustic sensor array localization"),
    ("25", "8", "2358", "On the Error Metrics Used for Direction of Arrival Estimation", "DOA evaluation metrics"),
    ("23", "3", "1077", "An Acoustic Localization Sensor Based on MEMS Microphone Array for Partial Discharge", "MEMS acoustic localization"),
    ("21", "23", "8031", "Sound Source Localization Using a Convolutional Neural Network and Regression Model", "learning-based SSL"),
    ("25", "2", "362", "Virtualized Microphone Array for Moving Sources Mapping", "moving-source microphone mapping"),
    ("25", "7", "2078", "Diffusion-Based Sound Source Localization Using a Distributed Network of Microphone Arrays", "distributed SSL"),
    ("21", "5", "1591", "A Robust Steered Response Power Localization Method for Wireless Acoustic Sensor Networks in an Outdoor Environment", "SRP localization baseline"),
    ("24", "22", "7390", "Enhancing Direction-of-Arrival Estimation with Multi-Task Learning", "multi-task DOA learning"),
    ("24", "9", "2701", "Research on a Sound Source Localization Method for UAV Detection Based on Improved Empirical Mode Decomposition", "UAV acoustic localization"),
    ("25", "6", "1928", "Performance Enhancement of Drone Acoustic Source Localization Through Distributed Microphone Arrays", "drone distributed microphone SSL"),
    ("23", "15", "6984", "Direction of Arrival Estimation of Coherent Wideband Sources Using Nested Array", "coherent wideband DOA"),
    ("24", "14", "4696", "Features for Evaluating Source Localization Effectiveness in Sound Maps from Acoustic Cameras", "SSL evaluation features"),
    ("17", "2", "230", "Wideband Direction of Arrival Estimation in the Presence of Unknown Mutual Coupling", "wideband DOA robustness"),
    ("22", "11", "4021", "Acoustic Estimation of the Direction of Arrival of an Unmanned Aerial Vehicle Based on Frequency Tracking in the Time-Frequency Plane", "UAV acoustic DOA"),
]


def doi(volume: str, issue: str, article: str) -> str:
    article_width = 5 if int(volume) < 16 else 4
    return f"10.3390/s{int(volume):02d}{int(issue):02d}{int(article):0{article_width}d}"


def mdpi_article_url(volume: str, issue: str, article: str) -> str:
    return f"https://www.mdpi.com/1424-8220/{volume}/{issue}/{article}"


def pdf_url(volume: str, article: str) -> str:
    return f"https://mdpi-res.com/d_attachment/sensors/sensors-{volume}-{int(article):05d}/article_deploy/sensors-{volume}-{int(article):05d}.pdf"


def safe_name(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return re.sub(r"_+", "_", text)[:90]


def download(url: str, dest: Path) -> None:
    req = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 reference-comparison-audit",
            "Accept": "application/pdf,*/*",
        },
    )
    with urlopen(req, timeout=120) as response:
        dest.write_bytes(response.read())


def page_count(path: Path) -> int | None:
    try:
        proc = subprocess.run(
            ["pdfinfo", str(path)],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"^Pages:\s+(\d+)", proc.stdout, flags=re.MULTILINE)
    return int(match.group(1)) if match else None


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, (volume, issue, article, title, note) in enumerate(PAPERS, start=1):
        item_doi = doi(volume, issue, article)
        item_pdf_url = pdf_url(volume, article)
        filename = f"{idx:02d}_s{volume}_{int(article):05d}_{safe_name(title)}.pdf"
        dest = PDF_DIR / filename
        status = "open_access_downloaded"
        error = ""
        try:
            if not dest.exists() or dest.stat().st_size < 1024:
                last_error: Exception | None = None
                for attempt in range(3):
                    try:
                        download(item_pdf_url, dest)
                        last_error = None
                        break
                    except (HTTPError, URLError, TimeoutError, OSError) as exc:
                        last_error = exc
                        time.sleep(1.5 + attempt)
                if last_error is not None:
                    raise last_error
                time.sleep(0.8)
            header = dest.read_bytes()[:4]
            if header != b"%PDF":
                status = "failed_validation"
                error = f"not a PDF header: {header!r}"
            elif dest.stat().st_size < 100_000:
                status = "failed_validation"
                error = f"unexpected small PDF: {dest.stat().st_size}"
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            status = "download_failed"
            error = str(exc)

        pages = page_count(dest) if dest.exists() and status == "open_access_downloaded" else None
        rows.append(
            {
                "index": idx,
                "title": title,
                "journal": "Sensors",
                "year": "20" + volume if int(volume) < 30 else "",
                "volume": volume,
                "issue": issue,
                "article_number": article,
                "doi": item_doi,
                "article_url": mdpi_article_url(volume, issue, article),
                "pdf_url": item_pdf_url,
                "local_pdf": str(dest),
                "pages": pages,
                "bytes": dest.stat().st_size if dest.exists() else 0,
                "status": status,
                "relevance_note": note,
                "error": error,
            }
        )

    expected_pdfs = {Path(row["local_pdf"]).name for row in rows}
    for old_pdf in PDF_DIR.glob("*.pdf"):
        if old_pdf.name not in expected_pdfs:
            old_pdf.unlink()

    with (OUT_DIR / "sensors_oa_pdf_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    (OUT_DIR / "sensors_oa_pdf_manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Sensors open-access PDF reference set",
        "",
        "Scope: MDPI Sensors papers visible as full-text PDF, selected for DOA estimation, microphone arrays, acoustic/sound source localization, UAV acoustic localization, and DOA evaluation metrics.",
        "",
        "| # | Status | Year | Title | DOI | Pages | Relevance |",
        "|---:|---|---:|---|---|---:|---|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row['index']} | {row['status']} | {row['year']} | [{row['title']}]({row['article_url']}) | [{row['doi']}](https://doi.org/{row['doi']}) | {row['pages'] or ''} | {row['relevance_note']} |"
        )
    (OUT_DIR / "sensors_oa_pdf_manifest.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    ok = sum(1 for row in rows if row["status"] == "open_access_downloaded")
    print(f"downloaded_and_validated={ok}/{len(rows)}")
    print(OUT_DIR)


if __name__ == "__main__":
    main()
