# GCPR-DOA DSP Revision

This directory is a clean-room revision of the rejected Applied Sciences paper. The
original submission under `../00_最终投稿备份_20260804/` remains the immutable record;
no original manuscript, result, or checkpoint is overwritten here.

The current target journal is `Digital Signal Processing (DSP)`, as recorded in
`../00_转向DSP记录_20260808.md`. Some script and file names still contain `TSP`
because the experiment protocol was built to a stricter TSP-level evidence standard;
those names now denote the evidence pipeline, not the active submission target.

## Scientific change

The previous fixed `12 x 12` covariance CNN and two-angle head are replaced by a
geometry-conditioned, sensor-permutation-invariant set predictor. It accepts
cross-spectral matrices, physical sensor coordinates, frequencies, and sensor masks,
then predicts one to three 3D directions. Its physics term now reconstructs the
observed covariance,

`R_pred = A(u, P, f) diag(p) A(u, P, f)^H + sigma^2 I`,

rather than merely rewarding beam power at predicted directions. A three-step,
backtracked reconstruction refinement is available at inference.

Full training saves both `gcpr_seed_<seed>_pretrain.pt` and the LOCATA-fine-tuned
`gcpr_seed_<seed>.pt`. The spherical geometry is excluded from synthetic training and
locked as a holdout; evaluate the pretraining checkpoint on it before any measurement
fine-tuning claim.

## Evidence states

- `smoke`: code-path validation only; never cite its numbers.
- `formal_candidate`: full locked budget for one training seed.
- `formal`: all five seeds, LOCATA evaluation, external baselines, paired ablations,
  recording-level statistics, and submission audit complete.

The audit is fail-closed. Missing evidence leaves `ready_for_tsp_submission=false`
and `ready_for_writing=false`; the DSP manuscript should only use frozen formal
results.

## Environment

The active system Python currently contains CPU-only PyTorch. For full training, create
a dedicated environment and install the archived CUDA wheel:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements-base.txt
.\.venv\Scripts\python -m pip install --force-reinstall "..\dependencies\wheels\torch-2.8.0+cu128-cp312-cp312-win_amd64.whl"
.\.venv\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Do not start the five-seed run unless the final command reports CUDA availability.

## Validation

```powershell
py -3 -m pytest
py -3 scripts\train.py --config configs\smoke.yaml --output results\smoke --smoke --device cpu
py -3 scripts\evaluate.py --checkpoint results\smoke\gcpr_seed_20260807.pt --output results\smoke\evaluation --synthetic-batches 2
py -3 scripts\evaluate_baselines.py --config configs\smoke.yaml --output results\smoke\baselines --synthetic-batches 1 --azimuth-points 13 --elevation-points 7
```

## LOCATA

The final release is pinned to Zenodo record `3630471`. The downloader requires an
explicit ODC-By 1.0 license acknowledgement, verifies repository sizes and MD5 hashes,
supports resume, rejects unsafe ZIP paths, and checks free disk space.

```powershell
.\.venv\Scripts\python scripts\download_locata.py --output D:\datasets\LOCATA --part all --extract --accept-license
```

The complete archives and extraction require at least 52 GB free. Development
recordings are used for training/validation; evaluation recordings remain test-only.
The configured validation split consists of whole `recording3` recordings, never
random frames.

Set `data.locata_root` in `configs/tsp_protocol.yaml` after extraction.

## Full experiment

The safest entry point is the formal pipeline. It writes a temporary config with the
actual LOCATA path, rejects missing decision text, evaluates all five seeds, evaluates
ablations, aggregates paired statistics, and runs the fail-closed submission audit:

```powershell
.\.venv\Scripts\python scripts\run_formal_pipeline.py --locata-root D:\datasets\LOCATA --external-baselines-root D:\research_dependencies\gcpr_baselines --device cuda
```

The formal pipeline is resumable by default. Existing checkpoints, per-seed evaluation
CSV files, baseline summaries, ablation summaries, generated tables, and rendered PDFs
are reused. Add `--force` only when an output must be recomputed.

To leave a watcher running after the LOCATA download starts, use:

```powershell
.\.venv\Scripts\python scripts\run_formal_when_ready.py --locata-root D:\datasets\LOCATA --external-baselines-root D:\research_dependencies\gcpr_baselines --device cuda
```

The watcher does not launch training until the verified LOCATA manifest and imported
Applied Sciences decision text are both present.

If the Zenodo connection stalls, a separate download watchdog can restart the downloader
without deleting the partial archive:

```powershell
.\.venv\Scripts\python scripts\watch_locata_download.py --locata-root D:\datasets\LOCATA --poll-seconds 300 --stall-seconds 1800
```

To inspect the current state without launching training:

```powershell
.\.venv\Scripts\python scripts\formal_status.py --locata-root D:\datasets\LOCATA --decision-inbox "$HOME\Desktop\AppliedSciences_decision_paste_here.txt"
```

To persist a machine-readable status snapshot:

```powershell
.\.venv\Scripts\python scripts\refresh_status.py --locata-root D:\datasets\LOCATA --decision-inbox "$HOME\Desktop\AppliedSciences_decision_paste_here.txt"
```

This writes `results\current_status.json`, `results\current_status.md`, and appends
a compact trend row to `results\status_history.jsonl`.

The lower-level commands remain available for manual recovery:

```powershell
.\.venv\Scripts\python scripts\fetch_external_baselines.py --output D:\research_dependencies\gcpr_baselines
.\.venv\Scripts\python scripts\train.py --config configs\tsp_protocol.yaml --output results\checkpoints --device cuda
.\.venv\Scripts\python scripts\evaluate.py --checkpoint results\checkpoints\gcpr_seed_20260807.pt --locata-root D:\datasets\LOCATA --output results\evaluation --device cuda
.\.venv\Scripts\python scripts\evaluate_baselines.py --config configs\tsp_protocol.yaml --locata-root D:\datasets\LOCATA --output results\baselines --device cuda
```

Repeat evaluation for every seed and aggregate paired recording-level results before
claiming formal evidence. External repositories are checked out at pinned commits but
are not redistributed because no license files were found; adaptations must be kept
outside the submission archive and described precisely.

After evaluating the full model and every ablation into separate CSV files, create the
paired two-level bootstrap table with:

```powershell
.\.venv\Scripts\python scripts\aggregate_formal.py --input results\formal\full.csv --input results\formal\no_geometry.csv --input results\formal\no_reconstruction.csv --input results\formal\fixed_k2.csv --reference full --comparators no_geometry no_reconstruction fixed_k2
```

Generate manuscript result tables and render the final PDF only after placeholders have
been replaced with audited text:

```powershell
.\.venv\Scripts\python scripts\populate_manuscript_results.py --project .
.\.venv\Scripts\python scripts\render_manuscript.py --project .
```

If the experiments were launched with `--experiments-only`, finish the submission
package after importing the Applied Sciences decision text with:

```powershell
.\.venv\Scripts\python scripts\finalize_submission.py --project . --locata-root D:\datasets\LOCATA --external-baselines-root D:\research_dependencies\gcpr_baselines
```

To leave that finalization step waiting in the background, use:

```powershell
.\.venv\Scripts\python scripts\finalize_when_ready.py --project . --locata-root D:\datasets\LOCATA --external-baselines-root D:\research_dependencies\gcpr_baselines
```

The finalization watcher waits for `results\formal\experiments_complete.json`, an
audit-ready Applied Sciences decision text, and supporting submission documents with
no remaining placeholders, then runs table generation, PDF rendering, and the
fail-closed submission audit.

## Submission gate

The manual information still needed for this gate is tracked in
`manuscript/SUBMISSION_INPUTS_NEEDED.md`.

Place the exact Applied Sciences decision text at
`manuscript/applied_sciences_decision_verbatim.txt` by importing a UTF-8 plain-text
copy of the decision:

```powershell
.\.venv\Scripts\python scripts\import_decision_text.py D:\path\to\applied_sciences_decision.txt
```

Then replace supporting-document placeholders using only explicit author-provided
metadata:

```powershell
.\.venv\Scripts\python scripts\prepare_supporting_documents.py --project . --target-journal "Digital Signal Processing" --corresponding-author "Name <email@example.com>" --funding-statement "No external funding was received for this work." --conflict-statement "The authors declare no competing interests." --previous-decision-date "YYYY-MM-DD" --previous-manuscript-id "applsci-xxxxxx"
```

Then run:

```powershell
py -3 scripts\audit_submission.py --locata-root D:\datasets\LOCATA --external-baselines-root D:\research_dependencies\gcpr_baselines
```

DSP submission writing is prohibited while the experiment-delivery and frozen-results
gates are false. If unseen-geometry, LOCATA multi-source, or reconstruction-ablation
evidence fails scientifically, return to method development rather than weakening the
gate.
