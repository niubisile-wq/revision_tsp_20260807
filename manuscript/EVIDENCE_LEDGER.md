# Evidence ledger for the DSP manuscript

## One-sentence argument

In broadband direction-of-arrival estimation, we test whether geometry-conditioned covariance reconstruction can support variable-cardinality 3D localization across array layouts, using multi-geometry simulation and recording-held-out LOCATA evaluation, with claims bounded to one to three sources and the evaluated array, frequency, and reverberation regimes.

## Terminology ledger

| Canonical term | First-use definition | Notes |
|---|---|---|
| GCPR-DOA | geometry-conditioned physics-reconstruction direction-of-arrival estimator | Working method name. Keep stable unless renamed before submission. |
| CSM | cross-spectral matrix | Use CSM after first definition. |
| PSD reconstruction | positive-semidefinite covariance reconstruction | Refers to reconstructing observed CSMs from steering vectors, source powers, and noise. |
| LOCATA | LOCATA Challenge dataset | Use only after the verified downloaded dataset is available. |
| OSPA | optimal subpattern assignment distance | Primary localization metric. |
| SRP-PHAT | steered-response power with phase transform | Classical baseline. |
| NormMUSIC | normalized MUSIC pseudo-spectrum baseline | Classical baseline. |
| SBL | sparse Bayesian learning | Classical covariance-domain baseline. |
| stress scenario | locked synthetic perturbation condition | Used only for evaluation, not model tuning. |

## Claim-evidence map

| Claim | Required evidence | Current status |
|---|---|---|
| The method handles variable array geometries. | Five-seed synthetic evaluation on held-out spherical and other geometries. | Pending formal pipeline. |
| The method is stress-tested outside the nominal synthetic setting. | `results/formal/synthetic.csv` with locked nominal, low-snapshot, sensor-position perturbation, sensor-dropout, and coherent-source scenarios. | Pending formal pipeline. |
| The method handles variable source cardinality. | Source-count F1 and OSPA for K=1-3 in simulation and LOCATA. | Pending formal pipeline. |
| Geometry conditioning contributes beyond the network backbone. | Paired ablation: full vs no_geometry. | Pending formal pipeline. |
| PSD reconstruction contributes beyond supervised direction loss. | Paired ablation: full vs no_reconstruction. | Pending formal pipeline. |
| The method improves over classical baselines. | SRP-PHAT, MUSIC, NormMUSIC, and SBL under locked metrics, with oracle and estimated source-count modes separated. | Pending formal pipeline. |
| The method improves over learned baselines. | Pinned learned baselines or clearly documented adapter comparisons. | External repositories pinned; formal results pending. |
| The manuscript transparently discloses the Applied Sciences rejection. | Verbatim decision text and metadata hash. | Source text not yet available. |

## Missing inputs

1. Verified LOCATA dataset manifest.

2. Verbatim Applied Sciences decision text.

3. Five formal checkpoints with `evidence_state=formal_candidate`.

4. LOCATA evaluation summary.

5. Classical baseline summary.

6. Synthetic stress-test summary.

7. Paired ablation summary.

8. Final result tables and figures.
