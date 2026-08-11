# Geometry-Conditioned Covariance Reconstruction for Variable-Cardinality Direction-of-Arrival Estimation

## Claim contract

The paper may make its central claim only if the locked submission gate passes:
geometry-conditioned covariance reconstruction must improve unseen-array transfer and
LOCATA multi-source localization across five training seeds. Simulation-only gains or
smoke outputs cannot support the claim.

## Abstract contract

1. Problem: learned DOA estimators are normally tied to one geometry and source count.
2. Method: sensor-pair encoding, set-valued 3D output, covariance reconstruction, and
   fixed-step inference refinement.
3. Evidence: multi-geometry simulation plus recording-held-out LOCATA evaluation.
4. Results: insert only locked five-seed effects and recording-bootstrap intervals.
5. Boundary: state array, frequency, source-count, reverberation, and domain limits.

No numerical placeholder may remain in a submitted abstract.

## 1. Introduction

- Define geometry transfer, variable cardinality, and simulation-to-measurement shift as
  separate failures.
- Contrast the method directly with DeepMUSIC, DA-MUSIC, SubspaceNet, SDOA-Net, SBL,
  MUSIC/NormMUSIC, and SRP-PHAT.
- State three contributions: permutation-invariant geometry conditioning, genuine PSD
  covariance reconstruction with nuisance powers, and recording-level measured evidence.
- Move the old training-distribution operating-regime result to a secondary contribution.

## 2. Signal model and method

- Define local Cartesian direction convention and the broadband steering law
  `a_m(u,f)=exp(-j 2 pi f p_m^T u / c)`.
- Specify pair features, masked permutation-invariant pooling, learned source queries,
  existence logits, normalized direction vectors, nonnegative source/noise powers, and
  Hungarian supervision.
- Define reconstruction, source-count, and geodesic losses with all weights from the
  locked configuration.
- Describe exactly three inference refinement steps and backtracking; report zero-step
  output separately.
- Prove sensor-permutation invariance from shared pair encoding and symmetric masked
  pooling. Do not claim geometry invariance beyond the evaluated distributions.

## 3. Experimental protocol

- Simulation: `M=4-32`, `K=1-3`, ULA/planar/spherical/random geometries, multi-frequency
  snapshots, low SNR, unseen-geometry tests, and locked stress tests for reduced
  snapshots, 5 mm sensor-position perturbation, 25% sensor dropout, and coherent
  sources.
- LOCATA: development-only training/validation by recording, evaluation-only final test,
  actual Tasks 1/3/4/5/6, synchronized VAD and optical ground truth.
- Baselines: current PCSC, DeepMUSIC/DA-MUSIC, SubspaceNet, SDOA-Net, SRP-PHAT,
  MUSIC/NormMUSIC, and SBL. Report classical baselines in separate oracle
  source-count and estimated source-count modes.
- Statistics: five training seeds, recording-level bootstrap, OSPA primary endpoint,
  source-count F1, p95 error, latency, and full source-level outputs.

## 4. Results

- Main table: unseen geometry, locked synthetic stress scenarios, and the locked
  LOCATA task/array strata, with paired intervals.
- Ablation: no geometry, no reconstruction, fixed `K=2`, zero refinement, three
  refinement steps, and close-source sampling.
- Failure analysis: speech inactivity, stress-test degradation, crossing sources,
  low SNR, wrong source count, and non-native sensor layouts.
- Efficiency: parameters, CPU/GPU batch-one latency including STFT/CPSM preprocessing,
  and refinement cost.

## 5. Discussion and conclusion

- Separate improvements caused by geometry conditioning, covariance reconstruction, and
  measurement fine-tuning.
- Report unresolved or adverse effects instead of selecting only favorable conditions.
- Limit deployment claims to the evaluated source counts, array sizes, frequencies, and
  LOCATA environment.

## Planned figures

1. Geometry-conditioned pair encoder, set decoder, PSD reconstruction, and refinement.
2. Unseen-geometry synthetic comparison with five-seed paired effects.
3. Synthetic stress-test table/plot for low snapshots, perturbation, dropout, and
   coherent sources.
4. LOCATA task results and recording-level uncertainty.
5. Reconstruction/geometry/cardinality/refinement ablations.
6. Error tails, source-count calibration, failure cases, and latency.
