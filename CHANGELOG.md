# Changelog

All notable changes to `Glacier.Clavier` are documented here.

## Unreleased

- Added dual-encoder `ContrastiveActionBank` (`Glacier.Clavier.Engine`) and blittable structs (`ContrastiveDecision`, `ContrastiveVerification`, `ContrastiveRankedAction`, `ContrastiveDecisionFlags`) for precomputed System-1 cached action routing, zero-alloc `RankTopK`, `VerifyTransition`, online InfoNCE training (`TrainContrastive`), and bounds-validated `.clcb` binary checkpoint persistence.

## v1.3.0 (2026-12-21)

- Added ARM64 NEON (`AdvSimd`/`AdvSimd.Arm64`) SIMD hot paths in `SimdKernels` (`Dot`, `SumOfSquares`, `Multiply`) using 4-way unrolled `FusedMultiplyAdd` and `AddPairwiseScalar` reduction, with Apple M6 parity tests (`Arm64NeonParityTests.cs`).
- Aligned `Glacier.Gpu` (`2.0.0` -> `2.1.0`) package dependency.
- Apple M6 NEON benchmarks (`.NET 10.0.16`, `macOS 27.3.0`, `dim=4096 x 1024`): `simd_dot_4096` at `0.8831 ms` median (`9.499 GFLOPS`, `38.00 GB/s`) and `simd_sum_of_squares_4096` at `0.8692 ms` (`9.650 GFLOPS`, `19.30 GB/s`).

## v1.2.3

- Aligned `Glacier.Gpu` dependency to `2.0.0`.

## v1.2.2

- Aligned `Glacier.Gpu` dependency to `1.3.0`.

## v1.2.1

- Added 4-way FMA unrolled `SimdKernels.Dot` kernels for decision/verification/score forward passes.
- Consolidated batch inference under single reader-lock acquisitions (`DecideBatch`, `VerifyBatch`, `ScoreBatch`).
- Enforced atomic conformal quantile updates under write-lock safety.

## v1.1.0

- Added online supervised training (`TrainDecision`, `TrainVerify`, `TrainScore`) across all three heads.
- Added split conformal gating (`CalibrateConformal`, `DecideConformalSet`, `ClavierPredictionSetSummary`).
- Added `.clvr` binary checkpoint save/load persistence on `ClavierSession`.
