![Glacier.Clavier Banner](assets/banner.jpg)

# Glacier.Clavier

[![NuGet CI](https://github.com/ian-cowley/Glacier.Clavier/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Clavier/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Clavier.svg)](https://www.nuget.org/packages/Glacier.Clavier/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Clavier` is a fast System-1 decision and policy engine for `.NET 10+`. When an application or agent needs instant discrete action selection (`Choice`), binary hypothesis checks (`Noul`), or bounded scalar scoring (`Score`) without waiting on an autoregressive LLM, `ClavierSession` answers in a single non-autoregressive pass—and escalates uncertain cases automatically using split conformal prediction.

All three heads return 8-byte blittable structs (`ClavierDecision`, `ClavierNoul`, `ClavierScore`) to eliminate managed heap allocations on hot paths. `SimdKernels` dispatches 4-way unrolled FMA dot products via `System.Numerics.Tensors`, a single reader-writer lock handles concurrent batched reads (`DecideBatch`, `VerifyBatch`, `ScoreBatch`) alongside online supervised updates, and everything compiles cleanly under `<IsAotCompatible>true</IsAotCompatible>`.

![Glacier.Clavier Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Clavier
```

Run `Choice`, `Noul`, and `Score` inference, apply online supervised updates, and persist `.clvr` checkpoints:

```csharp
using Glacier.Clavier.Engine;
using Glacier.Clavier.Model;

using var session = new ClavierSession(embeddingDim: 768, hiddenDim: 256, numActions: 8);

string[] actions = ["ENGAGE_TARGET", "RELOAD_WEAPON", "TAKE_COVER", "SCAN_PERIMETER"];
string state = "Hostile unit spotted at 15m. Primary Ammo empty (0/30).";

// 1. Discrete action selection, binary verification, and continuous rating
ClavierDecision decision = session.Decide(state.AsSpan(), actions);
ClavierNoul alert = session.Verify(state.AsSpan(), "Immediate reload required".AsSpan(), threshold: 0.5f);
ClavierScore urgency = session.Score(state.AsSpan(), "Combat urgency".AsSpan(), min: 0.0f, max: 100.0f);

// 2. Online supervised updates & .clvr checkpoint persistence
session.TrainDecision(state.AsSpan(), targetActionIndex: 1, actions, learningRate: 0.05f);
session.TrainVerify(state.AsSpan(), "Immediate reload required".AsSpan(), targetAffirmative: true);
session.TrainScore(state.AsSpan(), "Combat urgency".AsSpan(), targetValue: 92.0f, min: 0.0f, max: 100.0f);

using var fs = File.Create("policy.clvr");
session.SaveCheckpoint(fs);
```

## Capabilities & Highlights

- **Three Calibrated Decision Heads (`Choice`, `Noul`, `Score`):** Jointly encode state and candidate action strings independent of candidate order, verify assertions in `[0, 1]`, and score metrics inside bounded `[min, max]` ranges.
- **Split Conformal System-1 / System-2 Gating (`DecideConformalSet`):** Calibrate holdout non-conformity quantiles (`CalibrateConformal`) for finite-sample marginal coverage $1 - \alpha$; act immediately on singletons or escalate `EmptyPredictionSet` / `AmbiguousPredictionSet` to a downstream LLM.
- **Calibration Diagnostics (`ClavierCalibration`):** Measure Brier score, label-smoothed categorical cross-entropy, and Expected Calibration Error (ECE) over `Span<float>`.
- **Pluggable Encoders & Single-Lock Batches:** Plug custom semantic embeddings (`Glacier.Inference` or ONNX) via `ClavierStateEncoder`, or dispatch `DecideBatch`, `VerifyBatch`, and `ScoreBatch` under one reader lock.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — First policy session, online training, and conformal escalation gate
- [User Manual](docs/manual.md) — `ClavierSession`, `ClavierStateEncoder`, conformal prediction sets, calibration helpers, and `.clvr` checkpoints
- [Architecture](docs/architecture.md) — 8-byte blittable structs, reader-writer concurrency, 4-way FMA kernels, and conformal math
- [Benchmarks](docs/benchmarks.md) — Choice/Noul/Score latencies, `DecideBatch(64)` throughput, and Radeon 890M unified memory metrics
- [Sample Demo](samples/Glacier.Clavier.Demo/Program.cs) · [Changelog](CHANGELOG.md)

## Part of the Glacier Ecosystem

`Glacier.Clavier` serves as the System-1 fast-path gate across the **[Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)**:

- [Glacier.Agent](https://github.com/ian-cowley/Glacier.Agent) — Routes routine tool choices before escalating to `AgentExecutionEngine`
- [Glacier.Cli](https://github.com/ian-cowley/Glacier.Cli) — `glacier agent --clavier-model` integration
- [Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference) — System-2 GGUF LLM fallback and custom embedding encoder source
- [Glacier.Game](https://github.com/ian-cowley/Glacier.Game) — Real-time NPC and tactical policy evaluation in pure C#

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · Developed with Antigravity (Google DeepMind) and Claude · [MIT License](LICENSE)

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
