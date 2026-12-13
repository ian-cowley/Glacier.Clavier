# Tutorial 01: Getting Started with Glacier.Clavier

Build a fast `.NET 10` System-1 decision policy using `Glacier.Clavier` to classify actions (`Choice`), verify assertions (`Noul`), score continuous metrics (`Score`), and gate uncertain calls with split conformal prediction.

## What You Build

You create a `ClavierSession`, run single-pass inference across all three heads, apply online supervised updates, calibrate a split conformal threshold, and save/reload a `.clvr` checkpoint.

## Step 1: Create the Project

```powershell
dotnet new console -n ClavierQuickstart
cd ClavierQuickstart
dotnet add package Glacier.Clavier
```

## Step 2: Run Choice, Noul, Score, and Conformal Gating

Replace `Program.cs` with the following example:

```csharp
using Glacier.Clavier.Engine;
using Glacier.Clavier.Model;

using var session = new ClavierSession(embeddingDim: 768, hiddenDim: 256, numActions: 4);

string[] actions = ["ALLOW", "THROTTLE", "ESCALATE", "BLOCK"];
string state = "Repeated failed logins from unverified ASN within 10 seconds.";

// 1. Evaluate all three 8-byte decision heads
ClavierDecision decision = session.Decide(state.AsSpan(), actions);
ClavierNoul alert = session.Verify(state.AsSpan(), "Credential stuffing risk".AsSpan(), threshold: 0.5f);
ClavierScore severity = session.Score(state.AsSpan(), "Risk severity".AsSpan(), min: 0f, max: 100f);

Console.WriteLine($"Choice={actions[decision.ActionId]} ({decision.Confidence:P1}), Alert={alert.IsAffirmative} ({alert.Probability:P1}), Score={severity.Value:F1}");

// 2. Apply online supervised training and save a binary checkpoint
session.TrainDecision(state.AsSpan(), targetActionIndex: 3, actions, learningRate: 0.05f);
session.TrainVerify(state.AsSpan(), "Credential stuffing risk".AsSpan(), targetAffirmative: true);
session.TrainScore(state.AsSpan(), "Risk severity".AsSpan(), targetValue: 90f, min: 0f, max: 100f);

using (var fs = File.Create("policy.clvr"))
{
    session.SaveCheckpoint(fs);
}

// 3. Calibrate split conformal gating (95% target marginal coverage)
float[] calibrationScores = [0.02f, 0.05f, 0.08f, 0.11f, 0.14f, 0.04f, 0.09f, 0.07f, 0.12f, 0.06f,
                             0.03f, 0.10f, 0.05f, 0.08f, 0.13f, 0.04f, 0.06f, 0.11f, 0.09f, 0.07f];
session.CalibrateConformal(calibrationScores, alpha: 0.05f);

ClavierPredictionSet predSet = session.DecideConformalSet(state.AsSpan(), alpha: 0.05f, actions);
Console.WriteLine(predSet.IsSystem1Eligible
    ? $"System-1 singleton: {predSet.BestActionName}"
    : $"Escalate ({predSet.EscalationReason}): {predSet.Count} candidates");
```

## Step 3: Run the Program and Sample Demo

```powershell
dotnet run -c Release
```

To run the full tactical simulation and 3,000-inference benchmark demo:

```powershell
dotnet run --project samples/Glacier.Clavier.Demo/Glacier.Clavier.Demo.csproj -c Release
```

## Next Steps

- Read the [User Manual](../manual.md) for custom `ClavierStateEncoder` embeddings, batch overloads, and `ClavierCalibration` diagnostics (Brier score, cross-entropy, ECE).
- Review [Architecture](../architecture.md) for 8-byte blittable return structs, reader-writer batch locking, and 4-way FMA SIMD kernels.
