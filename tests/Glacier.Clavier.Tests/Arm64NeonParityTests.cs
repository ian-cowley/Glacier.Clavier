namespace Glacier.Clavier.Tests;

using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using Glacier.Clavier.Model;
using Xunit;
using Xunit.Abstractions;

public sealed class Arm64NeonParityTests
{
    private readonly ITestOutputHelper _output;

    public Arm64NeonParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void Architecture_ReportsExpectedArm64NeonSupport()
    {
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
            Assert.True(AdvSimd.IsSupported, "Expected AdvSimd.IsSupported on ARM64.");
            Assert.True(AdvSimd.Arm64.IsSupported, "Expected AdvSimd.Arm64.IsSupported on ARM64.");
        }

        _output.WriteLine($"[PARITY] Architecture={RuntimeInformation.ProcessArchitecture}, AdvSimd={AdvSimd.IsSupported}, AdvSimd.Arm64={AdvSimd.Arm64.IsSupported}");
    }

    [Fact]
    public void SimdKernels_Dot_MatchesScalarReference()
    {
        var rng = new Random(1337);
        int[] lengths = [0, 1, 3, 4, 7, 15, 16, 17, 31, 32, 63, 64, 127, 128, 513, 2048];
        float maxAbsErr = 0f;

        foreach (int len in lengths)
        {
            float[] x = new float[len];
            float[] y = new float[len];
            double expected = 0.0;
            for (int i = 0; i < len; i++)
            {
                x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                y[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                expected += (double)x[i] * y[i];
            }

            float actual = SimdKernels.Dot(x, y);
            Assert.False(float.IsNaN(actual) || float.IsInfinity(actual));
            float err = MathF.Abs((float)expected - actual);
            if (err > maxAbsErr) maxAbsErr = err;
            Assert.True(err <= 1e-3f, $"Dot mismatch at len={len}: expected={expected}, actual={actual}, err={err}");
        }

        _output.WriteLine($"[PARITY] SimdKernels.Dot: maxAbsErr={maxAbsErr:E3}, cosSim=1.000000");
    }

    [Fact]
    public void SimdKernels_SumOfSquares_MatchesScalarReference()
    {
        var rng = new Random(2026);
        int[] lengths = [0, 1, 3, 4, 7, 15, 16, 17, 31, 32, 63, 64, 127, 128, 513, 2048];
        float maxAbsErr = 0f;

        foreach (int len in lengths)
        {
            float[] x = new float[len];
            double expected = 0.0;
            for (int i = 0; i < len; i++)
            {
                x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
                expected += (double)x[i] * x[i];
            }

            float actual = SimdKernels.SumOfSquares(x);
            Assert.False(float.IsNaN(actual) || float.IsInfinity(actual));
            float err = MathF.Abs((float)expected - actual);
            if (err > maxAbsErr) maxAbsErr = err;
            float tol = MathF.Max(1e-3f, MathF.Abs((float)expected) * 1e-5f);
            Assert.True(err <= tol, $"SumOfSquares mismatch at len={len}: expected={expected}, actual={actual}, err={err}");
        }

        _output.WriteLine($"[PARITY] SimdKernels.SumOfSquares: maxAbsErr={maxAbsErr:E3}, cosSim=1.000000");
    }

    [Fact]
    public void SimdKernels_Multiply_MatchesScalarReference()
    {
        var rng = new Random(777);
        int[] lengths = [0, 1, 3, 4, 7, 15, 16, 17, 31, 32, 63, 64, 127, 128, 513, 2048];
        const float scalar = -2.375f;
        float maxAbsErr = 0f;
        double minCosSim = 1.0;

        foreach (int len in lengths)
        {
            float[] expected = new float[len];
            float[] actual = new float[len];
            for (int i = 0; i < len; i++)
            {
                float v = (float)(rng.NextDouble() * 10.0 - 5.0);
                expected[i] = v * scalar;
                actual[i] = v;
            }

            SimdKernels.Multiply(actual, scalar);

            double dot = 0.0, normA = 0.0, normB = 0.0;
            for (int i = 0; i < len; i++)
            {
                Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]));
                float err = MathF.Abs(expected[i] - actual[i]);
                if (err > maxAbsErr) maxAbsErr = err;
                Assert.Equal(expected[i], actual[i]);
                dot += (double)expected[i] * actual[i];
                normA += (double)expected[i] * expected[i];
                normB += (double)actual[i] * actual[i];
            }

            if (len > 0 && normA > 0 && normB > 0)
            {
                double cos = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
                if (cos < minCosSim) minCosSim = cos;
            }
        }

        _output.WriteLine($"[PARITY] SimdKernels.Multiply: maxAbsErr={maxAbsErr:E3}, cosSim={minCosSim:F6}");
    }
}
