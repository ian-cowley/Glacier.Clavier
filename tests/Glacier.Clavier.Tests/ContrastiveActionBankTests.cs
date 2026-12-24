using System;
using System.IO;
using System.Threading.Tasks;
using Glacier.Clavier.Engine;
using Glacier.Clavier.Model;
using Xunit;

namespace Glacier.Clavier.Tests;

public sealed class ContrastiveActionBankTests
{
    [Fact]
    public void RouteAndRankTopK_DistinctOrthogonalActions_RouteConfidently()
    {
        using var bank = new ContrastiveActionBank(inputDim: 32, projDim: 16, logitScale: 12.0f, seed: 7);

        float[] a0 = OneHot(32, 0);
        float[] a1 = OneHot(32, 8);
        float[] a2 = OneHot(32, 16);
        bank.RegisterAction("READ_FILE", a0);
        bank.RegisterAction("RUN_TESTS", a1);
        bank.RegisterAction("GIT_DIFF", a2);

        ContrastiveDecision d = bank.Route(a1, minMargin: 0.05f, minConfidence: 0.5f);
        Assert.Equal(1, d.SelectedIndex);
        Assert.Equal("RUN_TESTS", bank.GetActionId(d.SelectedIndex));
        Assert.True(d.Confidence > 0.9f);
        Assert.False(d.ShouldEscalate);
        Assert.Equal(ContrastiveDecisionFlags.None, d.Flags);

        Span<ContrastiveRankedAction> top = stackalloc ContrastiveRankedAction[2];
        int written = bank.RankTopK(a1, top);
        Assert.Equal(2, written);
        Assert.Equal(1, top[0].ActionIndex);
        Assert.True(top[0].CosineSimilarity > top[1].CosineSimilarity);
    }

    [Fact]
    public void Route_AmbiguousState_TriggersEscalation()
    {
        using var bank = new ContrastiveActionBank(inputDim: 16, projDim: 16, logitScale: 10.0f, seed: 3);
        bank.RegisterAction("A", OneHot(16, 0));
        bank.RegisterAction("B", OneHot(16, 1));

        float[] equal = new float[16];
        equal[0] = 0.7071f;
        equal[1] = 0.7071f;

        ContrastiveDecision d = bank.Route(equal, minMargin: 0.15f, minConfidence: 0.8f);
        Assert.True(d.ShouldEscalate);
        Assert.NotEqual(ContrastiveDecisionFlags.None, d.Flags);
    }

    [Fact]
    public void TrainContrastive_LiftsTargetProbabilityAndVerifyTransitionSeparatesPairs()
    {
        using var bank = new ContrastiveActionBank(inputDim: 24, projDim: 12, logitScale: 10.0f, seed: 11);
        bank.RegisterAction("SEARCH", OneHot(24, 0));
        bank.RegisterAction("EDIT", OneHot(24, 6));
        bank.RegisterAction("DELETE", OneHot(24, 12));

        float[] state = new float[24];
        state[3] = 1.0f; // Initially unrelated to EDIT

        float beforeProb = bank.VerifyTransition(state, "EDIT").Confidence;
        float firstLoss = bank.TrainContrastive(state, positiveActionIndex: 1, learningRate: 0.25f);
        float lastLoss = firstLoss;
        for (int i = 0; i < 15; i++)
        {
            lastLoss = bank.TrainContrastive(state, positiveActionIndex: 1, learningRate: 0.25f);
        }

        Assert.True(lastLoss < firstLoss);
        ContrastiveDecision after = bank.Route(state);
        Assert.Equal(1, after.SelectedIndex);
        Assert.True(bank.VerifyTransition(state, "EDIT").Confidence > beforeProb);
        Assert.True(bank.VerifyTransition(state, "EDIT").IsValid);
    }

    [Fact]
    public void Checkpoint_RoundTripPreservesScores_AndRejectsCorruptHeader()
    {
        using var original = new ContrastiveActionBank(inputDim: 16, projDim: 8, logitScale: 8.0f, seed: 9);
        original.RegisterAction("OPEN", "open file in editor");
        original.RegisterAction("SAVE", "write buffer to disk");

        using var ms = new MemoryStream();
        original.SaveCheckpoint(ms);
        ms.Position = 0;

        using var loaded = ContrastiveActionBank.LoadCheckpoint(ms);
        Assert.Equal(2, loaded.ActionCount);

        ContrastiveDecision d1 = original.Route("open file now");
        ContrastiveDecision d2 = loaded.Route("open file now");
        Assert.Equal(d1.SelectedIndex, d2.SelectedIndex);
        Assert.Equal(d1.TopCosineSimilarity, d2.TopCosineSimilarity, precision: 5);

        using var truncated = new MemoryStream([0x00, 0x01]);
        Assert.Throws<EndOfStreamException>(() => ContrastiveActionBank.LoadCheckpoint(truncated));

        using var bad = new MemoryStream([0x00, 0x01, 0x02, 0x03]);
        Assert.Throws<InvalidDataException>(() => ContrastiveActionBank.LoadCheckpoint(bad));

        using var badMagic = new MemoryStream();
        using (var bw = new BinaryWriter(badMagic, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            bw.Write(0xDEADBEEFu);
            bw.Write(1);
        }
        badMagic.Position = 0;
        Assert.Throws<InvalidDataException>(() => ContrastiveActionBank.LoadCheckpoint(badMagic));
    }

    [Fact]
    public async Task ConcurrentRouteAndRegister_NeverThrows()
    {
        using var bank = new ContrastiveActionBank(inputDim: 16, projDim: 8, seed: 5);
        bank.RegisterAction("init", OneHot(16, 0));

        Task writer = Task.Run(() =>
        {
            for (int i = 0; i < 40; i++)
                bank.RegisterAction($"act_{i}", OneHot(16, i % 16));
        });

        Task reader = Task.Run(() =>
        {
            float[] q = OneHot(16, 2);
            for (int i = 0; i < 200; i++)
                _ = bank.Route(q);
        });

        await Task.WhenAll(writer, reader);
        Assert.True(bank.ActionCount >= 40);
    }

    private static float[] OneHot(int dim, int idx)
    {
        var v = new float[dim];
        v[idx] = 1.0f;
        return v;
    }
}
