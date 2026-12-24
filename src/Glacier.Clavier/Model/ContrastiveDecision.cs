namespace Glacier.Clavier.Model;

using System;

/// <summary>
/// Flags describing why a <see cref="ContrastiveDecision"/> triggered System-2 escalation.
/// </summary>
[Flags]
public enum ContrastiveDecisionFlags : byte
{
    None = 0,
    EmptyBank = 1 << 0,
    LowConfidence = 1 << 1,
    LowMargin = 1 << 2,
}

/// <summary>
/// Blittable discrete routing outcome returned by <see cref="Engine.ContrastiveActionBank"/>.
/// </summary>
public readonly struct ContrastiveDecision
{
    public readonly int SelectedIndex;
    public readonly float Confidence;
    public readonly float TopCosineSimilarity;
    public readonly float Margin;
    public readonly bool ShouldEscalate;
    public readonly ContrastiveDecisionFlags Flags;

    public ContrastiveDecision(
        int selectedIndex,
        float confidence,
        float topCosineSimilarity,
        float margin,
        bool shouldEscalate,
        ContrastiveDecisionFlags flags)
    {
        SelectedIndex = selectedIndex;
        Confidence = confidence;
        TopCosineSimilarity = topCosineSimilarity;
        Margin = margin;
        ShouldEscalate = shouldEscalate;
        Flags = flags;
    }
}

/// <summary>
/// Blittable binary verification outcome for a single <c>(state, action)</c> pair.
/// </summary>
public readonly struct ContrastiveVerification
{
    public readonly float CosineSimilarity;
    public readonly float Confidence;
    public readonly bool IsValid;

    public ContrastiveVerification(float cosineSimilarity, float confidence, bool isValid)
    {
        CosineSimilarity = cosineSimilarity;
        Confidence = confidence;
        IsValid = isValid;
    }
}

/// <summary>
/// Ranked candidate entry written into caller-owned spans by <see cref="Engine.ContrastiveActionBank.RankTopK"/>.
/// </summary>
public readonly struct ContrastiveRankedAction
{
    public readonly int ActionIndex;
    public readonly float CosineSimilarity;
    public readonly float Probability;

    public ContrastiveRankedAction(int actionIndex, float cosineSimilarity, float probability)
    {
        ActionIndex = actionIndex;
        CosineSimilarity = cosineSimilarity;
        Probability = probability;
    }
}
