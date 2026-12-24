namespace Glacier.Clavier.Engine;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading;
using Glacier.Clavier.Model;

/// <summary>
/// Dual-encoder System-1 contrastive action router and trajectory verifier inspired by
/// Stanford/NVIDIA Contrastive Language Models (CLM-8B).
/// Precomputes and caches L2-normalized projected action embeddings in a contiguous flat
/// <see cref="float"/> matrix so routing and verification reduce to SIMD dot products
/// (<see cref="SimdKernels.Dot"/>) with margin/confidence escalation gating.
/// </summary>
public sealed class ContrastiveActionBank : IDisposable
{
    private const uint MagicHeader = 0x42434C43; // "CLCB" LE
    private const int FormatVersion = 1;
    private const int MaxCheckpointDim = 16_384;
    private const int MaxCheckpointActions = 100_000;

    private readonly int _inputDim;
    private readonly int _projDim;
    private readonly float _logitScale;
    private readonly ReaderWriterLockSlim _rwLock = new(LockRecursionPolicy.NoRecursion);

    // Row-major projection matrices: [projDim, inputDim]
    private float[] _stateProj;
    private float[] _actionProj;

    // Action bank storage
    private readonly List<string> _actionIds = new();
    private readonly Dictionary<string, int> _actionIndex = new(StringComparer.Ordinal);
    private float[] _rawActionEmbeddings;    // [capacity, inputDim]
    private float[] _cachedActionVectors;    // [capacity, projDim], L2-normalized
    private int _actionCapacity;
    private bool _disposed;

    public int InputDim => _inputDim;
    public int ProjectionDim => _projDim;
    public float LogitScale => _logitScale;

    public int ActionCount
    {
        get
        {
            _rwLock.EnterReadLock();
            try { return _actionIds.Count; }
            finally { _rwLock.ExitReadLock(); }
        }
    }

    public ContrastiveActionBank(
        int inputDim,
        int projDim,
        float logitScale = 10.0f,
        int seed = 42,
        int initialActionCapacity = 32)
    {
        if (inputDim <= 0) throw new ArgumentOutOfRangeException(nameof(inputDim), "inputDim must be positive.");
        if (projDim <= 0) throw new ArgumentOutOfRangeException(nameof(projDim), "projDim must be positive.");
        if (!float.IsFinite(logitScale) || logitScale <= 0f)
            throw new ArgumentOutOfRangeException(nameof(logitScale), "logitScale must be finite and positive.");
        if (initialActionCapacity <= 0) initialActionCapacity = 16;

        _inputDim = inputDim;
        _projDim = projDim;
        _logitScale = logitScale;
        _actionCapacity = initialActionCapacity;

        _stateProj = new float[projDim * inputDim];
        _actionProj = new float[projDim * inputDim];
        _rawActionEmbeddings = new float[initialActionCapacity * inputDim];
        _cachedActionVectors = new float[initialActionCapacity * projDim];

        // Shared near-identity / orthogonalized random projection so aligned embeddings start well-aligned
        var rng = new Random(seed);
        float scale = 1.0f / MathF.Sqrt(inputDim);
        for (int i = 0; i < _stateProj.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
            _stateProj[i] = v;
            _actionProj[i] = v;
        }
    }

    /// <summary>
    /// Registers or updates an action in the precomputed normalized cache using a raw embedding vector.
    /// </summary>
    public int RegisterAction(string actionId, ReadOnlySpan<float> rawActionEmbedding)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(actionId);
        if (rawActionEmbedding.Length != _inputDim)
            throw new ArgumentException($"Expected embedding length {_inputDim}, got {rawActionEmbedding.Length}.", nameof(rawActionEmbedding));

        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterWriteLock();
        try
        {
            return RegisterActionUnlocked(actionId, rawActionEmbedding);
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    /// <summary>
    /// Registers or updates an action using deterministic text feature hashing.
    /// </summary>
    public int RegisterAction(string actionId, ReadOnlySpan<char> actionText)
    {
        float[] rented = ArrayPool<float>.Shared.Rent(_inputDim);
        try
        {
            Span<float> vec = rented.AsSpan(0, _inputDim);
            EncodeTextDeterministic(actionText, vec);
            return RegisterAction(actionId, vec);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    public string GetActionId(int index)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterReadLock();
        try
        {
            return _actionIds[index];
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public ContrastiveDecision Route(
        ReadOnlySpan<char> stateText,
        float minMargin = 0.05f,
        float minConfidence = 0.5f)
    {
        float[] rented = ArrayPool<float>.Shared.Rent(_inputDim);
        try
        {
            Span<float> vec = rented.AsSpan(0, _inputDim);
            EncodeTextDeterministic(stateText, vec);
            return Route(vec, minMargin, minConfidence);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Scores all cached actions against <paramref name="stateEmbedding"/> in a single pass
    /// and flags escalation if softmax confidence or top-1/top-2 cosine margin falls below threshold.
    /// </summary>
    public ContrastiveDecision Route(
        ReadOnlySpan<float> stateEmbedding,
        float minMargin = 0.05f,
        float minConfidence = 0.5f)
    {
        if (stateEmbedding.Length != _inputDim)
            throw new ArgumentException($"Expected state embedding length {_inputDim}, got {stateEmbedding.Length}.", nameof(stateEmbedding));

        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterReadLock();
        try
        {
            int count = _actionIds.Count;
            if (count == 0)
            {
                return new ContrastiveDecision(-1, 0f, 0f, 0f, shouldEscalate: true, ContrastiveDecisionFlags.EmptyBank);
            }

            float[] stateBuf = ArrayPool<float>.Shared.Rent(_projDim);
            float[] scoreBuf = ArrayPool<float>.Shared.Rent(count);
            try
            {
                Span<float> projState = stateBuf.AsSpan(0, _projDim);
                ProjectAndNormalize(_stateProj, stateEmbedding, projState);

                Span<float> cosines = scoreBuf.AsSpan(0, count);
                int bestIdx = 0;
                float bestCos = float.NegativeInfinity;
                float secondCos = float.NegativeInfinity;

                for (int i = 0; i < count; i++)
                {
                    ReadOnlySpan<float> cachedAct = _cachedActionVectors.AsSpan(i * _projDim, _projDim);
                    float cos = SimdKernels.Dot(projState, cachedAct);
                    cosines[i] = cos;
                    if (cos > bestCos)
                    {
                        secondCos = bestCos;
                        bestCos = cos;
                        bestIdx = i;
                    }
                    else if (cos > secondCos)
                    {
                        secondCos = cos;
                    }
                }

                float maxLogit = bestCos * _logitScale;
                float sumExp = 0f;
                for (int i = 0; i < count; i++)
                {
                    sumExp += MathF.Exp(cosines[i] * _logitScale - maxLogit);
                }
                float topProb = sumExp > 0f ? 1.0f / sumExp : 0f;
                float margin = count > 1 ? bestCos - secondCos : 1.0f;

                ContrastiveDecisionFlags flags = ContrastiveDecisionFlags.None;
                if (topProb < minConfidence) flags |= ContrastiveDecisionFlags.LowConfidence;
                if (count > 1 && margin < minMargin) flags |= ContrastiveDecisionFlags.LowMargin;

                return new ContrastiveDecision(bestIdx, topProb, bestCos, margin, flags != ContrastiveDecisionFlags.None, flags);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stateBuf);
                ArrayPool<float>.Shared.Return(scoreBuf);
            }
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Writes up to <paramref name="destination"/>.Length top-ranked actions sorted by descending cosine similarity.
    /// </summary>
    public int RankTopK(ReadOnlySpan<float> stateEmbedding, Span<ContrastiveRankedAction> destination)
    {
        if (stateEmbedding.Length != _inputDim)
            throw new ArgumentException($"Expected state embedding length {_inputDim}, got {stateEmbedding.Length}.", nameof(stateEmbedding));
        if (destination.IsEmpty) return 0;

        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterReadLock();
        try
        {
            int count = _actionIds.Count;
            if (count == 0) return 0;
            int k = Math.Min(count, destination.Length);

            float[] stateBuf = ArrayPool<float>.Shared.Rent(_projDim);
            float[] cosBuf = ArrayPool<float>.Shared.Rent(count);
            float[] probBuf = ArrayPool<float>.Shared.Rent(count);
            int[] idxBuf = ArrayPool<int>.Shared.Rent(count);
            try
            {
                Span<float> projState = stateBuf.AsSpan(0, _projDim);
                ProjectAndNormalize(_stateProj, stateEmbedding, projState);

                float maxCos = float.NegativeInfinity;
                for (int i = 0; i < count; i++)
                {
                    float cos = SimdKernels.Dot(projState, _cachedActionVectors.AsSpan(i * _projDim, _projDim));
                    cosBuf[i] = cos;
                    idxBuf[i] = i;
                    if (cos > maxCos) maxCos = cos;
                }

                float sumExp = 0f;
                for (int i = 0; i < count; i++)
                {
                    float e = MathF.Exp((cosBuf[i] - maxCos) * _logitScale);
                    probBuf[i] = e;
                    sumExp += e;
                }
                float invSum = sumExp > 0f ? 1.0f / sumExp : 0f;

                // Partial selection sort for top-K (zero heap alloc)
                for (int i = 0; i < k; i++)
                {
                    int bestPos = i;
                    float bestScore = cosBuf[idxBuf[i]];
                    for (int j = i + 1; j < count; j++)
                    {
                        float s = cosBuf[idxBuf[j]];
                        if (s > bestScore)
                        {
                            bestScore = s;
                            bestPos = j;
                        }
                    }
                    if (bestPos != i)
                    {
                        (idxBuf[i], idxBuf[bestPos]) = (idxBuf[bestPos], idxBuf[i]);
                    }
                    int actionIdx = idxBuf[i];
                    destination[i] = new ContrastiveRankedAction(actionIdx, cosBuf[actionIdx], probBuf[actionIdx] * invSum);
                }
                return k;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stateBuf);
                ArrayPool<float>.Shared.Return(cosBuf);
                ArrayPool<float>.Shared.Return(probBuf);
                ArrayPool<int>.Shared.Return(idxBuf);
            }
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Verifies alignment between a state embedding and a single registered action ID.
    /// </summary>
    public ContrastiveVerification VerifyTransition(
        ReadOnlySpan<float> stateEmbedding,
        string actionId,
        float threshold = 0.5f)
    {
        if (stateEmbedding.Length != _inputDim)
            throw new ArgumentException($"Expected state embedding length {_inputDim}, got {stateEmbedding.Length}.", nameof(stateEmbedding));
        ArgumentException.ThrowIfNullOrWhiteSpace(actionId);

        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterReadLock();
        try
        {
            if (!_actionIndex.TryGetValue(actionId, out int idx))
            {
                return new ContrastiveVerification(0f, 0f, isValid: false);
            }

            float[] stateBuf = ArrayPool<float>.Shared.Rent(_projDim);
            try
            {
                Span<float> projState = stateBuf.AsSpan(0, _projDim);
                ProjectAndNormalize(_stateProj, stateEmbedding, projState);
                float cos = SimdKernels.Dot(projState, _cachedActionVectors.AsSpan(idx * _projDim, _projDim));
                float conf = 1.0f / (1.0f + MathF.Exp(-cos * _logitScale));
                return new ContrastiveVerification(cos, conf, conf >= threshold);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stateBuf);
            }
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    /// <summary>
    /// Performs one online InfoNCE contrastive gradient step aligning <paramref name="stateEmbedding"/>
    /// toward <paramref name="positiveActionIndex"/> and pushing it away from all other cached actions.
    /// </summary>
    public float TrainContrastive(
        ReadOnlySpan<float> stateEmbedding,
        int positiveActionIndex,
        float learningRate = 0.05f)
    {
        if (stateEmbedding.Length != _inputDim)
            throw new ArgumentException($"Expected state embedding length {_inputDim}, got {stateEmbedding.Length}.", nameof(stateEmbedding));
        if (!float.IsFinite(learningRate) || learningRate <= 0f)
            throw new ArgumentOutOfRangeException(nameof(learningRate));

        ObjectDisposedException.ThrowIf(_disposed, this);
        _rwLock.EnterWriteLock();
        try
        {
            int count = _actionIds.Count;
            if (count == 0)
                throw new InvalidOperationException("Cannot train on an empty action bank.");
            if ((uint)positiveActionIndex >= (uint)count)
                throw new ArgumentOutOfRangeException(nameof(positiveActionIndex));

            float[] stateBuf = ArrayPool<float>.Shared.Rent(_projDim);
            float[] gradProjBuf = ArrayPool<float>.Shared.Rent(_projDim);
            float[] probBuf = ArrayPool<float>.Shared.Rent(count);
            try
            {
                Span<float> projState = stateBuf.AsSpan(0, _projDim);
                ProjectAndNormalize(_stateProj, stateEmbedding, projState);

                float maxLogit = float.NegativeInfinity;
                for (int i = 0; i < count; i++)
                {
                    float logit = SimdKernels.Dot(projState, _cachedActionVectors.AsSpan(i * _projDim, _projDim)) * _logitScale;
                    probBuf[i] = logit;
                    if (logit > maxLogit) maxLogit = logit;
                }

                float sumExp = 0f;
                for (int i = 0; i < count; i++)
                {
                    float e = MathF.Exp(probBuf[i] - maxLogit);
                    probBuf[i] = e;
                    sumExp += e;
                }
                float invSum = sumExp > 0f ? 1.0f / sumExp : 0f;
                for (int i = 0; i < count; i++) probBuf[i] *= invSum;

                float loss = -MathF.Log(Math.Max(1e-7f, probBuf[positiveActionIndex]));

                Span<float> gradProj = gradProjBuf.AsSpan(0, _projDim);
                gradProj.Clear();
                for (int i = 0; i < count; i++)
                {
                    float coef = (probBuf[i] - (i == positiveActionIndex ? 1.0f : 0.0f)) * _logitScale;
                    ReadOnlySpan<float> actVec = _cachedActionVectors.AsSpan(i * _projDim, _projDim);
                    for (int d = 0; d < _projDim; d++)
                    {
                        gradProj[d] += coef * actVec[d];
                    }
                }

                // Update state projection matrix rows: W -= lr * gradProj * stateEmbedding^T
                for (int d = 0; d < _projDim; d++)
                {
                    float g = learningRate * gradProj[d];
                    int rowOff = d * _inputDim;
                    for (int k = 0; k < _inputDim; k++)
                    {
                        _stateProj[rowOff + k] -= g * stateEmbedding[k];
                    }
                }

                return loss;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(stateBuf);
                ArrayPool<float>.Shared.Return(gradProjBuf);
                ArrayPool<float>.Shared.Return(probBuf);
            }
        }
        finally
        {
            _rwLock.ExitWriteLock();
        }
    }

    public void SaveCheckpoint(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ObjectDisposedException.ThrowIf(_disposed, this);

        _rwLock.EnterReadLock();
        try
        {
            using var bw = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
            bw.Write(MagicHeader);
            bw.Write(FormatVersion);
            bw.Write(_inputDim);
            bw.Write(_projDim);
            bw.Write(_logitScale);
            bw.Write(_actionIds.Count);

            for (int i = 0; i < _stateProj.Length; i++) bw.Write(_stateProj[i]);
            for (int i = 0; i < _actionProj.Length; i++) bw.Write(_actionProj[i]);

            for (int i = 0; i < _actionIds.Count; i++)
            {
                bw.Write(_actionIds[i]);
                int rawOff = i * _inputDim;
                for (int k = 0; k < _inputDim; k++) bw.Write(_rawActionEmbeddings[rawOff + k]);
            }
            bw.Flush();
        }
        finally
        {
            _rwLock.ExitReadLock();
        }
    }

    public static ContrastiveActionBank LoadCheckpoint(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        uint magic = br.ReadUInt32();
        if (magic != MagicHeader)
            throw new InvalidDataException($"Invalid CLCB checkpoint magic: 0x{magic:X8}.");

        int version = br.ReadInt32();
        if (version != FormatVersion)
            throw new InvalidDataException($"Unsupported CLCB checkpoint version: {version}.");

        int inputDim = br.ReadInt32();
        int projDim = br.ReadInt32();
        float logitScale = br.ReadSingle();
        int actionCount = br.ReadInt32();

        if (inputDim <= 0 || inputDim > MaxCheckpointDim)
            throw new InvalidDataException($"Invalid CLCB inputDim: {inputDim}.");
        if (projDim <= 0 || projDim > MaxCheckpointDim)
            throw new InvalidDataException($"Invalid CLCB projDim: {projDim}.");
        if (!float.IsFinite(logitScale) || logitScale <= 0f)
            throw new InvalidDataException($"Invalid CLCB logitScale: {logitScale}.");
        if (actionCount < 0 || actionCount > MaxCheckpointActions)
            throw new InvalidDataException($"Invalid CLCB actionCount: {actionCount}.");

        long matrixFloats = (long)projDim * inputDim;
        if (matrixFloats > 64_000_000L)
            throw new InvalidDataException($"CLCB projection matrix exceeds safe size limit: {matrixFloats} floats.");

        var bank = new ContrastiveActionBank(inputDim, projDim, logitScale, seed: 1, initialActionCapacity: Math.Max(16, actionCount));
        try
        {
            for (int i = 0; i < bank._stateProj.Length; i++) bank._stateProj[i] = br.ReadSingle();
            for (int i = 0; i < bank._actionProj.Length; i++) bank._actionProj[i] = br.ReadSingle();

            float[] rawBuf = new float[inputDim];
            for (int i = 0; i < actionCount; i++)
            {
                string id = br.ReadString();
                for (int k = 0; k < inputDim; k++) rawBuf[k] = br.ReadSingle();
                bank.RegisterActionUnlocked(id, rawBuf);
            }
            return bank;
        }
        catch
        {
            bank.Dispose();
            throw;
        }
    }

    private int RegisterActionUnlocked(string actionId, ReadOnlySpan<float> rawEmbedding)
    {
        if (_actionIndex.TryGetValue(actionId, out int existingIdx))
        {
            rawEmbedding.CopyTo(_rawActionEmbeddings.AsSpan(existingIdx * _inputDim, _inputDim));
            ProjectAndNormalize(_actionProj, rawEmbedding, _cachedActionVectors.AsSpan(existingIdx * _projDim, _projDim));
            return existingIdx;
        }

        int newIdx = _actionIds.Count;
        if (newIdx >= _actionCapacity)
        {
            int newCap = Math.Max(newIdx + 1, _actionCapacity * 2);
            Array.Resize(ref _rawActionEmbeddings, newCap * _inputDim);
            Array.Resize(ref _cachedActionVectors, newCap * _projDim);
            _actionCapacity = newCap;
        }

        _actionIds.Add(actionId);
        _actionIndex[actionId] = newIdx;
        rawEmbedding.CopyTo(_rawActionEmbeddings.AsSpan(newIdx * _inputDim, _inputDim));
        ProjectAndNormalize(_actionProj, rawEmbedding, _cachedActionVectors.AsSpan(newIdx * _projDim, _projDim));
        return newIdx;
    }

    private void ProjectAndNormalize(ReadOnlySpan<float> matrix, ReadOnlySpan<float> input, Span<float> output)
    {
        for (int d = 0; d < _projDim; d++)
        {
            output[d] = SimdKernels.Dot(matrix.Slice(d * _inputDim, _inputDim), input);
        }

        float normSq = SimdKernels.SumOfSquares(output);
        if (normSq > 1e-12f)
        {
            float invNorm = 1.0f / MathF.Sqrt(normSq);
            for (int d = 0; d < _projDim; d++)
            {
                output[d] *= invNorm;
            }
        }
    }

    private static void EncodeTextDeterministic(ReadOnlySpan<char> text, Span<float> target)
    {
        target.Clear();
        int dim = target.Length;
        if (dim == 0 || text.IsEmpty) return;

        int i = 0;
        while (i < text.Length)
        {
            while (i < text.Length && !char.IsLetterOrDigit(text[i])) i++;
            int start = i;
            while (i < text.Length && char.IsLetterOrDigit(text[i])) i++;
            if (i == start) continue;

            uint hash = 2166136261u;
            for (int p = start; p < i; p++)
            {
                hash ^= char.ToLowerInvariant(text[p]);
                hash *= 16777619u;
            }
            int bucket = (int)(hash % (uint)dim);
            float sign = ((hash >> 31) & 1u) == 0 ? 1.0f : -1.0f;
            target[bucket] += sign;
        }

        float normSq = SimdKernels.SumOfSquares(target);
        if (normSq > 1e-12f)
        {
            float inv = 1.0f / MathF.Sqrt(normSq);
            for (int d = 0; d < dim; d++) target[d] *= inv;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _rwLock.Dispose();
    }
}
