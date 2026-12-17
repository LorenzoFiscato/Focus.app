using System.Numerics.Tensors;
using Focus.Core.Models;

namespace Focus.Core.Commands;

/// <summary>
/// Riconoscitore deterministico basato su similarità del coseno sugli embedding
/// rispetto ai centroidi di ciascuna classe (senza testa ML/ONNX).
/// </summary>
public sealed class EmbeddingCommandRecognizer
{
    private readonly Dictionary<CommandAction, float[]> _centroids;
    private readonly float _minSimilarity;

    /// <param name="centroids">Mappa azione -> vettore centroide (verrà normalizzato L2 se non lo è già).</param>
    /// <param name="minSimilarity">Soglia minima di cosine similarity (es. 0.55f - 0.75f); sotto ritorna non_capito.</param>
    public EmbeddingCommandRecognizer(
        IReadOnlyDictionary<CommandAction, float[]> centroids,
        float minSimilarity = 0.65f)
    {
        _minSimilarity = minSimilarity;
        _centroids = new Dictionary<CommandAction, float[]>();

        foreach (var (action, vec) in centroids)
        {
            if (action == CommandAction.non_capito || vec.Length == 0) continue;
            _centroids[action] = NormalizeL2(vec);
        }
    }

    /// <summary>Costruisce i centroidi a partire da esempi raggruppati per azione.</summary>
    public static Dictionary<CommandAction, float[]> BuildCentroids(
        IEnumerable<(CommandAction Action, float[] Embedding)> samples)
    {
        var sums = new Dictionary<CommandAction, double[]>();
        var counts = new Dictionary<CommandAction, int>();

        foreach (var (action, emb) in samples)
        {
            if (action == CommandAction.non_capito || emb.Length == 0) continue;

            var normEmb = NormalizeL2(emb);
            if (!sums.TryGetValue(action, out var acc))
            {
                acc = new double[normEmb.Length];
                sums[action] = acc;
                counts[action] = 0;
            }

            for (int i = 0; i < normEmb.Length; i++)
                acc[i] += normEmb[i];

            counts[action]++;
        }

        var result = new Dictionary<CommandAction, float[]>();
        foreach (var (action, acc) in sums)
        {
            int n = counts[action];
            if (n == 0) continue;

            var mean = new float[acc.Length];
            for (int i = 0; i < acc.Length; i++)
                mean[i] = (float)(acc[i] / n);

            result[action] = NormalizeL2(mean);
        }

        return result;
    }

    public CommandClassification Classify(float[] embedding)
    {
        if (embedding.Length == 0 || _centroids.Count == 0)
            return new CommandClassification(CommandAction.non_capito, 0, CommandAction.non_capito);

        var q = NormalizeL2(embedding);

        var bestAction = CommandAction.non_capito;
        float bestSim = float.NegativeInfinity;

        foreach (var (action, centroid) in _centroids)
        {
            if (centroid.Length != q.Length) continue;
            float sim = TensorPrimitives.CosineSimilarity(q, centroid);
            if (sim > bestSim)
            {
                bestSim = sim;
                bestAction = action;
            }
        }

        if (bestAction == CommandAction.non_capito || bestSim < _minSimilarity)
            return new CommandClassification(CommandAction.non_capito, Math.Max(0f, bestSim), CommandAction.non_capito);

        return new CommandClassification(bestAction, bestSim, bestAction);
    }

    private static float[] NormalizeL2(ReadOnlySpan<float> v)
    {
        double sumSq = 0;
        for (int i = 0; i < v.Length; i++)
            sumSq += (double)v[i] * v[i];

        var outVec = new float[v.Length];
        if (sumSq <= 1e-12) return outVec;

        double invNorm = 1.0 / Math.Sqrt(sumSq);
        for (int i = 0; i < v.Length; i++)
            outVec[i] = (float)(v[i] * invNorm);

        return outVec;
    }
}