using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Focus.Core.Ai;

/// <summary>
/// Una "testa" di classificazione esportata da ML.NET: prende un vettore di feature e restituisce
/// una probabilità per ogni classe. Usata sia dai comandi che dal filtro notifiche.
/// </summary>
internal sealed class OnnxHead : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _featuresName;
    private readonly bool _needsLabel;
    private readonly string[] _outputs;

    public OnnxHead(string modelPath)
    {
        _session = new InferenceSession(modelPath);
        _featuresName = _session.InputMetadata.ContainsKey("Features")
            ? "Features"
            : _session.InputMetadata.Keys.First();
        _needsLabel = _session.InputMetadata.ContainsKey("Label");
        _outputs = _session.OutputMetadata.ContainsKey("Score.output")
            ? new[] { "Score.output" }
            : _session.OutputMetadata.Keys.ToArray();
    }

    /// <summary>Probabilità per classe, nello stesso ordine di "classes" in comandi_meta.json.</summary>
    public float[] Run(float[] features)
    {
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_featuresName, new DenseTensor<float>(features, new[] { 1, features.Length }))
        };

        // L'export di ML.NET a volte chiede anche la colonna Label: si passa un valore finto, non viene usato.
        if (_needsLabel)
            inputs.Add(NamedOnnxValue.CreateFromTensor("Label", new DenseTensor<int>(new int[1], new[] { 1, 1 })));

        using var results = _session.Run(inputs, _outputs);

        var score = results.FirstOrDefault(r => r.Name == "Score.output")
            ?? results.FirstOrDefault(r => r.ValueType == OnnxValueType.ONNX_TYPE_TENSOR
                                           && r.ElementType == TensorElementType.Float)
            ?? throw new InvalidOperationException("Nessun tensore di score negli output ONNX.");

        return ToProbabilities(score.AsTensor<float>().ToArray());
    }

    /// <summary>Se i numeri sono già probabilità li lascia così, altrimenti applica softmax.</summary>
    internal static float[] ToProbabilities(float[] raw)
    {
        if (raw.Length < 2) return raw;

        bool alreadyProbs = raw.All(x => x >= -1e-4f && x <= 1.0001f) && Math.Abs(raw.Sum() - 1f) < 0.05f;
        if (alreadyProbs) return raw;

        float max = raw.Max();
        var exps = raw.Select(x => MathF.Exp(x - max)).ToArray();
        float sum = exps.Sum();
        return exps.Select(e => e / sum).ToArray();
    }

    public void Dispose() => _session.Dispose();
}