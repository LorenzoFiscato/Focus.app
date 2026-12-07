using Focus.Core.Abstractions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Focus.Core.Ai;

/// <summary>
/// Embedding denso con BGE-M3 (ONNX) e tokenizer SentencePiece (vocabolario XLM-R).
/// Estrae il vettore del token iniziale &lt;s&gt; (indice 0) e applica normalizzazione L2.
/// </summary>
public sealed class OnnxEmbedder : IEmbedder, IDisposable
{
    private const int BosId = 0;
    private const int EosId = 2;
    private const int UnkId = 3;
    private const int IdOffset = 1;

    private readonly InferenceSession _session;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly bool _usesTokenTypeIds;
    private readonly string _outputName;
    private readonly int _maxTokens;

    public int Dimensions { get; }

    public OnnxEmbedder(string modelPath, string tokenizerPath, int maxTokens = 512, int fallbackDimensions = 1024)
    {
        if (maxTokens < 3)
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens deve essere almeno 3");

        _maxTokens = maxTokens;
        _session = new InferenceSession(modelPath);

        using var stream = File.OpenRead(tokenizerPath);
        _tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false, addEndOfSentence: false);

        _usesTokenTypeIds = _session.InputMetadata.ContainsKey("token_type_ids");

        _outputName = _session.OutputMetadata.ContainsKey("sentence_embedding") ? "sentence_embedding"
                    : _session.OutputMetadata.ContainsKey("last_hidden_state") ? "last_hidden_state"
                    : _session.OutputMetadata.Keys.First();

        var dims = _session.OutputMetadata[_outputName].Dimensions;
        Dimensions = dims[^1] > 0 ? dims[^1] : fallbackDimensions;
    }

    public long[] Tokenize(string text)
    {
        var pieces = _tokenizer.EncodeToIds(text);

        var ids = new List<long>(Math.Min(pieces.Count, _maxTokens - 2) + 2) { BosId };
        foreach (var id in pieces)
        {
            if (ids.Count >= _maxTokens - 1) break;
            ids.Add(id == 0 ? UnkId : id + IdOffset);
        }
        ids.Add(EosId);
        return ids.ToArray();
    }

    public float[] Embed(string text)
    {
        var ids = Tokenize(text);
        int n = ids.Length;

        var inputIds = new DenseTensor<long>(ids, new[] { 1, n });
        var mask = new DenseTensor<long>(new[] { 1, n });
        for (int i = 0; i < n; i++) mask[0, i] = 1;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
            NamedOnnxValue.CreateFromTensor("attention_mask", mask),
        };
        if (_usesTokenTypeIds)
            inputs.Add(NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(new[] { 1, n })));

        using var results = _session.Run(inputs);
        var output = results.First(r => r.Name == _outputName).AsTensor<float>();
        var flat = output.ToArray();

        float[] vector;
        if (output.Dimensions.Length == 2)
        {
            vector = flat;
        }
        else
        {
            // Token <s> all'indice 0 (standard per dense embedding di BGE-M3)
            int d = output.Dimensions[2];
            vector = new float[d];
            Array.Copy(flat, 0, vector, 0, d);
        }

        NormalizeL2InPlace(vector);
        return vector;
    }

    private static void NormalizeL2InPlace(float[] vector)
    {
        double sumSq = 0;
        for (int i = 0; i < vector.Length; i++)
            sumSq += (double)vector[i] * vector[i];

        if (sumSq <= 0) return;

        float invNorm = (float)(1.0 / Math.Sqrt(sumSq));
        for (int i = 0; i < vector.Length; i++)
            vector[i] *= invNorm;
    }

    public void Dispose() => _session.Dispose();
}