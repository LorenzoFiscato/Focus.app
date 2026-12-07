using Focus.Core.Abstractions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace Focus.Core.Ai;

/// <summary>
/// Embedding con paraphrase-multilingual-MiniLM-L12-v2 (ONNX) e tokenizer SentencePiece
/// Pooling: media dei vettori dei token (come sentence-transformers), senza normalizzazione
///
/// NOTA SUGLI ID: il modello e' stato addestrato con il tokenizer XLM-R, i cui id sono quelli
/// di SentencePiece spostati di +1, con id speciali  &lt;s&gt;=0, &lt;pad&gt;=1, &lt;/s&gt;=2, &lt;unk&gt;=3
/// Qui si applica quella conversione. Va verificata confrontando gli id con quelli di tokenizer.json
/// (vedi il test StampaIdDelTokenizer).
/// </summary>
public sealed class OnnxEmbedder : IEmbedder, IDisposable
{
    private const int BosId = 0;
    private const int EosId = 2;
    private const int UnkId = 3;
    private const int IdOffset = 1;
    private const int MaxTokens = 128; // limite di questo modello

    private readonly InferenceSession _session;
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly bool _usesTokenTypeIds;
    private readonly string _outputName;

    public int Dimensions { get; }

    public OnnxEmbedder(string modelPath, string tokenizerPath)
    {
        _session = new InferenceSession(modelPath);

        using var stream = File.OpenRead(tokenizerPath);
        // Gli id speciali (inizio/fine frase) li aggiungiamo noi, quindi qui sono disattivati.
        _tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false, addEndOfSentence: false);

        _usesTokenTypeIds = _session.InputMetadata.ContainsKey("token_type_ids");

        _outputName = _session.OutputMetadata.ContainsKey("sentence_embedding") ? "sentence_embedding"
                    : _session.OutputMetadata.ContainsKey("last_hidden_state") ? "last_hidden_state"
                    : _session.OutputMetadata.Keys.First();

        var dims = _session.OutputMetadata[_outputName].Dimensions;
        Dimensions = dims[^1] > 0 ? dims[^1] : 384;
    }

    //Converte il testo negli id attesi dal modello (con inizio e fine frase)
    public long[] Tokenize(string text)
    {
        var pieces = _tokenizer.EncodeToIds(text);

        var ids = new List<long>(Math.Min(pieces.Count, MaxTokens - 2) + 2) { BosId };
        foreach (var id in pieces)
        {
            if (ids.Count >= MaxTokens - 1) break;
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

        // Output gia' a livello di frase: [1, d]
        if (output.Dimensions.Length == 2)
            return flat;

        // Output per token: [1, n, d] -> media sui token
        int d = output.Dimensions[2];
        var pooled = new float[d];
        for (int t = 0; t < n; t++)
            for (int j = 0; j < d; j++)
                pooled[j] += flat[t * d + j];
        for (int j = 0; j < d; j++)
            pooled[j] /= n;
        return pooled;
    }

    public void Dispose() => _session.Dispose();
}
