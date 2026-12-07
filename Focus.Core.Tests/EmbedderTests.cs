using Focus.Core.Ai;
using Microsoft.ML.OnnxRuntime;
using Xunit;
using Xunit.Abstractions;

namespace Focus.Core.Tests;

public class EmbedderTests
{
    private readonly ITestOutputHelper _out;
    public EmbedderTests(ITestOutputHelper output) => _out = output;

    // Test 1: il modello si carica? Quali input/output ha?
    [Fact]
    public void StampaMetadataDelModello()
    {
        using var session = new InferenceSession(ModelPaths.EmbeddingModel);

        _out.WriteLine("INPUT:");
        foreach (var (nome, meta) in session.InputMetadata)
            _out.WriteLine($"  {nome}  {meta.ElementType}  [{string.Join(", ", meta.Dimensions)}]");

        _out.WriteLine("OUTPUT:");
        foreach (var (nome, meta) in session.OutputMetadata)
            _out.WriteLine($"  {nome}  {meta.ElementType}  [{string.Join(", ", meta.Dimensions)}]");

        Assert.Contains("input_ids", session.InputMetadata.Keys);
    }

    // Test 2: gli id del tokenizer coincidono con quelli attesi dal modello?
    // Confrontali con quelli di tokenizer.json (vedi snippet Python nel messaggio).
    [Fact]
    public void StampaIdDelTokenizer()
    {
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        foreach (var frase in new[] { "ho un esame domani", "Sconto 50% solo oggi" })
            _out.WriteLine($"{frase}  ->  [{string.Join(", ", embedder.Tokenize(frase))}]");
    }

    // Test 3: frasi simili vicine, frasi diverse lontane.
    [Fact]
    public void FrasiSimiliHannoCosenoPiuAlto()
    {
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        var a = embedder.Embed("avvisami quando mi scrivono di giocare");
        var b = embedder.Embed("{\"time\":\"2026-12-03 19:16:20\",\"app\":\"com.discord\",\"title\":\"fWhipscord #fwhip-uploads: Sapphire\",\"text\":\"@everyone\",\"ongoing\":false,\"summary\":false,\"versione\":1}");
        var c = embedder.Embed("{\"time\":\"2026-12-03 19:38:39\",\"app\":\"com.whatsapp\",\"title\":\"‎I potati (4 messaggi): Giovanni\",\"text\":\"Quindi si gioca\",\"ongoing\":false,\"summary\":false,\"versione\":1}");

        float simili = VectorMath.Cosine(a, b);
        float diverse = VectorMath.Cosine(a, c);

        _out.WriteLine($"dimensione vettore: {a.Length}");
        _out.WriteLine($"coseno (esame / esame):  {simili:F3}");
        _out.WriteLine($"coseno (esame / sconto): {diverse:F3}");

        Assert.Equal(384, a.Length);
        Assert.True(simili > diverse, "Le frasi simili dovrebbero avere coseno piu' alto");
    }
}