using System.Text.Json;
using Focus.Core.Ai;
using Microsoft.ML.OnnxRuntime;
using Xunit;
using Xunit.Abstractions;

namespace Focus.Core.Tests;

public class EmbedderTests
{
    private const string RunEnvVar = "RUN_EMBEDDER_TESTS";
    private readonly ITestOutputHelper _out;

    public EmbedderTests(ITestOutputHelper output) => _out = output;

    private static bool ShouldSkip() =>
        !string.Equals(Environment.GetEnvironmentVariable(RunEnvVar), "1", StringComparison.OrdinalIgnoreCase);

    private sealed record NotificaRaw(
        string time,
        string app,
        string title,
        string text,
        bool ongoing,
        bool summary,
        int versione);

    private static string FormattaNotifica(string json)
    {
        var n = JsonSerializer.Deserialize<NotificaRaw>(json)!;
        var appBreve = n.app.Split('.').Last();
        return string.IsNullOrWhiteSpace(n.text)
            ? $"{appBreve} | {n.title}"
            : $"{appBreve} | {n.title}: {n.text}";
    }

    private static bool DaIgnorare(string json)
    {
        var n = JsonSerializer.Deserialize<NotificaRaw>(json)!;
        return n.ongoing || n.summary || n.app is "com.android.systemui" or "android";
    }

    [Fact]
    public void StampaMetadataDelModello()
    {
        if (ShouldSkip()) return;
        using var session = new InferenceSession(ModelPaths.EmbeddingModel);

        _out.WriteLine("INPUT:");
        foreach (var (nome, meta) in session.InputMetadata)
            _out.WriteLine($"  {nome}  {meta.ElementType}  [{string.Join(", ", meta.Dimensions)}]");

        _out.WriteLine("OUTPUT:");
        foreach (var (nome, meta) in session.OutputMetadata)
            _out.WriteLine($"  {nome}  {meta.ElementType}  [{string.Join(", ", meta.Dimensions)}]");

        Assert.Contains("input_ids", session.InputMetadata.Keys);
    }

    [Fact]
    public void StampaIdDelTokenizer()
    {
        if (ShouldSkip()) return;
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        foreach (var frase in new[] { "ho un esame domani", "Sconto 50% solo oggi" })
            _out.WriteLine($"{frase}  ->  [{string.Join(", ", embedder.Tokenize(frase))}]");
    }

    [Fact]
    public void ConfrontoJsonGrezzoVsTestoPulito()
    {
        if (ShouldSkip()) return;
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        var intentGioco = embedder.Embed("avvisami quando mi scrivono di giocare");

        var jsonGioco1 = "{\"time\":\"2026-12-03 19:38:39\",\"app\":\"com.whatsapp\",\"title\":\"I potati (4 messaggi): Giovanni\",\"text\":\"Quindi si gioca\",\"ongoing\":false,\"summary\":false,\"versione\":1}";
        var jsonGioco2 = "{\"time\":\"2026-12-03 18:33:05\",\"app\":\"com.whatsapp\",\"title\":\"Leo Clacio\",\"text\":\"va be fra se ci ripensi e ti viene voglia di tornare a giocare fammi sapere che saresti molto utile\",\"ongoing\":false,\"summary\":false,\"versione\":1}";
        var jsonDiscord = "{\"time\":\"2026-12-03 19:16:20\",\"app\":\"com.discord\",\"title\":\"fWhipscord #fwhip-uploads: Sapphire\",\"text\":\"@everyone\",\"ongoing\":false,\"summary\":false,\"versione\":1}";
        var jsonLavatrice = "{\"time\":\"2026-12-03 20:14:14\",\"app\":\"com.samsung.android.oneconnect\",\"title\":\"Lavatrice - Casa\",\"text\":\"Ciclo completato\",\"ongoing\":false,\"summary\":false,\"versione\":1}";

        float rawGioco1 = VectorMath.Cosine(intentGioco, embedder.Embed(jsonGioco1));
        float rawGioco2 = VectorMath.Cosine(intentGioco, embedder.Embed(jsonGioco2));
        float rawDiscord = VectorMath.Cosine(intentGioco, embedder.Embed(jsonDiscord));
        float rawLavatrice = VectorMath.Cosine(intentGioco, embedder.Embed(jsonLavatrice));

        float cleanGioco1 = VectorMath.Cosine(intentGioco, embedder.Embed(FormattaNotifica(jsonGioco1)));
        float cleanGioco2 = VectorMath.Cosine(intentGioco, embedder.Embed(FormattaNotifica(jsonGioco2)));
        float cleanDiscord = VectorMath.Cosine(intentGioco, embedder.Embed(FormattaNotifica(jsonDiscord)));
        float cleanLavatrice = VectorMath.Cosine(intentGioco, embedder.Embed(FormattaNotifica(jsonLavatrice)));

        _out.WriteLine($"JSON GREZZO  -> gioco1={rawGioco1:F3} | gioco2={rawGioco2:F3} | discord={rawDiscord:F3} | lavatrice={rawLavatrice:F3}");
        _out.WriteLine($"TESTO PULITO -> gioco1={cleanGioco1:F3} | gioco2={cleanGioco2:F3} | discord={cleanDiscord:F3} | lavatrice={cleanLavatrice:F3}");

        Assert.True(cleanGioco1 > cleanLavatrice);
        Assert.True(cleanGioco2 > cleanLavatrice);
    }

    [Fact]
    public void CortaCortaVsLungaLungaSuScuolaEVerifiche()
    {
        if (ShouldSkip()) return;
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        var intentScuola = embedder.Embed("verifiche e interrogazioni a scuola");

        var corta1 = embedder.Embed("Non m'ha interrogato");
        var corta2 = embedder.Embed("solo 4");
        var mediaCortaCorta = MediaVettori(corta1, corta2);

        var lunga1 = FormattaNotifica("{\"time\":\"2026-12-03 22:36:34\",\"app\":\"com.whatsapp\",\"title\":\"4CII: Andrea Santolin\",\"text\":\"ma ragazzi, qualcuno ha preso sopra nella verifica che vi hanno consegnato?\",\"ongoing\":false,\"summary\":false,\"versione\":1}");
        var lunga2 = FormattaNotifica("{\"time\":\"2026-12-03 22:37:06\",\"app\":\"com.whatsapp\",\"title\":\"4CII (6 messaggi): Peccy\",\"text\":\"ritorna al Rossi va\",\"ongoing\":false,\"summary\":false,\"versione\":1}");
        var mediaLungaLunga = MediaVettori(embedder.Embed(lunga1), embedder.Embed(lunga2));

        float simCortaCorta = VectorMath.Cosine(intentScuola, mediaCortaCorta);
        float simLungaLunga = VectorMath.Cosine(intentScuola, mediaLungaLunga);

        _out.WriteLine($"[Corta-Corta vs Lunga-Lunga PULITO] scuola: corta-corta={simCortaCorta:F3} | lunga-lunga={simLungaLunga:F3}");
        Assert.True(simLungaLunga > 0.45f);
        Assert.True(simCortaCorta > 0.35f);
    }

    [Fact]
    public void SequenzaMistaCortaLungaCortaLunga()
    {
        if (ShouldSkip()) return;
        using var embedder = new OnnxEmbedder(ModelPaths.EmbeddingModel, ModelPaths.EmbeddingTokenizer);

        var intent = embedder.Embed("giocare o entrare in chiamata");

        var step1Corta = embedder.Embed("Giovanni: Entra fst");
        var step2Lunga = embedder.Embed(FormattaNotifica("{\"time\":\"2026-12-03 20:10:44\",\"app\":\"com.whatsapp\",\"title\":\"Gioele\",\"text\":\"Adesso vediamo anche in chiamata dopo ti so dire se mi spieghi meglio\",\"ongoing\":false,\"summary\":false,\"versione\":1}"));
        var step3Corta = embedder.Embed("Faccio la doccia e arrivo");
        var step4Lunga = embedder.Embed(FormattaNotifica("{\"time\":\"2026-12-03 21:24:32\",\"app\":\"com.discord\",\"title\":\"I Potati\",\"text\":\"Chiamata persa da Gied\",\"ongoing\":false,\"summary\":false,\"versione\":1}"));
        var rumoreCasa = embedder.Embed(FormattaNotifica("{\"time\":\"2026-12-03 20:14:14\",\"app\":\"com.samsung.android.oneconnect\",\"title\":\"Lavatrice - Casa\",\"text\":\"Ciclo completato\",\"ongoing\":false,\"summary\":false,\"versione\":1}"));

        _out.WriteLine($"[Mista C-L-C-L PULITO] s1={VectorMath.Cosine(intent, step1Corta):F3} | s2={VectorMath.Cosine(intent, step2Lunga):F3} | s3={VectorMath.Cosine(intent, step3Corta):F3} | s4={VectorMath.Cosine(intent, step4Lunga):F3} | rumore={VectorMath.Cosine(intent, rumoreCasa):F3}");

        Assert.True(VectorMath.Cosine(intent, step2Lunga) > VectorMath.Cosine(intent, rumoreCasa));
        Assert.True(VectorMath.Cosine(intent, step4Lunga) > VectorMath.Cosine(intent, rumoreCasa));
    }

    [Fact]
    public void PreFiltroScartaSistemaESummary()
    {
        var batteria = "{\"time\":\"2026-12-04 22:44:54\",\"app\":\"com.android.systemui\",\"title\":\"Livello batteria 15%\",\"text\":\"Batteria scarica.\",\"ongoing\":false,\"summary\":false,\"versione\":2}";
        var ricarica = "{\"time\":\"2026-12-04 22:40:17\",\"app\":\"com.android.systemui\",\"title\":\"Ricarica\",\"text\":\"15%\",\"ongoing\":true,\"summary\":false,\"versione\":2}";
        var summaryWa = "{\"time\":\"2026-12-04 22:41:22\",\"app\":\"com.whatsapp\",\"title\":\"WhatsApp\",\"text\":\"5 messaggi da 2 chat\",\"ongoing\":false,\"summary\":true,\"versione\":2}";
        var messaggioVero = "{\"time\":\"2026-12-03 19:38:39\",\"app\":\"com.whatsapp\",\"title\":\"I potati: Giovanni\",\"text\":\"Quindi si gioca\",\"ongoing\":false,\"summary\":false,\"versione\":1}";

        Assert.True(DaIgnorare(batteria));
        Assert.True(DaIgnorare(ricarica));
        Assert.True(DaIgnorare(summaryWa));
        Assert.False(DaIgnorare(messaggioVero));
    }

    private static float[] MediaVettori(params float[][] vectors)
    {
        int dim = vectors[0].Length;
        var sum = new float[dim];
        foreach (var v in vectors)
            for (int i = 0; i < dim; i++)
                sum[i] += v[i];

        for (int i = 0; i < dim; i++)
            sum[i] /= vectors.Length;

        double normSq = 0;
        for (int i = 0; i < dim; i++)
            normSq += (double)sum[i] * sum[i];

        if (normSq > 0)
        {
            float invNorm = (float)(1.0 / Math.Sqrt(normSq));
            for (int i = 0; i < dim; i++)
                sum[i] *= invNorm;
        }

        return sum;
    }
}