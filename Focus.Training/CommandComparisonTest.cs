using System.Text.Json;
using Focus.Core.Abstractions;
using Focus.Core.Ai;
using Focus.Core.Commands;
using Focus.Core.Models;

namespace Focus.Training;

/// <summary>
/// Confronta, sulle stesse frasi, tre sistemi:
/// - "Regole" (qui classificatore deterministico su centroidi/embedding)
/// - AI (embedding + testa ONNX)
/// - Ibrido (AI come motore principale; se l'AI fa non_capito, interviene il classificatore su embedding)
/// Le righe con etichetta stato_attivita contano come "non capito": l'app non ha più quel comando.
/// </summary>
public static class CommandComparisonTest
{
    private sealed record Row(string Text, CommandAction Expected, CommandAction Rules, CommandAction Ai, CommandAction Hybrid);

    public static void Run(
        IEmbedder embedder,
        string trainedDir,
        string csvPath,
        double? threshold,
        int maxErrors,
        string? trainCsvForCentroids = null,
        float minCosineSimilarity = 0.65f)
    {
        var metaPath = Path.Combine(trainedDir, "comandi_meta.json");
        if (!File.Exists(csvPath)) { Console.WriteLine($"Manca il file di frasi: {csvPath}"); return; }
        if (!File.Exists(metaPath)) { Console.WriteLine($"Manca {metaPath}."); return; }

        string trainedWith;
        using (var doc = JsonDocument.Parse(File.ReadAllText(metaPath)))
            trainedWith = doc.RootElement.GetProperty("embedder").GetString() ?? "";

        var headPath = Path.Combine(trainedDir, $"comandi_head_{trainedWith}.onnx");
        if (!File.Exists(headPath)) { Console.WriteLine($"Manca {headPath}."); return; }

        using var classifier = new OnnxCommandClassifier(headPath, metaPath, embedder.Dimensions, threshold: threshold);

        var data = ReadCsv(csvPath);
        var normTexts = data.Select(d => TextNormalizer.Normalize(d.Text)).ToList();

        var centroidSource = !string.IsNullOrWhiteSpace(trainCsvForCentroids) && File.Exists(trainCsvForCentroids)
            ? ReadCsv(trainCsvForCentroids)
            : data;

        var cachePath = Path.Combine(trainedDir, $"emb_cache_{trainedWith}.bin");
        var cache = new EmbeddingCache(cachePath);

        var allToEmbed = normTexts
            .Concat(centroidSource.Select(d => TextNormalizer.Normalize(d.Text)))
            .Distinct();
        cache.Prepare(allToEmbed, embedder);

        var samples = centroidSource
            .Where(d => d.Expected != CommandAction.non_capito)
            .Select(d => (d.Expected, cache.Get(TextNormalizer.Normalize(d.Text))));

        var centroids = EmbeddingCommandRecognizer.BuildCentroids(samples);
        var embRecognizer = new EmbeddingCommandRecognizer(centroids, minCosineSimilarity);

        Console.WriteLine($"File: {csvPath} ({data.Count} frasi) | soglia AI {classifier.Threshold:F2} | soglia coseno {minCosineSimilarity:F2}\n");

        var rows = new List<Row>();
        for (int i = 0; i < data.Count; i++)
        {
            var (_, expected) = data[i];
            var norm = normTexts[i];
            var emb = cache.Get(norm);

            var r = embRecognizer.Classify(emb).Action;
            var a = classifier.ClassifyAsync(emb).GetAwaiter().GetResult().Action;
            // AI-first: l'AI decide se ha superato la soglia; il deterministico subentra solo su non_capito
            var h = a != CommandAction.non_capito ? a : r;
            rows.Add(new Row(norm, expected, r, a, h));
        }

        Console.WriteLine($"{"",-10}{"giuste",10}{"non capito (errato)",22}{"azione sbagliata",20}");
        Summary("Regole", rows, x => x.Rules);
        Summary("AI", rows, x => x.Ai);
        Summary("Ibrido", rows, x => x.Hybrid);

        var wrong = rows.Where(x => x.Rules != x.Expected || x.Ai != x.Expected || x.Hybrid != x.Expected).ToList();
        Console.WriteLine($"\nFrasi dove sbaglia almeno un sistema: {wrong.Count} (mostro le prime {Math.Min(maxErrors, wrong.Count)}). '*' = sbagliato.\n");
        Console.WriteLine($"{"frase",-42}{"atteso",-24}{"regole",-24}{"AI",-24}ibrido");
        foreach (var x in wrong.Take(maxErrors))
        {
            string Mark(CommandAction v) => v == x.Expected ? v.ToString() : "*" + v;
            Console.WriteLine($"{Cut(x.Text, 40),-42}{x.Expected,-24}{Mark(x.Rules),-24}{Mark(x.Ai),-24}{Mark(x.Hybrid)}");
        }
    }

    private static void Summary(string name, List<Row> rows, Func<Row, CommandAction> pick)
    {
        int ok = rows.Count(x => pick(x) == x.Expected);
        int missed = rows.Count(x => x.Expected != CommandAction.non_capito && pick(x) == CommandAction.non_capito);
        int wrong = rows.Count(x => pick(x) != CommandAction.non_capito && pick(x) != x.Expected);
        double n = rows.Count;
        Console.WriteLine($"{name,-10}{ok / n,10:P1}{missed / n,22:P1}{wrong / n,20:P1}");
    }

    private static List<(string Text, CommandAction Expected)> ReadCsv(string path)
    {
        var list = new List<(string, CommandAction)>();
        foreach (var line in File.ReadLines(path).Skip(1))
        {
            int i = line.LastIndexOf(',');
            if (i < 0) continue;
            var text = line[..i].Trim().Trim('"');
            var label = line[(i + 1)..].Trim().Trim('"');
            list.Add((text, ToAction(label)));
        }
        return list;
    }

    private static CommandAction ToAction(string label) => label switch
    {
        "inizia_attivita" => CommandAction.inizia_attivita,
        "ferma_attivita" => CommandAction.ferma_attivita,
        "pausa_attivita" => CommandAction.pausa_attivita,
        "riprendi_attivita" => CommandAction.riprendi_attivita,
        "notifiche_filtrate" => CommandAction.notifiche_filtrate,
        _ => CommandAction.non_capito
    };

    private static string Cut(string s, int n) => s.Length <= n ? s : s[..(n - 1)] + "…";
}