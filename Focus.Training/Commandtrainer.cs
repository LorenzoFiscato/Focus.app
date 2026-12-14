using System.Diagnostics;
using System.Text.Json;
using Focus.Core.Abstractions;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using Microsoft.ML.Transforms;

namespace Focus.Training;

/// <summary>
/// Addestra la testa di classificazione dei comandi: embedding (congelato) -> ML.NET LbfgsMaximumEntropy -> ONNX.
/// Legge comandi_train / val / test.csv (e, se esiste, comandi_manuale.csv con frasi scritte a mano).
///
/// ETICHETTE: interi 0..6 (indice in Classes). MapValueToKey li ordina per valore, quindi la chiave i+1 e' la
/// classe i e Score[i] e' il punteggio della classe i. La classe prevista si legge SEMPRE dall'indice del
/// punteggio piu' alto, mai da PredictedLabel (le sue convenzioni 1-based/0-based hanno causato uno scalino di uno).
/// </summary>
public static class CommandTrainer
{
    // Ordine = ordine delle classi nel modello. comandi_meta.json lo salva: non usare mai l'indice a memoria.
    public static readonly string[] Classes =
    {
        CommandDatasetGenerator.Start, CommandDatasetGenerator.Stop, CommandDatasetGenerator.Status,
        CommandDatasetGenerator.Pause, CommandDatasetGenerator.Resume, CommandDatasetGenerator.Filtered,
        CommandDatasetGenerator.Unknown,
    };

    private sealed class Row
    {
        public float[] Features { get; set; } = Array.Empty<float>();
        public int Label { get; set; }                 // 0..6
    }

    private sealed class Pred
    {
        public float[] Score { get; set; } = Array.Empty<float>();
    }

    public static void Run(IEmbedder embedder, string embedderName, string dataDir, string outDir, double threshold,
        float l1 = 1f, float l2 = 0.1f)
    {
        var train = ReadCsv(Path.Combine(dataDir, "comandi_train.csv"), normalize: false);
        var val = ReadCsv(Path.Combine(dataDir, "comandi_val.csv"), normalize: false);
        var test = ReadCsv(Path.Combine(dataDir, "comandi_test.csv"), normalize: false);

        var manualPath = Path.Combine(dataDir, "comandi_manuale.csv");
        var manual = File.Exists(manualPath) ? ReadCsv(manualPath, normalize: true) : null;

        // 1. Embedding (con cache su disco)
        var cache = new EmbeddingCache(Path.Combine(dataDir, $"embeddings_{embedderName}.bin"));
        var allTexts = train.Concat(val).Concat(test).Concat(manual ?? new()).Select(r => r.Text);
        cache.Prepare(allTexts, embedder);
        int dims = cache.Dimensions;

        // 2. Addestramento
        var ml = new MLContext(seed: 1);
        var trainView = ToView(ml, ToRows(train, cache), dims);

        int distinct = train.Select(r => r.Label).Distinct().Count();
        if (distinct != Classes.Length)
            throw new InvalidOperationException($"Nel training ci sono {distinct} classi su {Classes.Length}: ne manca qualcuna.");

        var keyMapper = ml.Transforms.Conversion
            .MapValueToKey("LabelKey", "Label", keyOrdinality: ValueToKeyMappingEstimator.KeyOrdinality.ByValue)
            .Fit(trainView);
        var trainKeyed = keyMapper.Transform(trainView);

        Console.WriteLine($"\nAddestramento su {train.Count} frasi ({dims} feature, {Classes.Length} classi), L1={l1}, L2={l2}...");
        var sw = Stopwatch.StartNew();
        var model = ml.MulticlassClassification.Trainers
            .LbfgsMaximumEntropy(new LbfgsMaximumEntropyMulticlassTrainer.Options
            {
                LabelColumnName = "LabelKey",
                FeatureColumnName = "Features",
                L1Regularization = l1,
                L2Regularization = l2,
            })
            .Fit(trainKeyed);
        Console.WriteLine($"Addestramento finito in {sw.Elapsed.TotalSeconds:F1} s");

        // 3. Valutazione. La soglia si sceglie guardando la VALIDAZIONE, non il test.
        Evaluate(ml, keyMapper, model, "TRAIN (controllo: la diagonale deve essere piena)", train, cache, dims, threshold, sweep: false);
        Evaluate(ml, keyMapper, model, "VALIDAZIONE", val, cache, dims, threshold, sweep: true, maxErrors: 25);
        Evaluate(ml, keyMapper, model, "TEST (frasi generate, template mai visti)", test, cache, dims, threshold, sweep: false, maxErrors: 25);
        if (manual != null)
            Evaluate(ml, keyMapper, model, "MANUALE (frasi scritte a mano)", manual, cache, dims, threshold, sweep: false, maxErrors: 25);

        // 4. Esportazione in ONNX (solo il classificatore) + informazioni per l'app
        Directory.CreateDirectory(outDir);
        var onnxPath = Path.Combine(outDir, $"comandi_head_{embedderName}.onnx");
        using (var fs = File.Create(onnxPath))
            ml.Model.ConvertToOnnx(model, trainKeyed, fs);

        var meta = new
        {
            embedder = embedderName,
            dimensions = dims,
            classes = Classes,
            scoreOrder = "Score[i] e' il punteggio di classes[i]; usare l'indice del massimo, non PredictedLabel",
            threshold,
            l1,
            l2,
        };
        File.WriteAllText(Path.Combine(outDir, "comandi_meta.json"),
            JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));

        Console.WriteLine($"\nSalvato: {onnxPath}");
    }

    private static void Evaluate(
        MLContext ml, ITransformer keyMapper, ITransformer model, string name,
        List<(string Text, string Label)> data, EmbeddingCache cache, int dims, double threshold, bool sweep,
        int maxErrors = 0)
    {
        var view = ToView(ml, ToRows(data, cache), dims);
        var scored = model.Transform(keyMapper.Transform(view));
        var preds = ml.Data.CreateEnumerable<Pred>(scored, reuseRowObject: false).ToList();

        int n = data.Count;
        int k = Classes.Length;
        int unk = Array.IndexOf(Classes, CommandDatasetGenerator.Unknown);
        var truth = data.Select(d => Array.IndexOf(Classes, d.Label)).ToArray();
        var guess = preds.Select(p => ArgMax(p.Score)).ToArray();
        var conf = preds.Select(p => p.Score.Max()).ToArray();

        Console.WriteLine($"\n=== {name}: {n} frasi ===");

        // Matrice di confusione (senza soglia)
        var matrix = new int[k, k];
        for (int i = 0; i < n; i++) matrix[truth[i], guess[i]]++;

        Console.WriteLine("Matrice di confusione (righe = vero, colonne = previsto)");
        Console.Write($"{"",-24}");
        for (int j = 0; j < k; j++) Console.Write($"{j,6}");
        Console.WriteLine("  richiamo");
        for (int i = 0; i < k; i++)
        {
            Console.Write($"{i}: {Classes[i],-20}");
            int rowSum = 0;
            for (int j = 0; j < k; j++) { Console.Write($"{matrix[i, j],6}"); rowSum += matrix[i, j]; }
            Console.WriteLine(rowSum > 0 ? $"  {100.0 * matrix[i, i] / rowSum,5:F1}%" : "      -");
        }

        Report($"Con soglia {threshold:F2}", truth, guess, conf, unk, threshold);

        if (maxErrors > 0)
        {
            Console.WriteLine($"\nErrori più sicuri (max {maxErrors}; [confidenza] frase, vero -> previsto):");
            var wrongIdx = Enumerable.Range(0, n).Where(i => guess[i] != truth[i])
                .OrderByDescending(i => conf[i]).Take(maxErrors);
            foreach (var i in wrongIdx)
                Console.WriteLine($"  [{conf[i]:F2}] \"{data[i].Text}\"  {Classes[truth[i]]} -> {Classes[guess[i]]}");
        }

        if (sweep)
        {
            Console.WriteLine("\nSoglia sulla confidenza (sotto la soglia -> non_capito):");
            Console.WriteLine("  soglia   giuste   non_capito_errati   AZIONI_SBAGLIATE");
            foreach (var t in new[] { 0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 })
            {
                var (ok, missed, wrong) = Count(truth, guess, conf, unk, t);
                Console.WriteLine($"  {t,5:F2}   {100.0 * ok / n,6:F1}%   {100.0 * missed / n,16:F1}%   {100.0 * wrong / n,15:F1}%");
            }
            Console.WriteLine("  (azione sbagliata = l'app farebbe la cosa sbagliata; non_capito errato = chiede di ripetere)");
        }
    }

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
            if (v[i] > v[best]) best = i;
        return best;
    }

    private static void Report(string title, int[] truth, int[] guess, float[] conf, int unk, double threshold)
    {
        int n = truth.Length;
        var (ok, missed, wrong) = Count(truth, guess, conf, unk, threshold);
        Console.WriteLine($"{title}: giuste {100.0 * ok / n:F1}%  |  non_capito errati {100.0 * missed / n:F1}%  |  azioni sbagliate {100.0 * wrong / n:F1}%");
    }

    // giuste / chiede di ripetere per errore / azione sbagliata (include il comando "fantasma": frase estranea che scatta un'azione)
    private static (int Ok, int Missed, int Wrong) Count(int[] truth, int[] guess, float[] conf, int unk, double threshold)
    {
        int ok = 0, missed = 0, wrong = 0;
        for (int i = 0; i < truth.Length; i++)
        {
            int g = conf[i] < threshold ? unk : guess[i];
            if (g == truth[i]) ok++;
            else if (g == unk) missed++;
            else wrong++;
        }
        return (ok, missed, wrong);
    }

    private static List<Row> ToRows(List<(string Text, string Label)> data, EmbeddingCache cache) =>
        data.Select(d =>
        {
            int idx = Array.IndexOf(Classes, d.Label);
            if (idx < 0) throw new InvalidOperationException($"Etichetta sconosciuta: '{d.Label}'");
            return new Row { Features = cache.Get(d.Text), Label = idx };
        }).ToList();

    private static IDataView ToView(MLContext ml, List<Row> rows, int dims)
    {
        var schema = SchemaDefinition.Create(typeof(Row));
        schema[nameof(Row.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, dims);
        return ml.Data.LoadFromEnumerable(rows, schema);
    }

    private static List<(string Text, string Label)> ReadCsv(string path, bool normalize)
    {
        var rows = new List<(string, string)>();
        foreach (var line in File.ReadLines(path).Skip(1))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            int comma = line.LastIndexOf(',');
            var text = line[..comma].Trim().Trim('"').Replace("\"\"", "\"");
            var label = line[(comma + 1)..].Trim();
            if (normalize) text = CommandDatasetGenerator.Normalize(text);
            if (text.Length > 0) rows.Add((text, label));
        }
        return rows;
    }
}