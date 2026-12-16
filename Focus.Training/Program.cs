using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Focus.Core.Ai;
using Focus.Training;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

// Uso (dalla radice del repository):
//   dotnet run --project Focus.Training -- --task dataset
//   dotnet run --project Focus.Training -- --task comandi --embedding-model <file.onnx> --tokenizer <sentencepiece.bpe.model> [--threshold 0.7]
//   dotnet run --project Focus.Training -- --task test --embedding-model <file.onnx> --tokenizer <sentencepiece.bpe.model> [--threshold 0.7] [--exit esci]
//
// I CSV stanno in data/comandi, le teste addestrate finiscono in trained/ (nella radice, tracciata da Git).

static string FindRepoRoot()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir != null && !File.Exists(Path.Combine(dir.FullName, "Focus.slnx")))
        dir = dir.Parent;
    return dir?.FullName ?? throw new DirectoryNotFoundException("Radice del repository non trovata (manca Focus.slnx).");
}

static Dictionary<string, string> ParseArgs(string[] args)
{
    var d = new Dictionary<string, string>();
    for (int i = 0; i < args.Length - 1; i++)
        if (args[i].StartsWith("--")) d[args[i][2..]] = args[i + 1];
    return d;
}

static void RunInteractiveTest(
    OnnxEmbedder embedder,
    string trainedDir,
    double threshold,
    string exitKeyword)
{
    var headModelPath = Path.Combine(trainedDir, "comandi_head_model.int8.onnx");
    var metaPath = Path.Combine(trainedDir, "comandi_meta.json");

    if (!File.Exists(headModelPath) || !File.Exists(metaPath))
    {
        Console.WriteLine($"File modello non trovati in '{trainedDir}'. Attesi: comandi_head_model.int8.onnx e comandi_meta.json.");
        return;
    }

    using var metaDoc = JsonDocument.Parse(File.ReadAllText(metaPath));
    string[] labels = ExtractLabels(metaDoc.RootElement);

    if (labels.Length == 0)
    {
        Console.WriteLine("Impossibile leggere le etichette delle classi da comandi_meta.json.");
        Console.WriteLine("Contenuto JSON trovato:\n" + File.ReadAllText(metaPath));
        return;
    }

    using var headSession = new InferenceSession(headModelPath);

    bool hasFeatures = headSession.InputMetadata.ContainsKey("Features");
    bool hasLabelInput = headSession.InputMetadata.ContainsKey("Label");
    string featureInputName = hasFeatures ? "Features" : headSession.InputMetadata.Keys.First();

    string[] requestedOutputs = headSession.OutputMetadata.ContainsKey("Score.output")
        ? headSession.OutputMetadata.ContainsKey("PredictedLabel.output")
            ? new[] { "Score.output", "PredictedLabel.output" }
            : new[] { "Score.output" }
        : headSession.OutputMetadata.Keys.ToArray();

    Console.WriteLine($"Modello caricato: {Path.GetFileName(headModelPath)} ({labels.Length} classi)");
    Console.WriteLine($"Soglia: {threshold:F2} | Scrivi '{exitKeyword}' per uscire.\n");

    while (true)
    {
        Console.Write("> ");
        var input = Console.ReadLine();
        if (input is null) break;

        var trimmed = input.Trim();
        if (string.Equals(trimmed, exitKeyword, StringComparison.OrdinalIgnoreCase))
        {
            Console.WriteLine("Uscita dal test AI.");
            break;
        }
        if (string.IsNullOrWhiteSpace(trimmed)) continue;

        var swTotal = Stopwatch.StartNew();

        var swEmbed = Stopwatch.StartNew();
        float[] embedding = embedder.Embed(trimmed);
        swEmbed.Stop();

        var swPredict = Stopwatch.StartNew();
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(
                featureInputName,
                new DenseTensor<float>(embedding, new[] { 1, embedding.Length }))
        };

        if (hasLabelInput)
        {
            inputs.Add(NamedOnnxValue.CreateFromTensor(
                "Label",
                new DenseTensor<int>(new int[1], new[] { 1, 1 })));
        }

        using var results = headSession.Run(inputs, requestedOutputs);
        var outputMap = ExtractScores(results, labels);
        swPredict.Stop();

        swTotal.Stop();

        var ordered = outputMap.OrderByDescending(kvp => kvp.Value).ToList();
        var best = ordered[0];
        double secondScore = ordered.Count > 1 ? ordered[1].Value : 0.0;
        double margin = best.Value - secondScore;
        bool accepted = best.Value >= threshold;

        Console.WriteLine("------------------------------------------------------------");
        Console.WriteLine($"Input             : {trimmed}");
        Console.WriteLine($"Esito             : {(accepted ? "ACCETTATO" : "INCERTO / SOTTO SOGLIA")} (soglia: {threshold:F2})");
        Console.WriteLine($"Risposta AI       : {best.Key}");
        Console.WriteLine($"Certezza          : {best.Value:P2} ({best.Value:F4})");
        Console.WriteLine($"Margine su 2a     : {margin:+0.0000;-0.0000;0.0000}");
        Console.WriteLine($"Tempi             : emb {swEmbed.Elapsed.TotalMilliseconds:F1} ms | head {swPredict.Elapsed.TotalMilliseconds:F1} ms | tot {swTotal.Elapsed.TotalMilliseconds:F1} ms");
        Console.WriteLine("Dettaglio classi  :");
        foreach (var kvp in ordered)
        {
            Console.WriteLine($"  - {kvp.Key,-20}: {kvp.Value:P2} ({kvp.Value:F4})");
        }
        Console.WriteLine("------------------------------------------------------------\n");
    }
}

static string[] ExtractLabels(JsonElement root)
{
    foreach (var prop in root.EnumerateObject())
    {
        if (prop.Value.ValueKind == JsonValueKind.Array &&
            prop.Value.GetArrayLength() > 0 &&
            prop.Value[0].ValueKind == JsonValueKind.String)
        {
            return prop.Value.EnumerateArray().Select(x => x.GetString()!).ToArray();
        }
    }
    return Array.Empty<string>();
}

static Dictionary<string, double> ExtractScores(
    IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
    string[] labels)
{
    var dict = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);

    var scoreValue = results.FirstOrDefault(r => r.Name == "Score.output")
        ?? results.FirstOrDefault(r => r.ValueType == OnnxValueType.ONNX_TYPE_TENSOR && r.ElementType == TensorElementType.Float);

    if (scoreValue == null)
        throw new InvalidOperationException("Nessun tensore di score trovato negli output ONNX.");

    float[] raw = scoreValue.AsTensor<float>().ToArray();

    bool isAlreadyProbs = raw.Length > 1 &&
        raw.All(x => x >= -1e-4f && x <= 1.0001f) &&
        Math.Abs(raw.Sum() - 1f) < 0.05f;

    double[] probs;
    if (!isAlreadyProbs && raw.Length > 1)
    {
        float max = raw.Max();
        double[] exps = raw.Select(x => Math.Exp(x - max)).ToArray();
        double sum = exps.Sum();
        probs = exps.Select(e => e / sum).ToArray();
    }
    else
    {
        probs = raw.Select(x => Math.Clamp((double)x, 0.0, 1.0)).ToArray();
    }

    int count = Math.Min(labels.Length, probs.Length);
    for (int i = 0; i < count; i++)
        dict[labels[i]] = probs[i];

    for (int i = count; i < probs.Length; i++)
        dict[$"classe_{i}"] = probs[i];

    return dict;
}

var options = ParseArgs(args);
var root = FindRepoRoot();
var task = options.GetValueOrDefault("task", "dataset");
var dataDir = options.GetValueOrDefault("data", Path.Combine(root, "data", "comandi"));
var inv = CultureInfo.InvariantCulture;

switch (task)
{
    case "dataset":
        CommandDatasetGenerator.Generate(dataDir);
        break;

    case "comandi":
    {
        if (!options.TryGetValue("embedding-model", out var modelPath) || !options.TryGetValue("tokenizer", out var tokenizerPath))
        {
            Console.WriteLine("Servono --embedding-model <file.onnx> e --tokenizer <file.model>.");
            return;
        }

        double threshold = options.TryGetValue("threshold", out var t)
            ? double.Parse(t, inv)
            : 0.4;

        float l1 = options.TryGetValue("l1", out var s1) ? float.Parse(s1, inv) : 1f;
        float l2 = options.TryGetValue("l2", out var s2) ? float.Parse(s2, inv) : 0.1f;

        using var embedder = new OnnxEmbedder(modelPath, tokenizerPath);
        var name = Path.GetFileNameWithoutExtension(modelPath);
        CommandTrainer.Run(embedder, name, dataDir, Path.Combine(root, "trained"), threshold, l1, l2);
        break;
    }

    case "test":
    {
        if (!options.TryGetValue("embedding-model", out var modelPath) || !options.TryGetValue("tokenizer", out var tokenizerPath))
        {
            Console.WriteLine("Servono --embedding-model <file.onnx> e --tokenizer <file.model>.");
            return;
        }

        double? threshold = options.TryGetValue("threshold", out var t) ? double.Parse(t, inv) : null;
        string exitKeyword = options.GetValueOrDefault("exit", "esci");
        var activities = options.GetValueOrDefault("activities", "studio,sonno,palestra,lavoro,lettura")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        using var embedder = new OnnxEmbedder(modelPath, tokenizerPath);
        CommandFlowTest.Run(embedder, Path.Combine(root, "trained"), threshold, exitKeyword,
            activities, Path.GetFileNameWithoutExtension(modelPath));
        break;
    }
    
    case "confronta":
    {
        if (!options.TryGetValue("embedding-model", out var modelPath) || !options.TryGetValue("tokenizer", out var tokenizerPath))
        {
            Console.WriteLine("Servono --embedding-model <file.onnx> e --tokenizer <file.model>.");
            return;
        }

        double? threshold = options.TryGetValue("threshold", out var t) ? double.Parse(t, inv) : null;
        int maxErrors = options.TryGetValue("max", out var m) ? int.Parse(m) : 40;

        var defaultFile = Path.Combine(dataDir, "comandi_manuale.csv");
        var csv = options.GetValueOrDefault("file", defaultFile);

        using var embedder = new OnnxEmbedder(modelPath, tokenizerPath);
        CommandComparisonTest.Run(embedder, Path.Combine(root, "trained"), csv, threshold, maxErrors);
        break;
    }

    default:
        Console.WriteLine($"Task sconosciuto: {task} (usa dataset, comandi o test).");
        break;
}