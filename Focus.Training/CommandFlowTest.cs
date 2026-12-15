using System.Diagnostics;
using System.Text.Json;
using Focus.Core.Abstractions;
using Focus.Core.Ai;
using Focus.Core.Commands;
using Focus.Core.Models;

namespace Focus.Training;

/// <summary>
/// Prova da console del flusso dei comandi, con le classi vere del core:
/// testo -> TextNormalizer -> embedder -> OnnxCommandClassifier -> CommandProcessor (nome attività).
/// </summary>
public static class CommandFlowTest
{
    public static void Run(
        IEmbedder embedder,
        string trainedDir,
        double? threshold,
        string exitKeyword,
        IReadOnlyCollection<string> activityNames,
        string embedderFileName)
    {
        var metaPath = Path.Combine(trainedDir, "comandi_meta.json");
        if (!File.Exists(metaPath))
        {
            Console.WriteLine($"Manca {metaPath}. Esegui prima --task comandi, oppure fai pull della cartella trained.");
            return;
        }

        string trainedWith;
        using (var doc = JsonDocument.Parse(File.ReadAllText(metaPath)))
            trainedWith = doc.RootElement.GetProperty("embedder").GetString() ?? "";

        var headPath = Path.Combine(trainedDir, $"comandi_head_{trainedWith}.onnx");
        if (!File.Exists(headPath))
        {
            Console.WriteLine($"Manca {headPath}.");
            return;
        }

        // Per la prova NON blocchiamo se il modello di embedding ha un nome diverso: avvisiamo soltanto.
        if (!string.Equals(trainedWith, embedderFileName, StringComparison.OrdinalIgnoreCase))
            Console.WriteLine($"ATTENZIONE: testa addestrata con '{trainedWith}', embedder in uso '{embedderFileName}'. " +
                              "I risultati possono essere meno precisi.\n");

        using var classifier = new OnnxCommandClassifier(headPath, metaPath, embedder.Dimensions, threshold: threshold);
        var processor = new CommandProcessor(embedder, classifier, () => activityNames);

        Console.WriteLine($"Testa: {Path.GetFileName(headPath)} | soglia {classifier.Threshold:F2}");
        Console.WriteLine($"Attività note: {string.Join(", ", activityNames)}");
        Console.WriteLine($"Scrivi un comando. '{exitKeyword}' per uscire.\n");

        while (true)
        {
            Console.Write("> ");
            var input = Console.ReadLine();
            if (input is null) break;
            if (string.Equals(input.Trim(), exitKeyword, StringComparison.OrdinalIgnoreCase)) break;
            if (string.IsNullOrWhiteSpace(input)) continue;

            var sw = Stopwatch.StartNew();
            var r = processor.ProcessAsync(input).GetAwaiter().GetResult();
            sw.Stop();

            Console.WriteLine("------------------------------------------------------------");
            Console.WriteLine($"Testo normalizzato : {r.NormalizedText}");
            Console.WriteLine($"Azione             : {r.Action}  (certezza {r.Confidence:P1})");
            if (!r.IsUnderstood)
                Console.WriteLine($"Preferenza modello : {r.TopGuess} (sotto soglia o 'non capito')");
            if (r.Action == CommandAction.inizia_attivita)
                Console.WriteLine($"Attività           : {r.ActivityName ?? "(nessuna corrispondente)"}");
            Console.WriteLine($"Il manager farebbe : {Describe(r)}");
            Console.WriteLine($"Tempo              : {sw.Elapsed.TotalMilliseconds:F1} ms");
            Console.WriteLine("------------------------------------------------------------\n");
        }
    }

    private static string Describe(CommandResult r) => r.Action switch
    {
        CommandAction.inizia_attivita => r.ActivityName is null
            ? "chiederebbe: quale attività vuoi avviare?"
            : $"avvia '{r.ActivityName}'",
        CommandAction.ferma_attivita => "ferma l'attività in corso",
        CommandAction.pausa_attivita => "mette in pausa",
        CommandAction.riprendi_attivita => "riprende",
        CommandAction.notifiche_filtrate => "mostra le notifiche filtrate",
        _ => "risponde: non ho capito"
    };
}