using System.Text.Json;
using Focus.Core.Abstractions;
using Focus.Core.Models;

namespace Focus.Core.Ai;

/// <summary>
/// Classificatore dei comandi: embedding -> testa ONNX -> classe con probabilità più alta.
/// Riceve l'embedding GIÀ calcolato: normalizzare il testo (TextNormalizer) e calcolare l'embedding
/// spetta a chi lo chiama (CommandProcessor).
/// La classe si legge SEMPRE dall'indice del massimo (mai da PredictedLabel) e si traduce con "classes" del meta.
/// </summary>
public sealed class OnnxCommandClassifier : ICommandClassifier, IDisposable
{
    private readonly OnnxHead _head;
    private readonly CommandAction[] _actions;
    private readonly int _dimensions;

    public double Threshold { get; }

    /// <param name="headPath">trained/comandi_head_*.onnx</param>
    /// <param name="metaPath">trained/comandi_meta.json</param>
    /// <param name="embeddingDimensions">Dimensioni dell'embedder in uso (IEmbedder.Dimensions).</param>
    /// <param name="expectedEmbedderName">Nome del modello di embedding in uso (es. "model.int8"). Se diverso dal meta, errore.</param>
    /// <param name="threshold">Se omessa si usa quella salvata nel meta.</param>
    public OnnxCommandClassifier(
        string headPath,
        string metaPath,
        int embeddingDimensions,
        string? expectedEmbedderName = null,
        double? threshold = null)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(metaPath));
        var root = doc.RootElement;

        var labels = ReadLabels(root);

        // Questi campi possono mancare nei meta scritti da versioni vecchie del trainer: in quel caso il controllo si salta.
        int? dims = root.TryGetProperty("dimensions", out var d) && d.ValueKind == JsonValueKind.Number ? d.GetInt32() : null;
        string? trainedWith = root.TryGetProperty("embedder", out var e) && e.ValueKind == JsonValueKind.String ? e.GetString() : null;
        double? metaThreshold = root.TryGetProperty("threshold", out var th) && th.ValueKind == JsonValueKind.Number ? th.GetDouble() : null;

        if (dims is not null && dims != embeddingDimensions)
            throw new InvalidOperationException(
                $"La testa è stata addestrata su vettori di {dims} dimensioni, ma l'embedder ne produce {embeddingDimensions}.");

        if (expectedEmbedderName is not null && trainedWith is not null &&
            !string.Equals(expectedEmbedderName, trainedWith, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException(
                $"La testa è stata addestrata con '{trainedWith}', ma si sta usando '{expectedEmbedderName}'. Riallena o usa lo stesso modello.");

        _actions = labels.Select(ToAction).ToArray();
        _dimensions = embeddingDimensions;
        Threshold = threshold ?? metaThreshold ?? 0.7;
        _head = new OnnxHead(headPath);
    }

    public Task<CommandClassification> ClassifyAsync(
        ReadOnlyMemory<float> commandEmbedding,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();

        if (commandEmbedding.Length != _dimensions)
            throw new ArgumentException(
                $"Embedding di {commandEmbedding.Length} valori, attesi {_dimensions}.", nameof(commandEmbedding));

        // L'inferenza ONNX è sincrona e dura pochi ms: niente Task.Run, chi chiama sceglie il thread.
        var probs = _head.Run(commandEmbedding.ToArray());
        if (probs.Length != _actions.Length)
            throw new InvalidOperationException(
                $"La testa restituisce {probs.Length} punteggi ma il meta elenca {_actions.Length} classi.");

        int best = 0;
        for (int i = 1; i < probs.Length; i++)
            if (probs[i] > probs[best]) best = i;

        var top = _actions[best];
        double confidence = probs[best];
        var action = confidence >= Threshold ? top : CommandAction.non_capito;

        return Task.FromResult(new CommandClassification(action, confidence, top));
    }

    // Cerca "classes"; se il meta ha un altro nome, usa il primo array di stringhe che trova.
    private static string[] ReadLabels(JsonElement root)
    {
        if (root.TryGetProperty("classes", out var c) && c.ValueKind == JsonValueKind.Array)
            return c.EnumerateArray().Select(x => x.GetString()!).ToArray();

        foreach (var prop in root.EnumerateObject())
            if (prop.Value.ValueKind == JsonValueKind.Array && prop.Value.GetArrayLength() > 0
                && prop.Value[0].ValueKind == JsonValueKind.String)
                return prop.Value.EnumerateArray().Select(x => x.GetString()!).ToArray();

        throw new InvalidOperationException("Nel meta non ci sono le classi (campo 'classes').");
    }

    // Le stringhe sono quelle del generatore del dataset (CommandDatasetGenerator).
    private static CommandAction ToAction(string label) => label switch
    {
        "inizia_attivita"    => CommandAction.inizia_attivita,
        "ferma_attivita"     => CommandAction.ferma_attivita,
        "stato_attivita" => CommandAction.non_capito,   // classe non più usata dall'app
        "pausa_attivita"     => CommandAction.pausa_attivita,
        "riprendi_attivita"  => CommandAction.riprendi_attivita,
        "notifiche_filtrate" => CommandAction.notifiche_filtrate,
        "non_capito"         => CommandAction.non_capito,
        _ => throw new InvalidOperationException($"Classe sconosciuta nel meta: '{label}'.")
    };

    public void Dispose() => _head.Dispose();
}