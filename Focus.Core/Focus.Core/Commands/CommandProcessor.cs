using Focus.Core.Abstractions;
using Focus.Core.Models;

namespace Focus.Core.Commands;

/// <summary>
/// Pipeline di decisione dei comandi:
///   testo -> normalizzazione -> embedding -> classificatore (AI) -> nome attività (regole).
/// Capisce, non esegue.
/// </summary>
public sealed class CommandProcessor : ICommandProcessor
{
    private readonly IEmbedder _embedder;
    private readonly ICommandClassifier _classifier;
    private readonly Func<IReadOnlyCollection<string>> _activityNames;

    /// <param name="activityNames">Fornisce i nomi delle attività dell'utente (letti a ogni comando, così restano aggiornati).</param>
    public CommandProcessor(
        IEmbedder embedder,
        ICommandClassifier classifier,
        Func<IReadOnlyCollection<string>> activityNames)
    {
        _embedder = embedder;
        _classifier = classifier;
        _activityNames = activityNames;
    }

    public async Task<CommandResult> ProcessAsync(string text, CancellationToken ct = default)
    {
        var normalized = TextNormalizer.Normalize(text);
        if (normalized.Length == 0)
            return new CommandResult(CommandAction.non_capito, null, 0, normalized);

        var embedding = _embedder.Embed(normalized);
        var c = await _classifier.ClassifyAsync(embedding, ct).ConfigureAwait(false);

        string? name = c.Action == CommandAction.inizia_attivita ? FindActivityName(normalized) : null;
        return new CommandResult(c.Action, name, c.Confidence, normalized, c.TopGuess);
    }

    /// <summary>
    /// Cerca nel testo il nome di una delle attività esistenti, come parola intera.
    /// Vince il nome più lungo ("studio di gruppo" prima di "studio").
    /// Restituisce il nome originale dell'attività, non quello normalizzato.
    /// </summary>
    private string? FindActivityName(string normalizedText)
    {
        var haystack = " " + normalizedText + " ";

        return _activityNames()
            .Select(n => (Original: n, Norm: TextNormalizer.Normalize(n)))
            .Where(x => x.Norm.Length > 0)
            .OrderByDescending(x => x.Norm.Length)
            .Where(x => haystack.Contains(" " + x.Norm + " ", StringComparison.Ordinal))
            .Select(x => x.Original)
            .FirstOrDefault();
    }
}