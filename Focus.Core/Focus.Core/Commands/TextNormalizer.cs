using System.Text;

namespace Focus.Core.Commands;

/// <summary>
/// Normalizza il testo di un comando prima di darlo al modello.
/// DETERMINISTICA. Training e app devono usare QUESTA stessa funzione.
/// Minuscolo, niente punteggiatura (tiene l'apostrofo), spazi singoli. Gli accenti restano.
/// </summary>
public static class TextNormalizer
{
    public static string Normalize(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;

        var sb = new StringBuilder(text.Length);
        foreach (var raw in text.ToLowerInvariant())
        {
            var c = raw is '’' or '‘' or '`' or '´' ? '\'' : raw;
            sb.Append(char.IsLetterOrDigit(c) || c == '\'' ? c : ' ');
        }

        return string.Join(' ', sb.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries));
    }
}