namespace Focus.Core.Models;

/// <summary>
/// Una notifica come la vede il core, già estratta dal sistema (Android o Windows).
/// I flag "protetti" li imposta chi legge la notifica dal sistema (es. dalla categoria
/// Android "call" o "alarm"). SafetyRules non indovina nulla dal testo.
/// </summary>
public sealed record NotificationInfo(
    string AppId,
    string? Category,
    string? Title,
    string? Text,
    DateTimeOffset ReceivedAt,
    bool IsCall = false,
    bool IsAlarm = false,
    bool IsSecurityCode = false,
    bool IsOngoing = false)
{
    /// <summary>Notifica che non va mai silenziata, qualunque cosa dica il modello.</summary>
    public bool IsProtected => IsCall || IsAlarm || IsSecurityCode;

    /// <summary>Titolo e testo uniti: è ciò che si dà all'embedder.</summary>
    public string FullText =>
        string.Join(". ", new[] { Title, Text }.Where(s => !string.IsNullOrWhiteSpace(s)));
}