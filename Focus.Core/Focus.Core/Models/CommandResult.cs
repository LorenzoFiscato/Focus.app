namespace Focus.Core.Models;

/// <summary>
/// Ciò che il processore ha capito da una frase.
/// ActivityName è valorizzato solo per StartActivity e solo se il nome corrisponde a un'attività esistente
/// (se è null, il manager può chiedere "quale attività?").
/// </summary>
public sealed record CommandResult(
    CommandAction Action,
    string? ActivityName,
    double Confidence,
    string NormalizedText,
    CommandAction TopGuess = CommandAction.non_capito)
{
    public bool IsUnderstood => Action != CommandAction.non_capito;
}