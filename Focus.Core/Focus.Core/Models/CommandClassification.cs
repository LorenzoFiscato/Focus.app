namespace Focus.Core.Models;

/// <summary>
/// Risultato del classificatore di comandi.
/// Action è già "filtrata": se la confidenza è sotto soglia vale Unknown.
/// TopGuess è la classe che il modello preferiva comunque (utile per log e messaggi tipo "forse intendevi...").
/// </summary>
public sealed record CommandClassification(CommandAction Action, double Confidence, CommandAction TopGuess)
{
    public bool IsUnderstood => Action != CommandAction.non_capito;
}