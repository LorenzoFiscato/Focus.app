namespace Focus.Core.Models;

public enum NotificationAction
{
    Passa,
    Silenzia
}

public enum NotificationReason
{
    Regola,
    Eccezione,
    Memoria,
    Modello,
    Ripiego
}

public sealed record NotificationDecision(
    NotificationAction Action,
    double? Probability,
    NotificationReason Reason,
    string? Explanation = null);