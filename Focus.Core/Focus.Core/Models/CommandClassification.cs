namespace Focus.Core.Models;

public readonly record struct CommandClassification(CommandAction Action, float Confidence);