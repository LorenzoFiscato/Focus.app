using Focus.Core.Models;

namespace Focus.Core.Abstractions;

/// <summary>Trasforma una frase dell'utente in un comando capito. Non esegue nulla: ci pensa ActivityManager.</summary>
public interface ICommandProcessor
{
    Task<CommandResult> ProcessAsync(string text, CancellationToken ct = default);
}