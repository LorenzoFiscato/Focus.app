namespace Focus.Core.Abstractions;

public interface IClock
{
    DateTimeOffset UtcNow { get; }
}