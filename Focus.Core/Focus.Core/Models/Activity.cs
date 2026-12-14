namespace Focus.Core.Models;

public enum AggressivenessLevel
{
    Prudente,
    Equilibrato,
    Deciso
}

public sealed record Activity
{
    public Guid Id { get; init; }
    public string Name { get; init; }
    public string Description { get; init; }
    public AggressivenessLevel Aggressiveness { get; init; }
    public IReadOnlySet<string> DistractingApps { get; init; }
    public bool AudioEnabled { get; init; }
   
    public IReadOnlySet<string> Exceptions { get; init; }

    public Activity(
        Guid id,
        string name,
        string description,
        AggressivenessLevel aggressiveness,
        IEnumerable<string>? distractingApps = null,
        bool audioEnabled = false,
        TimeSpan? defaultDuration = null,
        IEnumerable<string>? exceptions = null)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Il nome è obbligatorio.", nameof(name));

        if (defaultDuration is { } duration && duration <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(
                nameof(defaultDuration),
                "La durata deve essere maggiore di zero.");

        Id = id == Guid.Empty ? Guid.NewGuid() : id;
        Name = name.Trim();
        Description = description?.Trim() ?? "";
        Aggressiveness = aggressiveness;

        DistractingApps = new HashSet<string>(
            distractingApps ?? [],
            StringComparer.OrdinalIgnoreCase);

        AudioEnabled = audioEnabled;
        

        Exceptions = new HashSet<string>(
            exceptions ?? [],
            StringComparer.OrdinalIgnoreCase);
    }
}