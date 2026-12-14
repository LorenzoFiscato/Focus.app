namespace Focus.Core.Models;

public enum AggressivenessLevel
{
    Prudente,
    Equilibrato,
    Deciso
}

public sealed record Activity
{
    public Guid Id { get; }
    public string Name { get; }
    public string Description { get; }
    public AggressivenessLevel Aggressiveness { get; }
    public IReadOnlySet<string> DistractingApps { get; }
    public bool AudioEnabled { get; }
    public IReadOnlySet<string> Exceptions { get; }

    public Activity(
        Guid id,
        string name,
        string description = "",
        AggressivenessLevel aggressiveness = AggressivenessLevel.Equilibrato,
        IEnumerable<string>? distractingApps = null,
        bool audioEnabled = false,
        IEnumerable<string>? exceptions = null)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Il nome è obbligatorio.", nameof(name));

        Id = id == Guid.Empty ? Guid.NewGuid() : id;
        Name = name.Trim();
        Description = description?.Trim() ?? "";
        Aggressiveness = aggressiveness;
        DistractingApps = new HashSet<string>(distractingApps ?? [], StringComparer.OrdinalIgnoreCase);
        AudioEnabled = audioEnabled;
        Exceptions = new HashSet<string>(exceptions ?? [], StringComparer.OrdinalIgnoreCase);
    }
}