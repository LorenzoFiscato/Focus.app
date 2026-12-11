using Focus.Core.Models;
namespace Focus.Core.Abstractions;

public interface ICommandClassifier
{
    Task<CommandClassification> ClassifyAsync(
        ReadOnlyMemory<float> commandEmbedding,
        CancellationToken ct = default);
}

public interface IMuteClassifier
{
    Task<float> PredictMuteProbabilityAsync(
        ReadOnlyMemory<float> interactionFeatures,
        CancellationToken ct = default);
}