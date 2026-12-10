using Focus.Core.Models;
namespace Focus.Core.Abstractions;

public interface IAiClassifier
{
    Task<CommandClassification> ClassifyCommandAsync(
        ReadOnlyMemory<float> commandEmbedding,
        CancellationToken ct = default);

    Task<float> PredictMuteProbabilityAsync(
        ReadOnlyMemory<float> interactionFeatures,
        CancellationToken ct = default);
}

public readonly record struct CommandClassification(CommanAction Action, float Confidence);