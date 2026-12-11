using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Focus.Core.Ai;

public class FeatureBuilder
{
    public static float[] BuildNotificationFeatures(
        ReadOnlySpan<float> notificationEmbedding,
        ReadOnlySpan<float> activityEmbedding)
    {
        if (notificationEmbedding.Length != activityEmbedding.Length)
            throw new ArgumentException("Gli embedding devono avere la stessa dimensione.");

        int d = notificationEmbedding.Length;
        var features = new float[d * 4 + 1];

        // 1. e_n
        notificationEmbedding.CopyTo(features.AsSpan(0, d));

        // 2. e_a
        activityEmbedding.CopyTo(features.AsSpan(d, d));

        // 3. |e_n - e_a|
        var diffSpan = features.AsSpan(d * 2, d);
        TensorPrimitives.Subtract(notificationEmbedding, activityEmbedding, diffSpan);
        TensorPrimitives.Abs(diffSpan, diffSpan);

        // 4. e_n ⊙ e_a
        var prodSpan = features.AsSpan(d * 3, d);
        TensorPrimitives.Multiply(notificationEmbedding, activityEmbedding, prodSpan);

        // 5. coseno
        features[d * 4] = VectorMath.Cosine(notificationEmbedding, activityEmbedding);

        return features;
    }
    
    public static int FeatureLight(int embeddingDimensions) => embeddingDimensions * 4 + 1;
}