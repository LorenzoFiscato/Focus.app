using System.Numerics.Tensors;

namespace Focus.Core.Ai;

//Operazioni semplici sui vettori (servono anche per le feature del filtro)
public static class VectorMath
{
    public static float Cosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("I vettori devono avere la stessa lunghezza.");
        
        if(a.IsEmpty || b.IsEmpty) return 0f;
        
        float sim = TensorPrimitives.CosineSimilarity(a, b);
        
        return float.IsNaN(sim) ? 0f : sim;
        
    }
}