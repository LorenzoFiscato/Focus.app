namespace Focus.Core.Ai;

//Operazioni semplici sui vettori (servono anche per le feature del filtro)
public static class VectorMath
{
    public static float Cosine(float[] a, float[] b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("I vettori devono avere la stessa lunghezza.");

        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }

        if (na == 0 || nb == 0) return 0f;
        return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb)));
    }
}