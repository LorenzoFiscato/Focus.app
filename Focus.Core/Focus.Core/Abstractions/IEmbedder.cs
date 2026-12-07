namespace Focus.Core.Abstractions;

// Trasforma un testo in un vettore di significato (1024 per BGE-M3)
public interface IEmbedder
{
    int Dimensions { get; }

    float[] Embed(string text);
}