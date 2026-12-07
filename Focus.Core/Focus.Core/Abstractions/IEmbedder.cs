namespace Focus.Core.Abstractions;

//Trasforma un testo in un vettore di significato
public interface IEmbedder
{
    //Lunghezza del vettore restituito (384 per MiniLM)
    int Dimensions { get; }

    float[] Embed(string text);
}