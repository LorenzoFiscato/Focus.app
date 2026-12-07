namespace Focus.Core.Tests;

//Trova la cartella models/ risalendo dalla cartella dei test fino alla radice del repository
public static class ModelPaths
{
    public static string Models { get; } = Trova();

    public static string EmbeddingModel => Path.Combine(Models, "embedding", "model.int8.onnx");
    public static string EmbeddingTokenizer => Path.Combine(Models, "embedding", "sentencepiece.bpe.model");
    public static string WhisperModel => Path.Combine(Models, "whisper", "ggml-small-q5_1.bin");

    private static string Trova()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "models")))
            dir = dir.Parent;

        return dir is null
            ? throw new DirectoryNotFoundException("Cartella models/ non trovata risalendo da " + AppContext.BaseDirectory)
            : Path.Combine(dir.FullName, "models");
    }
}