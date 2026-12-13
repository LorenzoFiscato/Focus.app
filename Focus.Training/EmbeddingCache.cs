using System.Diagnostics;
using Focus.Core.Abstractions;

namespace Focus.Training;

/// <summary>
/// Calcola gli embedding una volta sola e li salva su disco.
/// ATTENZIONE: la cache e' legata al modello (il nome del file la contiene) ma NON alla configurazione
/// dell'embedder (prefisso, normalizzazione, maxTokens, pooling). Se cambi quelle, cancella il file .bin.
/// </summary>
public sealed class EmbeddingCache
{
    private readonly string _path;
    private readonly Dictionary<string, float[]> _vectors = new();

    public int Dimensions { get; private set; }

    public EmbeddingCache(string path)
    {
        _path = path;
        if (File.Exists(path)) Load();
    }

    public float[] Get(string text) => _vectors[text];

    /// <summary>Calcola gli embedding mancanti e stampa il tempo medio per frase.</summary>
    public void Prepare(IEnumerable<string> texts, IEmbedder embedder)
    {
        if (Dimensions != 0 && embedder.Dimensions != Dimensions)
            throw new InvalidOperationException(
                $"La cache ha vettori da {Dimensions} numeri ma l'embedder ne produce {embedder.Dimensions}. " +
                "Cancella il file della cache o usa lo stesso modello.");

        var missing = texts.Distinct().Where(t => !_vectors.ContainsKey(t)).ToList();
        Console.WriteLine($"Embedding: {_vectors.Count} in cache, {missing.Count} da calcolare.");
        if (missing.Count == 0) return;

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < missing.Count; i++)
        {
            var vector = embedder.Embed(missing[i]);
            Dimensions = vector.Length;
            _vectors[missing[i]] = vector;

            if ((i + 1) % 500 == 0 || i == missing.Count - 1)
            {
                Console.WriteLine($"  {i + 1}/{missing.Count}  ({sw.Elapsed.TotalMilliseconds / (i + 1):F0} ms per frase)");
                Save();
            }
        }
    }

    private void Save()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(_path))!);
        var tmp = _path + ".tmp";
        using (var w = new BinaryWriter(File.Create(tmp)))
        {
            w.Write(_vectors.Count);
            w.Write(Dimensions);
            foreach (var (text, vector) in _vectors)
            {
                w.Write(text);
                foreach (var f in vector) w.Write(f);
            }
        }
        File.Move(tmp, _path, overwrite: true);
    }

    private void Load()
    {
        using var r = new BinaryReader(File.OpenRead(_path));
        int count = r.ReadInt32();
        Dimensions = r.ReadInt32();
        for (int i = 0; i < count; i++)
        {
            var text = r.ReadString();
            var vector = new float[Dimensions];
            for (int j = 0; j < Dimensions; j++) vector[j] = r.ReadSingle();
            _vectors[text] = vector;
        }
    }
}