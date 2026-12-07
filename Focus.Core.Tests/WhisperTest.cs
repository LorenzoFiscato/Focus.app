using Focus.Core.Ai;
using Xunit;
using Xunit.Abstractions;

namespace Focus.Core.Tests;

public class WhisperTests
{
    private readonly ITestOutputHelper _out;
    public WhisperTests(ITestOutputHelper output) => _out = output;

    [Fact]
    public async Task TrascriviFileAudioDiProva()
    {
        // Usa la tua classe ModelPaths (o metti il percorso diretto del modello .bin)
        string modelPath = ModelPaths.WhisperModel;
        string inputWav = @"C:\Users\Thermal\Documents\Registrazioni di suoni\ferma_attività2.wav";
        string convertedWav = Path.Combine(Path.GetTempPath(), "whisper_temp_16khz.wav");

        Assert.True(File.Exists(modelPath), $"Modello non trovato: {modelPath}");
        Assert.True(File.Exists(inputWav), $"Audio non trovato: {inputWav}");

        using var stt = new WhisperSpeechToText(modelPath);

        try
        {
            _out.WriteLine("Conversione in 16kHz Mono...");
            await stt.ConvertTo16KhzWavAsync(inputWav, convertedWav);

            _out.WriteLine("Trascrizione in corso...");
            string risultato = await stt.TranscribeAsync(convertedWav);

            _out.WriteLine("=== TESTO TRASCRITTO ===");
            _out.WriteLine(risultato);

            Assert.False(string.IsNullOrWhiteSpace(risultato));
        }
        finally
        {
            if (File.Exists(convertedWav))
                File.Delete(convertedWav);
        }
    }
}
