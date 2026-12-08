using Focus.Core.Abstractions;
using NAudio.Wave;

namespace Focus.Core.Ai;

public sealed class WhisperSpeechToText : ISpeechToText, IDisposable
{
    private readonly Whisper.net.WhisperFactory _factory;

    public WhisperSpeechToText(string ggmlModelPath)
    {
        _factory = Whisper.net.WhisperFactory.FromPath(ggmlModelPath);
    }

    public Task<string> ConvertTo16KhzWavAsync(
        string inputAudioPath,
        string outputWavPath,
        CancellationToken ct = default)
    {
        return Task.Run(() =>
        {
            ct.ThrowIfCancellationRequested();

            var targetFormat = new WaveFormat(16000, 16, 1); // 16 kHz, 16-bit, mono

            using var reader = new AudioFileReader(inputAudioPath);
            using var resampler = new MediaFoundationResampler(reader, targetFormat)
            {
                ResamplerQuality = 60
            };

            WaveFileWriter.CreateWaveFile(outputWavPath, resampler);
            return outputWavPath;
        }, ct);
    }

    public async Task<string> TranscribeAsync(
        string audioPath,
        CancellationToken ct = default,
        string language = "it")
    {
        var builder = _factory.CreateBuilder()
            .WithLanguage(language)
            .WithPrompt("Inizia attività, ferma attività, stato attività, inizia modalità, smetti attività, comincia modalità, pausa, stop, riprendi, modalità, interrompi, basta");
        

        using var processor = builder.Build();
        await using var fileStream = File.OpenRead(audioPath);

        var sb = new System.Text.StringBuilder();
        await foreach (var segment in processor.ProcessAsync(fileStream, ct))
        {
            sb.AppendLine(segment.Text.Trim());
        }

        return sb.ToString().Trim();
    }

    public void Dispose() => _factory.Dispose();
}