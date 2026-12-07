namespace Focus.Core.Abstractions;

public interface ISpeechToText
{
    Task<string> TranscribeAsync(string audioPath, CancellationToken ct = default, string language = "it");
    Task<string> ConvertTo16KhzWavAsync(string inputAudioPath, string outputWavPath, CancellationToken ct = default);
}