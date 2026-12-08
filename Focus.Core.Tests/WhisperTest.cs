using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Focus.Core.Ai;
using Xunit;
using Xunit.Abstractions;

namespace Focus.Core.Tests;

public class WhisperTests
{
    private readonly ITestOutputHelper _out;
    public WhisperTests(ITestOutputHelper output) => _out = output;

    // === Impostazioni del test sul dataset ===
    // Se gli audio non sono ancora in data/comandi/audio, scrivi qui la cartella che li contiene,
    // ad esempio @"C:\Users\Thermal\Documents\Registrazioni di suoni".
    private static readonly string? AudioDirOverride = null;

    // Etichetta aggiuntiva da accodare al nome del modello per distinguere le prove
    // (es. "+it" se forzi la lingua, "+prompt" se usi il testo iniziale).
    private const string ConfigNote = "";

    // ---------------------------------------------------------------------
    // Nuovo: trascrive tutte le clip di clip.csv e confronta con la frase detta
    // ---------------------------------------------------------------------
    [Fact]
    public async Task TrascriviTuttiGliAudioEConfronta()
    {
        string modelPath = ModelPaths.WhisperModel;
        Assert.True(File.Exists(modelPath), $"Modello non trovato: {modelPath}");

        string comandiDir = TrovaCartellaComandi();
        string csvPath = Path.Combine(comandiDir, "clip.csv");
        string audioDir = AudioDirOverride ?? Path.Combine(comandiDir, "audio");

        Assert.True(File.Exists(csvPath), $"CSV non trovato: {csvPath}");
        Assert.True(Directory.Exists(audioDir), $"Cartella audio non trovata: {audioDir}");

        string config = Path.GetFileNameWithoutExtension(modelPath) + ConfigNote;
        var clips = LeggiClip(csvPath);
        _out.WriteLine($"Clip nel CSV: {clips.Count} | audio: {audioDir} | config: {config}");

        using var stt = new WhisperSpeechToText(modelPath);

        var risultati = new List<Risultato>();
        var mancanti = new List<string>();

        foreach (var clip in clips)
        {
            string input = Path.Combine(audioDir, clip.File);
            if (!File.Exists(input))
            {
                mancanti.Add(clip.File);
                continue;
            }

            string convertito = Path.Combine(Path.GetTempPath(), $"whisper_{Guid.NewGuid():N}.wav");
            try
            {
                await stt.ConvertTo16KhzWavAsync(input, convertito);

                var sw = Stopwatch.StartNew();
                string testo = await stt.TranscribeAsync(convertito);
                sw.Stop();

                string rif = Normalizza(clip.Detto);
                string ip = Normalizza(testo);

                risultati.Add(new Risultato(
                    clip, (testo ?? "").Trim(), Wer(rif, ip), Cer(rif, ip), rif == ip, sw.ElapsedMilliseconds, null));
            }
            catch (Exception ex)
            {
                risultati.Add(new Risultato(clip, "", 1, 1, false, 0, ex.Message));
            }
            finally
            {
                if (File.Exists(convertito))
                    File.Delete(convertito);
            }
        }

        // --- Dettaglio clip per clip ---
        _out.WriteLine("");
        _out.WriteLine($"=== CONFRONTO DETTO / CAPITO ({config}) ===");
        foreach (var r in risultati)
        {
            string esito = r.Errore != null ? "ERRORE " : r.Esatto ? "OK     " : "DIVERSO";
            _out.WriteLine(
                $"{esito} {r.Clip.File,-14} detto: \"{r.Clip.Detto}\" | capito: \"{r.Trascrizione}\" | WER {Pct(r.Wer)} | {r.Ms} ms");
            if (r.Errore != null)
                _out.WriteLine($"        -> {r.Errore}");
        }

        // --- Riepiloghi ---
        _out.WriteLine("");
        Riepilogo("TOTALE", risultati.GroupBy(_ => "tutte le clip"));
        Riepilogo("PER AZIONE", risultati.GroupBy(r => r.Clip.Azione));
        Riepilogo("PER SPLIT", risultati.GroupBy(r => r.Clip.Split));
        Riepilogo("PER DISPOSITIVO", risultati.GroupBy(r => r.Clip.Device));
        Riepilogo("PER RUMORE", risultati.GroupBy(r => r.Clip.Noise));

        if (mancanti.Count > 0)
        {
            _out.WriteLine("");
            _out.WriteLine($"Audio mancanti ({mancanti.Count}): {string.Join(", ", mancanti)}");
        }

        // --- Salvataggio (prima degli Assert, così i risultati parziali non si perdono) ---
        string trascrizioniPath = Path.Combine(comandiDir, "trascrizioni.csv");
        SalvaTrascrizioni(trascrizioniPath, config, risultati);

        string confrontoPath = Path.Combine(comandiDir, $"confronto_{NomeFileSicuro(config)}.csv");
        SalvaConfronto(confrontoPath, risultati);

        _out.WriteLine("");
        _out.WriteLine($"Salvato: {trascrizioniPath}");
        _out.WriteLine($"Salvato: {confrontoPath}");

        // Il test non fallisce per l'accuratezza (è una misura esplorativa),
        // ma solo se mancano file o non esce nessuna trascrizione.
        Assert.True(mancanti.Count == 0, "Audio mancanti: " + string.Join(", ", mancanti));
        Assert.Contains(risultati, r => r.Errore == null && !string.IsNullOrWhiteSpace(r.Trascrizione));
    }

    // =====================================================================
    // Tipi di appoggio
    // =====================================================================
    private sealed record Clip(
        string File, string Speaker, string Device, string Noise,
        string Detto, string Azione, string NomeAtteso, string Split);

    private sealed record Risultato(
        Clip Clip, string Trascrizione, double Wer, double Cer, bool Esatto, long Ms, string? Errore);

    // =====================================================================
    // Cartelle
    // =====================================================================
    private static string TrovaCartellaComandi()
    {
        // Facoltativo: imposta la variabile d'ambiente FOCUS_DATA_DIR sulla cartella "data".
        string? env = Environment.GetEnvironmentVariable("FOCUS_DATA_DIR");
        if (!string.IsNullOrWhiteSpace(env))
            return Path.Combine(env, "comandi");

        // Altrimenti risale dalla cartella di esecuzione finché trova data/comandi.
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            string candidata = Path.Combine(dir.FullName, "data", "comandi");
            if (Directory.Exists(candidata))
                return candidata;
            dir = dir.Parent;
        }

        throw new DirectoryNotFoundException(
            "Cartella data/comandi non trovata risalendo da " + AppContext.BaseDirectory +
            ". Creala nella radice della soluzione oppure imposta FOCUS_DATA_DIR.");
    }

    // =====================================================================
    // Lettura del CSV
    // =====================================================================
    private static List<Clip> LeggiClip(string csvPath)
    {
        var righe = File.ReadAllLines(csvPath, Encoding.UTF8)
            .Where(r => !string.IsNullOrWhiteSpace(r))
            .ToList();
        Assert.True(righe.Count > 1, "Il CSV è vuoto.");

        var intestazione = SplitCsv(righe[0]);

        int Indice(string nome)
        {
            int i = intestazione.FindIndex(h => h.Trim().Equals(nome, StringComparison.OrdinalIgnoreCase));
            Assert.True(i >= 0, $"Colonna '{nome}' non trovata. Intestazione: {string.Join(",", intestazione)}");
            return i;
        }

        int iFile = Indice("file");
        int iSpeaker = Indice("speaker");
        int iDevice = Indice("device");
        int iNoise = Indice("noise");
        int iDetto = Indice("frase_detta");
        int iAzione = Indice("azione");
        int iNome = Indice("nome_atteso");
        int iSplit = Indice("split");

        var clips = new List<Clip>();
        for (int n = 1; n < righe.Count; n++)
        {
            var c = SplitCsv(righe[n]);
            Assert.True(
                c.Count == intestazione.Count,
                $"Riga {n + 1} del CSV: attese {intestazione.Count} colonne, trovate {c.Count} -> {righe[n]}");

            clips.Add(new Clip(
                c[iFile].Trim(), c[iSpeaker].Trim(), c[iDevice].Trim(), c[iNoise].Trim(),
                c[iDetto].Trim(), c[iAzione].Trim(), c[iNome].Trim(), c[iSplit].Trim()));
        }
        return clips;
    }

    private static List<string> SplitCsv(string riga)
    {
        var campi = new List<string>();
        var sb = new StringBuilder();
        bool inVirgolette = false;

        for (int i = 0; i < riga.Length; i++)
        {
            char ch = riga[i];
            if (inVirgolette)
            {
                if (ch == '"')
                {
                    if (i + 1 < riga.Length && riga[i + 1] == '"') { sb.Append('"'); i++; }
                    else inVirgolette = false;
                }
                else sb.Append(ch);
            }
            else if (ch == '"') inVirgolette = true;
            else if (ch == ',') { campi.Add(sb.ToString()); sb.Clear(); }
            else sb.Append(ch);
        }
        campi.Add(sb.ToString());
        return campi;
    }

    private static string CsvQuote(string s) => "\"" + (s ?? "").Replace("\"", "\"\"") + "\"";

    // =====================================================================
    // Confronto dei testi
    // =====================================================================

    // Minuscole, senza accenti, senza punteggiatura, spazi singoli:
    // "Avvia attività studio." e "avvia attivita studio" risultano uguali.
    private static string Normalizza(string? testo)
    {
        if (string.IsNullOrWhiteSpace(testo)) return "";

        string d = testo.ToLowerInvariant().Normalize(NormalizationForm.FormD);
        var sb = new StringBuilder();
        foreach (char ch in d)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(ch) == UnicodeCategory.NonSpacingMark)
                continue;
            sb.Append(char.IsLetterOrDigit(ch) ? ch : ' ');
        }
        return Regex.Replace(sb.ToString(), @"\s+", " ").Trim();
    }

    // Distanza di Levenshtein su una sequenza qualsiasi (parole o caratteri).
    private static int Distanza<T>(IReadOnlyList<T> a, IReadOnlyList<T> b) where T : IEquatable<T>
    {
        var prec = new int[b.Count + 1];
        var corr = new int[b.Count + 1];
        for (int j = 0; j <= b.Count; j++) prec[j] = j;

        for (int i = 1; i <= a.Count; i++)
        {
            corr[0] = i;
            for (int j = 1; j <= b.Count; j++)
            {
                int costo = a[i - 1].Equals(b[j - 1]) ? 0 : 1;
                corr[j] = Math.Min(Math.Min(corr[j - 1] + 1, prec[j] + 1), prec[j - 1] + costo);
            }
            (prec, corr) = (corr, prec);
        }
        return prec[b.Count];
    }

    // Word Error Rate: parole sbagliate / parole della frase detta (può superare 100%).
    private static double Wer(string rif, string ip)
    {
        var r = rif.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var h = ip.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (r.Length == 0) return h.Length == 0 ? 0 : 1;
        return (double)Distanza(r, h) / r.Length;
    }

    // Character Error Rate: più utile del WER sulle frasi di una o due parole.
    private static double Cer(string rif, string ip)
    {
        if (rif.Length == 0) return ip.Length == 0 ? 0 : 1;
        return (double)Distanza(rif.ToCharArray(), ip.ToCharArray()) / rif.Length;
    }

    private static string Pct(double v) =>
        (v * 100).ToString("0", CultureInfo.InvariantCulture) + "%";

    // =====================================================================
    // Riepiloghi e salvataggio
    // =====================================================================
    private void Riepilogo(string titolo, IEnumerable<IGrouping<string, Risultato>> gruppi)
    {
        _out.WriteLine($"--- {titolo} ---");
        foreach (var g in gruppi.OrderBy(g => g.Key))
        {
            int n = g.Count();
            int esatti = g.Count(r => r.Esatto);
            _out.WriteLine(
                $"{g.Key,-24} clip: {n,3} | esatte: {esatti,3} ({Pct((double)esatti / n)}) | " +
                $"WER medio: {Pct(g.Average(r => r.Wer))} | CER medio: {Pct(g.Average(r => r.Cer))} | " +
                $"tempo medio: {g.Average(r => r.Ms):0} ms");
        }
    }

    // Aggiunge le trascrizioni a trascrizioni.csv (file,config,trascrizione),
    // sostituendo solo le righe della stessa configurazione.
    private static void SalvaTrascrizioni(string percorso, string config, IEnumerable<Risultato> risultati)
    {
        var righe = new List<string>();

        if (File.Exists(percorso))
        {
            foreach (var riga in File.ReadAllLines(percorso, Encoding.UTF8).Skip(1))
            {
                if (string.IsNullOrWhiteSpace(riga)) continue;
                var c = SplitCsv(riga);
                if (c.Count >= 2 && c[1] == config) continue;
                righe.Add(riga);
            }
        }

        foreach (var r in risultati.Where(r => r.Errore == null))
            righe.Add($"{r.Clip.File},{CsvQuote(config)},{CsvQuote(r.Trascrizione)}");

        File.WriteAllLines(
            percorso,
            new[] { "file,config,trascrizione" }.Concat(righe),
            new UTF8Encoding(false));
    }

    // Un file di confronto per configurazione, comodo da aprire per analizzare gli errori.
    private static void SalvaConfronto(string percorso, IEnumerable<Risultato> risultati)
    {
        var righe = new List<string>
        {
            "file,speaker,device,noise,split,azione,frase_detta,trascrizione,esatto,wer,cer,ms,errore"
        };

        foreach (var r in risultati)
        {
            righe.Add(string.Join(",",
                r.Clip.File, r.Clip.Speaker, r.Clip.Device, r.Clip.Noise, r.Clip.Split, r.Clip.Azione,
                CsvQuote(r.Clip.Detto), CsvQuote(r.Trascrizione),
                r.Esatto ? "1" : "0",
                r.Wer.ToString("0.00", CultureInfo.InvariantCulture),
                r.Cer.ToString("0.00", CultureInfo.InvariantCulture),
                r.Ms,
                CsvQuote(r.Errore ?? "")));
        }

        File.WriteAllLines(percorso, righe, new UTF8Encoding(false));
    }

    private static string NomeFileSicuro(string nome)
    {
        var invalidi = Path.GetInvalidFileNameChars();
        return string.Concat(nome.Select(c => invalidi.Contains(c) ? '_' : c));
    }
}