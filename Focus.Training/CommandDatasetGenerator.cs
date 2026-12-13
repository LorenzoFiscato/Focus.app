using System.Globalization;
using System.Text;

namespace Focus.Training;

/// <summary>
/// Genera il dataset testuale per l'AI dei comandi (testo -> azione).
///
/// Azioni (7 classi): inizia_attivita, ferma_attivita, stato_attivita, pausa_attivita,
/// riprendi_attivita, notifiche_filtrate, non_capito.
/// Non esistono durate: "prolunga", "elenco attivita'" e "quanto manca" NON sono azioni e
/// finiscono tra i negativi (non_capito), cosi' il modello non li forza sull'azione piu' vicina.
///
/// La divisione train / validazione / test e' PER TEMPLATE e PER NOME DI ATTIVITA':
/// nel test compaiono template e nomi che nel training non esistono.
/// Il generatore e' deterministico (stesso seed = stesso dataset).
/// </summary>
public static class CommandDatasetGenerator
{
    public const string Start = "inizia_attivita";
    public const string Stop = "ferma_attivita";
    public const string Status = "stato_attivita";
    public const string Pause = "pausa_attivita";
    public const string Resume = "riprendi_attivita";
    public const string Filtered = "notifiche_filtrate";
    public const string Unknown = "non_capito";

    public sealed record Options(
        int Seed = 42,
        int TrainPerClass = 600,
        int ValPerClass = 100,
        int TestPerClass = 100,
        double NoiseRate = 0.15,
        double UnknownMultiplier = 2.0);

    private enum Split { Test, Val, Train }

    // ---------------------------------------------------------------------------------
    // Template. {n} = nome dell'attivita'. Il testo viene poi normalizzato (minuscolo,
    // niente punteggiatura), quindi qui si scrive in modo naturale.
    // ---------------------------------------------------------------------------------
    private static readonly Dictionary<string, string[]> Templates = new()
    {
        [Start] = new[]
        {
            "inizia attività {n}", "avvia attività {n}", "attiva attività {n}", "comincia attività {n}",
            "inizia modalità {n}", "avvia modalità {n}", "attiva modalità {n}", "comincia modalità {n}",
            "inizia l'attività {n}", "avvia l'attività di {n}", "attiva la modalità {n}",
            "parti con {n}", "parti con la modalità {n}", "metti la modalità {n}", "metti modalità {n}",
            "imposta la modalità {n}", "iniziamo con {n}", "avvia {n}", "inizia {n}", "attiva {n}",
            "comincia {n}", "voglio iniziare {n}", "voglio fare {n}", "è ora di {n}", "passa a {n}",
            "vai in modalità {n}", "entra in modalità {n}",
            // senza nome: l'app chiedera' quale attivita'
            "inizia attività", "avvia attività", "inizia", "avvia", "comincia", "attiva la modalità",
            "avvia una modalità", "parti con l'attività",
        },
        [Stop] = new[]
        {
            "ferma attività", "ferma l'attività", "ferma", "stop", "stop attività", "basta", "basta così",
            "termina", "termina attività", "termina l'attività", "finisci", "finisci l'attività",
            "interrompi", "interrompi l'attività", "interrompi attività attuale", "smetti",
            "smetti l'attività", "chiudi l'attività", "chiudi attività", "fermati", "ferma tutto",
            "disattiva attività", "disattiva la modalità", "esci dalla modalità", "esci dall'attività",
            "ho finito", "ho finito l'attività", "concludi l'attività",
        },
        [Status] = new[]
        {
            "stato attività", "stato dell'attività", "dimmi lo stato", "dimmi lo stato dell'attività",
            "a che punto sono", "a che punto sono con l'attività", "come sta andando l'attività",
            "che attività è attiva", "quale attività è in corso", "che attività sto facendo",
            "cosa sto facendo", "c'è un'attività attiva", "da quanto tempo sono in attività",
            "qual è l'attività attuale", "in che modalità sono", "quale modalità è attiva",
        },
        [Pause] = new[]
        {
            "pausa", "pausa attività", "metti in pausa", "metti in pausa l'attività",
            "metti in pausa la modalità", "sospendi", "sospendi l'attività", "fai una pausa",
            "facciamo una pausa", "prendiamo una pausa", "voglio fare una pausa", "mettiamo in pausa",
            "attività in pausa", "pausa dall'attività",
        },
        [Resume] = new[]
        {
            "riprendi", "riprendi attività", "riprendi l'attività", "riprendiamo", "riprendiamo l'attività",
            "ricomincia", "ricomincia l'attività", "continua", "continua l'attività", "riattiva l'attività",
            "riprendi adesso", "torna all'attività", "togli la pausa", "fine pausa", "esci dalla pausa",
            "ho finito la pausa", "basta pausa","termina pausa"
        },
        [Filtered] = new[]
        {
            "notifiche filtrate", "leggi le notifiche filtrate", "mostra le notifiche filtrate",
            "cosa mi sono perso", "cosa ho perso", "che notifiche ho perso", "leggi cosa mi sono perso",
            "che notifiche sono state silenziate", "leggi le notifiche silenziate", "notifiche silenziate",
            "ci sono notifiche", "ho ricevuto notifiche", "dimmi le notifiche", "riepilogo delle notifiche",
            "cosa è stato silenziato", "mostrami le notifiche silenziate", "quante notifiche ho ricevuto",
            "quante notifiche hai silenziato",
        },
        [Unknown] = new[]
        {
            // domande e comandi generici
            "che ore sono", "come va", "che tempo fa", "che giorno è oggi", "chiama mamma", "scrivi a marco",
            "metti la musica", "apri whatsapp", "imposta una sveglia", "accendi la luce", "aumenta il volume",
            "abbassa il volume", "raccontami una barzelletta", "come ti chiami", "cosa sai fare",
            // frammenti e parole sole
            "ciao", "grazie", "sì", "no", "boh", "ok", "allora", "mhm", "attività", "modalità", "la modalità",
            // comandi di altre app con le stesse parole (negativi difficili)
            "ferma la musica", "metti in pausa la musica", "riprendi la canzone", "avvia la navigazione",
            "interrompi il download", "inizia una chiamata","avvia navigazione","comincia navigazione","termina navigazione","apri whatsapp",
            // azioni che l'app NON supporta (niente durate, niente elenco, niente gestione)
            "aggiungi dieci minuti", "aggiungi un quarto d'ora", "prolunga l'attività", "allunga l'attività",
            "quanto manca alla fine", "quanto tempo manca", "quali attività ho", "elenca le attività",
            "che attività ci sono", "mostrami tutte le attività", "cancella l'attività", "elimina l'attività",
            "crea una nuova attività", "modifica l'attività",
        },
    };

    // Nomi di attivita' (vengono divisi tra train / val / test: nel test ci sono nomi mai visti).
    private static readonly string[] Names =
    {
        "studio", "lavoro", "sonno", "palestra", "allenamento", "corsa", "yoga", "lettura", "deep work",
        "cucina", "cena", "cena in famiglia", "guida", "viaggio", "riunione", "meditazione", "scrittura",
        "programmazione", "esame", "ripasso", "compiti", "pittura", "musica", "chitarra", "pianoforte",
        "giardinaggio", "pulizie", "relax", "film", "gioco", "videogiochi", "riposo", "nuoto",
        "camminata", "ciclismo", "stretching", "preghiera", "studio notte", "studio mattina",
        "lavoro profondo", "lezione", "tesi", "progetto", "concentrazione", "lettura serale", "famiglia",
        "amici", "pranzo", "colazione", "riposino", "disegno", "fotografia", "cucito", "bricolage",
        "scacchi", "inglese", "matematica", "università", "ufficio", "casa", "weekend", "sera",
        // piu' nomi: il modello deve imparare a IGNORARE il nome e funzionare con quelli mai visti
        "fisica", "chimica", "biologia", "storia", "filosofia", "letteratura", "latino", "statistica",
        "economia", "diritto", "anatomia", "informatica", "algoritmi", "basi di dati", "analisi", "geometria",
        "spagnolo", "tedesco", "francese", "scrittura creativa", "blog", "podcast", "montaggio video",
        "grafica", "design", "revisione codice", "sviluppo", "email", "report", "presentazione", "colloquio",
        "brainstorming", "pianificazione", "contabilità", "telefonate", "clienti", "formazione", "corso online",
        "webinar", "laboratorio", "tirocinio", "seminario", "pesi", "cardio", "crossfit", "pilates", "boxe",
        "calcio", "basket", "tennis", "padel", "arrampicata", "escursione", "trekking", "sci", "surf", "danza",
        "canto", "batteria", "violino", "ukulele", "composizione", "ascolto", "ricamo", "maglia", "modellismo",
        "puzzle", "origami", "orto", "piante", "cura della casa", "bucato", "spesa", "riordino",
        "bilancio familiare", "tasse", "burocrazia", "viaggio in treno", "viaggio in auto", "pendolarismo",
        "sonno profondo", "nanna", "pisolino", "notte", "mattina", "pomeriggio", "tempo con i figli",
        "compiti dei bambini", "giochi da tavolo", "cena con amici", "aperitivo", "festa", "cinema",
        "serie tv", "teatro", "museo", "visita", "appuntamento", "lavoro creativo", "studio di gruppo",
        "preparazione esame", "ripasso notturno", "lettura veloce", "scrittura tesi",
    };

    private static readonly string[] Prefixes =
        { "per favore ", "puoi ", "potresti ", "ok ", "senti ", "ehi ", "allora ", "dai " };

    private static readonly string[] Suffixes =
        { " per favore", " grazie", " adesso", " ora", " subito" };

    // Per le domande ("da quanto tempo sono in attività", "cosa mi sono perso"): niente "puoi", "adesso", "subito".
    private static readonly string[] LightPrefixes = { "ok ", "senti ", "ehi ", "allora ", "dai " };
    private static readonly string[] LightSuffixes = { " per favore", " grazie" };

    // Errori tipici (verbi che cambiano forma, come "termina" -> "termino").
    private static readonly Dictionary<string, string> VerbSwaps = new()
    {
        ["termina"] = "termino", ["inizia"] = "iniziamo", ["avvia"] = "avvio", ["ferma"] = "fermo",
        ["riprendi"] = "riprendo", ["smetti"] = "smetto", ["comincia"] = "cominciamo",
        ["attiva"] = "attivo", ["interrompi"] = "interrompo", ["finisci"] = "finisco",
        ["sospendi"] = "sospendo", ["continua"] = "continuo", ["ricomincia"] = "ricomincio",
        ["chiudi"] = "chiudo", ["disattiva"] = "disattivo", ["mostra"] = "mostro", ["leggi"] = "leggo",
    };

    private static readonly (string From, string To)[] ArticleDrops =
    {
        ("l'attività", "attività"), ("la modalità", "modalità"), ("le notifiche", "notifiche"),
        ("la pausa", "pausa"), ("dell'attività", "attività"),
    };

    // ---------------------------------------------------------------------------------

    public static void Generate(string outDir, Options? options = null)
    {
        var o = options ?? new Options();
        var rng = new Random(o.Seed);
        Directory.CreateDirectory(outDir);

        // 1. Divisione UNA volta sola: per template e per nome.
        var nameSplit = SplitItems(Names, rng);
        var templateSplit = Templates.ToDictionary(kv => kv.Key, kv => SplitItems(kv.Value, rng));

        var used = new HashSet<string>();   // testi gia' usati in QUALSIASI split/classe: niente duplicati
        var report = new StringBuilder();
        report.AppendLine("REPORT DATASET COMANDI");
        report.AppendLine($"seed={o.Seed}  rumore={o.NoiseRate:P0}");
        report.AppendLine();

        foreach (var split in new[] { Split.Test, Split.Val, Split.Train })
        {
            var rows = new List<(string Text, string Label)>();
            report.AppendLine($"=== {split} ===");
            report.AppendLine($"nomi attività: {string.Join(", ", nameSplit[split])}");

            foreach (var label in Templates.Keys)
            {
                int target = TargetFor(split, label, o);
                var texts = GenerateTexts(label, templateSplit[label][split], nameSplit[split], target, o.NoiseRate, used, rng);
                foreach (var t in texts)
                {
                    used.Add(t);
                    rows.Add((t, label));
                }

                string warn = texts.Count < target ? $"  <-- meno del previsto ({target}): servono più template" : "";
                report.AppendLine($"{label,-20} template={templateSplit[label][split].Count,3}  frasi={texts.Count,4}{warn}");
                Console.WriteLine($"{split,-5} {label,-20} {texts.Count,4} / {target}");
            }

            Shuffle(rows, rng);
            WriteCsv(Path.Combine(outDir, $"comandi_{split.ToString().ToLowerInvariant()}.csv"), rows);
            report.AppendLine();
        }

        report.AppendLine("=== TEMPLATE PER SPLIT ===");
        foreach (var label in Templates.Keys)
        foreach (var split in new[] { Split.Test, Split.Val })
            report.AppendLine($"{label} / {split}: {string.Join(" | ", templateSplit[label][split])}");

        File.WriteAllText(Path.Combine(outDir, "comandi_report.txt"), report.ToString(), new UTF8Encoding(false));
        Console.WriteLine($"Salvato in: {Path.GetFullPath(outDir)}");
    }

    private static int TargetFor(Split split, string label, Options o)
    {
        int baseCount = split switch
        {
            Split.Train => o.TrainPerClass,
            Split.Val => o.ValPerClass,
            _ => o.TestPerClass,
        };
        return label == Unknown ? (int)(baseCount * o.UnknownMultiplier) : baseCount;
    }

    private static List<string> GenerateTexts(
        string label, IReadOnlyList<string> templates, IReadOnlyList<string> names, int target,
        double noiseRate, HashSet<string> used, Random rng)
    {
        var result = new HashSet<string>();
        int attempts = 0, maxAttempts = target * 60;

        while (result.Count < target && attempts++ < maxAttempts)
        {
            var template = templates[rng.Next(templates.Count)];
            var text = template.Contains("{n}")
                ? template.Replace("{n}", names[rng.Next(names.Count)])
                : template;

            text = Decorate(text, rng, label);
            if (rng.NextDouble() < noiseRate) text = AddNoise(text, rng);
            text = Normalize(text);

            if (text.Length == 0 || used.Contains(text)) continue;
            result.Add(text);
        }

        return result.ToList();
    }

    private static Dictionary<Split, List<string>> SplitItems(IReadOnlyList<string> items, Random rng)
    {
        var shuffled = items.OrderBy(_ => rng.Next()).ToList();
        int n = shuffled.Count;
        int nTest = Math.Max(2, (int)Math.Round(n * 0.15));
        int nVal = Math.Max(2, (int)Math.Round(n * 0.15));
        if (nTest + nVal >= n)
            throw new InvalidOperationException("Troppo pochi elementi per dividere in train/val/test.");

        return new Dictionary<Split, List<string>>
        {
            [Split.Test] = shuffled.Take(nTest).ToList(),
            [Split.Val] = shuffled.Skip(nTest).Take(nVal).ToList(),
            [Split.Train] = shuffled.Skip(nTest + nVal).ToList(),
        };
    }

    // Cortesia davanti e dietro alla frase ("per favore", "grazie", ...).
    private static string Decorate(string text, Random rng, string label)
    {
        // Le domande e i negativi non vogliono cortesie da imperativo: "puoi da quanto tempo sono in attività subito"
        // non e' una frase reale e confonde il modello.
        bool light = label is Status or Filtered or Unknown;
        var prefixes = light ? LightPrefixes : Prefixes;
        var suffixes = light ? LightSuffixes : Suffixes;

        if (rng.NextDouble() < 0.30) text = prefixes[rng.Next(prefixes.Length)] + text;
        if (rng.NextDouble() < 0.20) text += suffixes[rng.Next(suffixes.Length)];
        return text;
    }

    // ---- rumore: una sola modifica per frase, il significato non cambia ----

    private static string AddNoise(string text, Random rng)
    {
        switch (rng.Next(4))
        {
            case 0: return SwapVerb(text);
            case 1: return DropArticle(text);
            case 2: return StripAccents(text);   // "attivita" senza accento, tipico di chi scrive a tastiera
            default: return Typo(text, rng);
        }
    }

    private static string SwapVerb(string text)
    {
        var words = text.Split(' ');
        for (int i = 0; i < words.Length; i++)
        {
            if (VerbSwaps.TryGetValue(words[i], out var alt))
            {
                words[i] = alt;
                break;
            }
        }
        return string.Join(' ', words);
    }

    private static string DropArticle(string text)
    {
        foreach (var (from, to) in ArticleDrops)
            if (text.Contains(from)) return text.Replace(from, to);
        return text;
    }

    private static string StripAccents(string text)
    {
        var decomposed = text.Normalize(NormalizationForm.FormD);
        var sb = new StringBuilder(decomposed.Length);
        foreach (var c in decomposed)
            if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)
                sb.Append(c);
        return sb.ToString().Normalize(NormalizationForm.FormC);
    }

    private static string Typo(string text, Random rng)
    {
        var words = text.Split(' ');
        var candidates = Enumerable.Range(0, words.Length).Where(i => words[i].Length >= 5).ToList();
        if (candidates.Count == 0) return text;

        int wi = candidates[rng.Next(candidates.Count)];
        var chars = words[wi].ToList();
        int p = rng.Next(1, chars.Count - 1);          // 1 .. Count-2, quindi p+1 esiste sempre

        switch (rng.Next(3))
        {
            case 0: (chars[p], chars[p + 1]) = (chars[p + 1], chars[p]); break;   // lettere scambiate
            case 1: chars.RemoveAt(p); break;                                       // lettera mancante
            default: chars.Insert(p, chars[p]); break;                              // lettera doppia
        }

        words[wi] = new string(chars.ToArray());
        return string.Join(' ', words);
    }

    /// <summary>
    /// Minuscolo, senza punteggiatura, spazi puliti. Va tenuta UGUALE al TextNormalizer del core
    /// (quando c'e', usare quello: se differiscono, il modello vede un testo diverso da quello dell'app).
    /// </summary>
    public static string Normalize(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var c in text.ToLowerInvariant())
            sb.Append(char.IsLetterOrDigit(c) || c == '\'' ? c : ' ');
        return string.Join(' ', sb.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries));
    }

    private static void Shuffle<T>(List<T> list, Random rng)
    {
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }

    private static void WriteCsv(string path, List<(string Text, string Label)> rows)
    {
        using var w = new StreamWriter(path, false, new UTF8Encoding(false));
        w.WriteLine("text,label");
        foreach (var (text, label) in rows)
            w.WriteLine($"\"{text.Replace("\"", "\"\"")}\",{label}");
    }
}