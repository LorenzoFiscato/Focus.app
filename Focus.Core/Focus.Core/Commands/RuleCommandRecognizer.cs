using System.Text.RegularExpressions;
using Focus.Core.Models;

namespace Focus.Core.Commands;

/// <summary>
/// Riconoscitore di comandi a REGOLE (parole chiave), senza AI. Deterministico, istantaneo.
/// Serve come riferimento per misurare quanto valore aggiunge il modello, e come possibile primo livello.
/// Ordine delle regole: oggetti estranei -> riprendi -> pausa -> notifiche -> ferma -> avvia -> non capito.
/// </summary>
public sealed class RuleCommandRecognizer
{
    private const RegexOptions O = RegexOptions.CultureInvariant | RegexOptions.Compiled;

    // "ferma la musica", "riprendi la canzone", "avvia una chiamata": comandi su altre cose, non sulle attività.
    // Servono articolo + parola ("inizia musica" invece può essere un'attività chiamata Musica).
    private static readonly Regex OtherThings = new(
        @"(?:\b(?:il|lo|la|i|le|un|uno|una)\s+|\bl')(?:canzone|canzoni|musica|brano|video|film|serie|download|chiamata|registrazione|aggiornamento|backup|playlist|partita|gioco)\b", O);

    private static readonly Regex Resume = new(
        @"\b(?:riprendi|riprendere|riprendiamo|riparti|ripartire|ripartiamo|ricomincia|ricominciare|continua|continuare|continuiamo)\b" +
        @"|\b(?:togli|fine|finisci|esci(?:\s+dalla|\s+da)?)\s+(?:la\s+)?pausa\b", O);

    private static readonly Regex Pause = new(
        @"\b(?:pausa|pause|sospendi|sospendere|sospendiamo)\b", O);

    private static readonly Regex Filtered = new(
        @"\bnotific\w*|\b(?:mi\s+sono\s+perso|mi\s+sono\s+persa|ho\s+perso|mi\s+e\s+sfuggito)\b", O);

    private static readonly Regex Stop = new(
        @"\b(?:ferma|fermare|fermati|fermiamo|stop|stoppa|stoppare|termina|terminare|finisci|finire|concludi|concludere|chiudi|chiudere|interrompi|interrompere|basta|finito|finita|fine)\b", O);

    private static readonly Regex Start = new(
        @"\b(?:avvia|avviare|avviamo|inizia|iniziare|iniziamo|comincia|cominciare|cominciamo|attiva|attivare|attiviamo|parti|partiamo|lancia)\b" +
        @"|\bfai\s+partire\b|\bè\s+ora\s+di\b|\bmodalità\b|\bmodalita\b", O);

    public CommandClassification Classify(string text)
    {
        var action = Decide(TextNormalizer.Normalize(text));
        return new CommandClassification(action, action == CommandAction.non_capito ? 0 : 1, action);
    }

    private static CommandAction Decide(string t)
    {
        if (t.Length == 0 || OtherThings.IsMatch(t)) return CommandAction.non_capito;
        if (Resume.IsMatch(t)) return CommandAction.riprendi_attivita;
        if (Pause.IsMatch(t)) return CommandAction.pausa_attivita;
        if (Filtered.IsMatch(t)) return CommandAction.notifiche_filtrate;
        if (Stop.IsMatch(t)) return CommandAction.ferma_attivita;
        if (Start.IsMatch(t)) return CommandAction.inizia_attivita;
        return CommandAction.non_capito;
    }
}