# Hestia

Die [native Hestia-App für macOS](../../apps/HestiaMac/README.md) nutzt
denselben Assistentenkern über Swift. Die folgenden Befehle starten die
separate Browser-Demo.

Hestia ist ein lokaler Sprach- und Textassistent. Er schaltet und dimmt
Lampen, beantwortet Fragen mit einem optionalen lokalen Chatmodell,
durchsucht die eigene Wissensdatenbank und kann ausdrücklich
angeforderte Wikipedia- und Websuchen mit Quellen beantworten. Die
Standardkonfiguration startet im Textmodus mit simulierten Lampen.

## Hestia 0.3.0 im Heimnetz

Der Mac hält die Modelle auch bei geschlossenem Fenster bereit. Unter
**Zuhause** kannst du den Start bei der Anmeldung, Mikrofon, Sprachausgabe,
Satelliten und die optionale lokale Weboberfläche einstellen. „Nur lokal“
deaktiviert Wikipedia und Websuche. Der Modelldownload ist in diesem Modus
gesperrt. Lokale Modellimporte und konfigurierte Hausautomatisierung bleiben
verfügbar. Die [Anleitung für iPad und iPhone](../../apps/HestiaSatellite/README.md)
erklärt Kopplung, Aktivierung und Zugriffsrechte.

Mit aktivierter lokaler Weboberfläche nutzt auch die CLI den laufenden Mac.
Der folgende Aufruf startet keine eigene Modellinstanz.

```sh
cd cmd/hestia
go run . -ask 'Wie warm ist es im Wohnzimmer?'
```

### openHAB 5

Unter „Zuhause“ die HTTPS-Adresse ohne `/rest` und einen API-Token eingeben,
Zugang prüfen, Items auswählen und die Räume kontrollieren. Für eine
Installation auf demselben Rechner ist auch `http://127.0.0.1:8080`
möglich. Für den separaten CLI-Server den Token über
`HESTIA_OPENHAB_TOKEN` bereitstellen. Das Beispiel zeigt die Konfiguration
ohne Geheimnisse.

```json
{
  "local_only": true,
  "room_aliases": {"Kuchl": "Küche"},
  "openhab": {
    "Endpoint": "https://openhab.local:8443",
    "Persistence": true,
    "Items": [
      {"Item": "KitchenLight", "Feedback": "KitchenLightStatus", "Control": true,
       "Room": "Küche", "Name": "Insel", "Aliases": ["Kochinsel"]},
      {"Item": "KitchenTemperature", "Room": "Küche"},
      {"Item": "MainMeter", "Room": "Haus"}
    ]
  },
  "scenes": {
    "Abend": [{"target": "Insel", "room": "Küche", "action": "on"}]
  }
}
```

- Nur ausgewählte Items sind verfügbar. Die Steuerung ist standardmäßig
  gesperrt. Bei unklarer Semantik den Raum explizit setzen. Das optionale
  Feld `Sensitive` verlangt lokale Bestätigung. Auch mit Steuerrecht können
  Satelliten solche Geräte nicht schalten.
- Hestia sendet pro Ziel einen Befehl und prüft das separate Rückmelde-Item
  desselben Typs. Dieses muss tatsächliche Geräterückmeldungen liefern.
  Ohne Rückmeldung oder bei Zeitüberschreitung bleibt das Ergebnis
  `outcome_unknown`. Vor einem neuen Befehl den Zustand prüfen.
  Die [openHAB-REST-Dokumentation](https://www.openhab.org/docs/configuration/restdocs.html)
  und die [Ereignistypen](https://www.openhab.org/docs/developer/utils/events.html)
  beschreiben die zugrunde liegenden Schnittstellen.
- Die Präfixe `oh:`, `ha:` und `sim:` unterscheiden Plattformen. Wenn
  zwei Integrationen dasselbe Gerät veröffentlichen, wähle es nur einmal
  aus oder hinterlege etwa `"mirrors":{"ha:light.island":"oh:KitchenLight"}`.
  Der linke Eintrag verliert seinen Ausführungspfad. `sensitive_devices`
  akzeptiert eine Liste vollständiger IDs.
- Ohne reales System startet das Demohaus. `"simulator":true` ergänzt es
  bei Bedarf auch neben realen Geräten. „Aktiviere Szene Abend“ erfordert
  Bestätigung. `"model_planner":true` erlaubt einem konfigurierten lokalen
  Chatmodell, bis zu sechs Lichtaktionen zur Bestätigung vorzuschlagen.
- Persistenzabfragen verwenden die lokale Zeitzone des Macs. Die letzte Nacht
  reicht von 22 bis 6 Uhr, der Morgen beginnt um 6 Uhr. Der Energieverbrauch
  ist die Differenz eines kumulativen Zählers in Wh oder kWh. Lücken von
  mehr als 15 Minuten an den Intervallgrenzen, Zählerrücksetzungen und
  abgeschnittene Ergebnisse verhindern die Berechnung. Für den letzten
  Öffnungsvorgang sucht Hestia bis zu 30 Tage nach einem Zustandswechsel.
  Das Demohaus erzeugt synthetische Temperatur- und Verbrauchskurven.

## Start

Hestia ist ein separates Go-Modul. Es benötigt Go 1.27.3 oder neuer und einen
tinyRAG-Checkout neben GopherLLM. Für persistente Wissensdatenbanken muss
dieser Checkout WAL-Datenbanken über `WALManager.Checkpoint` speichern.
Hestia nutzt tinySQL v0.74.0.

```text
workspace/
  GopherLLM/cmd/hestia/
  tinyRAG/
```

```sh
cd cmd/hestia
go test ./...
go run .
```

Öffne [Hestia auf diesem Rechner](http://127.0.0.1:8787). Probiere
„Schalte die Stehlampe im Wohnzimmer ein“ oder
„Mach die Lampe in der Küche an“. Die Helligkeit änderst du mit
„Dimme die Stehlampe im Wohnzimmer auf 30 Prozent“. Bei mehreren passenden
Geräten fragt Hestia nach. Gruppenaktionen brauchen eine Bestätigung.

## Sprachmodelle und Aktivierungswort

Voxtral, Phonon und Whisper bleiben lokal geladen. Sie nutzen denselben Sprachkern
wie die Swift-Bindung.

```sh
go run . -voxtral-model /pfad/zu/voxtral-realtime.gguf
go run . -phonon-model /pfad/zu/model.fermion
go run . -whisper-model /pfad/zu/ggml-base.bin -whisper-language de
```

Auf Apple Silicon aktiviert `go run -tags metal . …` die verfügbaren
Metal-Pfade für Voxtral und lokale Chatmodelle. Für ein entpacktes
Phonon-Modell liegt `config.json` neben `model.fermion`.
[Phonon-Modellformat](../../docs/phonon.md)

Whisper verwendet `-whisper-language auto` als Voreinstellung. Im JSON
wählst du `"backend": "whisper"`, setzt `model_path` auf das lokale
GGML-F16/F32-Modell und kannst `"language": "de"` ergänzen.
[Native Whisper-Inferenz](../../docs/generation.md#whisper-transcription)

Klicke **Aufnehmen** für einen einzelnen Befehl oder **Zuhören aktivieren**
für den Aktivierungsmodus. Bei einer manuellen Aufnahme zeigt der Browser
die Dauer an und sendet den Clip erst mit **Aufnahme abschließen**. Mit
**Abbrechen** kannst du die Aufnahme verwerfen. Sage im Aktivierungsmodus
etwa „Computer, schalte die Stehlampe im Wohnzimmer ein“. Der Befehl kann
auch nach einer Pause von bis zu drei Sekunden beginnen. In diesem Fall
prüft das lokale Sprachmodell das Aktivierungswort zusammen mit dem Befehl
erneut. Beide Aufnahmen dürfen zusammen höchstens acht Sekunden dauern,
einschließlich Vorlauf und Stille am Ende.

Das Aktivierungswort muss am Satzanfang stehen. „Computer-Spiel“ löst
„Computer“ nicht aus. Bei mehrteiligen Ausdrücken ist ein Komma zwischen
den Wörtern erlaubt, ein Satzende unterbricht die Erkennung.

Ändere das Wort über `-listen-word "Hallo Nova"` oder `listen_word` in der Konfiguration.
Ein leerer Wert deaktiviert den Aktivierungsmodus. Die Erkennung hängt vom
Sprachmodell, der Aussprache und dem Mikrofon ab. Beim Tabwechsel stoppt
das Zuhören. Die optionale Sprachausgabe nutzt eine als lokal gemeldete
deutsche Systemstimme des Browsers.

## Wiki, Web und Dokumente

Wikipedia und Websuche sind einzeln zuschaltbar. Hestia sendet bei einem
expliziten Suchbefehl den Suchbegriff an den jeweiligen Dienst. Wikipedia
erhält dabei die üblichen Netzwerkdaten. Die SearXNG-Instanz kann die
Anfrage an ihre konfigurierten Suchmaschinen weiterleiten. Trefferseiten
werden geöffnet, wenn du im Browser einen Quellenlink anklickst.

```json
{
  "listen_word": "Computer",
  "speech": {
    "backend": "phonon",
    "model_path": "/pfad/zu/model.fermion"
  },
  "research": {
    "wikipedia": true,
    "wiki_language": "de",
    "web_endpoint": "http://127.0.0.1:8888/search"
  }
}
```

Speichere die Konfiguration z. B. als `hestia.json` und starte
`go run . -config hestia.json`. Bei Voxtral oder Phonon verwende
`"backend": "voxtral"` bzw. `"backend": "phonon"` und `model_path`.
Lass `web_endpoint` weg, wenn du nur Wikipedia möchtest. SearXNG benötigt
`json` unter `search.formats`. Für entfernte Instanzen ist HTTPS erforderlich.

- **Wikipedia** – „Wikipedia: Ada Lovelace“ oder „Suche auf Wikipedia nach Ada Lovelace“.
- **Web** – „Websuche: Fahrplan Hamburg“ oder „Suche im Internet nach Fahrplan Hamburg“.
- **Eigene Dokumente** – Eine bestehende Hestia-Wissensdatenbank unter
  `data_dir/knowledge.db` lässt sich mit `-embed-model /pfad/zu/embedding.gguf`
  lokal durchsuchen. Beispiel: „Was sagen meine Unterlagen über Resturlaub?“

[SearXNG Search API](https://docs.searxng.org/dev/search_api.html) ·
[MediaWiki REST API](https://www.mediawiki.org/wiki/API:REST_API/Reference#Search_pages)

Für allgemeine Fragen kannst du mit `-chat-model /pfad/zu/chat.gguf` oder
`chat_model_path` ein lokales Chatmodell wie Ministral laden. Das Modell
bekommt die aktuelle Frage. Die Antwort wird als Text angezeigt und kann
bei aktivierter Sprachausgabe vorgelesen werden. Modellantworten können
keine Geräteaktionen auslösen.

## Echte Lampen über Home Assistant

Setze `HESTIA_HA_TOKEN` auf ein Home-Assistant-Zugriffstoken und ergänze
`home_assistant` in der JSON-Konfiguration. Mit diesem Eintrag ersetzt die
explizite Geräteliste die Demo-Lampen. Verwende die tatsächlichen
`light.*`-IDs aus Home Assistant. Hestia prüft nach einem Schaltbefehl den
gemeldeten Zustand.

```json
{
  "home_assistant": {
    "endpoint": "https://homeassistant.example",
    "lights": [
      {"id": "light.stehlampe", "name": "Stehlampe", "room": "Wohnzimmer"}
    ]
  }
}
```

Eine auf demselben Rechner laufende Instanz kann auch per Loopback-HTTP
erreicht werden, etwa unter `http://127.0.0.1:8123`. Der Adapter unterstützt
Lampen. Die Einbindung von HomeKit-Geräten erfolgt bei Bedarf in Home
Assistant. [Home Assistant REST API](https://contributors.home-assistant.io/core/internals/rest-api/) ·
[HomeKit Device](https://www.home-assistant.io/integrations/homekit_controller/)

## Datenschutz

- Die Weboberfläche und API sind nur über Loopback erreichbar. Die API
  akzeptiert gleichursprüngliche Browserzugriffe und lokale Clients. Sie
  vertraut den Benutzern und Programmen mit Zugriff auf den Rechner.
- Das Mikrofon ist standardmäßig aus. Der Browser passt den Pegelfilter an
  das Hintergrundgeräusch an und hält einen kurzen Vorlauf für den Wortanfang.
  Nach einer Sprechpause sendet er den Abschnitt an den lokalen Hestia-Prozess.
  Das lokale Sprachmodell prüft das Aktivierungswort. Hestia verarbeitet
  Rohaufnahmen im Arbeitsspeicher und legt dafür keine Dateien an.
- Der Befehlsverlauf liegt standardmäßig im RAM. Mit
  `"persist_history": true` wird der Verlauf einschließlich Befehlstext in
  `data_dir/journal.jsonl` gespeichert. `data_dir` ist standardmäßig
  `./hestia-data`. Eine bereits vorhandene Verlaufsdatei bleibt auf der Platte.
- Web, Wikipedia und echte Geräte sind ab Werk deaktiviert. Die
  Weboberfläche lädt ihre Assets vom lokalen Hestia-Prozess.

`go test ./...` im Hauptrepo überspringt dieses verschachtelte Modul.
Für Hestias Tests führe den Befehl zusätzlich in `cmd/hestia` aus.

## Betrieb mit wenig Speicher

Mit `"low_memory": true` lädt Hestia das Chatmodell über GopherLLMs
CPU-Pfad mit bedarfsweiser Speicherabbildung. Die App begrenzt Antworten
auf 24 Tokens und die Wartezeit für die Generierung auf 50 Sekunden.
Die Einstellung betrifft weder die Spracherkennung noch die Größe der
Modelldatei. Stark quantisierte IQ1-Modelle können beim Dekodieren trotz
kleiner Dateien langsam sein. Für den normalen Licht- und Sensorbetrieb
kann `chat_model_path` leer bleiben.

Diese optionalen Integrationstests laufen im Verzeichnis `cmd/hestia`.
Sie verwenden ausschließlich vorhandene Dateien und das simulierte Haus.
Jeder Aufruf beendet seinen eigenen Modellprozess. Für die Sprachprobe
werden bis zu 30 Sekunden Mono-PCM16LE mit 16 kHz ohne WAV-Header benötigt.

```sh
HESTIA_TEST_VOXTRAL=/pfad/voxtral.gguf HESTIA_TEST_PCM16=/pfad/probe.pcm \
HESTIA_TEST_PHRASE="erwarteter Text" GOMAXPROCS=2 \
  nice -n 12 go test -p 1 -tags metal -run '^TestLocalVoxtralTurn$' -count=1 -v ./internal/hestia

HESTIA_TEST_MINISTRAL=/pfad/ministral.gguf GOMAXPROCS=2 \
  nice -n 12 go test -p 1 -tags metal -run '^TestLocalMinistralTurn$' -count=1 -v ./internal/hestia
```

Der zweite Test prüft die freie Antwort des Modells getrennt vom
regelbasierten, bestätigungspflichtigen Doppelbefehl. Die Tests laden
keine Modelle aus dem Internet. Ohne Metal-Build entfällt `-tags metal`.
