import AppKit
import ServiceManagement
import CoreImage.CIFilterBuiltins
import SwiftUI
import UniformTypeIdentifiers
import GopherLLM

@main
struct HestiaMacApp: App {
    @StateObject private var model = AssistantModel()
    @Environment(\.openWindow) private var openWindow
    var body: some Scene {
        Window("Hestia", id: "assistant") {
            ContentView(model: model)
                .frame(minWidth: 570, minHeight: 460)
        }
        .defaultSize(width: 750, height: 660)
        MenuBarExtra {
            Button("Hestia öffnen") { openWindow(id: "assistant"); NSApp.activate(ignoringOtherApps: true) }
            Button(model.captureMode == nil ? "Zuhören" : "Mikrofon stoppen") {
                if model.captureMode == nil { model.capture(.wake) } else { model.cancel() }
            }.disabled(model.captureMode == nil && !model.canRecord)
            Button("Beenden") { NSApp.terminate(nil) }
        } label: {
            Image(systemName: model.captureMode == nil ? "house" : "mic.fill").task { model.start() }
        }
    }
}

private struct ContentView: View {
    @ObservedObject var model: AssistantModel
    @State private var importing: ImportKind?
    @State private var loadedRooms = false

    private enum ImportKind { case speech, document, embed, chat }

    var body: some View {
        TabView {
            conversation.tabItem { Label("Assistent", systemImage: "waveform") }
            rooms.tabItem { Label("Geräte", systemImage: "lightbulb") }
            HomeSettings(model: model).tabItem { Label("Zuhause", systemImage: "house") }
            settings.tabItem { Label("Einstellungen", systemImage: "gearshape") }
        }
        .padding(14)
        .task { model.start() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in if model.captureMode == .manual { model.stopCapture() } }
        .safeAreaInset(edge: .bottom) { statusBar }
        .fileImporter(isPresented: Binding(get: { importing != nil }, set: { if !$0 { importing = nil } }),
                      allowedContentTypes: importing == .document ? [.plainText] : [.data, .folder]) { [kind = importing] result in
            switch result {
            case .success(let url):
                switch kind {
                case .document: model.importDocument(url)
                case .embed: model.importAssistantModel(url, configKey: "embed_model_path")
                case .chat: model.importAssistantModel(url, configKey: "chat_model_path")
                case .speech: model.importSpeech(url)
                case nil: break
                }
            case .failure(let error): model.report(error)
            }
        }
    }

    private var conversation: some View {
        VStack(alignment: .leading, spacing: 12) {
            if model.turns.isEmpty {
                ContentUnavailableView("Hestia", systemImage: "waveform", description: Text("Schalte die Stehlampe im Wohnzimmer ein."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollViewReader { scroll in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            ForEach(model.turns) { turn in
                                turnView(turn).id(turn.id)
                            }
                        }
                        .padding(.vertical, 6)
                    }
                    .onChange(of: model.turns.count) { _, _ in
                        if let last = model.turns.last { scroll.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
            Divider()
            HStack {
                TextField("Nachricht oder Befehl", text: $model.input)
                    .onSubmit(model.send)
                    .disabled(!model.ready || model.busy || model.captureMode != nil)
                Button("Senden", action: model.send)
                    .disabled(!model.ready || model.busy || model.captureMode != nil || model.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            HStack {
                Button {
                    if model.captureMode == .manual { model.finishRecording() }
                    else { model.capture(.manual) }
                } label: {
                    Label(model.captureMode == .manual ? "Aufnahme abschließen" : "Aufnehmen", systemImage: model.captureMode == .manual ? "stop.circle.fill" : "mic")
                }
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .disabled(!model.canRecord || model.captureMode == .wake)
                Button {
                    if model.captureMode == .wake { model.cancel() }
                    else { model.capture(.wake) }
                } label: {
                    Label(model.captureMode == .wake ? "Zuhören stoppen" : "Zuhören", systemImage: model.captureMode == .wake ? "stop.circle" : "ear")
                }
                .disabled(model.captureMode != .wake && (!model.canRecord || model.captureMode == .manual))
                Spacer()
                Button("Dokument importieren …") { importing = .document }
                    .disabled(!model.ready || model.busy || model.captureMode != nil)
            }
        }
        .padding(12)
    }

    private var rooms: some View {
        let groups = Dictionary(grouping: model.devices, by: \.Room)
        return List {
            Button("Aktualisieren") { model.admin("devices") }
                .disabled(!model.ready || model.busy)
            if let turn = model.turns.last {
                turnView(turn).buttonStyle(.bordered)
            }
            ForEach(groups.keys.sorted(), id: \.self) { room in
                Section(room) {
                    ForEach(groups[room] ?? []) { device in
                        DeviceRow(device: device, model: model)
                            .disabled(model.busy || model.captureMode != nil)
                    }
                }
            }
        }
        .task(id: model.ready && !model.busy) {
            guard model.ready else { loadedRooms = false; return }
            guard !model.busy, !loadedRooms else { return }
            loadedRooms = true
            model.admin("devices")
        }
        .onDisappear { loadedRooms = false }
    }

    private func turnView(_ turn: HestiaTurn) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(turn.InputText).font(.headline).textSelection(.enabled)
            Text(turn.Result).textSelection(.enabled)
            if let sources = turn.sources {
                ForEach(Array(sources.enumerated()), id: \.offset) { _, source in
                    if let url = URL(string: source.url), ["http", "https"].contains(url.scheme?.lowercased() ?? "") {
                        Link(source.title, destination: url)
                        if !source.snippet.isEmpty { Text(source.snippet).font(.callout) }
                    }
                }
            }
            if turn.Status == "clarifying" {
                if turn.Proposal?.Scope == "group" {
                    ForEach(turn.Candidates ?? []) { device in Text(device.Room + " · " + device.Name).font(.caption) }
                    Button("Gruppe bestätigen") { model.confirm(turn, device: "") }.disabled(model.busy)
                } else {
                    ForEach(turn.Candidates ?? []) { device in
                        Button {
                            model.confirm(turn, device: device.id)
                        } label: {
                            VStack(alignment: .leading) {
                                Text(device.Room + " · " + device.Name)
                                Text(device.id).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        .disabled(model.busy)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.quaternary.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
    }

    private var settings: some View {
        Form {
            Section("Sprache") {
                Picker("Sprachmodell", selection: $model.backend) {
                    ForEach(model.backends, id: \.self) { backend in Text(backend.rawValue.capitalized).tag(backend) }
                }
                .onChange(of: model.backend) { _, kind in model.selectBackend(kind) }
                TextField("Aktivierungswort", text: $model.activation)
                TextField("Hugging-Face-Repository", text: $model.reference)
                TextField(model.backend == .whisper ? "Dateiname (Whisper GGML)" : "Dateiname (optional)", text: $model.artifact)
                HStack {
                    Button("Von Hugging Face laden", action: model.downloadSpeech).disabled(model.downloadsBlocked)
                    Button("Modell importieren …") { importing = .speech }
                    if !model.modelName.isEmpty { Text(model.modelName).foregroundStyle(.secondary) }
                }
                if model.downloading { ProgressView(value: model.downloadProgress) }
            }
            Section("Assistent") {
                Text("Optionales Hestia-JSON für Wikipedia, Websuche, Home Assistant und lokale Modelle.")
                    .foregroundStyle(.secondary)
                TextEditor(text: $model.configuration).font(.system(.body, design: .monospaced)).frame(minHeight: 95)
                    .accessibilityLabel("Hestia-Konfiguration")
                SecureField("Home-Assistant-Token", text: $model.homeToken)
                SecureField("Hugging-Face-Token", text: $model.hubToken)
                HStack {
                    Button("Embedding-Modell importieren …") { importing = .embed }
                    Button("Chatmodell importieren …") { importing = .chat }
                }
                Button("Einstellungen anwenden", action: model.saveSettings)
            }
            Section("Datenschutz") {
                Text("Aufnahmen werden lokal verarbeitet. Hestia aktiviert das Mikrofon erst auf deine Anforderung und hört im Zuhörmodus auch bei geschlossenem Fenster weiter.")
                Text("Hugging Face erhält Modellanfragen. Externe Suchdienste und Home Assistant erhalten Anfragen nur bei konfiguriertem Zugriff.")
                DisclosureGroup("Datenschutzerklärung") {
                    if let url = Bundle.main.url(forResource: "PRIVACY", withExtension: "md"),
                       let policy = try? String(contentsOf: url, encoding: .utf8) {
                        Text(policy).textSelection(.enabled)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .disabled(model.busy || model.captureMode != nil)
    }

    private var statusBar: some View {
        VStack(alignment: .leading, spacing: 5) {
            if !model.error.isEmpty { Text(model.error).foregroundStyle(.red).textSelection(.enabled) }
            HStack {
                if model.captureMode != nil { Image(systemName: "mic.fill").foregroundStyle(.red) }
                Text(LocalizedStringKey(model.status))
                Spacer()
                if model.speaking { Label("Spricht", systemImage: "speaker.wave.2") }
                if model.busy || model.speaking || model.captureMode != nil { Button("Abbrechen", action: model.cancel) }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.regularMaterial)
    }
}

private struct HomeSettings: View {
    @ObservedObject var model: AssistantModel
    @State private var name = "iPad"
    @State private var room = "Küche"
    @State private var control = false
    @State private var language = "de"
    @State private var importing = false
    @State private var login = SMAppService.mainApp.status == .enabled

    var body: some View {
        Form {
            Section("Mac") {
                Toggle("Beim Anmelden starten", isOn: $login).onChange(of: login) { _, enabled in
                    do {
                        if enabled { try SMAppService.mainApp.register() }
                        else { try SMAppService.mainApp.unregister() }
                    } catch { model.report(error) }
                }
                Toggle("Mikrofon erlauben", isOn: $model.micAllowed).onChange(of: model.micAllowed) { _, on in if !on { model.cancel() } }
                Toggle("Antworten sprechen", isOn: $model.speak).onChange(of: model.speak) { _, on in UserDefaults.standard.set(on, forKey: "speak") }
                Slider(value: $model.sensitivity, in: 0.5...2) { Text("Empfindlichkeit") }
                Stepper("Nachfragen · \(Int(model.followSeconds)) s", value: $model.followSeconds, in: 0...30)
                Button(model.spotter == nil ? "Aktivierung per Transkript · Core ML importieren …" : "Lokales Schlüsselwortmodell ersetzen …") { importing = true }
                Toggle("Nur lokal · keine Websuche oder Downloads", isOn: $model.localOnly)
                Toggle("Lokale Weboberfläche und CLI", isOn: $model.web)
                Toggle("Lokale GGUF-Dateien ohne Kopie verknüpfen", isOn: $model.linkModels)
                Toggle("Speichersparendes Chatmodell · CPU, kurze Antworten", isOn: $model.lowMemory)
                Toggle("Aktionsvorschläge per Chatmodell", isOn: $model.planner)
                Button("Anwenden", action: model.applyHome)
            }
            Section("Satelliten · TLS · 8788") {
                Button(model.network?.Active == true ? "Netzwerk stoppen" : "Satelliten aktivieren") {
                    model.admin(model.network?.Active == true ? "stop" : "start")
                }
                if let network = model.network, network.Active {
                    TextField("Name", text: $name)
                    TextField("Raum", text: $room)
                    Picker("Sprache", selection: $language) { Text("Deutsch").tag("de"); Text("English").tag("en") }
                    Toggle("Geräte steuern", isOn: $control)
                    Text("Zugriff auf alle freigegebenen Räume. Code nur dem ausgewählten Gerät zeigen.").font(.caption)
                    Button("Zugriff genehmigen · 2 Minuten") { model.admin("invite", ["Name":name,"Room":room,"Control":control,"Language":language]) }
                    if !network.Code.isEmpty {
                        if let image = qr(network.Code) { Image(nsImage: image).interpolation(.none).resizable().frame(width: 220,height: 220) }
                        Text(network.Code).font(.caption.monospaced()).textSelection(.enabled)
                    }
                    Button("Aktualisieren") { model.admin("status") }
                    ForEach((network.Peers ?? [:]).keys.sorted(), id: \.self) { id in
                        if let peer = network.Peers?[id] {
                            HStack {
                                Text("\(peer.Name) · \(peer.Room) · \(peer.Control ? "Steuern" : "Lesen")")
                                Spacer()
                                Button("Widerrufen") { model.admin("revoke", ["ID":id]) }
                            }
                        }
                    }
                }
            }
            Section("openHAB") {
                TextField("https://openhab.local:8443", text: Binding(get: { model.endpoint }, set: model.changeEndpoint))
                SecureField("API-Token", text: $model.openToken)
                Toggle("Verlauf abfragen · Persistence", isOn: $model.history)
                Button("Zugang prüfen und Items laden") { model.admin("discover", ["Endpoint":model.endpoint,"Token":model.openToken]) }
                ForEach(model.discovered) { item in itemRow(item) }
                Button("Auswahl übernehmen", action: model.applyHome)
            }
        }
        .formStyle(.grouped)
        .disabled(model.busy)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.data]) { result in
            Task {
                do { model.spotter = try await KeywordSpotter.install(result.get()) }
                catch { model.report(error) }
            }
        }
    }
    private func itemRow(_ item: HostStatus.Item) -> some View {
        let id = item.Name
        return VStack(alignment: .leading) {
            Toggle("\(item.Label) · \(id) · \(item.Type)", isOn: Binding(get: { model.selections[id] != nil }, set: {
                model.selections[id] = $0 ? ["Item":id,"Room":item.Room] : nil
            }))
            if model.selections[id] != nil {
                TextField("Raum", text: field(id, "Room"))
                TextField("Rufname", text: field(id, "Name"))
                TextField("Beschreibung", text: field(id, "Description"))
                TextField("Aliasse, durch Komma getrennt", text: Binding(get: {
                    (model.selections[id]?["Aliases"] as? [String] ?? []).joined(separator: ", ")
                }, set: { value in
                    model.selections[id]?["Aliases"] = value.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                }))
                if ["light","switch","thermostat","shutter"].contains(item.Kind) {
                    Toggle("Steuern", isOn: flag(id, "Control"))
                    Toggle("Nur lokal mit Bestätigung", isOn: flag(id, "Sensitive"))
                    TextField("Separates Rückmelde-Item", text: field(id, "Feedback"))
                }
            }
        }
    }
    private func field(_ id: String, _ key: String) -> Binding<String> {
        Binding(get: { model.selections[id]?[key] as? String ?? "" }, set: { model.selections[id]?[key] = $0 })
    }
    private func flag(_ id: String, _ key: String) -> Binding<Bool> {
        Binding(get: { model.selections[id]?[key] as? Bool ?? false }, set: { model.selections[id]?[key] = $0 })
    }
    private func qr(_ text: String) -> NSImage? {
        let filter = CIFilter.qrCodeGenerator()
        filter.message = Data(text.utf8)
        guard let image = filter.outputImage, let cg = CIContext().createCGImage(image, from: image.extent) else { return nil }
        return NSImage(cgImage: cg, size: .zero)
    }
}

private struct DeviceRow: View {
    let device: HestiaTurn.Device
    @ObservedObject var model: AssistantModel
    @State private var draft: Double?

    var body: some View {
        VStack(alignment: .leading) {
            HStack {
                VStack(alignment: .leading) {
                    Text(device.Name).font(.headline)
                    Text(device.id).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Text(device.State?.value ?? device.State?.power.map { $0 ? "ON" : "OFF" } ?? "—")
                if device.ReadOnly == false && (device.Kind == "light" || device.Kind == "switch") {
                    Button("Ein") { model.control(device.id, action: "set_power", value: 1) }
                    Button("Aus") { model.control(device.id, action: "set_power", value: 0) }
                }
            }
            if device.ReadOnly == false, device.Kind == "light", let level = device.State?.brightness {
                HStack {
                    Slider(value: Binding(get: { draft ?? level }, set: { draft = $0 }), in: 0...100, step: 1)
                        .accessibilityLabel("Helligkeit")
                    Text("\(Int(draft ?? level)) %").monospacedDigit()
                    Button("Anwenden") {
                        guard let draft else { return }
                        model.control(device.id, action: "set_brightness", value: Int32(draft))
                        self.draft = nil
                    }.disabled(draft == nil)
                }.onChange(of: level) { _, _ in draft = nil }
            }
        }
        .buttonStyle(.bordered)
        .padding(.vertical, 4)
    }
}
