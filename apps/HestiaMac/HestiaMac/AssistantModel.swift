import AppKit
import AVFoundation
import Foundation
import GopherLLM

@MainActor
final class AssistantModel: ObservableObject {
    @Published var input = ""
    @Published var activation = UserDefaults.standard.string(forKey: "wake") ?? "Computer"
    @Published var backend = SpeechBackend.phonon
    @Published var reference = ""
    @Published var artifact = ""
    @Published var configuration = UserDefaults.standard.string(forKey: "configuration") ?? "{}"
    @Published var homeToken = ""
    @Published var hubToken = ""
    @Published private(set) var turns: [HestiaTurn] = []
    @Published private(set) var status = "Hestia wird gestartet …"
    @Published private(set) var error = ""
    @Published private(set) var modelName = ""
    @Published private(set) var captureMode: Microphone.Mode?
    @Published private(set) var busy = false
    @Published private(set) var ready = false
    @Published private(set) var downloading = false
    @Published private(set) var downloadProgress = 0.0

    private var host: NativeHestia?
    private var modelFiles: [String: ModelFileAccess] = [:]
    private var pendingFiles: [String: ModelFileAccess] = [:]

    private func keepAccess(_ access: ModelFileAccess?, key: String) {
        modelFiles[key] = access
        UserDefaults.standard.set(access?.bookmark, forKey: "access." + key)
    }

    private func restoreFiles() {
        for key in ["speechPath", "chat_model_path", "embed_model_path"] {
            guard let bookmark = UserDefaults.standard.data(forKey: "access." + key) else { continue }
            do {
                var stale = false
                let url = try URL(resolvingBookmarkData: bookmark, options: [.withSecurityScope, .withoutUI], relativeTo: nil, bookmarkDataIsStale: &stale)
                let file = try ModelFileAccess(url)
                modelFiles[key] = file
                if stale { keepAccess(file, key: key) }
            } catch { report(error) }
        }
    }
    @Published var openToken = ""
    @Published var endpoint = ""
    @Published var discovered: [HostStatus.Item] = []
    @Published var selections: [String: [String: Any]] = [:]
    @Published var network: HostStatus?
    @Published var devices: [HestiaTurn.Device] = []
    @Published var spotter = try? KeywordSpotter(url: KeywordSpotter.location)
    @Published var micAllowed = UserDefaults.standard.object(forKey: "micAllowed") as? Bool ?? true {
        didSet { UserDefaults.standard.set(micAllowed, forKey: "micAllowed") }
    }
    @Published var speak = UserDefaults.standard.bool(forKey: "speak")
    @Published var sensitivity = UserDefaults.standard.object(forKey: "sensitivity") as? Float ?? 1 {
        didSet { UserDefaults.standard.set(sensitivity, forKey: "sensitivity") }
    }
    @Published var followSeconds = UserDefaults.standard.object(forKey: "followSeconds") as? Double ?? 6.0 {
        didSet { UserDefaults.standard.set(followSeconds, forKey: "followSeconds") }
    }
    @Published var localOnly = false
    @Published var web = false
    @Published var history = false
    @Published var planner = false
    @Published var lowMemory = false
    @Published var linkModels = UserDefaults.standard.bool(forKey: "linkModels") {
        didSet { UserDefaults.standard.set(linkModels, forKey: "linkModels") }
    }
    @Published var speaking = false
    private var playbackID = UUID()
    private var followUntil = Date.distantPast
    private var service: NetService?
    private let output = AppleOutput()
    private var speechConfig: [String: String]?
    private var capture: Microphone?
    private var captureID: UUID?
    private var task: Task<Void, Never>?

    var canRecord: Bool { micAllowed && !modelName.isEmpty && !busy }
    var backends: [SpeechBackend] { SpeechBackend.allCases.filter(\.isAvailable) }

    func selectBackend(_ kind: SpeechBackend) {
        switch kind {
        case .phonon: reference = ""; artifact = ""
        case .voxtral, .whisper: reference = ""; artifact = ""
        }
    }

    private func support() throws -> URL {
        try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("Hestia", isDirectory: true)
    }

    private func open(_ json: String, token: String, oh: String) async throws -> NativeHestia {
        guard var config = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any] else { throw CocoaError(.fileReadCorruptFile) }
        if let speechConfig { config["speech"] = speechConfig }
        let data = try JSONSerialization.data(withJSONObject: config)
        let runtime = try await NativeHestia.open(configuration: String(decoding: data, as: UTF8.self), directory: support(), token: token, openToken: oh)
        let path = (config["speech"] as? [String:Any])?["model_path"] as? String
        modelName = path.map { URL(fileURLWithPath: $0).lastPathComponent } ?? ""
        return runtime
    }

    private func restoreNetwork() async throws {
        if UserDefaults.standard.bool(forKey: "satellites") { try await manage(["Action": "start"]) }
    }

    private var appliedLocalOnly = false
    var downloadsBlocked: Bool { localOnly || appliedLocalOnly }

    private func readSettings() {
        guard let config = try? JSONSerialization.jsonObject(with: Data(configuration.utf8)) as? [String:Any] else { return }
        web = config["loopback_web"] as? Bool ?? false
        planner = config["model_planner"] as? Bool ?? false
        lowMemory = config["low_memory"] as? Bool ?? false
        appliedLocalOnly = config["local_only"] as? Bool ?? false
        localOnly = appliedLocalOnly
        let oh = config["openhab"] as? [String:Any]
        history = oh?["Persistence"] as? Bool ?? false
        endpoint = oh?["Endpoint"] as? String ?? ""
        selections.removeAll()
        for item in oh?["Items"] as? [[String:Any]] ?? [] {
            if let id = item["Item"] as? String { selections[id] = item }
        }
    }

    func changeEndpoint(_ address: String) {
        guard address != endpoint else { return }
        endpoint = address
        discovered.removeAll()
        selections.removeAll()
        openToken = ""
    }

    func start() {
        guard host == nil, task == nil else { return }
        restoreFiles()
        homeToken = Credentials.read("home-assistant")
        openToken = Credentials.read("openhab")
        hubToken = Credentials.read("hugging-face")
        readSettings()
        perform("Hestia wird gestartet …") { [self] in
            if let path = UserDefaults.standard.string(forKey: "speechPath"),
               let saved = UserDefaults.standard.string(forKey: "speechBackend"),
               let kind = SpeechBackend(rawValue: saved), kind.isAvailable,
               FileManager.default.fileExists(atPath: path) {
                backend = kind
                speechConfig = ["backend": saved, "model_path": path]
                modelName = URL(fileURLWithPath: path).lastPathComponent
            }
            host = try await open(configuration, token: homeToken, oh: openToken)
            ready = true
            status = "Bereit"
            try await restoreNetwork()
        }
    }

    private func manage(_ request: [String:Any]) async throws {
        if host == nil && request["Action"] as? String != "discover" { throw GopherLLMError("Hestia ist nicht bereit.") }
        let result = try await NativeHestia.admin(host, request)
        switch request["Action"] as? String {
        case "discover": discovered = result.Items ?? []
        case "devices": devices = result.Devices ?? []
        default:
            network = result
            UserDefaults.standard.set(result.Active, forKey: "satellites")
            if result.Active && service == nil {
                service = NetService(domain: "local.", type: "_hestia._tcp.", name: Host.current().localizedName ?? "Hestia", port: 8788)
                service?.publish()
            } else if !result.Active { service?.stop(); service = nil }
        }
        status = "Bereit"
    }

    func admin(_ action: String, _ extra: [String:Any] = [:]) {
        perform("Hestia …") { [self] in try await manage(extra.merging(["Action":action]) { _,new in new }) }
    }

    func applyHome() {
        do {
            guard var config = try JSONSerialization.jsonObject(with: Data(configuration.utf8)) as? [String:Any] else { throw CocoaError(.fileReadCorruptFile) }
            var oh = config["openhab"] as? [String:Any] ?? [:]
            oh["Persistence"] = history
            oh["Endpoint"] = endpoint
            oh["Items"] = selections.keys.sorted().compactMap { selections[$0] }
            config["openhab"] = endpoint.isEmpty ? nil : oh
            config["local_only"] = localOnly
            config["loopback_web"] = web
            config["model_planner"] = planner
            config["low_memory"] = lowMemory
            configuration = String(decoding: try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted,.sortedKeys]), as: UTF8.self)
            saveSettings()
        } catch { report(error) }
    }

    private func disconnect() {
        service?.stop()
        service = nil
        devices = []
        turns = []
        network = nil
        host = nil
        ready = false
    }

    func saveSettings() {
        cancel()
        perform("Einstellungen werden angewendet …") { [self] in
            let applied = try JSONSerialization.jsonObject(with: Data(configuration.utf8)) as? [String:Any]
            let address = (applied?["openhab"] as? [String:Any])?["Endpoint"] as? String ?? ""
            guard openToken.isEmpty || address == endpoint else {
                throw GopherLLMError("Ändere die openHAB-Adresse unter „Zuhause“ und gib den Token erneut ein.")
            }
            if address != endpoint { discovered = [] }
            // Close the previous database before opening the same directory.
            disconnect()
            do {
                host = try await open(configuration, token: homeToken, oh: openToken)
                ready = true
                readSettings()
                try Credentials.save(openToken, account: "openhab")
                try Credentials.save(homeToken, account: "home-assistant")
                try Credentials.save(hubToken, account: "hugging-face")
                UserDefaults.standard.set(configuration, forKey: "configuration")
                for key in ["chat_model_path", "embed_model_path"] {
                    let path = applied?[key] as? String
                    if let file = pendingFiles[key], file.url.path == path { keepAccess(file, key: key) }
                    else if modelFiles[key]?.url.path != path { keepAccess(nil, key: key) }
                }
                pendingFiles.removeAll()
                UserDefaults.standard.set(activation, forKey: "wake")
                try await restoreNetwork()
                status = "Einstellungen gespeichert"
            } catch {
                if host == nil {
                    let previous = UserDefaults.standard.string(forKey: "configuration") ?? "{}"
                    let previousToken = Credentials.read("home-assistant")
                    host = try? await open(previous, token: previousToken, oh: Credentials.read("openhab"))
                    ready = host != nil
                    if ready { try? await restoreNetwork() }
                }
                throw error
            }
        }
    }

    func send() {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, let host, !busy else { return }
        input = ""
        perform("Hestia verarbeitet den Befehl …") { [self] in
            append(try await host.command(text))
        }
    }

    func control(_ device: String, action: String, value: Int32) {
        guard let host, captureMode == nil else { return }
        perform("Hestia verarbeitet den Befehl …") { [self] in
            append(try await host.control(device, action: action, value: value))
        }
    }

    func confirm(_ turn: HestiaTurn, device: String) {
        guard let host else { return }
        perform("Bestätigter Befehl wird ausgeführt …") { [self] in
            append(try await host.confirm(turn.id, device: device))
        }
    }

    private func append(_ turn: HestiaTurn) {
        if let target = turn.ResolvedTarget, let index = devices.firstIndex(where: { $0.id == target.id }) {
            devices[index] = target
        }
        if let i = turns.firstIndex(where: { $0.id == turn.id }) { turns[i] = turn }
        else { turns.append(turn) }
        status = "Bereit"
        if speak && !turn.Result.isEmpty {
            let restart = captureMode == .wake
            stopCapture()
            let id = UUID()
            playbackID = id
            speaking = true
            output.speak(turn.Result, language: Locale.current.language.languageCode?.identifier == "en" ? "en" : "de")
            Task {
                repeat { try? await Task.sleep(for: .milliseconds(200)) } while output.speaking
                guard playbackID == id else { return }
                speaking = false
                if restart && micAllowed && followUntil != .distantPast {
                    followUntil = Date().addingTimeInterval(followSeconds)
                    capture(.wake)
                }
            }
        }
    }

    func capture(_ mode: Microphone.Mode) {
        guard canRecord, captureMode == nil, ready else { return }
        perform("Mikrofon wird gestartet …") { [self] in
            let allowed = await AVCaptureDevice.requestAccess(for: .audio)
            guard allowed else { throw GopherLLMError("Erlaube Hestia den Mikrofonzugriff in den Systemeinstellungen.") }
            try Task.checkCancellation()
            playbackID = UUID()
            speaking = false
            output.stop()
            let word = activation.trimmingCharacters(in: .whitespacesAndNewlines)
            if mode == .wake && word.isEmpty { throw GopherLLMError("Gib zuerst ein Aktivierungswort ein.") }
            let id = UUID()
            capture = try Microphone(mode: mode, sensitivity: sensitivity) { [weak self] clip in
                Task { @MainActor [weak self] in
                    guard let self, self.captureID == id, !self.busy else { return }
                    if mode == .manual { self.stopCapture() }
                    self.transcribe(clip, activationPhrase: mode == .wake ? word : nil)
                }
            }
            captureID = id
            captureMode = mode
            status = mode == .manual ? "Aufnahme läuft" : "Hört auf „\(word)“"
        }
    }

    func finishRecording() {
        let clip = stopCapture()
        if !clip.isEmpty { transcribe(clip, activationPhrase: nil) }
    }

    @discardableResult
    func stopCapture() -> [Float] {
        captureID = nil
        captureMode = nil
        let clip = capture?.stop() ?? []
        capture = nil
        if !busy { status = "Bereit" }
        return clip
    }

    private func transcribe(_ clip: [Float], activationPhrase: String?) {
        guard let host else { return }
        perform("Sprache wird lokal erkannt …") { [self] in
            let needsWake = activationPhrase != nil && Date() >= followUntil
            if needsWake, let spotter, try await !spotter.matches(clip) { status = "Zuhören"; return }
            let transcript = try await host.transcribe(clip, word: needsWake ? activationPhrase : nil)
            try Task.checkCancellation()
            if !transcript.isEmpty {
                let turn = try await host.command(transcript)
                if activationPhrase != nil { followUntil = Date().addingTimeInterval(followSeconds) }
                append(turn)
            }
            status = captureMode == .wake ? "Hört auf „\(activationPhrase ?? activation)“" : "Bereit"
        }
    }

    func downloadSpeech() {
        guard !downloadsBlocked else { return }
        let ref = reference.trimmingCharacters(in: .whitespacesAndNewlines)
        let file = artifact.trimmingCharacters(in: .whitespacesAndNewlines)
        let kind = backend
        perform("Modell wird gesucht …") { [self] in
            downloading = true
            downloadProgress = 0
            defer { downloading = false }
            let cache = try support().appendingPathComponent("Models", isDirectory: true)
            let hub = GopherLLMHub(cacheDirectory: cache, token: hubToken.isEmpty ? nil : hubToken)
            let files: [String]?
            if kind == .phonon {
                let manifest = try await hub.inspect(ref)
                let paths = Set(manifest.files.map(\.path))
                let candidates = file.isEmpty ? paths.sorted().filter {
                    $0 == "model.fermion" || $0.hasSuffix("/model.fermion")
                } : [file]
                guard let pair = candidates.lazy.compactMap({ weight -> [String]? in
                    guard weight.hasSuffix(".fermion"), paths.contains(weight) else { return nil }
                    let prefix = weight.lastIndex(of: "/").map { String(weight[...$0]) } ?? ""
                    let config = prefix + "config.json"
                    return paths.contains(config) ? [weight, config] : nil
                }).first else {
                    throw GopherLLMError("Der Hub muss die .fermion-Datei und config.json im selben Ordner anbieten. Alternativ kannst du den entpackten Phonon-Ordner importieren.")
                }
                files = pair
            } else if kind == .whisper {
                guard !file.isEmpty else { throw GopherLLMError("Gib den Namen einer Whisper-Datei an, etwa ggml-base.bin.") }
                files = [file]
            } else {
                files = file.isEmpty ? nil : [file]
            }
            status = "Sprachmodell wird heruntergeladen …"
            let urls = try await hub.download(ref, files: files) { [weak self] event in
                guard event.totalBytes > 0 else { return }
                Task { @MainActor [weak self] in
                    self?.downloadProgress = min(1, Double(event.completedBytes) / Double(event.totalBytes))
                }
            }
            guard let url = urls.first else { throw GopherLLMError("Keine Modelldatei gefunden.") }
            try await loadSpeech(url, backend: kind)
        }
    }

    func importSpeech(_ url: URL) {
        let kind = backend
        perform("Modell wird importiert …") { [self] in
            if linkModels && kind == .voxtral && url.pathExtension.lowercased() == "gguf" {
                let file = try ModelFileAccess(url)
                try await loadSpeech(url, backend: kind, access: file)
                return
            }
            let dest = try support().appendingPathComponent("Imported/\(UUID().uuidString)", isDirectory: true)
            let local = try await Task.detached {
                let access = url.startAccessingSecurityScopedResource()
                defer { if access { url.stopAccessingSecurityScopedResource() } }
                let folder = try url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true
                let source = folder ? url.appendingPathComponent("model.fermion") : url
                try FileManager.default.createDirectory(at: dest, withIntermediateDirectories: true)
                do {
                    let target = dest.appendingPathComponent(source.lastPathComponent)
                    try FileManager.default.copyItem(at: source, to: target)
                    if folder {
                        try FileManager.default.copyItem(at: url.appendingPathComponent("config.json"), to: dest.appendingPathComponent("config.json"))
                    }
                    return target
                } catch {
                    try? FileManager.default.removeItem(at: dest)
                    throw error
                }
            }.value
            do { try await loadSpeech(local, backend: kind) }
            catch {
                try? FileManager.default.removeItem(at: dest)
                throw error
            }
        }
    }

    func importAssistantModel(_ url: URL, configKey: String) {
        perform("Modell wird importiert …") { [self] in
            guard url.pathExtension.lowercased() == "gguf" else { throw GopherLLMError("Wähle eine GGUF-Datei.") }
            guard var settings = try JSONSerialization.jsonObject(with: Data(configuration.utf8)) as? [String: Any] else {
                throw GopherLLMError("Die Hestia-Konfiguration muss ein JSON-Objekt sein.")
            }
            if linkModels {
                let file = try ModelFileAccess(url)
                settings[configKey] = file.url.path
                pendingFiles[configKey] = file
            } else {
                let folder = try support().appendingPathComponent("Imported/\(UUID().uuidString)", isDirectory: true)
                let local = try await Task.detached {
                    let access = url.startAccessingSecurityScopedResource()
                    defer { if access { url.stopAccessingSecurityScopedResource() } }
                    let target = folder.appendingPathComponent(url.lastPathComponent)
                    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                    do { try FileManager.default.copyItem(at: url, to: target) }
                    catch { try? FileManager.default.removeItem(at: folder); throw error }
                    return target
                }.value
                settings[configKey] = local.path
                pendingFiles[configKey] = nil
            }
            let json = try JSONSerialization.data(withJSONObject: settings, options: [.prettyPrinted, .sortedKeys])
            configuration = String(decoding: json, as: UTF8.self)
            status = "Modell importiert. Wende die Einstellungen an, um es zu laden."
        }
    }

    func importDocument(_ url: URL) {
        guard let host else { return }
        perform("Dokument wird lokal indexiert …") { [self] in
            let text = try await Task.detached {
                let access = url.startAccessingSecurityScopedResource()
                defer { if access { url.stopAccessingSecurityScopedResource() } }
                let file = try FileHandle(forReadingFrom: url)
                defer { try? file.close() }
                let data = try file.read(upToCount: (1 << 20) + 1) ?? Data()
                guard data.count <= 1 << 20, let text = String(data: data, encoding: .utf8) else {
                    throw GopherLLMError("Wähle eine UTF-8-Textdatei mit höchstens 1 MiB.")
                }
                return text
            }.value
            try await host.addDocument(title: url.deletingPathExtension().lastPathComponent, text: text)
            status = "Dokument indexiert"
        }
    }

    private func loadSpeech(_ url: URL, backend: SpeechBackend, access: ModelFileAccess? = nil) async throws {
        status = "Sprachmodell wird lokal geladen …"
        // A model change must not apply unfinished edits to network settings.
        let configuration = UserDefaults.standard.string(forKey: "configuration") ?? "{}"
        let homeToken = Credentials.read("home-assistant")
        let openToken = Credentials.read("openhab")
        let previous = speechConfig
        speechConfig = ["backend":backend.rawValue, "model_path":url.path]
        disconnect()
        do { host = try await open(configuration, token: homeToken, oh: openToken) }
        catch {
            speechConfig = previous
            host = try? await open(configuration, token: homeToken, oh: openToken)
            ready = host != nil
            if ready { try? await restoreNetwork() }
            throw error
        }
        ready = true
        do { try await restoreNetwork() } catch { report(error) }
        modelName = url.lastPathComponent
        keepAccess(access, key: "speechPath")
        UserDefaults.standard.set(url.path, forKey: "speechPath")
        UserDefaults.standard.set(backend.rawValue, forKey: "speechBackend")
        status = "Bereit"
    }

    func cancel() { playbackID = UUID(); speaking = false; followUntil = .distantPast; output.stop(); task?.cancel(); stopCapture() }
    func report(_ error: Error) { self.error = error.localizedDescription }

    private func perform(_ message: String, work: @escaping @MainActor () async throws -> Void) {
        guard task == nil else { return }
        busy = true
        error = ""
        status = message
        task = Task {
            defer { task = nil; busy = false }
            do { try await work() }
            catch is CancellationError { status = "Abgebrochen" }
            catch { report(error); status = ready ? "Bereit" : "Hestia ist nicht bereit." }
        }
    }
}

/// Balance the sandbox grant for as long as the native runtime can read
/// the mapped file, including while a replacement configuration is pending.
private final class ModelFileAccess {
    let url: URL
    let bookmark: Data
    private let scoped: Bool

    init(_ url: URL) throws {
        self.url = url
        scoped = url.startAccessingSecurityScopedResource()
        do {
            bookmark = try url.bookmarkData(options: [.withSecurityScope, .securityScopeAllowOnlyReadAccess],
                                            includingResourceValuesForKeys: nil, relativeTo: nil)
        } catch {
            if scoped { url.stopAccessingSecurityScopedResource() }
            throw error
        }
    }
    deinit { if scoped { url.stopAccessingSecurityScopedResource() } }
}
