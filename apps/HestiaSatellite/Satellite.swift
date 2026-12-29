import AVFoundation
import Charts
import SwiftUI
import UniformTypeIdentifiers
import VisionKit

@main struct Satellite: App {
    @StateObject private var station = Station()
    var body: some Scene { WindowGroup { Ambient(s: station) } }
}

struct Ambient: View {
    @ObservedObject var s: Station
    @Environment(\.scenePhase) private var phase
    @Environment(\.horizontalSizeClass) private var width
    @State private var settings = false
    @State private var text = ""
    var body: some View {
        NavigationStack {
            ZStack {
                LinearGradient(
                    colors: [Color.indigo.opacity(0.18), Color.teal.opacity(0.11), Color.clear],
                    startPoint: .topLeading, endPoint: .bottomTrailing
                ).ignoresSafeArea()
                GeometryReader { area in
                    ScrollView {
                        VStack(spacing: 24) {
                            HStack {
                                Circle().fill(s.dashboard == nil ? .orange : .green).frame(width: 9, height: 9)
                                Text(s.dashboard?.Profile.Room ?? s.label("Getrennt", "Disconnected"))
                                Spacer()
                                Button {
                                    settings = true
                                } label: {
                                    Image(systemName: "gearshape").font(.title2)
                                }
                            }
                            if let answer = s.reply {
                                conversation(answer).transition(.opacity.combined(with: .move(edge: .bottom)))
                            } else {
                                TimelineView(.everyMinute) { time in
                                    Text(time.date, style: .time).font(
                                        .system(
                                            size: width == .regular ? 150 : 96, weight: .thin, design: .rounded)
                                    )
                                    .minimumScaleFactor(0.45).lineLimit(1).monospacedDigit()
                                }
                                if let home = s.dashboard {
                                    ForEach(
                                        home.Devices.filter {
                                            $0.Room == home.Profile.Room && $0.State?.value != nil
                                        }
                                    ) { device in
                                        HStack {
                                            Text(device.Name).foregroundStyle(.secondary)
                                            Spacer()
                                            Text(device.State?.value ?? "—").bold()
                                        }.font(.title3)
                                    }
                                } else {
                                    Label("Hestia", systemImage: "house").font(.title2)
                                    Button(s.label("Mac verbinden", "Connect Mac")) { settings = true }
                                        .buttonStyle(.borderedProminent).controlSize(.large)
                                }
                            }
                            controls
                        }.frame(maxWidth: 670).padding(28).frame(maxWidth: .infinity, minHeight: area.size.height)
                    }
                }
            }
            .animation(.easeInOut(duration: 0.25), value: s.reply?.ID)
            .sheet(isPresented: $settings) { Preferences(s: s) }
        }
        .task {
            if !s.host.isEmpty { await s.connect(pair: false) }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(20))
                if phase == .active && !Task.isCancelled { await s.refresh() }
            }
        }
        .onChange(of: phase) { value in
            UIApplication.shared.isIdleTimerDisabled = value == .active && s.handsFree
            if value == .background && !(s.background && s.handsFree) { s.cancel() }
            if value == .active { Task { await s.refresh() } }
        }
        .onChange(of: s.handsFree) { UIApplication.shared.isIdleTimerDisabled = $0 }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in
            s.cancel()
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) { note in
            if note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
                == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
            {
                s.cancel()
            }
        }
    }

    private func conversation(_ answer: Answer) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(answer.InputText).font(.title3).foregroundStyle(.secondary)
            Text(answer.Result).font(.title2).textSelection(.enabled)
            if answer.Status == "clarifying" {
                ForEach(answer.Candidates ?? []) { device in
                    if answer.Proposal?.Scope == "group" {
                        Text(device.Room + " · " + device.Name)
                    } else {
                        Button(device.Room + " · " + device.Name) {
                            s.request("confirm", ["Turn": answer.ID, "Device": device.ID])
                        }
                    }
                }
                if answer.Proposal?.Scope == "group" {
                    Button(s.label("Gruppe bestätigen", "Confirm group")) {
                        s.request("confirm", ["Turn": answer.ID])
                    }.buttonStyle(.borderedProminent)
                }
            }
            if let level = answer.ResolvedTarget?.State?.brightness, answer.Status == "completed",
                s.dashboard?.Profile.Control == true
            {
                Dimmer(s: s, level: level).id(answer.ID)
            }
            ForEach(Array((answer.SeriesData ?? []).enumerated()), id: \.offset) { _, line in
                Text(line.Label + " · " + line.Unit).font(.caption)
                Chart(line.Points, id: \.Time) { point in
                    LineMark(
                        x: .value("Time", Date(timeIntervalSince1970: Double(point.Time) / 1000)),
                        y: .value(line.Unit, point.Value))
                }.chartYScale(domain: .automatic(includesZero: false)).frame(height: 130)
            }
            if let timing = answer.Timing {
                DisclosureGroup(s.label("Laufzeiten", "Timings")) {
                    ForEach(timing.keys.sorted(), id: \.self) { key in
                        if let ms = timing[key] {
                            LabeledContent(key.replacingOccurrences(of: "_ms", with: ""), value: "\(ms) ms")
                        }
                    }
                }.font(.caption)
            }
            Button(s.label("Zur Uhr", "Clock")) { s.reply = nil }
        }.frame(maxWidth: .infinity, alignment: .leading).padding(24).background(
            .regularMaterial, in: RoundedRectangle(cornerRadius: 24))
    }
    private var controls: some View {
        VStack(spacing: 18) {
            if s.dashboard != nil {
                Button {
                    s.talk()
                } label: {
                    Image(systemName: s.manual ? "stop.fill" : "mic.fill").font(.largeTitle).foregroundStyle(
                        .white
                    )
                    .frame(width: 94, height: 94).background(s.manual ? Color.red : Color.indigo, in: Circle())
                    .shadow(color: .indigo.opacity(0.22), radius: 16, y: 8)
                }.disabled(s.dashboard?.Speech.isEmpty != false)
                    .accessibilityLabel(s.manual ? s.label("Senden", "Send") : s.label("Sprechen", "Talk"))
            }
            if !s.partial.isEmpty { Text(s.partial).italic() }
            if s.speaking {
                Label(s.label("Spricht", "Speaking"), systemImage: "speaker.wave.2")
            } else if s.transmitting {
                Label(
                    s.manual
                        ? s.label("Aufnahme · Mac", "Recording · Mac")
                        : s.label("Verarbeitung · Mac", "Processing · Mac"), systemImage: "lock.fill")
            } else if s.listening {
                Label(s.label("Hört lokal zu", "Listening locally"), systemImage: "mic.fill").foregroundStyle(
                    .orange)
            } else if s.working {
                ProgressView()
            } else if s.dashboard?.Speech.isEmpty == true {
                Text(s.label("Sprachmodell am Mac laden", "Load speech model on Mac"))
            }
            if !s.message.isEmpty { Text(s.message).foregroundStyle(.orange) }
            if s.working || s.handsFree {
                Button(s.label("Stoppen", "Stop")) { s.cancel() }
            } else if s.wakeReady && s.dashboard?.Speech.isEmpty == false {
                Button(s.label("Freihändig", "Hands-free")) { s.listen() }.buttonStyle(.bordered)
            }
            if s.dashboard != nil {
                HStack {
                    TextField(s.label("Nachricht", "Message"), text: $text).onSubmit(send).textFieldStyle(
                        .roundedBorder)
                    Button(action: send) { Image(systemName: "arrow.up.circle.fill").font(.title) }
                }.disabled(s.working)
            }
        }
    }
    private func send() {
        guard !text.isEmpty else { return }
        s.request("text", ["Text": text])
        text = ""
    }
}

private struct Dimmer: View {
    @ObservedObject var s: Station
    @State var level: Double
    var body: some View {
        HStack {
            Image(systemName: "sun.min")
            Slider(value: $level, in: 0...100, step: 1)
            Button("\(Int(level)) %") { s.request("text", ["Text": "set it to \(Int(level))%"]) }
                .buttonStyle(.bordered)
        }.disabled(s.working)
    }
}

struct Preferences: View {
    @ObservedObject var s: Station
    @StateObject private var browser = Discovery()
    @Environment(\.dismiss) private var dismiss
    @State private var scan = false
    @State private var importing = false
    var body: some View {
        NavigationStack {
            Form {
                Section("Mac · TLS") {
                    ForEach(browser.hosts, id: \.self) { host in Button(host) { s.host = host } }
                    TextField("mac-mini.local", text: $s.host).textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    SecureField(s.label("Einmalcode", "Single-use code"), text: $s.code)
                    if DataScannerViewController.isSupported && DataScannerViewController.isAvailable {
                        Button(s.label("QR-Code scannen", "Scan QR code")) { scan = true }
                    }
                    Button(s.code.isEmpty ? s.label("Verbinden", "Connect") : s.label("Koppeln", "Pair")) {
                        Task {
                            await s.connect(pair: !s.code.isEmpty)
                            if s.dashboard != nil { dismiss() }
                        }
                    }
                    if !s.message.isEmpty { Text(s.message).foregroundStyle(.orange) }
                }.disabled(s.connecting)
                Section(s.label("Sprache", "Voice")) {
                    Toggle(
                        s.label("Vorläufiges Transkript · mehr Rechenzeit", "Live preview · more processing"),
                        isOn: $s.preview)
                    Toggle(s.label("Antworten sprechen", "Speak replies"), isOn: $s.speech)
                    Picker(s.label("Stimme", "Voice"), selection: $s.voice) {
                        Text("Auto").tag("")
                        ForEach(
                            AVSpeechSynthesisVoice.speechVoices().filter {
                                $0.language.hasPrefix(s.en ? "en" : "de")
                            }, id: \.identifier
                        ) { voice in Text(voice.name).tag(voice.identifier) }
                    }
                    TextField("Hey Hestia", text: $s.phrase).onChange(of: s.phrase) { _ in
                        s.templates = WakeTemplates()
                    }
                    Button(s.label("Core ML Schlüsselwort importieren", "Import Core ML keyword model")) {
                        importing = true
                    }
                    Text(
                        !s.wakeReady
                            ? s.label("Nur manuelle Aufnahme", "Push-to-talk only")
                            : s.label("Lokale Erkennung", "Local detection"))
                    if s.spotter == nil {
                        Text(
                            s.label(
                                "Experimentell · dreimal nur das Schlüsselwort aufnehmen. Muster bleiben bis zum Beenden im Speicher.",
                                "Experimental · record just the wake phrase three times. Patterns stay in memory until quit."
                            )
                        ).font(.caption)
                        Button(
                            s.enrolling
                                ? s.label("Aufnahme beenden", "Stop recording")
                                : "\(s.phrase) · \(s.templates.count)/3"
                        ) { s.enroll() }
                        .foregroundStyle(s.enrolling ? .red : .indigo)
                    }
                    if let ms = s.wakeMS { Text("Wake · \(ms) ms") }
                    Slider(value: $s.sensitivity, in: 0.5...2) { Text(s.label("Empfindlichkeit", "Sensitivity")) }
                    Stepper(
                        s.label("Nachfragen", "Follow-up") + " · \(Int(s.follow)) s", value: $s.follow, in: 0...30)
                    Toggle(s.label("Im Hintergrund zuhören", "Background listening"), isOn: $s.background)
                    Text(
                        s.label(
                            "Im Zeitfenster für Nachfragen wird Sprache auch ohne Schlüsselwort übertragen.",
                            "During follow-up, speech is sent without another keyword.")
                    ).font(.caption)
                }
                if let home = s.dashboard {
                    Section(
                        home.Profile.Name + " · "
                            + (home.Profile.Control
                                ? s.label("Steuern", "Control") : s.label("Lesen", "Read only"))
                    ) {
                        ForEach(home.Devices) { device in
                            LabeledContent(
                                device.Room + " · " + device.Name,
                                value: device.State?.value ?? device.State?.power.map { $0 ? "ON" : "OFF" } ?? "—")
                        }
                    }
                }
            }
            .navigationTitle("Hestia")
            .toolbar { Button(s.label("Fertig", "Done")) { dismiss() } }
            .sheet(isPresented: $scan) {
                Scanner {
                    s.code = $0
                    scan = false
                }
            }
            .fileImporter(isPresented: $importing, allowedContentTypes: [.data]) { result in
                Task {
                    do { s.spotter = try await KeywordSpotter.install(result.get()) } catch {
                        s.message = error.localizedDescription
                    }
                }
            }
        }.onAppear { s.cancel() }.onDisappear { if s.enrolling { s.cancel() } }
    }
}

struct Scanner: UIViewControllerRepresentable {
    let found: (String) -> Void
    class Delegate: NSObject, DataScannerViewControllerDelegate {
        let found: (String) -> Void
        init(_ found: @escaping (String) -> Void) { self.found = found }
        func dataScanner(
            _ dataScanner: DataScannerViewController, didAdd addedItems: [RecognizedItem],
            allItems: [RecognizedItem]
        ) {
            if case .barcode(let code)? = addedItems.first, let value = code.payloadStringValue { found(value) }
        }
    }
    func makeCoordinator() -> Delegate { Delegate(found) }
    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])])
        scanner.delegate = context.coordinator
        try? scanner.startScanning()
        return scanner
    }
    func updateUIViewController(_ controller: DataScannerViewController, context: Context) {}
}
