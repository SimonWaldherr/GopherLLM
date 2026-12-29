import AVFoundation
import SwiftUI

@MainActor final class Station: ObservableObject {
    @Published var host = UserDefaults.standard.string(forKey: "host") ?? ""
    @Published var code = ""
    @Published var dashboard: Dashboard?
    @Published var reply: Answer?
    @Published var message = ""
    @Published var partial = ""
    @AppStorage("preview") var preview = false
    @Published var manual = false
    @Published var listening = false
    @Published var transmitting = false
    @Published var speaking = false
    @Published var working = false
    @Published var background = false
    @Published var handsFree = false
    @Published var spotter = try? KeywordSpotter(url: KeywordSpotter.location)
    @Published var templates = WakeTemplates()
    @Published var enrolling = false
    var wakeReady: Bool { spotter != nil || templates.ready }
    @Published var wakeMS: Int?
    @AppStorage("phrase") var phrase = "Hey Hestia"
    @AppStorage("voice") var voice = ""
    @AppStorage("speech") var speech = true
    @AppStorage("sensitivity") var sensitivity = 1.0
    @AppStorage("follow") var follow = 5.0
    private var link: Transport?
    private var microphone: Microphone?
    private let output = AppleOutput()
    private var work: Task<Void, Never>?
    private var stream: AsyncStream<[Float]>.Continuation?
    private var until = Date.distantPast
    private var generation = UUID()
    private var refreshing: Transport?
    private var pendingCancel: Task<Void, Never>?
    @Published private(set) var connecting = false
    var en: Bool {
        dashboard?.Profile.Language == "en"
            || (dashboard == nil && Locale.current.language.languageCode?.identifier != "de")
    }
    func label(_ de: String, _ english: String) -> String { en ? english : de }

    func connect(pair: Bool) async {
        guard !connecting else { return }
        connecting = true
        defer { connecting = false }
        let address = host.trimmingCharacters(in: .whitespacesAndNewlines)
        cancel()
        link = nil
        dashboard = nil
        reply = nil
        message = ""
        do {
            var key = Vault.read()
            if pair {
                key = try await Transport(
                    host: address, credential: code.trimmingCharacters(in: .whitespacesAndNewlines)
                ).pair()
                code = ""
            }
            let connection = try Transport(host: address, credential: key)
            if pair { try Vault.save(key) }
            link = connection
            host = address
            UserDefaults.standard.set(address, forKey: "host")
            await refresh()
        } catch { message = label("Adresse und Code prüfen", "Check host and code") }
    }

    func refresh() async {
        guard let link, !working, refreshing !== link else { return }
        refreshing = link
        defer { if refreshing === link { refreshing = nil } }
        do {
            let data: Dashboard = try await link.send("status")
            guard link === self.link else { return }
            dashboard = data
            if !working { message = "" }
        } catch {
            if !working && link === self.link {
                cancel()
                dashboard = nil
                reply = nil
            }
        }
    }

    func cancel() {
        let active = transmitting
        generation = UUID()
        work?.cancel()
        work = nil
        stream?.finish()
        stream = nil
        _ = microphone?.stop()
        microphone = nil
        output.stop()
        enrolling = false
        handsFree = false
        listening = false
        manual = false
        partial = ""
        working = false
        transmitting = false
        speaking = false
        until = .distantPast
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        if active, let link {
            // Cancellation is peer-wide. Complete it before sending the next turn.
            pendingCancel = Task { let _: Bool? = try? await link.send("cancel") }
        }
    }

    func run(_ operation: @escaping (Transport) async throws -> Answer?) {
        guard let link, dashboard != nil, !working else { return }
        let id = generation
        working = true
        message = ""
        work = Task {
            do {
                await pendingCancel?.value
                try Task.checkCancellation()
                let answer = try await operation(link)
                try Task.checkCancellation()
                transmitting = false
                partial = ""
                if let answer {
                    reply = answer
                    if speech {
                        speaking = true
                        output.speak(answer.Result, language: en ? "en" : "de", voice: voice)
                        repeat { try await Task.sleep(for: .milliseconds(200)) } while output.speaking
                        speaking = false
                    }
                    until = Date().addingTimeInterval(follow)
                }
                working = false
                if handsFree {
                    listen()
                } else {
                    try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
                }
            } catch {
                guard generation == id else { return }
                if handsFree && (error as? URLError)?.code == .resourceUnavailable {
                    working = false
                    transmitting = false
                    listen()
                    return
                }
                cancel()
                message = label("Keine Bestätigung. Zustand prüfen.", "No confirmation. Check the device.")
            }
        }
    }

    func request(_ path: String, _ json: [String: String]) {
        cancel()
        run { [self] link in
            transmitting = true
            return try await link.send(path, json: json)
        }
    }

    private func audio() async throws {
        let allowed = await AVCaptureDevice.requestAccess(for: .audio)
        try Task.checkCancellation()
        guard allowed else { throw CocoaError(.fileReadNoPermission) }
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
        try session.setActive(true)
    }

    func talk() {
        if manual {
            _ = microphone?.stop()
            microphone = nil
            manual = false
            stream?.finish()
            stream = nil
            return
        }
        cancel()
        run { [self] link in
            try await audio()
            let (chunks, sink) = AsyncStream<[Float]>.makeStream(bufferingPolicy: .bufferingOldest(128))
            stream = sink
            let id = generation
            microphone = try Microphone(
                mode: .manual,
                stream: { samples in
                    if case .dropped = sink.yield(samples) {
                        Task { @MainActor [weak self] in if self?.generation == id { self?.cancel() } }
                    }
                }
            ) { [weak self] _ in
                Task { @MainActor in if self?.generation == id && self?.manual == true { self?.talk() } }
            }
            manual = true
            transmitting = true
            let clip: String = try await link.send("begin")
            var buffer = Data()
            var sent = 0
            for await samples in chunks {
                try Task.checkCancellation()
                samples.pcm16.withUnsafeBytes { buffer.append(contentsOf: $0) }
                if buffer.count >= 16000 {
                    sent += 1
                    if preview && sent % 4 == 0 && sent <= 12 && manual {
                        partial = try await link.send(
                            "chunk", audio: buffer, headers: ["X-Clip": clip, "X-Preview": "1"])
                    } else {
                        let _: Bool = try await link.send("chunk", audio: buffer, headers: ["X-Clip": clip])
                    }
                    buffer.removeAll(keepingCapacity: true)
                }
            }
            try Task.checkCancellation()
            return try await link.send("finish", audio: buffer, headers: ["X-Clip": clip])
        }
    }

    func enroll() {
        if enrolling {
            let clip = microphone?.stop() ?? []
            microphone = nil
            cancel()
            do {
                try templates.add(clip)
                message = ""
            } catch { message = label("Bitte kurz und deutlich sprechen", "Repeat the phrase clearly") }
            return
        }
        cancel()
        let id = generation
        enrolling = true
        work = Task { [self] in
            do {
                try await audio()
                microphone = try Microphone(mode: .manual) { [weak self] _ in
                    Task { @MainActor in if self?.generation == id { self?.cancel() } }
                }
                try await Task.sleep(for: .seconds(3))
                if generation == id && enrolling { enroll() }
            } catch {
                if generation == id {
                    cancel()
                    message = error.localizedDescription
                }
            }
        }
    }

    func listen() {
        guard !phrase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, wakeReady, dashboard != nil,
            !working, !listening
        else { return }
        handsFree = true
        let id = generation
        work = Task { [self] in
            do {
                try await audio()
                microphone = try Microphone(mode: .wake, sensitivity: Float(sensitivity)) { [weak self] clip in
                    Task { @MainActor in
                        guard let self, self.generation == id, self.listening else { return }
                        self.classify(clip)
                    }
                }
                listening = true
            } catch {
                if generation == id {
                    cancel()
                    message = error.localizedDescription
                }
            }
        }
    }

    private func classify(_ clip: [Float]) {
        guard wakeReady, !working else { return }
        _ = microphone?.stop()
        microphone = nil
        listening = false
        run { [self] link in
            let activated = Date() >= until
            if activated {
                let start = Date()
                let matched: Bool
                if let spotter {
                    matched = try await spotter.matches(clip)
                } else {
                    matched = await templates.matches(clip)
                }
                wakeMS = Int(-start.timeIntervalSinceNow * 1000)
                guard matched else { return nil }
            }
            try Task.checkCancellation()
            transmitting = true
            let id: String = try await link.send("begin", headers: ["X-Hands-Free": "1"])
            let data = clip.pcm16.withUnsafeBytes { Data($0) }
            let result: Answer = try await link.send(
                "finish", audio: data, headers: ["X-Clip": id, "X-Wake": activated ? phrase : ""])
            return result.Status == "cancelled" ? nil : result
        }
    }
}
