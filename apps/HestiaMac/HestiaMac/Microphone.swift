import AVFoundation
import Foundation

/// The audio tap owns the converter. Only the accumulator crosses threads.
final class Microphone {
    enum Mode { case manual, wake }
    private let engine = AVAudioEngine()
    private let accumulator: ClipAccumulator

    init(mode: Mode, sensitivity: Float = 1, stream: (@Sendable ([Float]) -> Void)? = nil, onClip: @escaping @Sendable ([Float]) -> Void) throws {
        accumulator = ClipAccumulator(mode: mode, sensitivity: sensitivity, stream: stream, onClip: onClip)
        let node = engine.inputNode
        let input = node.outputFormat(forBus: 0)
        guard input.channelCount > 0, input.sampleRate > 0,
              let mono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: input, to: mono) else {
            throw CaptureError.badFormat
        }
        let accumulator = accumulator
        node.installTap(onBus: 0, bufferSize: 2048, format: input) { buffer, _ in
            let frames = AVAudioFrameCount(ceil(Double(buffer.frameLength) * 16_000 / input.sampleRate) + 32)
            guard let converted = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: frames) else { return }
            var sent = false
            var error: NSError?
            converter.convert(to: converted, error: &error) { _, status in
                if sent { status.pointee = .noDataNow; return nil }
                sent = true
                status.pointee = .haveData
                return buffer
            }
            guard error == nil, let samples = converted.floatChannelData?.pointee else { return }
            accumulator.push(UnsafeBufferPointer(start: samples, count: Int(converted.frameLength)))
        }
        do { try engine.start() } catch {
            node.removeTap(onBus: 0)
            throw error
        }
    }

    func stop() -> [Float] {
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        return accumulator.finish()
    }

    private enum CaptureError: LocalizedError {
        case badFormat
        var errorDescription: String? { "Das Mikrofon liefert kein unterstütztes Audioformat." }
    }
}

final class ClipAccumulator: @unchecked Sendable {
    private let lock = NSLock()
    private let mode: Microphone.Mode
    private let onClip: @Sendable ([Float]) -> Void
    private let stream: (@Sendable ([Float]) -> Void)?
    private var manualFrames = 0
    private var voicedFrames = 0
    private var samples: [Float] = []
    private var preRoll: [Float] = []
    private var quiet = 0
    private var noise: Float = 0.000008
    private let sensitivity: Float
    private var overflow = false
    private var overflowFrames = 0
    private var stopped = false

    init(mode: Microphone.Mode, sensitivity: Float, stream: (@Sendable ([Float]) -> Void)?, onClip: @escaping @Sendable ([Float]) -> Void) {
        self.stream = stream
        self.mode = mode
        self.sensitivity = max(0.5, min(2, sensitivity))
        self.onClip = onClip
    }

    func push(_ chunk: UnsafeBufferPointer<Float>) {
        guard !chunk.isEmpty else { return }
        let clip: [Float]? = lock.withLock {
            guard !stopped else { return nil }
            if mode == .manual {
                let frames = chunk.prefix(480_000 - manualFrames).map { min(1, max(-1, $0)) }
                manualFrames += frames.count
                if let stream { stream(frames) } else { samples.append(contentsOf: frames) }
                if manualFrames == 480_000 {
                    stopped = true
                    return samples
                }
                return nil
            }

            let energy = chunk.reduce(Float.zero) { $0 + $1 * $1 } / Float(chunk.count)
            let threshold = max(0.000025, noise * (samples.isEmpty ? 6 : 3)) / sensitivity
            let loud = energy > threshold
            if !loud { noise += (energy - noise) * 0.06 }
            if samples.isEmpty && !overflow {
                if !loud {
                    preRoll.append(contentsOf: chunk)
                    if preRoll.count > 5600 { preRoll.removeFirst(preRoll.count - 5600) }
                    return nil
                }
                samples = preRoll
                preRoll = []
            }
            if loud { voicedFrames += chunk.count }
            quiet = loud ? 0 : quiet + chunk.count
            if !overflow {
                samples.append(contentsOf: chunk)
                if samples.count > 240_000 { overflow = true; samples = [] }
            }
            // Recover from a constant fan that was already running at
            // startup, without treating an overlong recording as a command.
            if overflow {
                overflowFrames += chunk.count
                noise += (energy - noise) * 0.02
                if overflowFrames > 48000 { quiet = 12800 }
            }
            guard quiet >= 12800 else { return nil }
            let result = overflow || voicedFrames < 2400 ? nil : samples.map { min(1, max(-1, $0)) }
            samples = []
            quiet = 0
            voicedFrames = 0
            overflow = false
            overflowFrames = 0
            return result
        }
        if let clip { onClip(clip) }
    }

    func finish() -> [Float] {
        lock.withLock {
            stopped = true
            defer { samples = []; preRoll = [] }
            return mode == .manual ? samples : []
        }
    }
}

import CoreML

/// Local raw-waveform keyword classifier. Run on a worker, never the audio tap.
final class KeywordSpotter: @unchecked Sendable {
    private let model: MLModel
    init(url: URL) throws {
        model = try MLModel(contentsOf: url)
        guard let shape = model.modelDescription.inputDescriptionsByName["audio"]?.multiArrayConstraint,
              shape.shape == [16000], shape.dataType == .float32,
              model.modelDescription.outputDescriptionsByName["probability"]?.type == .double else {
            throw CocoaError(.fileReadCorruptFile)
        }
    }

    static var location: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Keyword.mlmodelc")
    }

    static func install(_ source: URL) async throws -> KeywordSpotter {
        try await Task.detached {
            let access = source.startAccessingSecurityScopedResource()
            defer { if access { source.stopAccessingSecurityScopedResource() } }
            let compiled = try MLModel.compileModel(at: source)
            _ = try KeywordSpotter(url: compiled)
            let fm = FileManager.default
            try fm.createDirectory(at: location.deletingLastPathComponent(), withIntermediateDirectories: true)
            if fm.fileExists(atPath: location.path) { try fm.removeItem(at: location) }
            try fm.copyItem(at: compiled, to: location)
            return try KeywordSpotter(url: location)
        }.value
    }

    func matches(_ clip: [Float]) async throws -> Bool {
        try await Task.detached(priority: .userInitiated) { [self] in
            let input = try MLMultiArray(shape: [16000], dataType: .float32)
            let features = try MLDictionaryFeatureProvider(dictionary: ["audio": input])
            for start in stride(from: 0, to: min(24000, clip.count), by: 3200) {
                let count = min(16000, clip.count - start)
                input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
                    for i in 0..<16000 { buffer[i] = i < count ? clip[start+i] : 0 }
                }
                let prediction = try model.prediction(from: features)
                if (prediction.featureValue(for: "probability")?.doubleValue ?? 0) >= 0.94 { return true }
            }
            return false
        }.value
    }
}

@MainActor protocol SpeechOutput {
    func speak(_ text: String, language: String, voice: String)
    func stop()
}
@MainActor final class AppleOutput: SpeechOutput {
    private let engine = AVSpeechSynthesizer()
    var speaking: Bool { engine.isSpeaking }
    func stop() { engine.stopSpeaking(at: .immediate) }
    func speak(_ text: String, language: String, voice: String = "") {
        stop()
        let utterance = AVSpeechUtterance(string: String(text.prefix(800)))
        let installed = AVSpeechSynthesisVoice.speechVoices()
        guard let selected = installed.first(where: { $0.identifier == voice }) ??
                installed.first(where: { $0.language.hasPrefix(language) }) else { return }
        utterance.voice = selected
        engine.speak(utterance)
    }
}

extension Array where Element == Float {
    var pcm16: [Int16] { map { Int16(Swift.max(-1, Swift.min(1, $0)) * 32767) } }
}

#if os(iOS)
/// Optional speaker-dependent keyword spotting for devices without a Core ML
/// classifier. Only derived spectral contours are retained, in memory.
struct WakeTemplates: Sendable {
    private typealias Frame = [Float]
    private var examples: [[Frame]] = []
    var count: Int { examples.count }
    var ready: Bool { count == 3 }

    // Log-band energy, normalized per frame. Trim only the enrollment
    // endpoints. At detection time the remaining audio may be a command.
    private static func features(_ samples: [Float]) -> [Frame] {
        let signal = samples.prefix(40000)
        guard signal.count >= 4000 else { return [] }
        let coefficients = (0..<36).map { band in
            2 * cos(2 * Float.pi * 140 * pow(1.105, Float(band)) / 16000)
        }
        let frames = stride(from: 0, through: signal.count - 400, by: 320).map { start in
            signal[start..<start+400]
        }
        let powers = frames.map { frame in frame.reduce(Float.zero) { $0 + $1 * $1 } / 400 }
        let gate = max(0.000018, (powers.max() ?? 0) * 0.015)
        guard let start = powers.firstIndex(where: { $0 > gate }),
              let end = powers.lastIndex(where: { $0 > gate }), end - start >= 14 else { return [] }
        return frames[start...end].map { frame in
            var bands = [Float](repeating: 0, count: 12)
            for (index, c) in coefficients.enumerated() {
                var a: Float = 0, b: Float = 0
                for sample in frame {
                    let next = sample + c * a - b
                    b = a
                    a = next
                }
                bands[index / 3] += max(0, a*a + b*b - c*a*b)
            }
            bands = bands.map { log($0 + 0.0001) }
            let mean = bands.reduce(0,+) / Float(bands.count)
            bands = bands.map { $0 - mean }
            let length = sqrt(bands.reduce(Float(0)) { $0 + $1*$1 } + 0.00001)
            return bands.map { $0 / length }
        }
    }

    mutating func add(_ samples: [Float]) throws {
        let frames = Self.features(samples)
        guard (15...90).contains(frames.count) else { throw CocoaError(.fileReadCorruptFile) }
        if ready { examples = [] }
        examples.append(frames)
    }

    func matches(_ samples: [Float]) async -> Bool {
        guard ready else { return false }
        return await Task.detached(priority: .userInitiated) {
            let input = Self.features(samples)
            guard !input.isEmpty else { return false }
            // Prefix dynamic time warping allows speaking-rate differences
            // without searching unrelated speech later in the clip.
            var votes = 0
            for reference in examples {
                var prev = [Float](repeating: .infinity, count: input.count+1)
                prev[0] = 0
                for (i, frame) in reference.enumerated() {
                    var row = [Float](repeating: .infinity, count: prev.count)
                    for j in input.indices where abs(i-j) <= 4 + i/4 {
                        var dot: Float = 0
                        for k in frame.indices { dot += input[j][k] * frame[k] }
                        row[j+1] = 1 - dot + min(prev[j], prev[j+1]+0.08, row[j]+0.08)
                    }
                    prev = row
                }
                if (prev.min() ?? .infinity) / Float(reference.count) < 0.22 { votes += 1 }
            }
            return votes >= 2
        }.value
    }
}
#endif
