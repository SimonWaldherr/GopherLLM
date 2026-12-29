import Foundation

// Drive the tap synchronously with PCM blocks. No microphone permission,
// installed speech model or running host is needed.
@main
struct AudioTest {
    static func main() {
        let streamed = Counter()
        let completed = Counter()
        let manual = ClipAccumulator(
            mode: .manual, sensitivity: 1,
            stream: { streamed.add($0.count) },
            onClip: { samples in
                precondition(samples.isEmpty)
                completed.add(1)
            })
        let block = [Float](repeating: 0.1, count: 2048)
        for _ in 0..<240 { block.withUnsafeBufferPointer(manual.push) }
        precondition(streamed.value == 30 * 16_000 && completed.value == 1)
        precondition(manual.finish().isEmpty)

        let detected = Counter()
        let wake = ClipAccumulator(mode: .wake, sensitivity: 1, stream: nil) {
            detected.add($0.count)
        }
        func feed(_ level: Float, blocks: Int) {
            let buffer = [Float](repeating: level, count: 800)
            for _ in 0..<blocks { buffer.withUnsafeBufferPointer(wake.push) }
        }

        // A short impulse after a long pre-roll must not count as speech.
        feed(0, blocks: 12)
        feed(0.1, blocks: 1)
        feed(0, blocks: 16)
        precondition(detected.value == 0)

        // Preserve the last 350 ms before speech and a pause mid-sentence.
        feed(0, blocks: 12)
        feed(0.1, blocks: 5)
        feed(0, blocks: 8)
        feed(0.1, blocks: 5)
        feed(0, blocks: 15)
        precondition(detected.value == 0)
        feed(0, blocks: 1)
        precondition(detected.value == (7 + 5 + 8 + 5 + 16) * 800)
        print("Hestia audio capture tests passed")
    }
}

private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    func add(_ n: Int) { lock.withLock { count += n } }
}
