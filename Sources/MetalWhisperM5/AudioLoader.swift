import AudioToolbox
import AVFoundation
import Foundation

enum AudioLoader {
    static let sampleRate = 16_000

    static func load16kHzMono(from url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        return try load16kHzMono(file: file, estimatedFrames: file.length)
    }

    static func load16kHzMono(file: AVAudioFile, estimatedFrames: AVAudioFramePosition) throws -> [Float] {
        let source = file.processingFormat
        guard let input = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: 32_768) else {
            throw MetalWhisperError.invalidAudioInput
        }

        // Compressed streams may report an approximate length. Bound the initial
        // allocation and let the decoder determine where the stream ends.
        var samples: [Float] = []
        let estimate = Double(max(0, estimatedFrames)) * Double(sampleRate) / source.sampleRate
        if estimate.isFinite { samples.reserveCapacity(Int(min(estimate, Double(sampleRate * 60)))) }
        if source.sampleRate == Double(sampleRate), source.channelCount == 1 {
            while true {
                try Task.checkCancellation()
                guard try read(file, into: input, requested: input.frameCapacity) else {
                    break
                }
                try appendMonoSamples(from: input, to: &samples)
            }
        } else {
            guard let target = AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false
            ), let converter = AVAudioConverter(from: source, to: target),
               let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: 32_768) else {
                throw MetalWhisperError.invalidAudioInput
            }
            converter.downmix = true
            let reader = ConverterInput(file: file, buffer: input)
            while true {
                try Task.checkCancellation()
                var conversionError: NSError?
                let status = converter.convert(to: output, error: &conversionError) { packetCount, inputStatus in
                    reader.next(requested: packetCount, status: inputStatus)
                }
                if let readError = reader.error { throw readError }
                if let conversionError { throw conversionError }
                if status == .error { throw MetalWhisperError.invalidAudioInput }
                try appendMonoSamples(from: output, to: &samples)
                if status == .endOfStream { break }
                if status == .inputRanDry && reader.reachedEnd && output.frameLength == 0 { break }
            }
        }

        guard !samples.isEmpty else { throw MetalWhisperError.invalidAudioInput }
        return samples
    }

    static func chunkRanges(sampleCount: Int, samplesPerWindow: Int = 480_000) -> [Range<Int>] {
        guard sampleCount > 0, samplesPerWindow > 0 else { return [] }
        return stride(from: 0, to: sampleCount, by: samplesPerWindow).map { start in
            start..<(start + min(samplesPerWindow, sampleCount - start))
        }
    }

    // Leave room for the decoder to finish a phrase before the 30 s model limit.
    // Each cut is shared by adjacent packs, so sample and timestamp offsets stay exact.
    static func pauseAwareRanges(_ samples: [Float], samplesPerWindow: Int) throws -> [Range<Int>] {
        guard samplesPerWindow == 30 * sampleRate, samples.count > samplesPerWindow else {
            return chunkRanges(sampleCount: samples.count, samplesPerWindow: samplesPerWindow)
        }

        let hop = sampleRate / 50 // 20 ms, aligned to Whisper timestamp ticks
        let radius = 8 // Compare 320 ms of energy centered on each potential cut.
        var ranges: [Range<Int>] = []
        var start = 0
        while samples.count - start > samplesPerWindow {
            try Task.checkCancellation()
            // Search from 26 to 29.7 s, leaving at least five seconds for final speech.
            let limit = min(start + samplesPerWindow - 15 * hop, samples.count - 5 * sampleRate)
            let last = limit - limit % hop
            let first = min(start + 26 * sampleRate, last - sampleRate)
            let steps = (last - first) / hop
            var energy: [Double] = []
            energy.reserveCapacity(steps + 2 * radius)
            for frame in -radius..<(steps + radius) {
                let offset = first + frame * hop
                var sum = 0.0
                for sample in samples[offset..<(offset + hop)] {
                    let value = Double(sample)
                    sum += value * value
                }
                energy.append(sum)
            }

            // Keep the full window across digital silence to avoid extra silent packs.
            var cut = start + samplesPerWindow
            let end = samples.count - cut < 5 * sampleRate ? samples.count : cut
            if energy.contains(where: { $0 > 0 }) || samples[last..<end].contains(where: { $0 != 0 }) {
                var best = Double.infinity
                for step in 0...steps {
                    let score = energy[step..<(step + 2 * radius)].reduce(0, +)
                    // Prefer later cuts on ties to keep batch sizes down.
                    if score <= best {
                        best = score
                        cut = first + step * hop
                    }
                }
            }
            ranges.append(start..<cut)
            start = cut
        }
        ranges.append(start..<samples.count)
        return ranges
    }

    // AVAudioConverter requests input synchronously. This state is local to one converter
    // and is inspected by the caller only after each conversion call returns.
    private final class ConverterInput: @unchecked Sendable {
        private let file: AVAudioFile
        private let buffer: AVAudioPCMBuffer
        private(set) var reachedEnd = false
        private(set) var error: Error?

        init(file: AVAudioFile, buffer: AVAudioPCMBuffer) {
            self.file = file
            self.buffer = buffer
        }

        func next(
            requested: AVAudioFrameCount, status: UnsafeMutablePointer<AVAudioConverterInputStatus>
        ) -> AVAudioPCMBuffer? {
            if !reachedEnd {
                do {
                    if try AudioLoader.read(file, into: buffer, requested: requested) {
                        status.pointee = .haveData
                        return buffer
                    }
                } catch {
                    self.error = error
                }
                reachedEnd = true
            }
            status.pointee = .endOfStream
            return nil
        }
    }

    private static func read(
        _ file: AVAudioFile, into buffer: AVAudioPCMBuffer,
        requested: AVAudioFrameCount
    ) throws -> Bool {
        let frames = min(requested, buffer.frameCapacity)
        guard frames > 0 else { return false }
        buffer.frameLength = 0
        do {
            try file.read(into: buffer, frameCount: frames)
        } catch let error as NSError where error.domain == NSOSStatusErrorDomain
            && error.code == Int(kAudioFileEndOfFileError) {
            // Some decoders return an EOF status instead of a zero-length buffer.
        } catch let error as NSError where isGenericEOF(
            error, frameLength: buffer.frameLength, position: file.framePosition, length: file.length
        ) {
            return false
        }
        return buffer.frameLength > 0
    }

    // Some AVAudioFile reads surface a generic Foundation error at EOF.
    // Only consult the reported length after a failed read, since it can be underestimated.
    static func isGenericEOF(
        _ error: NSError, frameLength: AVAudioFrameCount,
        position: AVAudioFramePosition, length: AVAudioFramePosition
    ) -> Bool {
        error.domain == "Foundation._GenericObjCError" && error.code == 0
            && frameLength == 0 && position >= length
    }

    private static func appendMonoSamples(from buffer: AVAudioPCMBuffer, to samples: inout [Float]) throws {
        guard let channel = buffer.floatChannelData?.pointee else { throw MetalWhisperError.invalidAudioInput }
        let frames = UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))
        guard frames.allSatisfy(\.isFinite) else { throw MetalWhisperError.invalidAudioInput }
        samples.append(contentsOf: frames)
    }
}
