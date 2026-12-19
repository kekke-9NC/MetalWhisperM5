import CryptoKit
import Foundation
import XCTest
@testable import MetalWhisperM5

final class ModelIntegrationTests: XCTestCase {
    private static let sampleSHA256 = "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e"
    private static let sampleURL = URL(string:
        "https://raw.githubusercontent.com/ggml-org/whisper.cpp/2eeeba56e9edd762b4b38467bab96c2517163158/samples/jfk.wav"
    )!

    @MainActor
    func testPublicSpeechAutoFallbackBatchAndTimestamps() async throws {
        let (modelURL, audioURL, directory) = try await fixture()
        defer { try? FileManager.default.removeItem(at: directory) }

        let automatic = try MetalWhisperEngine(
            modelURL: modelURL, configuration: .init(maxBatchPacks: 2, enableProfiling: true)
        )
        let fallback = try MetalWhisperEngine(
            modelURL: modelURL,
            configuration: .init(
                encoderBackend: .mps, decoderBackend: .mps, crossKVFormat: .f16,
                maxBatchPacks: 2, enableProfiling: true
            )
        )
        let options = MetalWhisperDecodeOptions(languageCode: "en")
        let result = try automatic.transcribe(audioURL: audioURL, options: options)
        XCTAssertTrue(result.text.lowercased().contains("ask not what your country can do for you"), result.text)
        XCTAssertTrue(result.text.lowercased().contains("ask what you can do for your country"), result.text)
        XCTAssertEqual(result.detectedLanguage, "en")
        XCTAssertEqual(result.durationSeconds, 11, accuracy: 0.001)
        XCTAssertFalse(result.segments.isEmpty)
        XCTAssertFalse(result.tokens.isEmpty)
        XCTAssertEqual(result.profile?.encodedPacks, 1)

        let portable = try fallback.transcribe(audioURL: audioURL, options: options)
        // Quantized and F16 caches can choose different punctuation for the same words.
        XCTAssertEqual(Self.words(in: portable.text), Self.words(in: result.text))
        let profile = try XCTUnwrap(portable.profile)
        XCTAssertEqual(profile.encoderBackend, .mps)
        XCTAssertEqual(profile.decoderBackend, .mps)
        XCTAssertEqual(profile.crossKVFormat, .f16)
        XCTAssertEqual(profile.encodedPacks, 1)

        let samples = try AudioLoader.load16kHzMono(from: audioURL)
        let full = MetalWhisperPackInput(samples: samples, durationSeconds: result.durationSeconds)
        let prefixSamples = Array(samples.prefix(80_000))
        let prefix = MetalWhisperPackInput(samples: prefixSamples, durationSeconds: 5)
        let fullText = try XCTUnwrap(automatic.transcribeBatch(packs: [full], options: options).first?.text)
        let prefixText = try XCTUnwrap(automatic.transcribeBatch(packs: [prefix], options: options).first?.text)
        XCTAssertEqual(fullText.trimmingCharacters(in: .whitespacesAndNewlines), result.text)
        XCTAssertNotEqual(fullText, prefixText)
        let batch = try automatic.transcribeBatch(packs: [full, prefix, full], options: options)
        XCTAssertEqual(batch.map(\.text), [fullText, prefixText, fullText])

        let repeated = samples + [Float](repeating: 0, count: 480_000 - samples.count) + samples
        let long = try automatic.transcribe(samples16kHz: repeated, options: options)
        XCTAssertEqual(long.durationSeconds, 41, accuracy: 0.001)
        XCTAssertEqual(long.profile?.encodedPacks, 2)
        XCTAssertTrue(long.segments.contains { $0.start >= 30 && $0.end <= 41.001 })
        XCTAssertTrue(long.tokens.contains { $0.start >= 30 })
        XCTAssertEqual(long.segments.map(\.start), long.segments.map(\.start).sorted())
    }

    @MainActor
    func testDictionarySpeechSilenceAndFallback() async throws {
        let (modelURL, audioURL, directory) = try await fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let samples = try AudioLoader.load16kHzMono(from: audioURL)
        let engine = try MetalWhisperEngine(
            modelURL: modelURL, configuration: .init(maxBatchPacks: 2, enableProfiling: true)
        )
        var options = MetalWhisperDecodeOptions(languageCode: "en", temperatureSchedule: [0])
        let baseline = try engine.transcribe(samples16kHz: samples, options: options)
        XCTAssertTrue(baseline.text.lowercased().contains("your country"), baseline.text)
        XCTAssertFalse(baseline.tokens.isEmpty)

        options.dictionary = .init()
        let empty = try engine.transcribe(samples16kHz: samples, options: options)
        XCTAssertEqual(Array(empty.text.utf8), Array(baseline.text.utf8))
        XCTAssertEqual(empty.tokens, baseline.tokens)
        XCTAssertEqual(empty.segments, baseline.segments)

        // Check the common stem too, in case the decoder drops or splits the numeric suffix.
        let entries = (0..<300).map { MetalWhisperDictionaryEntry(term: "QuasarLab\($0)") }
        options.dictionary = .init(entries: entries)
        let speech = try engine.transcribe(samples16kHz: samples, options: options)
        XCTAssertTrue(speech.text.lowercased().contains("ask not"), speech.text)
        XCTAssertFalse(speech.text.lowercased().contains("quasar"), speech.text)
        let silence = try engine.transcribe(samples16kHz: [Float](repeating: 0, count: samples.count), options: options)
        XCTAssertFalse(silence.text.lowercased().contains("quasar"), silence.text)
        XCTAssertFalse(silence.segments.contains { $0.text.lowercased().contains("quasar") })
        XCTAssertEqual(silence.profile?.encodedPacks, 0)

        // Skip more than a full prefetch queue between two speech windows.
        let quiet = MetalWhisperPackInput(samples: [0, 0], durationSeconds: 1)
        let spoken = MetalWhisperPackInput(samples: samples, durationSeconds: 11)
        let mixed = [quiet, spoken] + Array(repeating: quiet, count: 20) + [spoken, quiet]
        let results = try engine.transcribeBatch(packs: mixed, options: options)
        XCTAssertEqual(results.count, mixed.count)
        for (index, result) in results.enumerated() {
            if index == 1 || index == mixed.count - 2 {
                XCTAssertTrue(result.text.lowercased().contains("ask not"), result.text)
            } else {
                XCTAssertEqual(result.text, "")
                XCTAssertEqual(result.noSpeechProb, 1)
                XCTAssertEqual(result.encodeMs, 0)
                XCTAssertEqual(result.decodeMs, 0)
            }
        }

        // Isolate post-processing from any changes to beam selection.
        options.dictionary = .init(entries: [.init(term: "COUNTRY", aliases: ["country"], boost: 0)], maxPromptTokens: 0)
        let normalized = try engine.transcribe(samples16kHz: samples, options: options)
        XCTAssertTrue(normalized.text.contains("your COUNTRY"), normalized.text)
        XCTAssertTrue(normalized.segments.contains { $0.text.contains("COUNTRY") })
        XCTAssertTrue(normalized.tokens.contains { $0.text.contains("COUNTRY") })
        for segment in normalized.segments {
            XCTAssertEqual(segment.tokens.map(\.text).joined(), segment.text)
        }
        XCTAssertEqual(normalized.segments.map(\.start), baseline.segments.map(\.start))
        XCTAssertEqual(normalized.segments.map(\.end), baseline.segments.map(\.end))

        // Force a temperature retry, then reuse both slots for new packs.
        options.temperatureSchedule = [0, 0.01]
        options.compressionRatioThreshold = 0
        // Sparse speech triggers verification. The caller prompt must not restart it on fallback.
        options.dictionary = .init(entries: [.init(term: "country")])
        let full = MetalWhisperPackInput(samples: samples, durationSeconds: 30, initialPrompt: "Speech.")
        let retried = try engine.transcribeBatch(packs: Array(repeating: full, count: 4), options: options)
        XCTAssertEqual(retried.count, 4)
        for pack in retried {
            XCTAssertEqual(pack.temperatureUsed, 0.01)
            XCTAssertTrue(pack.text.lowercased().contains("your country"), pack.text)
        }

        options = .init(languageCode: "en", temperatureSchedule: [0])
        let reset = try engine.transcribe(samples16kHz: samples, options: options)
        XCTAssertEqual(reset.text, baseline.text)
        XCTAssertEqual(reset.tokens, baseline.tokens)
    }

    @MainActor
    func testDictionaryThirtyMinuteBatchReuse() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["METAL_WHISPER_TEST_30_MINUTES"] == "1",
                          "Set METAL_WHISPER_TEST_30_MINUTES=1 to exercise 60 consecutive windows")
        let (modelURL, audioURL, directory) = try await fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let samples = try AudioLoader.load16kHzMono(from: audioURL)
        let window = samples + [Float](repeating: 0, count: 480_000 - samples.count)
        let engine = try MetalWhisperEngine(
            modelURL: modelURL, configuration: .init(maxBatchPacks: 2)
        )
        let options = MetalWhisperDecodeOptions(
            languageCode: "en", temperatureSchedule: [0], dictionary: .init(entries: [.init(term: "country")])
        )
        let pack = MetalWhisperPackInput(samples: window, durationSeconds: 30)
        let results = try engine.transcribeBatch(packs: Array(repeating: pack, count: 60), options: options)
        XCTAssertEqual(results.count, 60)
        for (index, result) in results.enumerated() {
            let text = result.text.lowercased()
            XCTAssertEqual(text.components(separatedBy: "ask not").count, 2, "Window \(index) \(text)")
            XCTAssertTrue(text.contains("for your country"), "Window \(index) \(text)")
        }
    }

    @MainActor
    private func fixture() async throws -> (URL, URL, URL) {
        let environment = ProcessInfo.processInfo.environment
        let modelPath = environment["METAL_WHISPER_MODEL_PATH"] ?? ""
        try XCTSkipIf(modelPath.isEmpty, "Set METAL_WHISPER_MODEL_PATH to a large-v3 GGML or GGUF model")
        _ = try requireMetalDevice()
        let modelURL = URL(fileURLWithPath: modelPath)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        do {
            return (modelURL, try await Self.verifiedSample(environment: environment, temporaryDirectory: directory), directory)
        } catch {
            try? FileManager.default.removeItem(at: directory)
            throw error
        }
    }

    private static func words(in text: String) -> [Substring] {
        text.split { $0.isWhitespace || $0.isPunctuation }
    }

    private static func verifiedSample(environment: [String: String], temporaryDirectory: URL) async throws -> URL {
        let checkoutSample = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Benchmarks/samples/jfk.wav")
        let override = environment["METAL_WHISPER_TEST_AUDIO_PATH"].flatMap {
            $0.isEmpty ? nil : URL(fileURLWithPath: $0)
        }
        let cachedSample = FileManager.default.fileExists(atPath: checkoutSample.path) ? checkoutSample : nil
        if let localSample = override ?? cachedSample {
            try verifySampleDigest(Data(contentsOf: localSample))
            return localSample
        }

        let request = URLRequest(url: sampleURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 30)
        let (download, response) = try await URLSession.shared.data(for: request)
        let status = try XCTUnwrap((response as? HTTPURLResponse)?.statusCode)
        guard status == 200 else { throw NSError(domain: "Public sample HTTP response", code: status) }
        try verifySampleDigest(download)
        let sample = temporaryDirectory.appendingPathComponent("jfk.wav")
        try download.write(to: sample, options: .atomic)
        return sample
    }

    private static func verifySampleDigest(_ data: Data) throws {
        let actual = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        guard actual == sampleSHA256 else {
            throw NSError(domain: "JFK sample SHA-256 mismatch", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Expected JFK sample SHA-256 \(sampleSHA256), got \(actual)"
            ])
        }
    }
}
