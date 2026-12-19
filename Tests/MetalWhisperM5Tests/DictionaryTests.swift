import Foundation
import XCTest
@testable import MetalWhisperCLI
@testable import MetalWhisperM5

final class DictionaryTests: XCTestCase {
    private let tokenizer = WhisperVocabTokenizer(
        tokenBytes: (0...255).map { [UInt8($0)] } + [Array(" a".utf8), Array("ab".utf8)],
        nVocab: 51_866
    )

    func testLoaderDefaultsAndCLI() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("dictionary.txt")
        try "\u{feff} AGN \r\n\n じゃすみん => JASMINE\n".write(to: url, atomically: true, encoding: .utf8)
        let expected = MetalWhisperDictionary(entries: [
            .init(term: "AGN"), .init(term: "JASMINE", aliases: ["じゃすみん"])
        ])
        let args = ["--model", "model", "--audio", "audio", "--dictionary", url.path]
        guard case .transcribe(let invocation) = try Arguments.parse(args, environment: [:]) else {
            return XCTFail("Missing transcription")
        }
        XCTAssertEqual(invocation.decodeOptions.dictionary, expected)
        XCTAssertThrowsError(try Arguments.parse(args + ["--output", url.path], environment: [:]))
        XCTAssertThrowsError(try Arguments.parse(Array(args.dropLast()), environment: [:]))
        for invalid in ["alias => ", "=> wrong", "a => b => c", "{"] {
            try Data(invalid.utf8).write(to: url)
            XCTAssertThrowsError(try MetalWhisperDictionary.load(from: url))
        }
        for json in [#"[{"term":"AGN"},{"term":"JASMINE","aliases":["じゃすみん"]}]"#,
                     #"{"entries":[{"term":"AGN"},{"term":"JASMINE","aliases":["じゃすみん"]}]}"#] {
            try Data(json.utf8).write(to: url)
            XCTAssertEqual(try MetalWhisperDictionary.load(from: url), expected)
        }
        try JSONEncoder().encode(expected).write(to: url)
        XCTAssertEqual(try MetalWhisperDictionary.load(from: url), expected)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: 4 * 1024 * 1024 + 1)
        try handle.close()
        XCTAssertThrowsError(try MetalWhisperDictionary.load(from: url))
        XCTAssertThrowsError(try MetalWhisperDictionary.load(from: directory))
    }

    func testDigitalSilenceAndQuietSpeech() {
        XCTAssertTrue(WhisperDictionary.isSilent(Array(repeating: 0, count: 480_000)))
        XCTAssertTrue(WhisperDictionary.isSilent(Array(repeating: 0.2, count: 1600)))
        let lsb: Float = 1 / 32768
        XCTAssertTrue(WhisperDictionary.isSilent([0, -lsb, lsb]))
        XCTAssertFalse(WhisperDictionary.isSilent(Array(repeating: 0, count: 16000) + [0.0001]))
    }

    func testValidation() {
        let entry = MetalWhisperDictionaryEntry(term: "a")
        for source in [
            MetalWhisperDictionary(entries: [entry], defaultBoost: .nan),
            .init(entries: [entry], minLogProbForBoost: .infinity),
            .init(entries: [entry], maxPromptTokens: -1),
            .init(entries: [.init(term: "x", boost: -1)]),
            .init(entries: [.init(term: "x", aliases: ["   "])]),
            .init(entries: [.init(term: "x", aliases: ["<|en|>"])]),
            .init(entries: [.init(term: "a\nb")]),
            .init(entries: [.init(term: String(repeating: "x", count: 1025))])
        ] {
            XCTAssertThrowsError(try WhisperDictionary(source, tokenizer: tokenizer, limit: 200))
        }
    }

    func testPromptVerificationUsesSpeechDensityAndEchoAcrossLanguages() throws {
        let entries: [MetalWhisperDictionaryEntry] = [.init(term: "星空"), .init(term: "観測")]
        let dictionary = try WhisperDictionary(.init(entries: entries), tokenizer: tokenizer, limit: 200)
        XCTAssertTrue(dictionary.needsPromptCheck("星空観測。", textTokens: 6, duration: 1))
        XCTAssertTrue(dictionary.needsPromptCheck("A fragment", textTokens: 3, duration: 15))
        XCTAssertTrue(dictionary.needsPromptCheck("", textTokens: 0, duration: 1))
        XCTAssertFalse(dictionary.needsPromptCheck("星空を観測した", textTokens: 8, duration: 2))
        let noPrompt = try WhisperDictionary(
            .init(entries: entries, maxPromptTokens: 0), tokenizer: tokenizer, limit: 200
        )
        XCTAssertFalse(noPrompt.needsPromptCheck("星空", textTokens: 2, duration: 10))
    }

    func testPromptSelectionRequiresConfirmationOfEntireEcho() throws {
        let dictionary = try WhisperDictionary(
            .init(entries: [.init(term: "Orbit"), .init(term: "星空")]), tokenizer: tokenizer, limit: 200
        )
        XCTAssertFalse(dictionary.preferPrompted("Orbit 星空", tokens: 6, over: "Orbit", retryTokens: 2))
        XCTAssertFalse(dictionary.preferPrompted("Orbit", tokens: 2, over: "", retryTokens: 0))
        XCTAssertFalse(dictionary.preferPrompted("Orbit", tokens: 2, over: "hello", retryTokens: 1))
        XCTAssertTrue(dictionary.preferPrompted("Orbit", tokens: 2, over: " orbit.", retryTokens: 3))
        XCTAssertTrue(dictionary.preferPrompted("星空", tokens: 4, over: "星空。", retryTokens: 5))
        XCTAssertFalse(dictionary.preferPrompted("a start", tokens: 2, over: "a start and end", retryTokens: 4))
    }

    func testFailedRetryCannotDisplaceSpeechOrConfirmUnrelatedEcho() throws {
        let dictionary = try WhisperDictionary(
            .init(entries: [.init(term: "Orbit")]), tokenizer: tokenizer, limit: 200
        )
        for (text, expected) in [("a start", true), ("Orbit", false), ("", false)] {
            XCTAssertEqual(dictionary.preferPrompted(
                text, tokens: 2, over: "loop loop loop", retryTokens: 6, retryPassesQuality: false
            ), expected)
        }
    }

    func testPromptBudgetAndEcho() throws {
        XCTAssertEqual(tokenizer.dictionaryTokens(" ab"), [256, 98])
        XCTAssertEqual(tokenizer.dictionaryTokens("ab"), [257])
        let dictionary = try WhisperDictionary(
            .init(entries: [.init(term: "ab"), .init(term: "long"), .init(term: "c")], maxPromptTokens: 4),
            tokenizer: tokenizer, limit: 6
        )
        XCTAssertEqual(dictionary.prefix(context: [1, 2, 3], limit: 6), [256, 98, 32, 99, 2, 3])
        XCTAssertTrue(dictionary.isEcho(" AB, c. AB!"))
        XCTAssertFalse(dictionary.isEcho("ab cd"))
        XCTAssertTrue(dictionary.isEcho("long, long."))
        XCTAssertFalse(dictionary.isEcho("long enough"))
        let large = try WhisperDictionary(
            .init(entries: (0..<1000).map { .init(term: "item\($0)") }, maxPromptTokens: .max),
            tokenizer: tokenizer, limit: 200
        )
        XCTAssertLessThanOrEqual(large.prefix(context: [], limit: 200).count, 200)
    }

    func testPromoteOutsideGPUListWithAcousticAndRepeatGuards() throws {
        let dictionary = try WhisperDictionary(
            .init(entries: [.init(term: "xy", boost: 10), .init(term: "z", boost: 0)], maxPromptTokens: 0),
            tokenizer: tokenizer, limit: 200
        )
        let node = dictionary.advance(0, token: 120)
        let original = (0..<8).map(UInt32.init)
        func rank(_ state: Int, history: [Int], lp: Float, logMass: Float = 0) -> ([UInt32], [Float]) {
            var row = [Float](repeating: -.infinity, count: 260)
            var ids = original
            var scores = (0..<8).map { -2.3 - Float($0) * 0.05 }
            for i in scores.indices { row[i] = scores[i] }
            row[121] = lp
            row[122] = -2.8
            dictionary.rerank(node: state, history: history, row: row, logAllowedMass: logMass, tokens: &ids, scores: &scores)
            XCTAssertEqual(row[121], lp)
            return (ids, scores)
        }
        // A token with 10% filtered probability can have just 0.1% raw probability.
        XCTAssertEqual(rank(node, history: [120], lp: log(0.1), logMass: log(0.01)).0, original)
        XCTAssertEqual(rank(node, history: [120], lp: log(0.1), logMass: log(0.5)).0.first, 121)
        let promoted = rank(node, history: [120], lp: -4)
        XCTAssertEqual(promoted.0, [121, 0, 1, 2, 3, 4, 5, 6])
        XCTAssertEqual(promoted.1[0] - promoted.1[1], 1.3, accuracy: 0.0001)
        XCTAssertEqual(rank(node, history: [120], lp: -4.01).0, original)
        XCTAssertEqual(rank(node, history: [121, 120], lp: -3).0, original)
        XCTAssertEqual(rank(0, history: [], lp: -3).0, original)
        XCTAssertEqual(dictionary.advance(node, token: tokenizer.specials.eot), 0)
        XCTAssertEqual(dictionary.advance(node, token: tokenizer.specials.timestampBegin), 0)
    }

    func testLongestMatchAndTokenAlignment() throws {
        var aliases = DictionaryReplacements()
        aliases.add("ジャス", term: "short")
        aliases.add("ジャスミン", term: "JASMINE")
        aliases.add("cat", term: "猫")
        aliases.add("猫", term: "never cascades")
        func segment(_ parts: [String]) -> MetalWhisperSegment {
            let tokens = parts.enumerated().map { i, text in
                MetalWhisperToken(id: i, text: text, start: Double(i), end: Double(i + 1),
                                  probability: 0.8, isTimestamp: false)
            }
            return .init(start: 0, end: Double(parts.count), text: parts.joined(),
                         avgLogProb: -0.2, noSpeechProb: 0, tokens: tokens)
        }
        let input = segment(["このジャ", "スミ", "ンは", "cat", "です。 cat cat2 cat_cat cats écat"])
        let result = try XCTUnwrap(aliases.apply([input]).first)
        XCTAssertEqual(result.text, "このJASMINEは猫です。 猫 cat2 cat_cat cats écat")
        XCTAssertEqual(result.tokens.map(\.text).joined(), result.text)
        XCTAssertEqual(result.tokens.first?.id, 0)
        XCTAssertEqual(result.tokens.first?.start, 0)
        XCTAssertEqual(result.tokens.first?.end, 3)
        XCTAssertEqual(result.tokens.last?.end, input.end)
        let split = [segment(["cat"]), segment(["alog cat"])]
        XCTAssertEqual(aliases.apply(split, after: "s"), split)
        XCTAssertEqual(aliases.apply([split[0]], before: "s"), [split[0]])
    }
}
