import XCTest
@testable import MetalWhisperM5

final class DictionaryGraphemeTests: XCTestCase {
    func testSplitAccentPreservesUneditedTokensAndFusesEditedSpan() throws {
        let parts = ["e", "\u{301}", " cat"]
        let tokens = parts.enumerated().map { i, text in
            MetalWhisperToken(id: i, text: text, start: Double(i), end: Double(i + 1),
                              probability: 0.8, isTimestamp: false)
        }
        let input = MetalWhisperSegment(start: 0, end: 3, text: parts.joined(),
                                        avgLogProb: -0.2, noSpeechProb: 0, tokens: tokens)
        var aliases = DictionaryReplacements()
        aliases.add("cat", term: "猫")
        let tail = try XCTUnwrap(aliases.apply([input]).first)
        XCTAssertEqual(tail.text, "é 猫")
        XCTAssertEqual(tail.tokens.prefix(2), tokens.prefix(2))
        XCTAssertEqual(tail.tokens.last?.id, 2)

        aliases.add("é", term: "E")
        let both = try XCTUnwrap(aliases.apply([input]).first)
        XCTAssertEqual(both.text, "E 猫")
        XCTAssertEqual(both.tokens.map(\.text), ["E", " 猫"])
        XCTAssertEqual(both.tokens.map(\.id), [0, 2])
        XCTAssertEqual(both.tokens.first?.start, 0)
        XCTAssertEqual(both.tokens.first?.end, 2)
    }
}
