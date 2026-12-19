import XCTest
@testable import MetalWhisperM5

final class PauseAwareRangeTests: XCTestCase {
    private let second = AudioLoader.sampleRate

    private func ranges(_ samples: [Float]) throws -> [Range<Int>] {
        try AudioLoader.pauseAwareRanges(samples, samplesPerWindow: 30 * second)
    }

    func testCutsCenterOnSustainedPausesWithExactCoverage() throws {
        var samples = [Float](repeating: 0.2, count: 66 * second + 13)
        let first = 26 * second
        let secondCut = 54 * second
        for center in [first, secondCut] {
            let radius = 160 * second / 1000
            for index in (center - radius)..<(center + radius) { samples[index] = 0.001 }
        }
        // A short, deeper dip within speech should not displace the sustained pause.
        for index in (28 * second)..<(28 * second + 320) { samples[index] = 0 }

        let expected = [0..<first, first..<secondCut, secondCut..<samples.count]
        XCTAssertEqual(try ranges(samples), expected)
        XCTAssertEqual(try ranges(samples), expected)
    }

    func testSteadyInputLeavesRoomForFinalSpeech() throws {
        let samples = [Float](repeating: 0.1, count: 30 * second + 1)
        let cut = 25 * second
        XCTAssertEqual(try ranges(samples), [0..<cut, cut..<samples.count])
        XCTAssertEqual(try ranges(Array(samples.dropLast())), [0..<(30 * second)])
        XCTAssertEqual(try ranges([]), [])
        var restart = [Float](repeating: 0, count: 30 * second + 1)
        restart[30 * second] = 0.1
        XCTAssertEqual(try ranges(restart), [0..<cut, cut..<restart.count])
    }

    func testSilenceMaintainsFixedWindowsButSpeechRestartMovesCut() throws {
        var samples = [Float](repeating: 0, count: 60 * second)
        XCTAssertEqual(try ranges(samples), AudioLoader.chunkRanges(sampleCount: samples.count))
        samples[30 * second - 1] = 0.25
        XCTAssertEqual(try ranges(samples).first, 0..<(29 * second + 700 * second / 1000))
    }
}
