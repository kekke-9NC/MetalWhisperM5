import Metal
import XCTest
@testable import MetalWhisperM5

final class DecoderEdgeCaseTests: XCTestCase {
    func testSamplingFallsBackToLastFiniteTokenWithMaskedEOT() {
        let logProbs: [Float] = [-.infinity, 0, -.infinity, 0, -.infinity]
        // Model a one-ULP shortfall in the second pass with EOT masked at index zero.
        let total: Double = 2
        for threshold in [total.nextDown, total, total.nextUp] {
            let (token, score) = MetalWhisperEngine.selectSample(
                logProbs: logProbs, count: logProbs.count, invT: 1, maxScaled: 0, threshold: threshold
            )
            XCTAssertEqual(token, 3)
            XCTAssertEqual(score, 0)
        }
    }

    func testMissingEncodersThrowMetalUnavailable() {
        func check<T>(_ encoder: T?) {
            XCTAssertThrowsError(try requireMetalEncoder(encoder)) { error in
                guard case MetalWhisperError.metalUnavailable = error else {
                    return XCTFail("Unexpected error \(error)")
                }
            }
        }
        check(nil as MTLComputeCommandEncoder?)
        check(nil as MTLBlitCommandEncoder?)
    }

    func testDecodeAheadExcludedFromSubmitAndWait() {
        let profile = MetalWhisperProfile()
        profile.recordDecodeStep(
            gpuSeconds: 0.008, rows: 1, reused: false, aheadCpuMs: 7,
            start: 0, submit: 0.001, committed: 0.003, wait: 0.010, end: 0.011
        )
        XCTAssertEqual(profile.decodeStepSubmitMs, 2, accuracy: 1e-9)
        XCTAssertEqual(profile.decodeAheadCpuMs, 7)
        XCTAssertEqual(profile.decodeStepGpuWaitMs, 1, accuracy: 1e-9)
    }
}
