import Foundation
import XCTest
@testable import MetalWhisperM5

final class MelPrefetcherTests: XCTestCase {
    func testSilenceSkipsExtractionOnlyWhenEnabled() throws {
        let packs = [MetalWhisperPackInput(samples: [0, 0], durationSeconds: 1)]
        for detect in [true, false] {
            let prefetcher = MetalWhisperMelPrefetcher(detectSilence: detect) { _ in
                XCTAssertFalse(detect)
                return [1]
            }
            prefetcher.schedule(packs: packs, upTo: 1)
            XCTAssertEqual(try prefetcher.take(index: 0), detect ? [] : [1])
            prefetcher.waitForWorkers()
        }
    }

    func testCancellationSkipsQueuedSamplesAndInFlightExtraction() {
        let started = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let prefetcher = MetalWhisperMelPrefetcher(detectSilence: false) { _ in
            XCTFail("Cancelled worker started extraction")
            return [1]
        }
        let pack = MetalWhisperPackInput(durationSeconds: 1) {
            started.signal()
            _ = release.wait(timeout: .now() + 5)
            return [0]
        }
        prefetcher.schedule(packs: Array(repeating: pack, count: 18), upTo: 18)
        for _ in 0..<MetalWhisperMelPrefetcher.workerLimit {
            XCTAssertEqual(started.wait(timeout: .now() + 1), .success)
        }
        prefetcher.cancel()
        for _ in 0..<18 { release.signal() }
        prefetcher.waitForWorkers()
        XCTAssertEqual(started.wait(timeout: .now()), .timedOut)
        XCTAssertThrowsError(try prefetcher.take(index: 0)) { XCTAssertTrue($0 is CancellationError) }
    }

    func testCancelledTaskStopsWaitingForMel() {
        let prefetcher = MetalWhisperMelPrefetcher(detectSilence: false) { $0 }
        let started = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        let task = Task.detached {
            started.signal()
            defer { finished.signal() }
            do {
                _ = try prefetcher.take(index: 0)
                XCTFail("Expected cancellation")
            } catch {
                XCTAssertTrue(error is CancellationError)
            }
        }
        XCTAssertEqual(started.wait(timeout: .now() + 1), .success)
        task.cancel()
        XCTAssertEqual(finished.wait(timeout: .now() + 1), .success)
        prefetcher.cancel()
    }
}
