import Metal
import XCTest
@testable import MetalWhisperM5

final class DictionaryFilterTests: XCTestCase {
    func testRawMassBeforeTimestampSuppression() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        try checkFilter(device: device, version: .version3_1)
        if #available(macOS 15.0, *) {
            try checkFilter(device: device, version: .version3_2)
        }
    }

    private func checkFilter(device: MTLDevice, version: MTLLanguageVersion) throws {
        let library = try MetalWhisperKernels.makeLibrary(device: device, languageVersion: version)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let width = 1024
        let masses: [Float] = [0.01, 0.5]
        let rows = masses.count
        var input = [Float](repeating: -.infinity, count: rows * width)
        for (row, mass) in masses.enumerated() {
            input[row * width] = log(0.1 * mass)
            input[row * width + 65] = log(0.9 * mass)
            input[row * width + 1023] = log(1 - mass)
        }
        let textOnly: [UInt32] = [0, 1, 0, 0, 0, 1023, 0, 0]
        let rules = Array(repeating: textOnly, count: rows).flatMap { $0 }
        let global: [UInt32] = [UInt32(width), 900, 920, 8]
        let mask = [UInt8](repeating: 0, count: width)
        func buffer(_ size: Int) throws -> MTLBuffer {
            try XCTUnwrap(device.makeBuffer(length: size, options: .storageModeShared))
        }
        let delta = try buffer(rows * 4)
        var baseline: [Float] = []
        for enabled in [false, true] {
            let pipeline = try MetalWhisperKernels.makeLogitsFilter(library, dictionary: enabled)
            let logits = try XCTUnwrap(device.makeBuffer(bytes: input, length: input.count * 4, options: .storageModeShared))
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(logits, offset: 0, index: 0)
            encoder.setBytes(mask, length: mask.count, index: 1)
            encoder.setBytes(rules, length: rules.count * 4, index: 2)
            encoder.setBuffer(try buffer(rows * 32), offset: 0, index: 3)
            encoder.setBuffer(try buffer(rows * 32), offset: 0, index: 4)
            encoder.setBytes(global, length: global.count * 4, index: 5)
            encoder.setBuffer(try buffer(rows * 4), offset: 0, index: 6)
            if enabled { encoder.setBuffer(delta, offset: 0, index: 7) }
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            let result = Array(UnsafeBufferPointer(
                start: logits.contents().assumingMemoryBound(to: Float.self), count: input.count
            ))
            if !enabled { baseline = result; continue }
            XCTAssertEqual(result, baseline)
            for (row, mass) in masses.enumerated() {
                let adjustment = delta.contents().assumingMemoryBound(to: Float.self)[row]
                XCTAssertEqual(result[row * width + 1023], -.infinity)
                XCTAssertEqual(result[row * width], log(0.1), accuracy: 1e-5)
                XCTAssertEqual(result[row * width] + adjustment, log(0.1 * mass), accuracy: 1e-5)
            }
        }
    }
}
