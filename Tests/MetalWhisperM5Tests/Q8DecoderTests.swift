import Accelerate
import Metal
import XCTest
@testable import MetalWhisperM5

final class Q8DecoderTests: XCTestCase {
    func testOverdispatchPreservesPadding() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let kernels = try Q8Decoder(device: device)
        func buffer<T: Numeric>(_ value: T, count: Int) throws -> MTLBuffer {
            let length = count * MemoryLayout<T>.stride
            let result = try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared))
            result.contents().initializeMemory(as: T.self, repeating: value, count: count)
            return result
        }
        // Pad inputs too, so a missing guard causes a deterministic sentinel mismatch.
        let indices = try buffer(UInt32(0), count: 2)
        let codes = try buffer(Int8(3), count: 64)
        let scales = try buffer(Float16(2), count: 2)
        let positions = try buffer(Float(1), count: 64)
        let embedded = try buffer(Float16(-1), count: 96)
        let expanded = try buffer(Float16(-1), count: 64)
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var shape = SIMD2<UInt32>(1, 32)
        encoder.setComputePipelineState(kernels.embedding)
        encoder.setBuffer(indices, offset: 0, index: 0)
        encoder.setBuffer(indices, offset: 0, index: 1)
        encoder.setBuffer(codes, offset: 0, index: 2)
        encoder.setBuffer(positions, offset: 0, index: 3)
        encoder.setBuffer(embedded, offset: 0, index: 4)
        encoder.setBytes(&shape, length: 8, index: 5)
        encoder.setBuffer(scales, offset: 0, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: 2, height: 2, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        var vectorCount: UInt32 = 8
        encoder.setComputePipelineState(kernels.expand)
        encoder.setBuffer(codes, offset: 0, index: 0)
        encoder.setBuffer(scales, offset: 0, index: 1)
        encoder.setBuffer(expanded, offset: 0, index: 2)
        encoder.setBytes(&vectorCount, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1)
        )
        encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        let embedding = embedded.contents().assumingMemoryBound(to: Float16.self)
        let expansion = expanded.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<96 { XCTAssertEqual(embedding[i], i < 32 ? 7 : -1) }
        for i in 0..<64 { XCTAssertEqual(expansion[i], i < 32 ? 6 : -1) }
    }

    func testSplitWeightsAndProjection() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let kernels = try Q8Decoder(device: device)
        let n = 19, k = 1280
        var raw = Data()
        for block in 0..<(n * k / 32) {
            var scale = Float16(Float(block % 11 - 5) * 0.00031)
            withUnsafeBytes(of: &scale) { raw.append(contentsOf: $0) }
            for lane in 0..<32 {
                raw.append(UInt8(truncatingIfNeeded: block * 77 + lane * 39))
            }
        }
        let slice = RawTensorSlice(name: "w", dims: [k, n], ftype: 8, offset: 0)
        let reader = GGMLTensorReader(fileData: raw, table: ["w": slice], device: device)
        let weights = try reader.decoderMatrix(["w"], shape: [k, n], q8: true)
        XCTAssertEqual(weights.buffer.length, raw.count)
        var reference = [Float](repeating: 0, count: n * k)
        raw.withUnsafeBytes { src in
            MetalWhisperModel.dequantizeQ8_0ToF32(src: src.baseAddress!, dst: &reference, count: n * k)
        }
        let input = try XCTUnwrap(device.makeBuffer(length: 21 * k * 2, options: .storageModeShared))
        let output = try XCTUnwrap(device.makeBuffer(length: 21 * n * 4, options: .storageModeShared))
        let x = input.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<(21 * k) { x[i] = Float16(Float(i * 37 % 113 - 56) / 57) }
        for rows in [1, 4, 5, 10, 21] {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(cb.makeComputeCommandEncoder())
            kernels.dispatch(
                encoder, rows: rows, columns: n, inner: k,
                input: input, weights: weights.buffer, output: output, logits: true
            )
            encoder.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            let y = output.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<(rows * n) {
                var expected: Float = 0
                for j in 0..<k {
                    expected += Float(x[i / n * k + j]) * reference[i % n * k + j]
                }
                XCTAssertEqual(y[i], expected, accuracy: 0.00099)
            }
        }
    }

    func testPackedQ8PreferencePreservesGGMLBackend() throws {
        guard let path = ProcessInfo.processInfo.environment["METAL_WHISPER_GGML"],
              let device = MTLCreateSystemDefaultDevice(),
              MetalWhisperKernels.supportsApple10Optimizations(device: device) else {
            throw XCTSkip("Requires Apple10 and METAL_WHISPER_GGML")
        }
        func backend(keepPacked: Bool) throws -> MetalWhisperDecoderBackend {
            try autoreleasepool {
                let engine = try MetalWhisperEngine(
                    modelURL: URL(fileURLWithPath: path),
                    configuration: .init(keepQ8DecoderPacked: keepPacked)
                )
                XCTAssertFalse(engine.usesDirectQ8Decoder)
                return engine.decoderBackend
            }
        }
        let automatic = try backend(keepPacked: false)
        XCTAssertEqual(try backend(keepPacked: true), automatic)
    }

    func testGGUFWideThenNarrow() throws {
        guard let path = ProcessInfo.processInfo.environment["METAL_WHISPER_GGUF"],
              let device = MTLCreateSystemDefaultDevice(),
              MetalWhisperKernels.supportsApple10Optimizations(device: device) else {
            throw XCTSkip("Requires Apple10 and METAL_WHISPER_GGUF")
        }
        let options = MetalWhisperDecodeOptions(
            languageCode: "en", temperatureSchedule: [0], maxDecodeTokens: 4,
            initialPrompt: "This prompt is long enough to span more than ten input tokens."
        )
        for keepPacked in [false, true] {
            try autoreleasepool {
                let engine = try MetalWhisperEngine(
                    modelURL: URL(fileURLWithPath: path),
                    configuration: .init(maxBatchPacks: 3, enableProfiling: true, keepQ8DecoderPacked: keepPacked)
                )
                XCTAssertEqual(engine.decoderBackend, .auto)
                XCTAssertTrue(engine.usesDirectQ8Decoder)
                if keepPacked { try verifyHead(engine) }
                let wide = try engine.transcribe(samples16kHz: .init(repeating: 0, count: 61 * 16000), options: options)
                XCTAssertEqual(wide.profile?.decoderBackend, keepPacked ? .auto : .mps)
                XCTAssertEqual(wide.profile?.usesDirectQ8Decoder, keepPacked)
                let narrow = try engine.transcribe(samples16kHz: .init(repeating: 0, count: 16000), options: options)
                XCTAssertEqual(narrow.profile?.decoderBackend, .auto)
                XCTAssertEqual(narrow.profile?.usesDirectQ8Decoder, true)
            }
        }
    }
}

extension Q8DecoderTests {
    // Compare all vocabulary logits against FP32 without allocating a full dense head.
    private func verifyHead(_ engine: MetalWhisperEngine) throws {
        let model = engine.model
        let weights = model.decTokenEmb.buffer
        let kernels = try XCTUnwrap(model.q8Decoder)
        let n = model.hparams.nVocab
        let k = model.hparams.nTextState
        let input = try XCTUnwrap(engine.device.makeBuffer(length: 10 * k * 2, options: .storageModeShared))
        let output = try XCTUnwrap(engine.device.makeBuffer(length: 10 * n * 4, options: .storageModeShared))
        let x = input.contents().assumingMemoryBound(to: Float16.self)
        var transposed = [Float](repeating: 0, count: k * 10)
        for i in 0..<(10 * k) {
            x[i] = Float16(Float(i * 379 % 1129 - 564) / 300)
            transposed[(i % k) * 10 + i / k] = Float(x[i])
        }
        let codes = weights.contents().assumingMemoryBound(to: Int8.self)
        let scales = (weights.contents() + n * k).assumingMemoryBound(to: Float16.self)
        var tile = [Float](repeating: 0, count: 256 * k)
        var expected = [Float](repeating: 0, count: n * 10)
        for start in stride(from: 0, to: n, by: 256) {
            let count = min(n - start, 256)
            for block in 0..<(count * k / 32) {
                let first = start * k + 32 * block
                let scale = Float(scales[first / 32])
                for j in 0..<32 { tile[32 * block + j] = Float(codes[first + j]) * scale }
            }
            expected.withUnsafeMutableBufferPointer { result in
                vDSP_mmul(
                    tile, 1, transposed, 1, result.baseAddress! + 10 * start, 1, vDSP_Length(count), 10, vDSP_Length(k)
                )
            }
        }
        for rows in [1, 5, 10] {
            let cb = try XCTUnwrap(engine.commandQueue.makeCommandBuffer())
            let encoder = try XCTUnwrap(cb.makeComputeCommandEncoder())
            kernels.dispatch(
                encoder, rows: rows, columns: n, inner: k, input: input, weights: weights, output: output, logits: true
            )
            encoder.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            let logits = output.contents().assumingMemoryBound(to: Float.self)
            var peak: Float = 0
            for i in 0..<(rows * n) {
                let error = abs(logits[i] - expected[(i % n) * 10 + i / n])
                peak = error.isFinite ? max(peak, error) : .infinity
            }
            print("Q8 head B=\(rows), vocab=\(n), max absolute error=\(peak)")
            XCTAssertLessThan(peak, 1e-3)
        }
    }
}

extension Q8DecoderTests {
    func testParallelPackedMergeMatchesSerialForAllBeamCounts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let frames = 1500
        let query = (0..<(5 * 64)).map { Float16(sinf(Float($0) * 0.17)) }
        let codes = (0..<(frames * 128)).map { Int8(truncatingIfNeeded: $0 * 17 + $0 / 128) }
        let scales = (0..<(frames * 2)).map { Float16(0.001 * Float(1 + $0 % 7)) }
        let bias = [Float](repeating: 0.07, count: 64)
        let q = try XCTUnwrap(device.makeBuffer(bytes: query, length: query.count * 2, options: .storageModeShared))
        let kv = try XCTUnwrap(device.makeBuffer(bytes: codes, length: codes.count, options: .storageModeShared))
        let s = try XCTUnwrap(device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared))
        let b = try XCTUnwrap(device.makeBuffer(bytes: bias, length: bias.count * 4, options: .storageModeShared))
        func merge(parallel: Bool) throws -> [Float16] {
            let kernels = try MetalWhisperKernels(
                device: device, enableTensorEncoder: false, crossKVFormat: .q8Packed, parallelCrossMerge: parallel
            )
            let pipeline = try XCTUnwrap(kernels.decoderCrossAttnPackFusedQ8)
            var result: [Float16] = []
            for beams in 1...5 {
                let out = try XCTUnwrap(device.makeBuffer(length: 5 * 64 * 2, options: .storageModeShared))
                let cb = try XCTUnwrap(queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
                enc.setComputePipelineState(pipeline)
                enc.setBuffer(q, offset: 0, index: 0)
                enc.setBuffer(kv, offset: 0, index: 1)
                var group = SIMD8<UInt32>(0, UInt32(beams), 0, 1, 2, 3, 4, 0)
                enc.setBytes(&group, length: 32, index: 3)
                enc.setBuffer(out, offset: 0, index: 4)
                let params: [UInt32] = [1, 1, UInt32(frames), 1, 64, 0]
                enc.setBytes(params, length: 24, index: 5)
                enc.setBuffer(b, offset: 0, index: 6)
                enc.setBuffer(s, offset: 0, index: 7)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 192, height: 1, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error { throw error }
                let ptr = out.contents().assumingMemoryBound(to: Float16.self)
                result.append(contentsOf: UnsafeBufferPointer(start: ptr, count: beams * 64))
            }
            return result
        }
        let serial = try merge(parallel: false)
        let parallel = try merge(parallel: true)
        XCTAssertEqual(serial, parallel)
    }
}
