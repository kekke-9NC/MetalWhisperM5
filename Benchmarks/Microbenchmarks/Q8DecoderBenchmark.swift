// swiftc -O -swift-version 6 Sources/MetalWhisperM5/*.swift \
//   Benchmarks/Microbenchmarks/Q8DecoderBenchmark.swift -o /tmp/q8-decoder-benchmark
import MetalPerformanceShaders

/// One complete sweep of 192 distinct matrices between head dispatches.
/// The weight sets exceed the system cache. No attention, epilogues or token filter.
@main
struct Q8DecoderBenchmark {
    static func main() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw MetalWhisperError.metalUnavailable
        }
        let q8 = try Q8Decoder(device: device)
        func buffer(_ length: Int) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw MetalWhisperError.bufferAllocationFailed("Benchmark")
            }
            memset(buffer.contents(), 0x21, length)
            return buffer
        }

        let layer = [(3840, 1280), (1280, 1280), (1280, 1280), (1280, 1280), (5120, 1280), (1280, 5120)]
        let shapes = Array(repeating: layer, count: 32).flatMap { $0 } + [(51866, 1280)]
        let weights = try shapes.map { n, k in (try buffer(n * k / 32 * 34), try buffer(n * k * 2)) }
        let input = try buffer(120 * 5120 * 2)
        let output = try buffer(120 * 51866 * 4)
        print(device.name, "median GPU ms, synthetic weights, 1 warm-up + 5 measured")
        print("B backend projections head")
        for m in [1, 5, 10, 20, 40, 80, 120] {
            let mm = shapes.map { n, k in
                MPSMatrixMultiplication(
                    device: device, transposeLeft: false, transposeRight: true, resultRows: m,
                    resultColumns: n, interiorColumns: k, alpha: 1, beta: 0
                )
            }
            for direct in [true, false] {
                var times = [[Double](), [Double]()]
                for run in 0...5 {
                    for head in 0...1 {
                        try autoreleasepool {
                            guard let cb = queue.makeCommandBuffer() else { throw MetalWhisperError.metalUnavailable }
                            let encoder = direct ? cb.makeComputeCommandEncoder() : nil
                            guard !direct || encoder != nil else { throw MetalWhisperError.metalUnavailable }
                            for i in (head == 0 ? 0..<192 : 192..<193) {
                                let (n, k) = shapes[i]
                                if let encoder {
                                    q8.dispatch(
                                        encoder, rows: m, columns: n, inner: k, input: input,
                                        weights: weights[i].0, output: output, logits: head == 1
                                    )
                                } else {
                                    func mat(_ b: MTLBuffer, _ rows: Int, _ cols: Int, fp32: Bool = false) -> MPSMatrix {
                                        let descriptor = MPSMatrixDescriptor(
                                            rows: rows, columns: cols, rowBytes: cols * (fp32 ? 4 : 2),
                                            dataType: fp32 ? .float32 : .float16
                                        )
                                        return MPSMatrix(buffer: b, descriptor: descriptor)
                                    }
                                    mm[i].encode(
                                        commandBuffer: cb, leftMatrix: mat(input, m, k),
                                        rightMatrix: mat(weights[i].1, n, k),
                                        resultMatrix: mat(output, m, n, fp32: head == 1)
                                    )
                                }
                            }
                            encoder?.endEncoding()
                            cb.commit()
                            cb.waitUntilCompleted()
                            if let error = cb.error { throw error }
                            if run > 0 { times[head].append((cb.gpuEndTime - cb.gpuStartTime) * 1000) }
                        }
                    }
                }
                print(m, direct ? "Q8" : "MPS", times[0].sorted()[2], times[1].sorted()[2])
            }
        }
    }
}
