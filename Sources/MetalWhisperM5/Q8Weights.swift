import Metal

extension GGMLTensorReader {
    func decoderMatrix(_ names: [String], shape: [Int], q8: Bool) throws -> DecoderMatrix {
        guard q8 else {
            return try DecoderMatrix(buffer: makeConcatF16Buffer(names, shape: shape), isQ8: false)
        }
        let slices = try names.map { try requireSlice($0, shape: shape) }
        let elements = shape[0] * shape[1] * names.count
        let length = elements / 32 * 34
        guard length <= device.maxBufferLength,
              let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw MetalWhisperError.bufferAllocationFailed("Q8 decoder")
        }
        try fileData.withUnsafeBytes { raw in
            var codes = buffer.contents()
            var scales = codes.advanced(by: elements)
            for slice in slices {
                guard slice.ftype == 8 else {
                    throw MetalWhisperError.unsupportedQuantization(slice.ftype, slice.name)
                }
                var src = raw.baseAddress!.advanced(by: slice.offset)
                for _ in 0..<(shape[0] * shape[1] / 32) {
                    scales.copyMemory(from: src, byteCount: 2)
                    codes.copyMemory(from: src + 2, byteCount: 32)
                    src += 34
                    codes += 32
                    scales += 2
                }
            }
        }
        return DecoderMatrix(buffer: buffer, isQ8: true)
    }
}

extension Q8Decoder {
    /// One transient copy per transcription with wide decoder batches. The
    /// serial command queue orders this expansion before subsequent MPS reads.
    func expandWeights(
        _ matrices: [DecoderMatrix], queue: MTLCommandQueue
    ) throws -> [ObjectIdentifier: MTLBuffer] {
        guard let cb = queue.makeCommandBuffer(), let encoder = cb.makeComputeCommandEncoder() else {
            throw MetalWhisperError.metalUnavailable
        }
        var buffers: [ObjectIdentifier: MTLBuffer] = [:]
        encoder.setComputePipelineState(expand)
        for matrix in matrices {
            let elements = matrix.buffer.length / 34 * 32
            guard let output = queue.device.makeBuffer(length: elements * 2, options: .storageModePrivate) else {
                encoder.endEncoding()
                throw MetalWhisperError.bufferAllocationFailed("Expanded Q8 decoder")
            }
            encoder.setBuffer(matrix.buffer, offset: 0, index: 0)
            encoder.setBuffer(matrix.buffer, offset: elements, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            var vectorCount = UInt32(elements / 4)
            encoder.setBytes(&vectorCount, length: MemoryLayout<UInt32>.size, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: Int(vectorCount), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            buffers[ObjectIdentifier(matrix.buffer)] = output
        }
        encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        return buffers
    }
}
