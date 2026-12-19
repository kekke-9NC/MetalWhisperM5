import Metal

/// Q8_0 planes share one allocation. Codes are row-major with one half scale
/// per 32 codes in the trailing plane. Decoder inner sizes are multiples of 256.
struct DecoderMatrix: @unchecked Sendable {
    let buffer: MTLBuffer
    let isQ8: Bool
}

struct Q8Decoder {
    let embedding: MTLComputePipelineState
    let expand: MTLComputePipelineState
    private let projections: [Int: MTLComputePipelineState]

    init(device: MTLDevice) throws {
        let options = MTLCompileOptions()
        if #available(macOS 15.0, *) { options.mathMode = .safe } else { options.fastMathEnabled = false }
        let library = try device.makeLibrary(source: Self.source, options: options)
        func compile(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalWhisperError.metalUnavailable
            }
            return try device.makeComputePipelineState(function: function)
        }
        embedding = try compile("embed_q8")
        expand = try compile("expand_q8")
        projections = try [1: compile("q8_1"), 5: compile("q8_5"), 10: compile("q8_10")]
    }

    func dispatch(
        _ encoder: MTLComputeCommandEncoder, rows: Int, columns: Int, inner: Int,
        input: MTLBuffer, weights: MTLBuffer, output: MTLBuffer, logits: Bool
    ) {
        let tile = rows == 1 ? 1 : rows <= 5 ? 5 : 10
        var params = SIMD4<UInt32>(UInt32(rows), UInt32(columns), UInt32(inner), logits ? 1 : 0)
        encoder.setComputePipelineState(projections[tile]!)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(weights, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: columns * inner, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&params, length: 16, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: (columns + 3) / 4, height: (rows + tile - 1) / tile, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private static let source = #"""
    #include <metal_stdlib>
    using namespace metal;

    kernel void embed_q8(
        device const uint* tokens, device const uint* positions, device const char* codes,
        device const float* pos, device half* out, constant uint2& shape,
        device const half* scales, uint2 gid [[thread_position_in_grid]]
    ) {
        if (gid.x >= shape.y || gid.y >= shape.x) return;
        const uint i = tokens[gid.y] * shape.y + gid.x;
        const half value = half(codes[i]) * scales[i / 32];
        out[gid.y * shape.y + gid.x] = half(float(value) + pos[positions[gid.y] * shape.y + gid.x]);
    }

    kernel void expand_q8(device const char4* codes, device const half* scales,
                          device half4* out, constant uint& vectorCount,
                          uint i [[thread_position_in_grid]]) {
        if (i >= vectorCount) return;
        out[i] = half4(codes[i]) * scales[i / 8];
    }

    struct Code8 { char4 lo, hi; };
    struct Input8 { half4 lo, hi; };

    template<uint B>
    inline void project(device const Input8* x, device const Code8* codes, device const half* scales,
                        device uchar* out, constant uint4& p, uint2 group, uint tid) {
        const uint n = group.x * 4 + tid / 32;
        if (n >= p.y) return;
        const uint first = group.y * B;
        const uint stride = p.z / 8;
        float sums[B] = {};
        for (uint k = tid % 32; k < stride; k += 32) {
            const uint idx = n * stride + k;
            const Code8 w = codes[idx];
            const float scale = float(scales[idx / 4]);
            const float4 lo = float4(w.lo), hi = float4(w.hi);
            #pragma clang loop unroll(full)
            for (uint b = 0; b < B; ++b) {
                const Input8 a = x[min(first + b, p.x - 1) * stride + k];
                sums[b] += scale * (dot(float4(a.lo), lo) + dot(float4(a.hi), hi));
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0; b < B; ++b) {
            const float sum = simd_sum(sums[b]);
            if (tid % 32 == 0 && first + b < p.x) {
                const uint index = (first + b) * p.y + n;
                if (p.w) ((device float*)out)[index] = sum;
                else ((device half*)out)[index] = half(sum);
            }
        }
    }

    #define PROJECT(B) \
        kernel void q8_##B(device const Input8* x, device const Code8* codes, device const half* scales, \
            device uchar* out, constant uint4& p, uint2 group [[threadgroup_position_in_grid]], \
            uint tid [[thread_index_in_threadgroup]]) { project<B>(x, codes, scales, out, p, group, tid); }
    PROJECT(1)
    PROJECT(5)
    PROJECT(10)
    """#
}
