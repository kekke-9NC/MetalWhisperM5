import Foundation

/// Little-endian GGUF v3, Whisper large-v3 Q8_0. Resolve all tensor ranges
/// before handing the mapped data to the parallel Metal buffer loader.
struct GGUFTensorReader {
    private let bytes: UnsafeRawBufferPointer
    private var cursor = 0
    private var remainingArrayElements = 1_000_000
    private var readingMetadata = false
    private var remainingBytes: Int {
        (readingMetadata ? min(bytes.count, 32 * 1024 * 1024) : bytes.count) - cursor
    }
    private var numbers: [String: Int] = [:]
    private var strings: [String: String] = [:]
    private var tokens: [String] = []
    private var types: [Int] = []
    private var suppressed: [Int] = []
    private var beginSuppressed: [Int] = []

    static func read(_ data: Data) throws -> MetalWhisperModel.ModelIndex {
        try data.withUnsafeBytes { raw in
            var reader = GGUFTensorReader(bytes: raw)
            return try reader.parse()
        }
    }

    private func invalid(_ detail: String) -> MetalWhisperError {
        .invalidModelHeader("GGUF: \(detail)")
    }

    private mutating func integer<T: FixedWidthInteger>(_ type: T.Type) throws -> T {
        let size = MemoryLayout<T>.size
        guard size <= remainingBytes else { throw invalid("unexpected EOF") }
        defer { cursor += size }
        return T(littleEndian: bytes.loadUnaligned(fromByteOffset: cursor, as: T.self))
    }

    private mutating func count(limit: Int) throws -> Int {
        let value = try integer(UInt64.self)
        guard value <= UInt64(limit) else { throw invalid("invalid length or offset") }
        return Int(value)
    }

    private mutating func string(limit: Int = 1024) throws -> String {
        let length = try count(limit: limit)
        guard length <= remainingBytes,
              let result = String(bytes: bytes[cursor..<(cursor + length)], encoding: .utf8) else {
            throw invalid("truncated or invalid UTF-8 string")
        }
        cursor += length
        return result
    }

    private mutating func arrayHeader() throws -> (UInt32, Int) {
        let type = try integer(UInt32.self)
        let length = try count(limit: 100_000)
        guard length <= remainingArrayElements else { throw invalid("too many array elements") }
        remainingArrayElements -= length
        return (type, length)
    }

    private mutating func skip(type: UInt32, elements: Int, depth: Int = 1) throws {
        let width: Int
        switch type {
        case 0, 1, 7: width = 1
        case 2, 3: width = 2
        case 4, 5, 6: width = 4
        case 10, 11, 12: width = 8
        case 8:
            for _ in 0..<elements {
                let size = try count(limit: 65_536)
                guard size <= remainingBytes else { throw invalid("truncated string array") }
                cursor += size
            }
            return
        case 9:
            guard depth < 8 else { throw invalid("array nesting too deep") }
            for _ in 0..<elements {
                let (element, length) = try arrayHeader()
                try skip(type: element, elements: length, depth: depth + 1)
            }
            return
        default: throw invalid("unsupported metadata type \(type)")
        }
        guard elements <= remainingBytes / width else { throw invalid("truncated metadata") }
        cursor += elements * width
    }

    private mutating func readMetadata(_ size: Int) throws {
        readingMetadata = true
        defer { readingMetadata = false }
        var keys = Set<String>()
        var hasMerges = false
        for _ in 0..<size {
            let key = try string()
            guard keys.insert(key).inserted else { throw invalid("duplicate key \(key)") }
            let type = try integer(UInt32.self)
            if key == "general.alignment", type != 4 { throw invalid("alignment must be uint32") }
            switch type {
            case 0: numbers[key] = Int(try integer(UInt8.self))
            case 1: numbers[key] = Int(try integer(Int8.self))
            case 2: numbers[key] = Int(try integer(UInt16.self))
            case 3: numbers[key] = Int(try integer(Int16.self))
            case 4: numbers[key] = Int(try integer(UInt32.self))
            case 5: numbers[key] = Int(try integer(Int32.self))
            // Out-of-range values cannot match required parameters. Unknown keys
            // may legitimately contain the full unsigned range.
            case 10: numbers[key] = Int(exactly: try integer(UInt64.self))
            case 11: numbers[key] = Int(exactly: try integer(Int64.self))
            case 8: strings[key] = try string(limit: 65_536)
            case 9:
                let (element, n) = try arrayHeader()
                switch (key, element) {
                case ("tokenizer.ggml.tokens", 8):
                    guard n == 51_866 else { throw invalid(key) }
                    tokens = try (0..<n).map { _ in try string() }
                case ("tokenizer.ggml.token_type", 5):
                    guard n == 51_866 else { throw invalid(key) }
                    types = try (0..<n).map { _ in Int(try integer(Int32.self)) }
                case ("stt.whisper.suppress_tokens", 5):
                    suppressed = try (0..<n).map { _ in Int(try integer(Int32.self)) }
                case ("stt.whisper.begin_suppress_tokens", 5):
                    beginSuppressed = try (0..<n).map { _ in Int(try integer(Int32.self)) }
                case ("tokenizer.ggml.merges", 8):
                    // Prompt encoding uses the same vocabulary lookup as GGML.
                    guard n == 50_000 else { throw invalid(key) }
                    try skip(type: element, elements: n)
                    hasMerges = true
                default: try skip(type: element, elements: n)
                }
            default: try skip(type: type, elements: 1)
            }
        }
        guard hasMerges else { throw invalid("missing or invalid tokenizer.ggml.merges") }
        if keys.contains("stt.variant"), strings["stt.variant"] != "whisper-large-v3" {
            throw invalid("unsupported variant")
        }
    }

    private func parameters() throws -> WhisperHParams {
        guard strings["general.architecture"] == "whisper", strings["tokenizer.ggml.model"] == "gpt2" else {
            throw invalid("expected Whisper with a GPT-2 tokenizer")
        }
        let hp = WhisperHParams(
            nVocab: 51_866, nAudioCtx: 1500, nAudioState: 1280, nAudioHead: 20, nAudioLayer: 32,
            nTextCtx: 448, nTextState: 1280, nTextHead: 20, nTextLayer: 32, nMels: 128, ftype: 8
        )
        let sp = WhisperSpecialTokens(nVocab: hp.nVocab)
        let required = [
            "encoder.n_layers": hp.nAudioLayer, "encoder.d_model": hp.nAudioState,
            "encoder.n_heads": hp.nAudioHead, "encoder.ffn_dim": 4 * hp.nAudioState,
            "encoder.num_mel_bins": hp.nMels, "encoder.max_source_positions": hp.nAudioCtx,
            "decoder.n_layers": hp.nTextLayer, "decoder.d_model": hp.nTextState,
            "decoder.n_heads": hp.nTextHead, "decoder.ffn_dim": 4 * hp.nTextState,
            "decoder.max_target_positions": hp.nTextCtx, "decoder.vocab_size": hp.nVocab,
            "sot_token_id": sp.sot, "transcribe_token_id": sp.transcribe, "translate_token_id": sp.translate,
            "prev_sot_token_id": sp.prev, "no_timestamps_token_id": sp.noTimestamps
        ]
        for (key, value) in required where numbers["stt.whisper." + key] != value {
            throw invalid("missing or unsupported \(key)")
        }
        let frontend = [
            "num_mels": hp.nMels, "sample_rate": WhisperLogMelExtractor.sampleRate,
            "n_fft": WhisperLogMelExtractor.nFFT, "win_length": WhisperLogMelExtractor.nFFT,
            "hop_length": WhisperLogMelExtractor.hopLength
        ]
        for (key, value) in frontend where numbers["stt.frontend." + key] != value {
            throw invalid("missing or unsupported frontend \(key)")
        }
        guard strings["stt.frontend.normalize"] == "whisper_logmel",
              strings["stt.frontend.window"] == "hann_periodic" else {
            throw invalid("incompatible frontend")
        }
        let textMask = WhisperSpecialTokens.suppressNonSpeechTokenIDs.filter { $0 < sp.eot }
        guard numbers["tokenizer.ggml.bos_token_id"] == sp.eot,
              numbers["tokenizer.ggml.eos_token_id"] == sp.eot,
              suppressed == textMask + [sp.sot, sp.translate, sp.transcribe, sp.solm, sp.prev, sp.noSpeech],
              beginSuppressed == [220, sp.eot], tokens.count == hp.nVocab, types.count == hp.nVocab else {
            throw invalid("incompatible Whisper vocabulary or suppression rules")
        }
        var controls = ["endoftext", "startoftranscript"] + WhisperSpecialTokens.languageCodes
        controls += ["translate", "transcribe", "startoflm", "startofprev", "nospeech", "notimestamps"]
        guard controls.count == sp.timestampBegin - sp.eot,
              types[..<sp.eot].allSatisfy({ $0 == 1 }) else { throw invalid("invalid text vocabulary") }
        for (index, label) in controls.enumerated() {
            let id = sp.eot + index
            guard types[id] == 3, tokens[id] == "<|\(label)|>" else { throw invalid("control token \(id)") }
        }
        // This exporter marks timestamp labels as ordinary GPT-2 tokens.
        for id in sp.timestampBegin..<hp.nVocab {
            let ticks = id - sp.timestampBegin
            let fraction = ticks % 50 * 2
            let label = "<|\(ticks / 50).\(fraction < 10 ? "0" : "")\(fraction)|>"
            guard types[id] == 1, tokens[id] == label else { throw invalid("timestamp token \(id)") }
        }
        return hp
    }

    // GPT-2 remaps bytes outside these printable ranges to consecutive
    // Unicode scalars starting at U+0100. A token can end mid-UTF-8 sequence.
    private static let inverse: [UInt32: UInt8] = {
        var table: [UInt32: UInt8] = [:]
        var next: UInt32 = 256
        for b in UInt8.min...UInt8.max {
            switch b {
            case 33...126, 161...172, 174...255: table[UInt32(b)] = b
            default:
                table[next] = b
                next += 1
            }
        }
        return table
    }()

    static func tokenBytes(_ token: String, type: Int) throws -> [UInt8] {
        if type == 3 { return Array(token.utf8) }
        guard type == 1 else { throw MetalWhisperError.invalidModelHeader("unsupported GGUF token type") }
        return try token.unicodeScalars.map {
            guard let byte = inverse[$0.value] else {
                throw MetalWhisperError.invalidModelHeader("invalid GPT-2 byte encoding")
            }
            return byte
        }
    }

    private func decodedVocabulary(_ hp: WhisperHParams) throws -> [[UInt8]] {
        let decoded = try zip(tokens, types).map { try Self.tokenBytes($0, type: $1) }
        // Both reference files reserve an empty row immediately before EOT.
        let reserved = WhisperSpecialTokens(nVocab: hp.nVocab).eot - 1
        guard decoded[reserved].isEmpty else { throw invalid("expected empty reserved token") }
        var seen = Set<[UInt8]>(minimumCapacity: reserved)
        var singletons = 0
        for (id, bytes) in decoded[..<reserved].enumerated() {
            guard !bytes.isEmpty else { throw invalid("empty text token \(id)") }
            guard seen.insert(bytes).inserted else { throw invalid("duplicate text token \(id)") }
            if bytes.count == 1 { singletons += 1 }
        }
        guard singletons == 256 else { throw invalid("incomplete byte vocabulary") }
        return decoded
    }

    private struct Tensor {
        let name: String
        let dims: [Int]
        let type: Int32
        // Dimensions here come exclusively from the validated model profile.
        var byteCount: Int {
            let count = dims.reduce(1, *)
            return type == 8 ? count / 32 * 34 : count * 4
        }
    }

    private func schema(_ hp: WhisperHParams) -> [String: Tensor] {
        var result: [String: Tensor] = [:]
        let d = hp.nAudioState
        func add(_ key: String, _ name: String, _ dims: [Int], _ type: Int32 = 0) {
            result[key] = Tensor(name: name, dims: dims, type: type)
        }
        func pair(_ key: String, _ name: String, _ dims: [Int] = [], bias: Bool = true) {
            add(key + ".weight", name + ".weight", dims.isEmpty ? [d] : dims, dims.count == 2 ? 8 : 0)
            if bias { add(key + ".bias", name + ".bias", [dims.last ?? d]) }
        }
        add("frontend.mel_filterbank", "frontend.mel_filterbank", [201, hp.nMels])
        add("frontend.window", "frontend.window", [400])
        pair("enc.conv.0", "encoder.conv1", [3, hp.nMels, d])
        pair("enc.conv.1", "encoder.conv2", [3, d, d])
        add("enc.pos_emb.weight", "encoder.positional_embedding", [d, hp.nAudioCtx])
        add("dec.pos_emb.weight", "decoder.positional_embedding", [d, hp.nTextCtx])
        pair("enc.final_norm", "encoder.ln_post")
        pair("dec.final_norm", "decoder.ln")
        pair("dec.token_embd", "decoder.token_embedding", [d, hp.nVocab], bias: false)
        for (side, target, layers) in [("enc", "encoder", hp.nAudioLayer), ("dec", "decoder", hp.nTextLayer)] {
            for i in 0..<layers {
                let src = "\(side).blocks.\(i)."
                let dst = "\(target).blocks.\(i)."
                func attention(_ norm: String, _ key: String, _ name: String) {
                    pair(src + norm, dst + name + "_ln")
                    for (short, long) in [("q", "query"), ("k", "key"), ("v", "value"), ("out", "out")] {
                        pair(src + key + "." + short, dst + name + "." + long, [d, d], bias: short != "k")
                    }
                }
                if side == "enc" {
                    attention("norm_attn", "attn", "attn")
                } else {
                    attention("norm_self", "self_attn", "attn")
                    attention("norm_cross", "cross_attn", "cross_attn")
                }
                pair(src + "norm_ffn", dst + "mlp_ln")
                pair(src + "ffn.fc1", dst + "mlp.0", [d, 4 * d])
                pair(src + "ffn.fc2", dst + "mlp.2", [4 * d, d])
            }
        }
        return result
    }

    private mutating func parse() throws -> MetalWhisperModel.ModelIndex {
        guard try integer(UInt32.self) == 0x46554747, try integer(UInt32.self) == 3 else {
            throw invalid("expected version 3")
        }
        let tensorCount = try count(limit: 4096)
        let metadataCount = try count(limit: 4096)
        try readMetadata(metadataCount)
        let hp = try parameters()
        let vocabulary = try decodedVocabulary(hp)
        let alignment = numbers["general.alignment"] ?? 32
        guard (8...65_536).contains(alignment), alignment.nonzeroBitCount == 1 else {
            throw invalid("invalid alignment")
        }
        var expected = schema(hp)
        guard tensorCount == expected.count else { throw invalid("incorrect tensor count") }
        var entries: [(offset: Int, tensor: Tensor)] = []
        for _ in 0..<tensorCount {
            let key = try string()
            guard let tensor = expected.removeValue(forKey: key) else { throw invalid("unexpected tensor \(key)") }
            guard try integer(UInt32.self) == tensor.dims.count else { throw invalid("rank for \(key)") }
            for dimension in tensor.dims {
                guard try integer(UInt64.self) == dimension else { throw invalid("dimensions for \(key)") }
            }
            guard try integer(Int32.self) == tensor.type else { throw invalid("type for \(key)") }
            let offset = try count(limit: bytes.count)
            guard offset.isMultiple(of: alignment) else { throw invalid("misaligned \(key)") }
            entries.append((offset, tensor))
        }
        let start = (cursor + alignment - 1) & ~(alignment - 1)
        var end = start
        var table: [String: RawTensorSlice] = [:]
        for (offset, tensor) in entries.sorted(by: { $0.offset < $1.offset }) {
            guard offset >= end - start, offset <= bytes.count - start - tensor.byteCount else {
                throw invalid("overlapping or truncated \(tensor.name)")
            }
            table[tensor.name] = RawTensorSlice(
                name: tensor.name, dims: tensor.dims, ftype: tensor.type, offset: start + offset
            )
            end = start + offset + tensor.byteCount
        }
        func floats(_ key: String) throws -> [Float] {
            guard let slice = table[key] else { throw invalid(key) }
            return try (0..<slice.dims.reduce(1, *)).map { i in
                let value = bytes.loadUnaligned(fromByteOffset: slice.offset + i * 4, as: Float.self)
                guard value.isFinite else { throw invalid(key) }
                return value
            }
        }
        return try MetalWhisperModel.ModelIndex(
            hparams: hp, melFilters: floats("frontend.mel_filterbank"),
            tokenBytes: vocabulary,
            table: table, window: floats("frontend.window")
        )
    }
}
