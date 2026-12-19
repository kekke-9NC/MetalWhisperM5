import Foundation
import XCTest
@testable import MetalWhisperM5

final class GGUFTests: XCTestCase {
    func testByteRecovery() throws {
        XCTAssertEqual(try GGUFTensorReader.tokenBytes("ĠhelloĊ", type: 1), Array(" hello\n".utf8))
        XCTAssertEqual(try GGUFTensorReader.tokenBytes("ãģ", type: 1), [0xe3, 0x81])
        XCTAssertEqual(try GGUFTensorReader.tokenBytes("<|ja|>", type: 3), Array("<|ja|>".utf8))
        XCTAssertThrowsError(try GGUFTensorReader.tokenBytes("語", type: 1))
        XCTAssertThrowsError(try GGUFTensorReader.tokenBytes("", type: 2))
    }

    private func little<T: FixedWidthInteger>(_ value: T) -> Data {
        withUnsafeBytes(of: value.littleEndian) { Data($0) }
    }

    private func field(_ key: String, _ type: UInt32, _ value: Data) -> Data {
        little(UInt64(key.utf8.count)) + Data(key.utf8) + little(type) + value
    }

    private func array(_ type: UInt32, _ count: UInt64) -> Data {
        little(type) + little(count)
    }

    // A sentinel after the test fields proves that parsing resumed at the correct byte.
    private func checkMetadata(_ fields: [Data], _ reason: String, line: UInt = #line) {
        var data = Data("GGUF".utf8) + little(UInt32(3)) + little(UInt64(1261))
        data += little(UInt64(fields.count))
        for field in fields { data += field }
        XCTAssertThrowsError(try GGUFTensorReader.read(data), line: line) { error in
            guard case MetalWhisperError.invalidModelHeader(let detail) = error else {
                return XCTFail("Unexpected error \(error)", line: line)
            }
            XCTAssertEqual(detail, "GGUF: " + reason, line: line)
        }
    }

    func testNestedMetadataAndIntegerWidths() {
        var nested = array(9, 3)
        nested += array(8, 1) + little(UInt64(3)) + Data("abc".utf8)
        nested += array(9, 1) + array(2, 2) + little(UInt16(7)) + little(UInt16(8))
        nested += array(0, 0)
        let sentinel = field("sentinel", 4, little(UInt32(0)))
        checkMetadata([
            field("extra", 9, nested), field("u8", 0, little(UInt8.max)), field("i8", 1, little(Int8.min)),
            field("u16", 2, little(UInt16.max)), field("i16", 3, little(Int16.min)),
            field("i32", 5, little(Int32.min)), field("u64", 10, little(UInt64.max)),
            field("i64", 11, little(Int64.min)), sentinel, sentinel
        ], "duplicate key sentinel")
        checkMetadata([field("general.alignment", 5, little(Int32(32)))], "alignment must be uint32")
    }

    func testRequiredParametersAcceptMixedIntegerWidths() {
        let sp = WhisperSpecialTokens(nVocab: 51_866)
        var fields = [
            field("general.architecture", 8, little(UInt64(7)) + Data("whisper".utf8)),
            field("tokenizer.ggml.model", 8, little(UInt64(4)) + Data("gpt2".utf8)),
            field("tokenizer.ggml.merges", 9, array(8, 50_000) + Data(count: 8 * 50_000)),
            field("stt.whisper.encoder.n_layers", 0, little(UInt8(32))),
            field("stt.whisper.encoder.n_heads", 1, little(Int8(20))),
            field("stt.whisper.encoder.d_model", 2, little(UInt16(1280))),
            field("stt.whisper.encoder.ffn_dim", 3, little(Int16(5120))),
            field("stt.whisper.encoder.num_mel_bins", 5, little(Int32(128))),
            field("stt.whisper.decoder.vocab_size", 11, little(Int64(51_866)))
        ]
        let decoder = [
            "decoder.n_layers": 32, "decoder.n_heads": 20, "decoder.d_model": 1280,
            "decoder.ffn_dim": 5120, "decoder.max_target_positions": 448, "sot_token_id": sp.sot,
            "transcribe_token_id": sp.transcribe, "translate_token_id": sp.translate,
            "prev_sot_token_id": sp.prev, "no_timestamps_token_id": sp.noTimestamps
        ]
        for (key, value) in decoder {
            fields.append(field("stt.whisper." + key, 4, little(UInt32(value))))
        }
        let frontend = ["num_mels": 128, "sample_rate": 16_000, "n_fft": 400, "win_length": 400, "hop_length": 160]
        for (key, value) in frontend {
            fields.append(field("stt.frontend." + key, 4, little(UInt32(value))))
        }
        // Only the frontend string settings are absent at this stage of validation.
        let key = "stt.whisper.encoder.max_source_positions"
        checkMetadata(fields + [field(key, 10, little(UInt64(1500)))], "incompatible frontend")
        checkMetadata(fields + [field(key, 10, little(UInt64.max))], "missing or unsupported encoder.max_source_positions")
    }

    func testNestedMetadataLimits() {
        var nested = array(0, 1) + Data([42])
        for _ in 1..<8 { nested = array(9, 1) + nested }
        checkMetadata([field("extra", 9, nested)], "missing or invalid tokenizer.ggml.merges")
        checkMetadata([field("extra", 9, array(9, 1) + nested)], "array nesting too deep")
        checkMetadata([field("extra", 9, array(9, 1) + array(10, 2))], "truncated metadata")
        checkMetadata([field("extra", 9, array(9, 1) + array(8, UInt64.max))], "invalid length or offset")

        var wide = array(9, 10)
        for _ in 0..<9 { wide += array(0, 100_000) + Data(count: 100_000) }
        wide += array(0, 100_000)
        checkMetadata([field("extra", 9, wide)], "too many array elements")
    }

    func testModelErrorDescriptions() {
        XCTAssertEqual(MetalWhisperError.invalidModelHeader("GGUF: invalid alignment").errorDescription,
                       "Could not read the Whisper model: GGUF: invalid alignment")
        XCTAssertEqual(MetalWhisperError.unsupportedQuantization(99, "weight").errorDescription,
                       "Unsupported tensor type 99 for weight.")
    }

    func testMalformedHeaders() {
        var header = Data("GGUF".utf8)
        func append<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) }
        }
        append(UInt32(3))
        append(UInt64(1261))
        append(UInt64(1))
        append(UInt64(17))
        header.append(contentsOf: "general.languages".utf8)
        append(UInt32(9))
        append(UInt32(8))
        append(UInt64.max)
        header.append(Data(count: 32))
        for i in [4, 8, 16, 24, 28, 63, header.count] {
            XCTAssertThrowsError(try GGUFTensorReader.read(header.prefix(i)))
        }
        XCTAssertThrowsError(try MetalWhisperModel.readIndex(header))
        header[4] = 2
        XCTAssertThrowsError(try MetalWhisperModel.readIndex(header))
    }

    func testMalformedVocabularyAndTensorDirectory() throws {
        guard let path = ProcessInfo.processInfo.environment["METAL_WHISPER_GGUF"] else {
            throw XCTSkip("Set METAL_WHISPER_GGUF to the large-v3 Q8_0 file")
        }
        let mapped = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped)
        // The reference file starts its directory with the rank-two mel filterbank.
        // Copy only the prefix before mutating so Data never copies the full model.
        let prefix = mapped.prefix(4 * 1024 * 1024).withUnsafeBytes { Data($0) }
        let key = try XCTUnwrap(prefix.range(of: Data("frontend.mel_filterbank".utf8)))
        let type = key.upperBound + 4 + 2 * 8
        let offset = type + 4
        guard offset + 8 <= prefix.count else { return XCTFail("Short tensor directory") }

        func check(_ data: Data, _ reason: String, line: UInt = #line) {
            XCTAssertThrowsError(try GGUFTensorReader.read(data), line: line) { error in
                guard case MetalWhisperError.invalidModelHeader(let detail) = error else {
                    return XCTFail("Unexpected error \(error)", line: line)
                }
                XCTAssertTrue(detail.contains(reason), detail, line: line)
            }
        }
        // Array type, element type and count precede the length-prefixed strings.
        let tokens = try XCTUnwrap(prefix.range(of: Data("tokenizer.ggml.tokens".utf8)))
        let first = tokens.upperBound + 4 + 4 + 8
        guard first + 18 <= prefix.count else { return XCTFail("Short vocabulary") }
        func replacingFirstToken(_ text: String) -> Data {
            var data = prefix
            data[first] = UInt8(text.utf8.count)
            data.replaceSubrange((first + 8)..<(first + 9), with: text.utf8)
            return data
        }
        check(replacingFirstToken("\""), "duplicate text token 1")
        check(replacingFirstToken(""), "empty text token 0")
        check(replacingFirstToken("!~!~"), "incomplete byte vocabulary")

        var invalid = prefix
        invalid[type] = 8
        check(invalid, "type for frontend.mel_filterbank")
        invalid[type] = 0
        invalid[offset] = 1
        check(invalid, "misaligned frontend.mel_filterbank")
        invalid.replaceSubrange(offset..<(offset + 8), with: repeatElement(UInt8.max, count: 8))
        check(invalid, "invalid length or offset")
        check(prefix.prefix(offset + 7), "unexpected EOF")
    }

    func testLargeV3Equivalence() throws {
        let env = ProcessInfo.processInfo.environment
        guard let gguf = env["METAL_WHISPER_GGUF"],
              let ggml = env["METAL_WHISPER_GGML"] ?? env["METAL_WHISPER_MODEL_PATH"] else {
            throw XCTSkip("Set METAL_WHISPER_GGUF and METAL_WHISPER_GGML to the large-v3 Q8_0 and Q5_0 files")
        }
        func read(_ path: String) throws -> MetalWhisperModel.ModelIndex {
            let mapped = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped)
            return try MetalWhisperModel.readIndex(mapped)
        }
        if env["METAL_WHISPER_GGML"] == nil {
            let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: ggml))
            defer { try? file.close() }
            if try file.read(upToCount: 4) == Data("GGUF".utf8) {
                throw XCTSkip("Set METAL_WHISPER_GGML explicitly when METAL_WHISPER_MODEL_PATH is GGUF")
            }
        }
        let model = try read(gguf)
        let reference = try read(ggml)
        XCTAssertEqual(model.table.count, 1261)
        XCTAssertEqual(model.table.values.filter { $0.ftype == 8 }.count, 513)
        XCTAssertEqual(model.table.values.filter { $0.ftype == 0 }.count, 748)
        for (name, slice) in reference.table {
            let mapped = try XCTUnwrap(model.table[name], name)
            XCTAssertEqual(mapped.dims.filter { $0 != 1 }, slice.dims.filter { $0 != 1 }, name)
        }

        // The GGML file stops before EOT. Check the remaining 1,609 labels
        // against the canonical Whisper large-v3 ID order.
        XCTAssertEqual(reference.tokenBytes.count, 50_257)
        var labels = ["endoftext", "startoftranscript"] + WhisperSpecialTokens.languageCodes
        labels += ["translate", "transcribe", "startoflm", "startofprev", "nospeech", "notimestamps"]
        labels += (0...1500).map { String(format: "%d.%02d", $0 / 50, $0 % 50 * 2) }
        let expected = reference.tokenBytes + labels.map { Array("<|\($0)|>".utf8) }
        XCTAssertEqual(expected.count, 51_866)
        XCTAssertEqual(model.tokenBytes.count, expected.count)
        for (id, pair) in zip(model.tokenBytes, expected).enumerated() {
            XCTAssertEqual(pair.0, pair.1, "token \(id)")
        }

        let a = WhisperVocabTokenizer(tokenBytes: reference.tokenBytes, nVocab: reference.hparams.nVocab)
        let b = WhisperVocabTokenizer(tokenBytes: model.tokenBytes, nVocab: model.hparams.nVocab)
        for text in ["こんにちは、音声認識のテストです。", "Let's test Whisper!", "明日 10:30 に会議 🎙️"] {
            let ids = a.encodePrompt(text)
            XCTAssertEqual(b.encodePrompt(text), ids)
            XCTAssertEqual(b.decode(ids), a.decode(ids))
            XCTAssertEqual(b.decode(ids), " " + text)
        }

        let extractor = WhisperLogMelExtractor(nMels: 128, melFilters: reference.melFilters)
        func check(_ values: [Float], _ baseline: [Float]) {
            XCTAssertEqual(values.count, baseline.count)
            let error = zip(values, baseline).map { abs($0 - $1) }.max() ?? .infinity
            XCTAssertLessThan(error, 1e-5)
        }
        check(model.melFilters, reference.melFilters)
        check(try XCTUnwrap(model.window), extractor.hannWindow)
    }
}
