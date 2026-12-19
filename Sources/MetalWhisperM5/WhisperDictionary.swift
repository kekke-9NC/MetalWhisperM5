import Foundation

extension WhisperVocabTokenizer {
    // Whisper's text token IDs are byte-pair merge ranks. Do not merge across
    // word/punctuation boundaries, or include control labels stored by GGUF.
    func dictionaryTokens(_ text: String) -> [Int] {
        var ids: [Int] = []
        for match in text.matches(of: /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/) {
            var pieces = match.output.utf8.map { [$0] }
            while pieces.count > 1 {
                var rank = specials.eot
                var best = 0
                for i in 1..<pieces.count {
                    if let id = byteLookup[pieces[i - 1] + pieces[i]], id < rank {
                        best = i
                        rank = id
                    }
                }
                if rank == specials.eot { break }
                let left = pieces[best - 1], right = pieces[best]
                var merged: [[UInt8]] = []
                var i = 0
                while i < pieces.count {
                    if pieces[i] == left, i + 1 < pieces.count, pieces[i + 1] == right {
                        merged.append(left + right)
                        i += 2
                    } else {
                        merged.append(pieces[i])
                        i += 1
                    }
                }
                pieces = merged
            }
            for piece in pieces {
                guard let id = byteLookup[piece], id < specials.eot else { return [] }
                ids.append(id)
            }
        }
        return ids
    }
}

/// Immutable after construction. The engine holds one model-specific cache under its serial lock.
final class WhisperDictionary {
    let source: MetalWhisperDictionary
    private(set) var replacements = DictionaryReplacements()
    private struct Node {
        var edges: [Int: Int] = [:]
        var failure = 0
        var boost: Float = 0
    }
    private var nodes = [Node()]
    private var prompt: [Int] = []
    private var echoTerms: Set<String> = []
    private var longestEchoTerm = 0

    init(_ source: MetalWhisperDictionary, tokenizer: WhisperVocabTokenizer, limit: Int) throws {
        self.source = source
        guard source.minLogProbForBoost.isFinite, source.minLogProbForBoost <= 0,
              source.defaultBoost.isFinite, source.defaultBoost >= 0, source.maxPromptTokens >= 0 else {
            throw MetalWhisperError.invalidConfiguration("Invalid dictionary thresholds or token budget")
        }
        let budget = min(limit, source.maxPromptTokens)
        var encoded: [String: [Int]] = [:]
        for entry in source.entries {
            let term = try Self.clean(entry.term)
            let key = Self.echoKey(term)
            echoTerms.insert(key)
            longestEchoTerm = max(longestEchoTerm, key.count)
            let boost = entry.boost ?? source.defaultBoost
            guard boost.isFinite, boost >= 0 else {
                throw MetalWhisperError.invalidConfiguration("Invalid dictionary boost")
            }
            for alias in entry.aliases {
                let key = try Self.clean(alias)
                if source.enablePostReplacement { replacements.add(key, term: term) }
            }
            for spelling in [" " + term, term] {
                let known = encoded[spelling]
                let ids = known ?? tokenizer.dictionaryTokens(spelling)
                guard !ids.isEmpty else { continue }
                encoded[spelling] = ids
                if known == nil, spelling.first == " ", prompt.count + ids.count <= budget {
                    prompt += ids
                }
                if boost > 0 { insert(ids, boost: min(3, boost)) }
            }
        }
        var queue = Array(nodes[0].edges.values)
        var index = 0
        while index < queue.count {
            let parent = queue[index]
            index += 1
            for (token, child) in nodes[parent].edges {
                let suffix = advance(nodes[parent].failure, token: token)
                nodes[child].failure = suffix
                queue.append(child)
            }
        }
    }

    private static func clean(_ value: String) throws -> String {
        let text = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 1024, !text.contains("<|"), !text.contains("|>"),
              text.rangeOfCharacter(from: .controlCharacters) == nil else {
            throw MetalWhisperError.invalidConfiguration("Unsafe, empty or oversized dictionary term or alias")
        }
        return text
    }

    private func insert(_ ids: [Int], boost: Float) {
        var parent = 0
        for id in ids {
            if nodes[parent].edges[id] == nil {
                nodes[parent].edges[id] = nodes.count
                nodes.append(Node())
            }
            parent = nodes[parent].edges[id]!
            nodes[parent].boost = max(nodes[parent].boost, boost)
        }
    }

    func advance(_ parent: Int, token: Int) -> Int {
        var node = parent
        while node != 0 && nodes[node].edges[token] == nil { node = nodes[node].failure }
        return nodes[node].edges[token] ?? 0
    }

    func prefix(context: [Int], limit: Int) -> [Int] {
        prompt + context.suffix(max(0, limit - prompt.count))
    }

    private static func echoKey(_ text: String) -> String {
        text.lowercased().filter { !$0.isWhitespace && !$0.isPunctuation }
    }

    // Peak-to-peak variation within two 16-bit PCM steps covers digital
    // silence, DC offsets and one-bit dither. A single stronger event protects
    // the whole window, even when surrounded by long pauses.
    static func isSilent(_ samples: [Float]) -> Bool {
        var low = Float.infinity
        var high = -Float.infinity
        for sample in samples {
            low = min(low, sample)
            high = max(high, sample)
            if high - low > 2.0 / 32768 { return false }
        }
        return true
    }

    // A prompt can be mistaken for previously transcribed speech. Check sparse
    // output in text BPE tokens (also works without word separators). This only
    // triggers verification; a pause or a short utterance is not itself an error.
    func needsPromptCheck(_ text: String, textTokens: Int, duration: Double) -> Bool {
        guard !prompt.isEmpty else { return false }
        return isEcho(text) || Double(textTokens) < duration * 2.5
    }

    func preferPrompted(
        _ text: String, tokens: Int, over retry: String, retryTokens: Int, retryPassesQuality: Bool = true
    ) -> Bool {
        guard !text.isEmpty else { return false }
        // A longer list is not evidence of more speech. Require the retry
        // to corroborate every term before restoring dictionary-only text.
        if isEcho(text) { return Self.echoKey(text) == Self.echoKey(retry) }
        return !retryPassesQuality || tokens >= retryTokens
    }

    func isEcho(_ text: String) -> Bool {
        guard !prompt.isEmpty || nodes.count > 1 else { return false }
        let key = Self.echoKey(text)
        guard !key.isEmpty else { return false }
        if echoTerms.contains(key) { return true }
        // The model may continue an ordered list past the end of the prompt.
        // Require complete coverage, including for Japanese without separators.
        let letters = Array(key)
        var reachable: Set<Int> = [0]
        for i in letters.indices where reachable.contains(i) {
            var term = ""
            for j in i..<min(letters.count, i + longestEchoTerm) {
                term.append(letters[j])
                if echoTerms.contains(term) {
                    if j + 1 == letters.count { return true }
                    reachable.insert(j + 1)
                }
            }
        }
        return false
    }

    // Merge eligible outgoing edges with the GPU's exact top eight. Only a
    // boosted token can enter from outside that set. Keep the filtered row intact
    // for confidence metrics and fallback. Normalize over the entire vocabulary.
    func rerank(
        node: Int, history: [Int], row: UnsafePointer<Float>, logAllowedMass: Float,
        tokens: UnsafeMutablePointer<UInt32>, scores: UnsafeMutablePointer<Float>
    ) {
        var changes: [Int: Float] = [:]
        var cursor = node
        repeat {
            for (token, child) in nodes[cursor].edges {
                let lp = row[token]
                guard lp.isFinite, lp + logAllowedMass >= source.minLogProbForBoost,
                      !history.suffix(16).contains(token) else { continue }
                // A partial first token alone is weak evidence for a multi-token term.
                let factor: Float = cursor == 0 && !nodes[child].edges.isEmpty ? 0.25 : 1
                changes[token] = max(changes[token] ?? 0, nodes[child].boost * factor)
            }
            if cursor == 0 { break }
            cursor = nodes[cursor].failure
        } while true
        guard !changes.isEmpty else { return }
        var extra: Double = 0
        for token in changes.keys.sorted() {
            let boost = changes[token]!
            extra += exp(Double(row[token])) * expm1(Double(boost))
            let score = row[token] + boost
            var pos = 7
            if let existing = (0..<8).first(where: { scores[$0].isFinite && tokens[$0] == UInt32(token) }) {
                pos = existing
            } else if score < scores[pos] || (score == scores[pos] && token > Int(tokens[pos])) {
                continue
            }
            while pos > 0 && (score > scores[pos - 1] ||
                (score == scores[pos - 1] && token < Int(tokens[pos - 1]))) {
                scores[pos] = scores[pos - 1]
                tokens[pos] = tokens[pos - 1]
                pos -= 1
            }
            scores[pos] = score
            tokens[pos] = UInt32(token)
        }
        let correction = Float(log1p(extra))
        for i in 0..<8 { scores[i] -= correction }
    }
}

struct DictionaryReplacements {
    private struct Node {
        var children: [Character: Int] = [:]
        var term: String?
    }
    private var nodes = [Node()]

    mutating func add(_ alias: String, term: String) {
        var node = 0
        for letter in alias {
            if nodes[node].children[letter] == nil {
                nodes[node].children[letter] = nodes.count
                nodes.append(Node())
            }
            node = nodes[node].children[letter]!
        }
        if nodes[node].term == nil { nodes[node].term = term }
    }

    // Latin letters (including accented ones), numbers and underscores join words.
    // Japanese runs allow substring matches next to Latin abbreviations.
    private static func word(_ c: Character?) -> Bool {
        guard let c else { return false }
        return c == "_" || c.isNumber || c.isUppercase || c.isLowercase
    }

    func apply(_ segments: [MetalWhisperSegment], before: Character? = nil, after: Character? = nil) -> [MetalWhisperSegment] {
        guard nodes.count > 1 else { return segments }
        return segments.indices.map { i in
            let before = i > 0 ? segments[i - 1].text.last : before
            let after = i + 1 < segments.count ? segments[i + 1].text.first : after
            return replace(segments[i], before: before, after: after)
        }
    }

    // Keep segment boundaries and fuse only the source tokens touched by an
    // edit, preserving their full timing span and the first acoustic token ID.
    private func replace(
        _ segment: MetalWhisperSegment, before: Character?, after: Character?
    ) -> MetalWhisperSegment {
        let tokens = segment.tokens
        let source = tokens.map(\.text).joined()
        guard source == segment.text else { return segment }
        let text = Array(source)
        var edits: [(range: Range<Int>, term: String)] = []
        var i = 0
        while i < text.count {
            defer { i += 1 }
            if Self.word(text[i]) && Self.word(i == 0 ? before : text[i - 1]) { continue }
            var node = 0
            var best: (Range<Int>, String)?
            for j in i..<text.count {
                guard let next = nodes[node].children[text[j]] else { break }
                node = next
                if let term = nodes[node].term,
                   !(Self.word(text[j]) && Self.word(j + 1 == text.count ? after : text[j + 1])) {
                    best = (i..<(j + 1), term)
                }
            }
            if let best {
                edits.append(best)
                i = best.0.upperBound - 1
            }
        }
        guard !edits.isEmpty else { return segment }
        // Character boundaries can cross tokens. Translate matches to byte
        // offsets in the original spelling so untouched tokens stay intact.
        let bytes = Array(source.utf8)
        var offsets = [0]
        for character in text { offsets.append(offsets.last! + character.utf8.count) }
        for index in edits.indices {
            let range = edits[index].range
            edits[index].range = offsets[range.lowerBound]..<offsets[range.upperBound]
        }
        var output: [MetalWhisperToken] = []
        var start = 0
        var editIndex = 0
        var tokenIndex = 0
        while tokenIndex < tokens.count {
            let first = tokens[tokenIndex]
            var end = start + first.text.utf8.count
            var cursor = start
            var value = ""
            while editIndex < edits.count, edits[editIndex].range.lowerBound < end {
                let edit = edits[editIndex]
                while end < edit.range.upperBound {
                    tokenIndex += 1
                    end += tokens[tokenIndex].text.utf8.count
                }
                value += String(decoding: bytes[cursor..<edit.range.lowerBound], as: UTF8.self) + edit.term
                cursor = edit.range.upperBound
                editIndex += 1
            }
            value += String(decoding: bytes[cursor..<end], as: UTF8.self)
            output.append(.init(
                id: first.id, text: value, start: first.start, end: tokens[tokenIndex].end,
                probability: first.probability, isTimestamp: first.isTimestamp
            ))
            tokenIndex += 1
            start = end
        }
        return .init(
            start: segment.start, end: segment.end, text: output.map(\.text).joined(),
            avgLogProb: segment.avgLogProb, noSpeechProb: segment.noSpeechProb, tokens: output
        )
    }
}
