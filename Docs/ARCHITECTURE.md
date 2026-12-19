# Architecture

MetalWhisperM5 uses Swift for model loading, audio preparation, and scheduling. AVFoundation decodes audio, Accelerate computes log-mel features, and Metal and Metal Performance Shaders execute the neural network. The public Swift library and `metal-whisper` CLI share the same engine.

```mermaid
flowchart LR
    File["Audio file"] --> Convert["AVFoundation: 16 kHz mono Float32"]
    PCM["16 kHz mono Float32 PCM"] --> Windows["Consecutive model windows"]
    Convert --> Windows
    Windows --> Mel["Accelerate: log-mel features"]
    Packs["Caller-defined audio packs"] --> Mel
    Model["Local Whisper GGML or GGUF model"] --> Weights["Shared Metal weight buffers"]
    Mel --> Encoder["Batched Metal and MPS encoder"]
    Weights --> Encoder
    Encoder --> Cross["Per-window Cross-KV cache"]
    Weights --> Decoder["Continuously batched Metal and MPS decoder"]
    Cross --> Decoder
    Decoder <-->|Beam histories| Self["Self-KV slot pool"]
    Decoder --> Text["Ordered text, segments, and tokens"]
```

The file and PCM APIs divide the input into consecutive model windows, at most 30 seconds long. For long GGUF inputs, the engine looks for pauses near each boundary, typically 26–29.7 seconds into a window. It compares energy over 320 ms at 20 ms intervals and keeps the full window across digital silence. Adjacent windows share a cut point without dropping or repeating samples. The engine can prepare log-mel features ahead of inference. It returns results in source order and shifts segment and token times by each window's starting sample. Decoding a caller-supplied `MetalWhisperPackInput` uses its own prompt and returns pack-relative timestamps.

## Native GGML and GGUF loading and log-mel features

The GGML loader uses a memory-mapped view when available and indexes tensor slices before preparing Metal weight buffers. It supports F32, F16, Q5_0, and Q8_0 tensor encodings. The loader expands weights into the formats needed by the chosen pipelines and can keep the Q5_0 output head in packed form for the tensor path. The vocabulary and mel filter bank come from the same model, with UTF-8 reconstructed after token bytes are assembled.

The file header selects the loader. GGUF support targets Whisper large-v3 Q8_0 in GGUF v3. The reader checks Whisper dimensions, tokenizer metadata, special IDs and tensor ranges, then maps the tensors into the same internal layout used by GGML. It reverses GPT-2 byte encoding before joining token bytes. Text tokens must have distinct, nonempty byte sequences and cover all 256 single bytes. The reference vocabulary reserves one empty row at ID 50,256 immediately before EOT. Decoding each token independently as UTF-8 would corrupt characters split across token boundaries.

The paired model tests use `METAL_WHISPER_GGML` and `METAL_WHISPER_GGUF`. GGML stores 50,257 vocabulary rows. The remaining 1,609 IDs in the 51,866-entry vocabulary have canonical special and timestamp labels. The tests use these labels for the implicit rows and check the mel filter bank and Hann window with a maximum absolute error below 1e-5.

The audio path converts to mono Float32 at 16 kHz. Accelerate computes the windowed Fourier transform, applies the model's mel filter bank, and normalizes the log-mel features. Mel extraction workers prepare a bounded number of windows while the GPU processes the active batch.

## GPU selection and precision

`MetalWhisperConfiguration` allows explicit backend and Cross-KV choices. Builds with the macOS 26 SDK or newer can select the Apple10 optimizations. In automatic mode, the engine tests macOS availability and `supportsFamily(.apple10)`. The cooperative encoder additionally requires a 1,500-frame audio context and 64-dimensional heads. The engine JIT-compiles the Metal shader source and creates the pipeline states before selecting the optimized path. When the optimized encoder or Cross-KV pipelines are unavailable, the engine uses the portable MPS encoder with F16 Cross-KV. When the requested tensor decoder head is unavailable, the engine uses the MPS decoder.

The baseline encoder uses MPS matrix multiplications and a portable tiled FlashAttention kernel. Metal 4 cooperative FlashAttention uses tensor operations for full query tiles. The last query tile uses the higher-precision accumulation kernel. A register-tiled attention kernel also has its own precision tests. When the selected Metal 4 decoder pipeline is available with Q5_0 head weights, automatic mode can use MPS with a tensor output head for inputs of at most 120 seconds.

Layer normalization moments, softmax, and logits use FP32. GELU evaluates its erf formulation with a table and local polynomial and is checked against `libm`. The Metal compiler uses `mathMode = .safe` on macOS 15 and later and disables fast math on macOS 14. The portable shaders target Metal 3.1 on macOS 14 and Metal 3.2 on macOS 15 and later.

## GGUF decoder weights

On supported GPUs the decoder can read packed Q8_0 blocks directly. With automatic selection, calls that can have more than ten simultaneous beam rows expand the decoder matrices and tied output head into temporary F16 buffers for MPS. The decoder switches back to packed weights when at most ten rows remain and releases the temporary buffers when the call returns. Use `MetalWhisperConfiguration(decoderBackend: .auto, keepQ8DecoderPacked: true)` to request direct decoding at all widths or `decoderBackend: .mps` to select the expanded path. The packed preference applies only when automatic selection can use packed Q8 weights. It leaves GGML decoder selection unchanged. Check `engine.usesDirectQ8Decoder` for availability and `profile.usesDirectQ8Decoder` for a call without wide expansion. The latter is optional for compatibility with older profiles.

The [decoder microbenchmark](../Benchmarks/Microbenchmarks/Q8DecoderBenchmark.swift) sweeps 192 distinct projection matrices and times the output head separately. On M5 Pro, median GPU times in milliseconds after one warmup and five measured passes were as follows. These synthetic measurements exclude attention and token selection.

| Beam rows | Q8 projections | MPS projections | Q8 head | MPS head |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.136 | 6.269 | 0.242 | 0.458 |
| 5 | 3.493 | 6.305 | 0.247 | 0.468 |
| 10 | 4.224 | 6.138 | 0.314 | 0.470 |
| 20 | 7.341 | 7.433 | 0.618 | 0.554 |
| 40 | 14.592 | 7.750 | 1.284 | 0.561 |
| 80 | 29.306 | 8.148 | 2.694 | 0.588 |
| 120 | 47.513 | 8.437 | 4.298 | 0.641 |

## Optional dictionary

1. Canonical spellings enter the prompt as whole terms in entry order when they fit the token budget (`maxPromptTokens`, default 96). The total prompt limit is 200 tokens. The high-level API can add confident text from the previous window if it has already finished when the next window starts.
2. A token trie tracks matches for each beam. Candidate tokens must meet `minLogProbForBoost` (default −4) before receiving a boost (default 1.5). Temperature sampling skips beam reranking.
3. With `enablePostReplacement` enabled, aliases match case-sensitively within each segment. The longest match wins. A replacement keeps the combined timing span and first acoustic ID of the affected tokens. Disable replacement when the original acoustic token mapping matters.

When the output only contains dictionary terms or has fewer than 2.5 text tokens per second, the engine can verify it by decoding again without dictionary history. This can increase latency. Set `maxPromptTokens` to zero to skip dictionary prompting while retaining beam bias and alias replacement.

Each term and alias must fit in 1,024 UTF-8 bytes. Control characters and special token strings are rejected.

## Cross-attention KV

An encoder window has one Cross-KV slot shared by its decoder beams. The packed Q8 path quantizes non-rotated keys and values with independent scales per frame and head. The cross-attention kernel reads packed values, applies their scales, and runs the softmax with FP32 arithmetic. GGUF packed attention computes five partial reductions in parallel and combines them in a fixed order. The engine can reuse slots for later windows and preserve an active slot for decoding retries, including temperature fallback. F16 Cross-KV stores half-precision values and uses the portable fused attention kernel.

## Continuous batching and memory

The engine admits new windows when a Cross-KV slot becomes available. The decoder groups active beams across windows and uses shared prefixes in the self-attention beam tree. The Self-KV slot pool recycles token rows as beams finish or retry. Both caches allocate against active capacity, and the Self-KV allocation can grow to preserve slot identities while copying cached rows. For GGUF calls with more than two windows in flight, the initial Self-KV allocation allows up to 71 generated token slots per beam in addition to the shared prefix. Other calls start with up to 48. Result delivery follows input order.

Automatic batch sizing uses `MTLDevice.recommendedMaxWorkingSetSize`. The table shows limits before the model-specific GPU buffer cap. An explicit `maxBatchPacks` can constrain concurrent windows.

| Recommended working set | Automatic in-flight limit |
| --- | ---: |
| Below 16 GiB | 4 |
| 16 to below 24 GiB | 6 |
| 24 to below 32 GiB | 8 |
| 32 to below 40 GiB | 12 |
| 40 to below 48 GiB | 16 |
| 48 GiB and above | 24 |

Shared storage holds model weights and data that the CPU writes or reads. GPU-private buffers hold most intermediate activations and the KV caches. The engine reuses buffers across transcriptions and serializes access to its mutable workspace when a caller shares an engine.

## MPS decode-ahead

During MPS decoding, the CPU may encode the next command buffer while the GPU works on the current one. The preparation binds the existing buffers. The engine updates the shared token and KV metadata after beam selection, before submission. If the next step has matching decoder row and cross-group counts, the GPU can run the prepared commands. When the shape changes, the engine encodes a new command buffer.

Set `prepareDecoderAhead` to control this optimization. The optional `MetalWhisperProfileReport` includes decode-ahead preparation and reuse counts, GPU timings, CPU command encoding and wait timings, and Self-KV high-water marks. CPU and GPU phases can overlap.

[Numerical regression tests](../Tests/MetalWhisperM5Tests) · [Benchmark reproduction and measurement details](../Benchmarks/README.md).

## Reproducing the GGUF measurements

Use the release CLI, English and default decoding (beam 5). Build [transcribe.cpp at fcdf11c](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866) with CMake in Release mode and use its default Metal decoder (greedy first pass, no beam option). Both commands use the same Q8_0 GGUF file.

```sh
.build/release/metal-whisper --model "$MODEL" --audio "$WAV" --language en --output metal.txt
transcribe-cli -m "$MODEL" -l en -o reference.txt "$WAV"
```

Use JFK and chapter 7 from [the public samples](../Benchmarks/README.md). The additional short clip spans 30–55 seconds of the chapter 7 WAV. For the longer clip, get chapters 8 and 9 from [the same recording](https://archive.org/details/prideandprejudice_1005_librivox). Run these commands in the samples directory with FFmpeg 8.1.2.

```sh
ffmpeg -ss 30 -t 25 -i pride-and-prejudice-ch07.wav -fflags +bitexact short.wav
ffmpeg -i 'concat:prideandprejudice_07_austen.mp3|prideandprejudice_08_austen.mp3|prideandprejudice_09_austen.mp3' \
  -t 1800 -fflags +bitexact -ar 16000 -ac 1 long.wav
```

The SHA-256 digests for the 25 s and 1,799.948 s WAVs are `98cd3bbdd3fccb7c43e853b3dc4981c35e47819b8ed3ddad7af9a8499fef46f8` and `c8be651da767cc68887a449fda61a712f9bb64a741a40b3d51f7a6cdfd0c949a`.

For word error rate, use the spoken JFK excerpt and the body text of [Project Gutenberg ebook 1342](https://www.gutenberg.org/cache/epub/1342/pg1342.txt). Omit illustrations, titles, chapter labels and reader credits. Score the short clip from “of his” through “to pay their duty to their” and the long clip through “Darcy only smiled … and the general” in chapter 9. Lowercase the text, remove apostrophes, extract runs of ASCII letters and digits, and divide word-level edit distance by the reference word count. The 25 s cut begins within “deficiency” and ends just before “aunt”. The score excludes the incomplete first word, including the variant “efficiency”, and counts all four audible words after “pay”. Edition and spelling differences count as errors. Check for loops by looking for three consecutive copies of any span of 1–32 normalized words.

## Decoder allocation and warm calls

A separate release-mode Swift process loaded the GGUF model with `MetalWhisperConfiguration(decoderBackend: backend, enableProfiling: true)` on an M5 Pro. Each row uses the same engine for one initial transcription and three timed `transcribe(audioURL:options:)` calls in English. Each call started after the system GPU utilization reached 0%. Times are medians including audio loading. The API returns the complete transcript, so these measurements do not give time to first token.

| Decoder | Input | Metal after load (GiB) | Metal after first call (GiB) | Peak RSS (GiB) | Warm call (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Auto (direct Q8) | JFK | 2.496 | 2.682 | 3.786 | 319.7 |
| MPS (F16) | JFK | 3.194 | 3.380 | 4.483 | 414.6 |
| Auto (direct Q8) | 25 s | 2.496 | 2.721 | 3.786 | 899.4 |
| MPS (F16) | 25 s | 3.194 | 3.419 | 4.484 | 1,208.1 |

`MTLDevice.currentAllocatedSize` measures live Metal allocations in the process. These readings exclude temporary peaks during inference. Peak RSS comes from `/usr/bin/time -l` over the lifetime of the process. The two measurements can overlap on Apple unified memory.

The automatic path also ran three warm calls with an empty dictionary, interleaved with the three default calls in the table. Median times for empty versus absent dictionaries were 319.1 versus 319.7 ms on JFK and 893.1 versus 899.4 ms on the 25 s clip. UTF-8 transcripts, segments and tokens matched exactly in every call. The observed differences are under 1%.

## CLI regression checks

The Q8_0 comparison in the README used macOS 27.0.1 on an M5 Pro. Both builds had previously run on the device. Each timed launch started after `ioreg` reported 0% GPU utilization. Each Q8_0 comparison used three trials with the order reversed on the second trial. The following wall times are in seconds. No transcript in this comparison triggered the loop check.

| Input | MetalWhisperM5 | transcribe.cpp |
| --- | --- | --- |
| JFK (11 s) | 0.527, 0.540, 0.522 | 0.615, 0.593, 0.586 |
| LibriVox (25 s) | 1.103, 1.094, 1.104 | 1.115, 1.094, 1.125 |
| LibriVox (638 s) | 6.825, 6.671, 6.501 | 25.231, 26.009, 25.155 |
| LibriVox (30 min) | 17.257, 17.889, 17.966 | 67.574, 68.677, 67.388 |

| Input | Q8_0 MetalWhisperM5 peak GPU / RSS (GiB) | Q8_0 transcribe.cpp peak GPU / RSS (GiB) | Q5_0 baseline (s) | Q5_0 candidate (s) |
| --- | ---: | ---: | ---: | ---: |
| JFK | 3.862 / 3.786 | 3.004 / 0.426 | 0.676 | 0.678 |
| 25 s | 3.686 / 3.786 | 2.986 / 0.426 | 1.436 | 1.435 |
| Chapter 7 | 9.545 / 3.786 | 3.961 / 0.531 | 6.293 | 6.203 |
| 30 min | 10.387 / 3.786 | 4.046 / 0.725 | 16.119 | 15.875 |

GPU values are system-wide peaks sampled from `In use system memory` in IOAccelerator with 75 ms between polls. RSS is per process. The table gives the highest peak across three Q8_0 trials. Q5_0 timings use the median of three short runs and one paired run on each longer input.

With no dictionary, the final Q5_0 release build produced byte-identical transcripts to baseline `6dfa603` in all eight paired trials. Both builds recorded the same word errors (JFK 0/22, 25 s 5/87, chapter 7 213/2,000, 30 min 728/5,247) and no loops. An earlier run of the baseline itself varied by seven words on the 30-minute file.

The JFK median grew by 2 ms, so the trials do not establish zero slowdown. Individual JFK times were 0.691, 0.676 and 0.667 s for the baseline and 1.165, 0.678 and 0.675 s for the candidate. The 25 s times were 1.436, 1.434 and 1.442 s for the baseline and 1.435, 1.438 and 1.435 s for the candidate.

## Long-input profiling

These separate `--profile` calls used the cooperative attention encoder (two windows per pass), packed Q8 Cross-KV, and automatic decoder selection with wide MPS expansion. The scheduler allowed 24 concurrent windows. The measurements are independent of the three launch trials above.

| Input | Windows | Wall (s) | Init (ms) | Encoder (ms) | Prefill (ms) | Decoder steps (ms) | Peak used / allocated Self-KV slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chapter 7 | 24 | 6.667 | 121.3 | 2,677.3 | 76.3 | 3,677.9 | 12,243 / 13,416 |
| 30 min | 66 | 17.388 | 127.6 | 7,246.9 | 320.3 | 9,544.3 | 12,977 / 13,416 |

Decoder steps took the most time on both inputs. The GPU accounted for 3,555.0 and 9,294.0 ms of those steps. The encoder used 2,662.9 and 7,221.4 ms of GPU time. GPU and CPU times overlap.

## Dictionary check

The 25 s excerpt contains four mentions of three names. The dictionary contains `Philips`, `Meryton` and `Longbourn`. The alias version replaces the first entry with `Phillips => Philips`. These results measure the final text, including postprocessing.

| Dictionary | Distinct names matched | Mentions matched | Word errors |
| --- | ---: | ---: | ---: |
| None | 2/3 | 3/4 | 5/87 |
| Three names | 2/3 | 3/4 | 5/87 |
| Three names and one alias | 3/3 | 4/4 | 4/87 |

The decoder recognized *Meryton* twice and *Longbourn* once but rendered *Philips* as *Phillips*. The gain came from the spelling correction. There was no measured increase in acoustic recall from the names alone. A separate dictionary of 300 absent technical phrases left the 25 s transcript unchanged.

A second set of 300 unrelated words sampled from the macOS system dictionary also gave zero exact term insertions on both short inputs. The JFK output was unchanged. On the 25 s clip, this set recovered the four words after “pay” and changed capitalization and punctuation. Neither set establishes a general false-positive rate.

In a separate synthetic English trial, the macOS Samantha voice read 12 technical names in sentences. Only token bias was enabled (`defaultBoost: 3`, `maxPromptTokens: 0`, `enablePostReplacement: false`). Exact spelling improved from 11/12 to 12/12 by changing “JIRA” to “Jira”. Both runs matched all 12 names case-insensitively.
