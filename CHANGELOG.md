# Changelog

All notable changes to this project are documented here. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Each release must have a non-empty section here before it can be tagged — `.github/workflows/release-validate.yml` refuses a tag whose version has no entry, and the GitHub Release body is this file's section for that version. voxr-codec, voxr, and voxr-narrate release together at one version.

## [Unreleased]

### Fixed

- Loudness enhancement keeps all its limiting within `max_limiting_db`, so recordings with sharp peaks are no longer squashed harder than allowed.

## [0.16.2] - 2027-01-01

### Fixed

- MP4 and MOV audio tracks now play every edit in order, so recordings with a middle section cut out no longer stop at the cut.
- Streaming voice detection keeps each utterance within the configured maximum length when its closing pause finishes past that limit.
- Narration keeps a later take with speech when the first take has none, instead of keeping the silent take.

## [0.16.1] - 2027-01-01

### Added

- Audio files can now be read piece by piece with exact seeking, so players and long recordings no longer need the whole file in memory.
- Sample-rate conversion now works on live interleaved audio between any two rates, 44.1 kHz included, with the same output as whole-file conversion.
- Tempo change now works on live audio from quarter speed to four times the speed, without changing the pitch.
- Sound output on Linux now reports the real playback delay, so video can stay in time with Bluetooth headphones.

### Fixed

- 32-bit stereo FLAC now gives an error. It decoded to noise before.
- Denoising keeps the last samples of a recording that is no whole number of hops long. Up to 255 of them came back as silence.

## [0.16.0] - 2026-12-29

### Breaking

- The root error types across all three crates are now marked non-exhaustive so callers must include a wildcard arm when matching them.
- AMR-NB encoding and decoding now conform to the standard bitstream layout and scaling, so files written by earlier releases will not decode accurately with this version.

### Changed

- This release now requires numr 3.0 and boostr 0.17.
- Updated resampling dependency and release automation actions to newer versions.

### Fixed

- Fixed AMR-NB line spectral frequency scaling, fractional pitch interpolation, lag decoding, algebraic codebook layouts across all eight modes, fixed gain table scaling, and input/output gain scaling for interoperability with standard decoders.

## [0.15.0] - 2026-12-27

### Breaking

- This release now requires numr 2.1, boostr 0.16.1, containr 0.2, and regexr 0.7.1.

### Added

- Continuous pitch tracking follows speech pitch as a single path and optionally detects creaky voice.
- Recording comparison identifies where a copy differs in loudness, pitch, tone, breath, distortion, pulse timing, clicks, or blurred vowels.
- Audio decoding now reads AIFF, CAF, and MP2 files.

### Changed

- Continuous integration now compiles and tests the live audio output feature.
- Release automation actions and transitive dependencies are updated to newer versions.

### Fixed

- Narration speech checking now reads tens and teens before thousand as one number and recognizes billions and trillions.
- Truncated WAV files now return an error from strict decoding functions instead of decoding only the partial content.
- WAV decoding now reads files that contain trailing bytes after the declared header length.
- Ogg decoding now returns all concatenated logical streams instead of stopping after the first stream.
- Voice activity segmentation keeps the trailing speech after splitting a long utterance at the maximum duration limit.
- Whisper transcription resamples audio at sample rates other than 16 kHz before computing features and word timings.
- Whisper transcription returns decoded text with a replacement character when generation stops inside a multi-byte character.
- The audio playback pump keeps and writes the remainder of a chunk when the output device accepts only part of it.
- Example run commands now reference existing feature names.

## [0.14.0] - 2026-12-20

### Added

- A standalone telephony and streaming audio codec library supports G.711, G.722, Opus, G.729A/AB, AMR-NB, and AMR-WB in pure Rust without machine learning dependencies.
- Packet loss concealment, comfort noise generation, dual-tone multi-frequency event framing, and RTP payload packing support real-time voice over IP pipelines without heap allocations.
- Stateful streaming resampling converts live audio frames cleanly across common telephony and speech sample rates.
- Audio files can now be written directly as lossless FLAC, Ogg Opus, WebM, Matroska, and MP4 without external tools.
- Native file decoding now reads AMR-NB, AMR-WB, G.722, and G.729 recordings directly in both the core library and narration tools.
- Packet-level compressed audio decoding, stereo downmixing, real-time mixing primitives, and optional live Linux audio output support low-latency playback.

### Fixed

- MP4 Opus files now apply edit-list trimming accurately during decoding.
- Decoders now guard against crafted container delay and padding overflows and reject empty silence-only AMR files.
- Real-time audio output avoids teardown hangs, resets recovery retries cleanly, and stays idle while paused.

## [0.13.0] - 2026-12-20

### Breaking

- Transcription options add fields for language restriction and primary-language bias, so struct literals must include default fill syntax.
- Turn completion directory loading requires shape operations on the runtime client bound.

### Added

- Opt-in Moonshine streaming speech recognition provides a transcription bundle and benchmark example for incremental transcripts.
- Kokoro synthesis streams audio chunks with raised-cosine crossfading across chunk boundaries and supports seeded streaming runs.
- Turn completion scoring loads quantized checkpoint files directly and quantizes unquantized encoder weights at load time.
- Turn completion directory loading falls back to a single quantized file when no standard checkpoint file is present.
- Automatic speech language detection restricts detection to a ranked list of candidate languages with an optional bias favoring the primary language.

### Changed

- Both crates require boostr 0.15.
- Turn completion directory loading with an explicit compute data type rejects quantized files with an error pointing to the dedicated loaders.

## [0.12.0] - 2026-12-18

### Added

- Causal streaming denoising removes stationary background noise from live audio chunks in real time across common sample rates while preserving clean speech and trailing prosody.
- A standalone Butterworth high-pass filter is now available for both whole clips and stateful chunk-by-chunk audio streams.
- Opt-in Smart Turn v3 turn-completion scoring predicts whether a speaker has finished their turn from single clips, batched clips, or arbitrary sample rates with automatic resampling.
- Streaming voice activity detection now exposes the currently buffered speech audio during an active utterance for speculative turn checks.

### Changed

- Both crates now require boostr 0.14. Update your boostr dependency to match.

### Fixed

- The offline enhancement pipeline now rejects negative or non-finite high-pass corner frequencies instead of silently skipping the filter.

## [0.11.0] - 2026-12-17

### Breaking

- `WhisperBundle` transcription methods now use `WhisperClient<R>` (requiring `QuantMatmulOps`, `DequantOps`, `TypeConversionOps`, and `KvCacheOps`), and `from_dir_with_dtype` rejects dtypes that the runtime cannot compute, such as `DType::F16` on `WgpuRuntime`.

### Added

- `wgpu` feature exposes cross-platform GPU acceleration for Whisper on Metal, DX12, and Vulkan, with `WhisperBackend::try_wgpu` and `WhisperBackend::wgpu_or_cpu` for graceful fallback to CPU when no adapter is present.
- `WhisperBundle::from_gguf` and `WhisperBundle::from_gguf_with_files` load quantized GGUF Whisper checkpoints across `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K`, and `from_dir` and `from_dir_with_dtype` auto-detect a single `.gguf` checkpoint when no SafeTensors weights are present.
- `voxr::vad` now exposes `VadGate`, `VadStreamSegmenter`, `VadStreamGate`, `VadStreamOptions`, and `VadStreamEvent` for stateful per-chunk Silero VAD gating with hysteresis, onset debouncing, pre-roll buffering, and bounded utterance splitting at 8 kHz and 16 kHz, alongside re-exports of `SileroVad`, `VadConfig`, and `VadState`.

### Changed

- `voxr` and `voxr-narrate` now require `boostr 0.13`; update your `boostr` dependency to match.
- `WhisperBundle` caches a 16 kHz `MelFrontend` across transcriptions instead of rebuilding the Hann window and mel filterbank on each call.

## [0.10.0] - 2026-11-29

### Changed

- `numr`, `boostr`: Requires `numr 1.0` and `boostr 0.12`. Update callers to those versions.

## [0.9.2] - 2026-11-16

### Fixed

- `whisper` transcripts: timestamp tokens such as `<|4.08|>` no longer appear as text or words. Fine-tuned checkpoints that emit them under `<|notimestamps|>`, such as mesolitica's Malaysian Whisper, now transcribe cleanly.

## [0.9.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.

## [0.9.0] - 2026-11-05

### Changed

- `decode` trims: MP4 edit lists, track timescales, Matroska codec delays, and discard padding read through containr. voxr's own parsers for them are removed. symphonia still demuxes and decodes the packets.
- containr dependency: `decode` requires containr 0.1, with its `mp4` and `mkv` features.
- boostr and numr dependencies: voxr and voxr-narrate require boostr 0.11 and numr 0.15. Move your own boostr and numr dependencies to these versions.

### Fixed

- Discard padding in live WebM: padding counts in every Cluster of unknown size, so the decode drops what ffmpeg drops. Before, the read stopped counting after the first such Cluster.

## [0.8.0] - 2026-11-01

voxr and voxr-narrate move to boostr 0.10.

### Changed

- **boostr dependency** — voxr and voxr-narrate require boostr 0.10.

## [0.7.0] - 2026-10-13

### Changed

#### Dependencies

- voxr and voxr-narrate require boostr 0.9 and numr 0.13. voxr's public fields name boostr model types, such as `WhisperBundle::model`, and its engines take numr runtime types.
- voxr-narrate requires voxr 0.7.

## [0.6.0] - 2026-10-12

### Changed

#### Dependencies

- voxr and voxr-narrate require boostr 0.8. voxr's public fields name boostr model types, such as `WhisperBundle::model`, and voxr-narrate's adapters name boostr types.
- voxr requires splintr 0.22. `WhisperBundle::tokenizer` is a splintr `AnyTokenizer`.
- voxr-narrate requires voxr 0.6.

## [0.5.0] - 2026-10-11

### Changed

#### Dependencies

- voxr and voxr-narrate require boostr 0.7 and numr 0.12. voxr's engines and scorers take numr runtime types, and voxr-narrate's adapters name boostr and numr types. A caller that hands voxr a tensor or runtime uses these versions.
- voxr-narrate requires voxr 0.5.

## [0.4.0] - 2026-10-11

### Added

#### voxr

- `KokoroEngine::from_dir_on` and `VitsEngine::from_dir_on` load an engine onto any numr runtime's device, such as CUDA.
- `load_vits_from_dir_on` builds the VITS `TtsBundle` on any runtime's device.
- `KokoroEngine::synthesize_seeded` and `KokoroEngine::with_seed` seed Kokoro's harmonic source. The same text, voice, speed and seed give the same samples on one device. CPU and GPU run separate PRNGs, so one seed gives different samples on each.

#### voxr-narrate

- `KokoroSpeech` passes the take's seed to Kokoro. A re-roll at a new seed now gives a new Kokoro take.

### Changed

#### voxr

- `KokoroEngine<R>` and `VitsEngine<R>` are generic over the runtime, with `CpuRuntime` as the default. `from_dir` still loads on the CPU, so existing call sites compile unchanged. `KokoroEngine`'s `model`, `client` and `device` fields take `R`'s types.
- `KokoroEngine` holds a private seed field, so a struct literal no longer builds one. Use `from_dir` or `from_dir_on`.
- `TtsEngine` holds for both engines on every runtime whose client covers the model's ops.
- A seeded VITS take reproduces on one device only. CPU and GPU draw different noise from one seed.

#### voxr-narrate

- `KokoroSpeech<'a, R>` and `VitsSpeech<'a, R>` are generic over the runtime, with `CpuRuntime` as the default.
- The `kokoro` and `vits` features enable the `numr` and `boostr` dependencies, whose types the adapters' bounds name.
- `KokoroSpeech` refuses a seed that is not a whole number from 0 to 2^53 - 1, as `VitsSpeech` does.

#### Dependencies

- voxr and voxr-narrate require boostr 0.6 and numr 0.11. boostr 0.6 runs Kokoro on any runtime, and numr 0.11 makes the inverse STFT give the same samples on every GPU run. The `Tensor` and runtime types voxr passes through come from these versions, so a caller that hands voxr a tensor must use the same ones.

## [0.3.0] - 2026-10-11

### Added

#### voxr-narrate

- `AnchorStep::ShortOpening`: a voice designed from an opening of fewer than `OPENING_WORDS` words says that its reference is short.
- `Doubtful` and `doubtful_parts`: the parts a speech check marks `ok ?`, counted by kind (doubtful word, stray pause, pitch peak, click).

### Changed

#### voxr-narrate

- `verdict_lines` takes the `Doubtful` count beside the problems. The summary names the parts marked `ok ?`, with their part numbers and kinds. The exit code stays 0.
- `AnchorStep` has a new variant, so a `match` over it needs an arm for `ShortOpening`.
- A VoxCPM2 stray pause advises `--reroll` for its part. Each stray pause adds `BAD_STRAY_PAUSE` to a take's badness, so retries and re-rolls keep the take with fewer.

## [0.2.0] - 2026-10-10

### Changed

- **Dependencies** — voxr and voxr-narrate require boostr 0.5 and numr 0.10. The `Tensor` and runtime types they pass through come from these versions, so a caller that hands voxr a tensor must use the same ones.

## [0.1.1] - 2026-10-10

### Fixed

#### voxr-narrate

- Compiling the narration patterns no longer overflows a 1 MiB stack, the size of a Windows main thread. A debug build crashed on the first script it read.

## [0.1.0] - 2026-10-09

First release of `voxr` and `voxr-narrate`.

### Added

#### voxr

- RIFF/WAVE read and write, including stream headers of unknown length.
- Compressed-audio decode behind `decode`: FLAC, MP3, AAC-LC and ALAC in MP4/M4A/MOV, and Opus and Vorbis in Ogg/WebM/MKV, with ffmpeg-matched trims and downmix. Multichannel AAC, HE-AAC and Opus past two channels are refused.
- Resamplers: a general polyphase resampler, and resamplers that match ffmpeg's default output, SciPy's `resample_poly` and librosa's default output.
- A WSOLA tempo engine that matches ffmpeg's `atempo` output.
- The reference-take enhancement chain: denoise, filters, loudness normalization and a limiter.
- Pitch tracking, take quality, spectral distance, and word and character error rates.
- Single-sound metrics and the sound review of the motion-video skill, with CLAP ranking behind `clap`.
- English G2P: the misaki lexicon pipeline behind `misaki`, the spaCy `en_core_web_sm` tokenizer behind `spacy-tokenizer`, its tagger behind `spacy-tagger`, and a neural out-of-vocabulary fallback.
- `TtsEngine`, `TtsBundle` and `Voice` behind `tts`.
- Kokoro synthesis behind `kokoro`, loaded from a model directory.
- VITS (MMS-TTS) synthesis behind `vits`, with uroman romanization for `is_uroman` checkpoints.
- VoxCPM2 voice cloning behind `voxcpm`: reusable reference voices, continuation prompts, per-request guidance and steps, bad-take retry and batched requests.
- Whisper transcription with word timings behind `whisper`.
- Silero VAD segmentation behind `vad`.
- Speech-corpus preparation behind `corpus`.
- The TTS quality gate: signal statistics, pace, intelligibility and timbre.

#### voxr-narrate

- Narration script, timed script and subtitle parsing, tags, and numbers read back from words and digits.
- The speech check of a take against its script, and glitch detection and repair.
- The voice polish chain, and reference-voice preparation for cloning.
- The take loop: cache keys, seeds, take records, the pick of each part's best take, speaking pace and its verdict, anchor voices, timed placement and joins.
- A whole VoxCPM2 run from script to voiceover, and a per-phrase run for every other engine.
- Engine adapters for Kokoro, VITS and VoxCPM2, and Whisper as the hearing, behind features.
- Time-stretch of the spoken track to a pace behind `stretch`.
- The speak and transcribe commands of the motion-video skill: argument parsing, every printed line, file and exit code, and the video manifest's narration.
