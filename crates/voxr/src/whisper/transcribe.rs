//! One-call transcription on top of [`WhisperBundle`].
//!
//! [`WhisperBundle::transcribe`] owns the whole front-to-back path — mel front
//! end, encoder, greedy decode, detokenize — so a caller never hand-assembles
//! it. The mel bin count comes from the bundle, so an 80-bin `whisper-tiny` and
//! a 128-bin `whisper-large-v3` are driven by identical caller code.
//!
//! `transcribe_segments` needs the `vad` feature: it consumes the
//! [`SpeechSegment`]s the segmenter produces, and nothing else in this crate
//! defines that range type.

use crate::error::{Error, Result};
use crate::resample::resample;
#[cfg(feature = "vad")]
use crate::vad::SpeechSegment;
use crate::whisper::bundle::WhisperBundle;
use crate::whisper::dtw;
use crate::whisper::words::{self, WordTiming};
use boostr::model::audio::{WhisperClient, alignment_matrix};
use numr::dtype::DType;
use numr::ops::{SortingOps, StatisticalOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;
use splintr::WhisperVariant;

/// HF's fixed `time_precision`: one decoder-side token step covers 2 encoder
/// frames (the encoder's second conv has stride 2), and each encoder frame
/// covers a 10 ms mel hop, so one token step covers `2 * 0.010 = 0.02` s.
/// Not derived from any checkpoint config — every `openai/whisper-*` release
/// uses this same constant.
const TIME_PRECISION_SECS: f32 = 0.02;

/// Whisper's encoder window, in seconds. `MelOptions::whisper` pads or trims
/// every input to exactly this, so longer audio is data loss, not a long decode.
const WHISPER_WINDOW_SECS: usize = 30;

/// What a transcription run can vary. [`Default`] detects the language across
/// all supported languages and uses the checkpoint's own token budget.
#[derive(Debug, Clone, Default)]
pub struct TranscribeOptions<'a> {
    /// Force a single BCP-47 language code (takes precedence over `allowed_languages`).
    pub language: Option<&'a str>,
    /// Restrict automatic language detection to this ranked list of BCP-47 codes
    /// (index 0 = primary). Ignored on English-only checkpoints or when `language` is `Some`.
    /// If len == 1, pins directly to that language without running detection.
    pub allowed_languages: Option<&'a [&'a str]>,
    /// Additive logit bias for `allowed_languages[0]` (primary language) during constrained
    /// detection so accented primary speech is not flipped to a secondary language on a close
    /// tie. Default: `0.0` (e.g. callers can pass `0.75`–`1.25` to prefer #1 on ambiguous audio).
    pub primary_language_bias: f32,
    /// Translate to English instead of transcribing in the source language.
    pub translate: bool,
    /// Overrides the checkpoint's own `max_new_tokens` when set. Use it to bound
    /// a run so a divergent decode cannot spin for the full 448 steps.
    pub max_new_tokens: Option<usize>,
}

/// The result of one transcription: the text and the ids it was decoded from.
///
/// Both are returned because callers need different halves — re-tokenizing with
/// a different tokenizer needs the text, and detecting a degenerate decode (a
/// repetition loop, an empty generation) needs the ids.
#[derive(Debug, Clone)]
pub struct Transcription {
    /// Decoded text, with special tokens skipped.
    pub text: String,
    /// The generated ids only: no SOT prefix, no trailing end-of-text.
    pub tokens: Vec<u32>,
    /// The language token the decode ran under: the caller's, or the detected
    /// one. `None` only for an english-only checkpoint.
    pub language: Option<&'static str>,
}

impl<R: Runtime<DType = DType>> WhisperBundle<R> {
    /// Compute the Whisper mel spectrogram, resampling to 16 kHz first when
    /// `sample_rate` is another rate. Returns `(mel_values, num_frames)`, where
    /// `num_frames` counts the frames of the audio itself, without the padding.
    pub(super) fn compute_mel(
        &self,
        samples: &[f32],
        sample_rate: usize,
    ) -> Result<(Vec<f32>, usize)> {
        let model_rate = self.mel_frontend.sample_rate();
        let resampled;
        let samples = if sample_rate == model_rate {
            samples
        } else {
            let rate = |rate: usize| {
                u32::try_from(rate).map_err(|_| Error::InvalidArgument {
                    arg: "sample_rate",
                    reason: format!("{rate} Hz does not fit in a u32"),
                })
            };
            resampled = resample(samples, rate(sample_rate)?, rate(model_rate)?)?;
            &resampled
        };
        let mel = self.mel_frontend.compute(samples)?;
        Ok((mel, samples.len() / self.mel_frontend.options().hop_length))
    }

    /// Transcribe one utterance. `samples` must be mono at `sample_rate`, and are
    /// resampled to 16 kHz when that is another rate.
    ///
    /// Audio longer than 30 s is **rejected**, not truncated: Whisper's encoder
    /// takes a fixed 30 s window, so a 20-minute recording otherwise yields a
    /// plausible transcript of its first 30 seconds with nothing to mark the
    /// rest as lost. Segment first — `speech_timestamps` in
    /// `crate::vad` produces exactly the segments `transcribe_segments`
    /// consumes.
    pub fn transcribe<C>(
        &self,
        client: &C,
        samples: &[f32],
        sample_rate: usize,
        opts: &TranscribeOptions<'_>,
    ) -> Result<Transcription>
    where
        C: WhisperClient<R>,
        R::Client: WhisperClient<R>,
    {
        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample rate must be non-zero".into(),
            });
        }
        let max_samples = WHISPER_WINDOW_SECS * sample_rate;
        if samples.len() > max_samples {
            let secs = samples.len() as f64 / sample_rate as f64;
            return Err(Error::InvalidArgument {
                arg: "samples",
                reason: format!(
                    "audio is {secs:.3} s ({} samples at {sample_rate} Hz), over Whisper's fixed \
                     {WHISPER_WINDOW_SECS} s window ({max_samples} samples); segment the audio \
                     first (see voxr::vad::speech_timestamps) and transcribe each segment",
                    samples.len()
                ),
            });
        }

        let (mel, _) = self.compute_mel(samples, sample_rate)?;
        if self.num_mel_bins == 0 || !mel.len().is_multiple_of(self.num_mel_bins) {
            return Err(Error::InvalidArgument {
                arg: "samples",
                reason: format!(
                    "mel of {} values is not a whole number of {}-bin frames",
                    mel.len(),
                    self.num_mel_bins
                ),
            });
        }
        let num_frames = mel.len() / self.num_mel_bins;

        let shape = [1, self.num_mel_bins, num_frames];
        let mel_t = Tensor::<R>::from_slice(&mel, &shape, client.device())?;
        let encoded = self.model.encode(client, &mel_t)?;

        // A multilingual decoder was trained with a language token right after
        // SOT. Prompting it without one leaves the language slot to be filled by
        // the argmax stream, and the transcript that follows is byte noise. An
        // english-only decoder was trained with no language slot at all, so a
        // code passed for it is dropped rather than inserted.
        let language = self.resolve_language_choice(client, &encoded, opts)?;

        let prompt = self.sot_prompt(language, opts.translate);
        let mut gen_opts = self.generate_options();
        if let Some(budget) = opts.max_new_tokens {
            gen_opts.max_new_tokens = budget;
        }
        let tokens = self.model.generate(client, &encoded, &prompt, &gen_opts)?;

        // `AnyTokenizer::decode` skips control tokens, but the bundled vocab
        // spells timestamp ids as `<|t.tt|>` text, so they are filtered first.
        let (text_tokens, _) = words::text_tokens(&tokens, self.variant.first_timestamp_token_id());
        let text = self
            .tokenizer
            .decode(&text_tokens)
            .map_err(|e| Error::ModelError {
                reason: format!("decoding {} whisper token ids: {e}", tokens.len()),
            })?;

        Ok(Transcription {
            text,
            tokens,
            language,
        })
    }

    /// Transcribe one utterance, plus word-level timestamps via HuggingFace's
    /// DTW alignment path (the notimestamps + DTW path
    /// `transformers.js`'s `return_timestamps: 'word'` runs).
    ///
    /// Same 30 s rule and language handling as [`Self::transcribe`]; the two
    /// differ only in that this one also runs a second decode pass that
    /// captures cross-attention, DTW-aligns it to the mel frames, and
    /// collates the result into per-word spans.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ModelError`] naming this bundle's checkpoint
    /// directory when it ships no `alignment_heads` in
    /// `generation_config.json` — word timestamps have no alignment heads to
    /// average over without it, matching HF's own refusal in `_set_num_frames`.
    pub fn transcribe_words<C>(
        &self,
        client: &C,
        samples: &[f32],
        sample_rate: usize,
        opts: &TranscribeOptions<'_>,
    ) -> Result<(Transcription, Vec<WordTiming>)>
    where
        C: WhisperClient<R> + StatisticalOps<R> + SortingOps<R>,
        R::Client: WhisperClient<R>,
    {
        let alignment_heads =
            self.generation
                .alignment_heads
                .as_ref()
                .ok_or_else(|| Error::ModelError {
                    reason: format!(
                        "{} ships no `alignment_heads` in generation_config.json; word \
                         timestamps need it to know which cross-attention heads to average",
                        self.checkpoint_dir.display()
                    ),
                })?;

        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample rate must be non-zero".into(),
            });
        }
        let max_samples = WHISPER_WINDOW_SECS * sample_rate;
        if samples.len() > max_samples {
            let secs = samples.len() as f64 / sample_rate as f64;
            return Err(Error::InvalidArgument {
                arg: "samples",
                reason: format!(
                    "audio is {secs:.3} s ({} samples at {sample_rate} Hz), over Whisper's fixed \
                     {WHISPER_WINDOW_SECS} s window ({max_samples} samples); segment the audio \
                     first (see voxr::vad::speech_timestamps) and transcribe each segment",
                    samples.len()
                ),
            });
        }

        let (mel, num_frames) = self.compute_mel(samples, sample_rate)?;
        if self.num_mel_bins == 0 || !mel.len().is_multiple_of(self.num_mel_bins) {
            return Err(Error::InvalidArgument {
                arg: "samples",
                reason: format!(
                    "mel of {} values is not a whole number of {}-bin frames",
                    mel.len(),
                    self.num_mel_bins
                ),
            });
        }
        let num_mel_frames = mel.len() / self.num_mel_bins;

        let shape = [1, self.num_mel_bins, num_mel_frames];
        let mel_t = Tensor::<R>::from_slice(&mel, &shape, client.device())?;
        let encoded = self.model.encode(client, &mel_t)?;

        let language = self.resolve_language_choice(client, &encoded, opts)?;

        let prompt = self.sot_prompt(language, opts.translate);
        let mut gen_opts = self.generate_options();
        if let Some(budget) = opts.max_new_tokens {
            gen_opts.max_new_tokens = budget;
        }

        // Only the decoder layers named by an alignment head need capturing.
        let mut layers: Vec<usize> = alignment_heads.iter().map(|&(l, _)| l).collect();
        layers.sort_unstable();
        layers.dedup();

        let (tokens, weights) = self
            .model
            .generate_with_cross_attentions(client, &encoded, &prompt, &gen_opts, &layers)?;
        let (text_tokens, text_positions) =
            words::text_tokens(&tokens, self.variant.first_timestamp_token_id());

        let text = self
            .tokenizer
            .decode(&text_tokens)
            .map_err(|e| Error::ModelError {
                reason: format!("decoding {} whisper token ids: {e}", tokens.len()),
            })?;
        let transcription = Transcription {
            text,
            tokens: tokens.clone(),
            language,
        };

        if tokens.is_empty() {
            return Ok((transcription, Vec::new()));
        }

        let prefix_len = prompt.len();

        // `num_frames` is the real (unpadded) audio's raw mel-frame count, HF's
        // own deprecated-fallback formula (`len(raw_speech) // hop_length`):
        // `alignment_matrix` halves this itself to land on the encoder's
        // downsampled frame count, so the raw count is passed through as-is.
        let matrix = alignment_matrix(
            client,
            &weights,
            alignment_heads,
            num_frames,
            self.generation.median_filter_width,
            prefix_len,
        )?;
        let frames = num_frames / 2;
        let matrix_host: Vec<f32> = matrix.try_to_vec()?;

        let full_token_timestamps = dtw::token_timestamps(
            &matrix_host,
            tokens.len(),
            frames,
            TIME_PRECISION_SECS,
            prefix_len,
        );

        let eos_token_id = self.variant.eos_token_id();
        let (word_texts, text_indices) =
            words::combine_tokens_into_words(&self.tokenizer, &text_tokens, language, eos_token_id);
        let token_indices = words::remap_token_indices(text_indices, &text_positions);
        let word_timings = words::collate_word_timestamps(
            &word_texts,
            &token_indices,
            &full_token_timestamps,
            prefix_len,
        );

        Ok((transcription, word_timings))
    }

    /// Detect the spoken language from an already-encoded window.
    ///
    /// Runs the decoder one step from `<|sot|>` with every non-language id
    /// masked out and maps the winning id back to its code. Errors on an
    /// english-only checkpoint, which carries no language block to pick from.
    pub fn detect_language<C>(&self, client: &C, encoded: &Tensor<R>) -> Result<&'static str>
    where
        C: WhisperClient<R>,
        R::Client: WhisperClient<R>,
    {
        let candidates = self.language_token_ids();
        if candidates.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "language",
                reason: format!(
                    "{:?} carries no language tokens, so there is nothing to detect",
                    self.variant
                ),
            });
        }
        let picked = self.model.detect_language(
            client,
            encoded,
            self.variant.sot_token_id(),
            &candidates,
        )?;
        self.language_code(picked).ok_or_else(|| Error::ModelError {
            reason: format!("language detection picked id {picked}, outside the language block"),
        })
    }

    /// Resolve the decode language according to `opts` and `self.variant`.
    ///
    /// Order: English-only -> `None`; explicit `language`; single-entry
    /// `allowed_languages` (skips detection); ranked multi-entry
    /// `allowed_languages` with `primary_language_bias`; full unconstrained
    /// detection across all checkpoint languages.
    fn resolve_language_choice<C>(
        &self,
        client: &C,
        encoded: &Tensor<R>,
        opts: &TranscribeOptions<'_>,
    ) -> Result<Option<&'static str>>
    where
        C: WhisperClient<R>,
        R::Client: WhisperClient<R>,
    {
        if self.variant == WhisperVariant::EnglishOnly {
            return Ok(None);
        }
        if let Some(code) = opts.language {
            return Ok(Some(self.resolve_language(code)?));
        }
        let Some(allowed) = opts.allowed_languages else {
            return Ok(Some(self.detect_language(client, encoded)?));
        };
        match allowed {
            [] => Ok(Some(self.detect_language(client, encoded)?)),
            [single] => Ok(Some(self.resolve_language(single)?)),
            list => {
                if !opts.primary_language_bias.is_finite() {
                    return Err(Error::InvalidArgument {
                        arg: "primary_language_bias",
                        reason: format!(
                            "primary_language_bias must be finite, got {}",
                            opts.primary_language_bias
                        ),
                    });
                }
                let mut candidate_ids = Vec::with_capacity(list.len());
                for &code in list {
                    let id = self.variant.language_token_id(code).ok_or_else(|| {
                        Error::InvalidArgument {
                            arg: "allowed_languages",
                            reason: format!("{code:?} is not a language {:?} knows", self.variant),
                        }
                    })?;
                    if !candidate_ids.contains(&id) {
                        candidate_ids.push(id);
                    }
                }
                if candidate_ids.len() == 1 {
                    let id = candidate_ids[0];
                    let lang = self.language_code(id).ok_or_else(|| Error::ModelError {
                        reason: format!("language token {id} is outside the language block"),
                    })?;
                    return Ok(Some(lang));
                }
                let scored = self.model.detect_language_logits(
                    client,
                    encoded,
                    self.variant.sot_token_id(),
                    &candidate_ids,
                )?;
                let picked =
                    pick_ranked_language(&scored, opts.primary_language_bias).ok_or_else(|| {
                        Error::ModelError {
                            reason: "constrained language detection returned no candidates".into(),
                        }
                    })?;
                self.language_code(picked)
                    .map(Some)
                    .ok_or_else(|| Error::ModelError {
                        reason: format!(
                            "language detection picked id {picked}, outside the language block"
                        ),
                    })
            }
        }
    }

    /// Map a caller's language code onto the variant's own spelling, or error
    /// naming the code so a typo is not silently decoded language-free.
    fn resolve_language(&self, code: &str) -> Result<&'static str> {
        let id = self
            .variant
            .language_token_id(code)
            .ok_or_else(|| Error::InvalidArgument {
                arg: "language",
                reason: format!("{code:?} is not a language {:?} knows", self.variant),
            })?;
        self.language_code(id).ok_or_else(|| Error::ModelError {
            reason: format!("language token {id} for {code:?} is outside the language block"),
        })
    }

    /// Transcribe each segment of `samples`. Segments come from
    /// [`speech_timestamps`](crate::vad::speech_timestamps); each is sliced out
    /// of `samples` and transcribed independently, so each must still fit
    /// Whisper's 30 s window.
    ///
    /// A segment whose range falls outside `samples` is an error naming the
    /// offending index and its bounds.
    #[cfg(feature = "vad")]
    pub fn transcribe_segments<C>(
        &self,
        client: &C,
        samples: &[f32],
        sample_rate: usize,
        segments: &[SpeechSegment],
        opts: &TranscribeOptions<'_>,
    ) -> Result<Vec<Transcription>>
    where
        C: WhisperClient<R>,
        R::Client: WhisperClient<R>,
    {
        let mut out = Vec::with_capacity(segments.len());
        for (i, seg) in segments.iter().enumerate() {
            if seg.start > seg.end || seg.end > samples.len() {
                return Err(Error::InvalidArgument {
                    arg: "segments",
                    reason: format!(
                        "segment {i} covers samples {}..{}, outside the {} samples given",
                        seg.start,
                        seg.end,
                        samples.len()
                    ),
                });
            }
            out.push(self.transcribe(client, &samples[seg.start..seg.end], sample_rate, opts)?);
        }
        Ok(out)
    }
}

/// Choose the highest-scoring `(token_id, logit)` pair after adding
/// `primary_bias` to the first entry. Ties keep the earlier (higher-ranked)
/// candidate and non-finite scores never displace finite ones.
fn pick_ranked_language(scored: &[(u32, f32)], primary_bias: f32) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for (idx, &(id, logit)) in scored.iter().enumerate() {
        let adjusted = if idx == 0 {
            logit + primary_bias
        } else {
            logit
        };
        if !adjusted.is_finite() {
            continue;
        }
        match best {
            None => best = Some((id, adjusted)),
            Some((_, best_score)) if adjusted > best_score => best = Some((id, adjusted)),
            Some(_) => {}
        }
    }
    best.map(|(id, _)| id)
        .or_else(|| scored.first().map(|&(id, _)| id))
}

#[cfg(test)]
mod tests {
    use super::pick_ranked_language;

    #[test]
    fn primary_language_bias_breaks_close_ties_and_ignores_nan() {
        let scored = [(50259u32, 1.0f32), (50282u32, 1.5f32)];
        assert_eq!(pick_ranked_language(&scored, 0.0), Some(50282));
        assert_eq!(pick_ranked_language(&scored, 0.75), Some(50259));

        let tied = [(50259u32, 2.0f32), (50282u32, 2.0f32)];
        assert_eq!(pick_ranked_language(&tied, 0.0), Some(50259));

        let with_nan = [(50259u32, f32::NAN), (50282u32, -1.0f32)];
        assert_eq!(pick_ranked_language(&with_nan, 1.0), Some(50282));
    }
}
