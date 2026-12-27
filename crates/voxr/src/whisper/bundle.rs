//! Load a standalone Whisper checkpoint (HF layout) into a [`WhisperBundle`].
//!
//! Expected directory layout (what `openai/whisper-*` ships on HuggingFace):
//! ```text
//! <dir>/
//!   config.json                    # architecture + vocab_size + hidden sizes
//!   tokenizer.json                 # byte-level BPE vocab + merges
//!   model.safetensors              # weights (all prefixes under `model.*`)
//!                                  # — or, for a sharded checkpoint,
//!                                  # model.safetensors.index.json plus its shards
//!   generation_config.json         # optional — decoding constraints, parsed
//!                                  # into [`WhisperGenerationConfig`]
//!   preprocessor_config.json       # optional — mel params (num_mel_bins, etc.)
//! ```
//!
//! The weights, `config.json` and variant detection are boostr's:
//! [`WhisperModel::from_checkpoint`] returns a [`WhisperCheckpoint`], and this
//! module adds the tokenizer and `generation_config.json` on top.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use splintr::{AnyTokenizer, PretrainedVocab, WhisperVariant, from_json_path, from_vocab};

use crate::error::{Error, Result};
use boostr::model::audio::mel::{MelFrontend, MelOptions};
use boostr::model::audio::whisper_loader::WhisperCheckpoint;
use boostr::model::audio::whisper_model::{GenerateOptions, WhisperModel};
use boostr::model::config::AudioConfig;
use boostr::quant::traits::DequantOps;
use numr::dtype::DType;
use numr::ops::{ShapeOps, TypeConversionOps};
use numr::runtime::Runtime;

/// Everything a caller needs to run Whisper transcription: the model, the
/// tokenizer, and the variant metadata that tells callers which language tokens
/// / control tokens to emit as the SOT prompt.
pub struct WhisperBundle<R: Runtime> {
    pub model: WhisperModel<R>,
    pub tokenizer: AnyTokenizer,
    pub variant: WhisperVariant,
    pub config: AudioConfig,
    /// Number of mel filterbank bins (80 for tiny/base/small/medium/large, 128 for v3).
    pub num_mel_bins: usize,
    /// Decoding constraints read from the checkpoint's `generation_config.json`,
    /// or the variant defaults when the checkpoint ships no such file.
    pub generation: WhisperGenerationConfig,
    /// The directory this bundle was loaded from, kept only so an error that
    /// needs the checkpoint (missing `alignment_heads`, for word timestamps)
    /// can name it.
    pub checkpoint_dir: PathBuf,
    /// Precomputed 16 kHz mel frontend reused across transcriptions.
    pub(crate) mel_frontend: MelFrontend,
}

/// Decoding constraints from a Whisper checkpoint's `generation_config.json`.
///
/// The file is optional. When it is absent the loader falls back to
/// [`WhisperGenerationConfig::for_variant`], which suppresses **nothing** — a
/// decode run under empty suppression drifts from the reference implementation
/// as soon as the model prefers a token OpenAI's config forbids (punctuation,
/// markup, sound-effect tags). An empty `suppress_tokens` is therefore the
/// signal that this checkpoint carried no config, not that it suppressed
/// nothing: every `openai/whisper-*` release ships a non-empty list.
///
/// The deprecated `forced_decoder_ids` field is read from no checkpoint and
/// deliberately ignored: it overrides the language/task prefix that
/// [`WhisperBundle::sot_prompt`] already builds correctly, and in HuggingFace
/// itself it truncates generation to a single token.
#[derive(Debug, Clone)]
pub struct WhisperGenerationConfig {
    /// Token IDs forbidden at every generated position.
    pub suppress_tokens: Vec<u32>,
    /// Token IDs forbidden at the first generated position only.
    pub begin_suppress_tokens: Vec<u32>,
    /// Token IDs that end generation. `eos_token_id` in the file, a single
    /// integer or a list.
    pub eos_token_ids: Vec<u32>,
    /// Maximum length of the **full** decoder sequence, prefix included (448 for
    /// every Whisper release).
    pub max_length: usize,
    /// `(decoder_layer, head)` pairs whose cross-attention DTW-aligns best
    /// with word boundaries (HF's `generation_config.json:alignment_heads`).
    /// `None` when the checkpoint ships no such list — word timestamps are
    /// then unavailable, matching HF's own refusal in
    /// `_set_num_frames` when a model has no `alignment_heads`.
    pub alignment_heads: Option<Vec<(usize, usize)>>,
    /// Median filter width for the alignment matrix (HF's
    /// `config.json:median_filter_width`, default 7 when the checkpoint
    /// omits it — `WhisperConfig`'s own default).
    pub median_filter_width: usize,
}

/// Whisper's native mel frontend sample rate in Hz.
const WHISPER_SAMPLE_RATE: usize = 16_000;

/// `WhisperConfig`'s default `median_filter_width` when a checkpoint's
/// `config.json` omits the field (every `openai/whisper-*` release does,
/// since none overrides it).
const DEFAULT_MEDIAN_FILTER_WIDTH: usize = 7;

/// Whisper's decoder position budget — `max_target_positions` in config.json and
/// `max_length` in generation_config.json alike.
const WHISPER_MAX_LENGTH: usize = 448;

impl WhisperGenerationConfig {
    /// Defaults for a checkpoint that ships no `generation_config.json`: no
    /// suppression, the variant's own `<|endoftext|>`, and Whisper's 448-token
    /// sequence budget.
    pub fn for_variant(variant: WhisperVariant) -> Self {
        Self {
            suppress_tokens: Vec::new(),
            begin_suppress_tokens: Vec::new(),
            eos_token_ids: vec![variant.eos_token_id()],
            max_length: WHISPER_MAX_LENGTH,
            alignment_heads: None,
            median_filter_width: DEFAULT_MEDIAN_FILTER_WIDTH,
        }
    }
}

impl<R: Runtime<DType = DType>> WhisperBundle<R> {
    /// Load a bundle from a Whisper checkpoint directory (SafeTensors or GGUF),
    /// keeping each SafeTensors weight in the dtype the file stores it in.
    ///
    /// SafeTensors (`model.safetensors` or `model.safetensors.index.json`) take
    /// priority when present. When neither exists, this loads a single `*.gguf`
    /// file from `dir`, pairing it with a sibling `config.json` when present.
    ///
    /// `openai/whisper-large-v3` ships **fp16** weights, so this yields an fp16
    /// model on runtimes that support fp16 compute. Use
    /// [`Self::from_dir_with_dtype`] with `DType::F32` to load such a
    /// checkpoint for f32 compute.
    pub fn from_dir<P: AsRef<Path>>(dir: P, device: &R::Device) -> Result<Self>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        let dir = dir.as_ref();
        if has_safetensors(dir) {
            let checkpoint = WhisperModel::<R>::from_checkpoint(dir, device)?;
            return Self::wrap(dir, checkpoint, None, None);
        }

        let gguf_path = find_single_gguf(dir)?;
        let cfg_path = dir.join("config.json");
        let config_opt = cfg_path.is_file().then_some(cfg_path.as_path());
        let checkpoint = match config_opt {
            Some(cfg) => WhisperModel::<R>::from_gguf_with_config(&gguf_path, cfg, device)?,
            None => WhisperModel::<R>::from_gguf(&gguf_path, device)?,
        };
        Self::wrap(dir, checkpoint, None, config_opt)
    }

    /// Load a bundle from a checkpoint directory (SafeTensors or GGUF), casting
    /// SafeTensors weights to `dtype` on load.
    ///
    /// Rejects dtypes unsupported for floating-point compute on runtime `R`
    /// (such as `DType::F16` or `DType::BF16` on WebGPU) before reading files.
    /// When `dir` contains a quantized `*.gguf` checkpoint instead of
    /// SafeTensors, `dtype` must be `DType::F32`.
    pub fn from_dir_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
    ) -> Result<Self>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        validate_compute_dtype::<R>(dtype)?;
        let dir = dir.as_ref();
        if has_safetensors(dir) {
            let checkpoint =
                WhisperModel::<R>::from_checkpoint_with_dtype(dir, device, client, dtype)?;
            return Self::wrap(dir, checkpoint, None, None);
        }

        let gguf_path = find_single_gguf(dir)?;
        if dtype != DType::F32 {
            return Err(Error::InvalidArgument {
                arg: "dtype",
                reason: format!(
                    "quantized GGUF checkpoint {} cannot be cast to {dtype:?}; use DType::F32 or \
                     WhisperBundle::from_gguf",
                    gguf_path.display()
                ),
            });
        }
        let cfg_path = dir.join("config.json");
        let config_opt = cfg_path.is_file().then_some(cfg_path.as_path());
        let checkpoint = match config_opt {
            Some(cfg) => WhisperModel::<R>::from_gguf_with_config(&gguf_path, cfg, device)?,
            None => WhisperModel::<R>::from_gguf(&gguf_path, device)?,
        };
        Self::wrap(dir, checkpoint, None, config_opt)
    }

    /// Load a bundle from a standalone Whisper `.gguf` file.
    ///
    /// Multilingual V1/V2/V3 checkpoints load their bundled `splintr`
    /// vocabulary automatically. English-only checkpoints require a sibling
    /// `tokenizer.json` beside `gguf_path` or an explicit path via
    /// [`Self::from_gguf_with_files`].
    ///
    /// A standalone `.gguf` without a sibling `generation_config.json` uses
    /// [`WhisperGenerationConfig::for_variant`] with empty `suppress_tokens`.
    pub fn from_gguf<P: AsRef<Path>>(gguf_path: P, device: &R::Device) -> Result<Self>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        Self::from_gguf_with_files(gguf_path, None, None, device)
    }

    /// Load a bundle from a Whisper `.gguf` file with optional explicit
    /// `tokenizer.json` and `config.json` paths.
    ///
    /// When `config_path` is `Some`, architecture parameters and
    /// `median_filter_width` are read from that file instead of inferring from
    /// GGUF metadata alone. When `tokenizer_path` is `Some`, that tokenizer is
    /// loaded instead of the bundled vocabulary or sibling `tokenizer.json`.
    ///
    /// A standalone `.gguf` without a sibling `generation_config.json` in its
    /// parent directory uses [`WhisperGenerationConfig::for_variant`] with
    /// empty `suppress_tokens`.
    pub fn from_gguf_with_files<P: AsRef<Path>>(
        gguf_path: P,
        tokenizer_path: Option<&Path>,
        config_path: Option<&Path>,
        device: &R::Device,
    ) -> Result<Self>
    where
        R::Client: ShapeOps<R> + DequantOps<R>,
    {
        let gguf_path = gguf_path.as_ref();
        let dir = gguf_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let checkpoint = match config_path {
            Some(cfg) => WhisperModel::<R>::from_gguf_with_config(gguf_path, cfg, device)?,
            None => WhisperModel::<R>::from_gguf(gguf_path, device)?,
        };
        Self::wrap(dir, checkpoint, tokenizer_path, config_path)
    }

    /// The precomputed 16 kHz mel frontend reused across transcriptions.
    pub fn mel_frontend(&self) -> &MelFrontend {
        &self.mel_frontend
    }

    /// Add the tokenizer, generation config, and reusable mel frontend to an
    /// already-loaded checkpoint.
    fn wrap(
        dir: &Path,
        checkpoint: WhisperCheckpoint<R>,
        tokenizer_path: Option<&Path>,
        config_path: Option<&Path>,
    ) -> Result<Self> {
        let WhisperCheckpoint {
            model,
            config,
            variant,
            num_mel_bins,
        } = checkpoint;

        // Explicit tokenizer path takes priority; otherwise multilingual
        // v1/v2/v3 load zero-config from splintr's bundled vocab, and
        // English-only checkpoints load `tokenizer.json` from `dir`.
        let tokenizer = match tokenizer_path {
            Some(tok_path) => from_json_path(tok_path).map_err(|e| Error::ModelError {
                reason: format!("loading {}: {e}", tok_path.display()),
            })?,
            None => match whisper_pretrained_vocab(variant) {
                Some(vocab) => from_vocab(vocab).map_err(|e| Error::ModelError {
                    reason: format!("loading bundled {variant:?} whisper tokenizer: {e}"),
                })?,
                None => {
                    let tok_path = dir.join("tokenizer.json");
                    if !tok_path.is_file() {
                        return Err(Error::ModelError {
                            reason: format!(
                                "English-only Whisper checkpoint requires tokenizer.json at {}; \
                                 place tokenizer.json beside the checkpoint or call \
                                 WhisperBundle::from_gguf_with_files",
                                tok_path.display()
                            ),
                        });
                    }
                    from_json_path(&tok_path).map_err(|e| Error::ModelError {
                        reason: format!("loading {}: {e}", tok_path.display()),
                    })?
                }
            },
        };

        let generation = load_generation_config(dir, config_path, variant)?;
        let mel_opts = MelOptions::whisper(num_mel_bins, WHISPER_SAMPLE_RATE);
        let mel_frontend = MelFrontend::new(WHISPER_SAMPLE_RATE, mel_opts)?;

        Ok(Self {
            model,
            tokenizer,
            variant,
            config,
            num_mel_bins,
            generation,
            checkpoint_dir: dir.to_path_buf(),
            mel_frontend,
        })
    }

    /// [`GenerateOptions`] prefilled from the checkpoint's own generation config.
    ///
    /// Callers that decode without these constraints get a transcript that
    /// diverges from the reference implementation, so this is the default way to
    /// drive [`WhisperModel::generate`]; override individual fields afterwards
    /// when a run needs a tighter budget or extra stop tokens.
    pub fn generate_options(&self) -> GenerateOptions {
        let mut eos_token_ids = self.generation.eos_token_ids.clone();
        let variant_eos = self.variant.eos_token_id();
        if eos_token_ids.is_empty() {
            eos_token_ids.push(variant_eos);
        }

        // `max_length` counts the whole decoder sequence, `max_new_tokens` does
        // not count the prefix — subtract the longest prompt this variant builds
        // (sot, language, task, notimestamps).
        let prefix_len = self.sot_prompt(Some("en"), false).len();

        GenerateOptions {
            max_new_tokens: self.generation.max_length.saturating_sub(prefix_len),
            eos_token_ids,
            suppress_tokens: self.generation.suppress_tokens.clone(),
            begin_suppress_tokens: self.generation.begin_suppress_tokens.clone(),
        }
    }

    /// Language token ids in the variant's language order: `sot + 1` onwards,
    /// one per entry of [`WhisperVariant::languages`]. Empty for an
    /// english-only checkpoint, whose decoder was never trained to emit one.
    pub fn language_token_ids(&self) -> Vec<u32> {
        language_token_ids(self.variant)
    }

    /// The language code a language token id spells, or `None` for any id
    /// outside the language block.
    pub fn language_code(&self, token_id: u32) -> Option<&'static str> {
        language_code(self.variant, token_id)
    }

    /// Build the "start-of-transcript" prompt for greedy decoding.
    ///
    /// Layout (multilingual): `[<|sot|>, <|lang|>, <|task|>, <|notimestamps|>]`.
    /// Layout (english-only):  `[<|sot|>, <|transcribe|>, <|notimestamps|>]` —
    /// english-only checkpoints carry `<|translate|>`/`<|transcribe|>` in their
    /// special table too, so the task token is always emitted; only the language
    /// token is skipped when `language` is `None`.
    ///
    /// `language` accepts BCP-47-ish codes (`"en"`, `"zh"`, `"yue"`, ...). Pass
    /// `None` to skip the language token (english-only) or to let the decoder
    /// auto-detect via a separate preliminary decode.
    pub fn sot_prompt(&self, language: Option<&str>, translate: bool) -> Vec<u32> {
        let mut out = vec![self.variant.sot_token_id()];
        if let Some(code) = language
            && let Some(id) = self.variant.language_token_id(code)
        {
            out.push(id);
        }
        if translate {
            out.push(self.variant.translate_token_id());
        } else {
            out.push(self.variant.transcribe_token_id());
        }
        out.push(self.variant.notimestamps_token_id());
        out
    }
}

// ── internals ───────────────────────────────────────────────────────────────

fn validate_compute_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<()> {
    if !dtype.is_float() || !R::computes_float_dtype(dtype) {
        return Err(Error::InvalidArgument {
            arg: "dtype",
            reason: format!(
                "dtype {dtype:?} is not supported for floating-point compute on runtime {}; use \
                 DType::F32",
                R::name()
            ),
        });
    }
    Ok(())
}

fn has_safetensors(dir: &Path) -> bool {
    dir.join("model.safetensors").is_file() || dir.join("model.safetensors.index.json").is_file()
}

fn find_single_gguf(dir: &Path) -> Result<PathBuf> {
    let entries = std::fs::read_dir(dir).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", dir.display()),
    })?;
    let mut ggufs = Vec::new();
    for entry in entries {
        let path = entry
            .map_err(|e| Error::ModelError {
                reason: format!("reading {}: {e}", dir.display()),
            })?
            .path();
        let is_gguf = path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        if is_gguf {
            ggufs.push(path);
        }
    }
    ggufs.sort();
    match ggufs.len() {
        0 => Err(Error::ModelError {
            reason: format!(
                "no Whisper weights found in {}: expected SafeTensors (config.json + \
                 model.safetensors or model.safetensors.index.json) or a single *.gguf file",
                dir.display()
            ),
        }),
        1 => Ok(ggufs.into_iter().next().expect("length checked")),
        _ => {
            let names: Vec<String> = ggufs
                .iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
                .collect();
            Err(Error::ModelError {
                reason: format!(
                    "multiple *.gguf files found in {} ({}); pass an explicit file path to \
                     WhisperBundle::from_gguf",
                    dir.display(),
                    names.join(", ")
                ),
            })
        }
    }
}

/// Raw `generation_config.json`. Every field is optional — checkpoints ship
/// wildly different subsets, and a missing field falls back to the variant
/// default rather than failing the load.
#[derive(Debug, Deserialize)]
struct HfGenerationConfig {
    #[serde(default)]
    suppress_tokens: Option<Vec<u32>>,
    #[serde(default)]
    begin_suppress_tokens: Option<Vec<u32>>,
    #[serde(default)]
    eos_token_id: Option<TokenIdField>,
    #[serde(default)]
    max_length: Option<usize>,
    #[serde(default)]
    alignment_heads: Option<Vec<[usize; 2]>>,
}

/// The `config.json` fields this loader reads outside of boostr's own
/// `AudioConfig` parse — just `median_filter_width`, which boostr's
/// `WhisperModel::from_checkpoint` has no reason to carry.
#[derive(Debug, Deserialize)]
struct HfModelConfig {
    #[serde(default)]
    median_filter_width: Option<usize>,
}

/// `eos_token_id` is a bare integer on every `openai/whisper-*` release, but the
/// HF schema also permits a list.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TokenIdField {
    One(u32),
    Many(Vec<u32>),
}

impl TokenIdField {
    fn into_vec(self) -> Vec<u32> {
        match self {
            Self::One(id) => vec![id],
            Self::Many(ids) => ids,
        }
    }
}

/// Read `generation_config.json` if the checkpoint ships one.
///
/// A missing file is not an error — it yields
/// [`WhisperGenerationConfig::for_variant`]. A file that exists but cannot be
/// read or parsed IS an error: silently decoding without the constraints it
/// carries produces a subtly wrong transcript.
fn load_generation_config(
    dir: &Path,
    config_path: Option<&Path>,
    variant: WhisperVariant,
) -> Result<WhisperGenerationConfig> {
    let median_filter_width = read_median_filter_width(dir, config_path)?;

    let path = dir.join("generation_config.json");
    if !path.exists() {
        return Ok(WhisperGenerationConfig {
            median_filter_width,
            ..WhisperGenerationConfig::for_variant(variant)
        });
    }

    let bytes = std::fs::read(&path).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", path.display()),
    })?;
    let raw: HfGenerationConfig =
        serde_json::from_slice(&bytes).map_err(|e| Error::ModelError {
            reason: format!("parsing {}: {e}", path.display()),
        })?;

    let eos_token_ids = raw
        .eos_token_id
        .map(TokenIdField::into_vec)
        .unwrap_or_else(|| vec![variant.eos_token_id()]);
    let alignment_heads = raw
        .alignment_heads
        .map(|pairs| pairs.into_iter().map(|[l, h]| (l, h)).collect());

    Ok(WhisperGenerationConfig {
        suppress_tokens: raw.suppress_tokens.unwrap_or_default(),
        begin_suppress_tokens: raw.begin_suppress_tokens.unwrap_or_default(),
        eos_token_ids,
        max_length: raw.max_length.unwrap_or(WHISPER_MAX_LENGTH),
        alignment_heads,
        median_filter_width,
    })
}

/// Read `config.json:median_filter_width`, falling back to
/// [`DEFAULT_MEDIAN_FILTER_WIDTH`] when `config_path` is `None` and no
/// `config.json` exists in `dir`, or when the file omits the field.
fn read_median_filter_width(dir: &Path, config_path: Option<&Path>) -> Result<usize> {
    let (path, required) = match config_path {
        Some(p) => (p.to_path_buf(), true),
        None => (dir.join("config.json"), false),
    };
    if !required && !path.exists() {
        return Ok(DEFAULT_MEDIAN_FILTER_WIDTH);
    }
    let bytes = std::fs::read(&path).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", path.display()),
    })?;
    let raw: HfModelConfig = serde_json::from_slice(&bytes).map_err(|e| Error::ModelError {
        reason: format!("parsing {}: {e}", path.display()),
    })?;
    Ok(raw
        .median_filter_width
        .unwrap_or(DEFAULT_MEDIAN_FILTER_WIDTH))
}

/// Language token ids of `variant` in language order, empty for english-only.
fn language_token_ids(variant: WhisperVariant) -> Vec<u32> {
    if variant == WhisperVariant::EnglishOnly {
        return Vec::new();
    }
    let first = variant.sot_token_id() + 1;
    (0..variant.languages().len() as u32)
        .map(|i| first + i)
        .collect()
}

/// The language code `token_id` spells under `variant`, or `None` outside the
/// language block.
fn language_code(variant: WhisperVariant, token_id: u32) -> Option<&'static str> {
    let first = variant.sot_token_id() + 1;
    let index = token_id.checked_sub(first)? as usize;
    variant.languages().get(index).copied()
}

/// Map a [`WhisperVariant`] to splintr's bundled pretrained vocab, if one
/// exists. Multilingual v1/v2/v3 are bundled; English-only (and any future
/// variant without bundled support) returns `None` and loads from
/// `tokenizer.json` instead.
fn whisper_pretrained_vocab(variant: WhisperVariant) -> Option<PretrainedVocab> {
    match variant {
        WhisperVariant::V1Multilingual => Some(PretrainedVocab::WhisperV1),
        WhisperVariant::V2Multilingual => Some(PretrainedVocab::WhisperV2),
        WhisperVariant::V3Multilingual => Some(PretrainedVocab::WhisperV3),
        WhisperVariant::EnglishOnly => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_config_defaults_when_file_missing() {
        let dir = Path::new("/nonexistent-whisper-checkpoint");
        let defaults = load_generation_config(dir, None, WhisperVariant::V2Multilingual)
            .expect("missing generation_config.json must not be an error");
        assert!(defaults.suppress_tokens.is_empty());
        assert!(defaults.begin_suppress_tokens.is_empty());
        assert_eq!(defaults.eos_token_ids, vec![50257]);
        assert_eq!(defaults.max_length, 448);
        assert!(defaults.alignment_heads.is_none());
        assert_eq!(defaults.median_filter_width, 7);
    }

    #[test]
    fn language_block_round_trips_through_ids() {
        for variant in [
            WhisperVariant::V1Multilingual,
            WhisperVariant::V2Multilingual,
            WhisperVariant::V3Multilingual,
        ] {
            let ids = language_token_ids(variant);
            assert_eq!(ids.len(), variant.languages().len());
            assert_eq!(ids[0], variant.sot_token_id() + 1);
            assert_eq!(ids.last().copied(), Some(variant.translate_token_id() - 1));
            for (id, code) in ids.iter().zip(variant.languages()) {
                assert_eq!(language_code(variant, *id), Some(*code));
                assert_eq!(variant.language_token_id(code), Some(*id));
            }
            assert_eq!(language_code(variant, variant.sot_token_id()), None);
            assert_eq!(language_code(variant, variant.translate_token_id()), None);
        }
        assert!(language_token_ids(WhisperVariant::EnglishOnly).is_empty());
    }

    #[test]
    fn generation_config_parses_scalar_and_list_eos() {
        let scalar: HfGenerationConfig = serde_json::from_str(
            r#"{"suppress_tokens":[1,2],"begin_suppress_tokens":[220,50257],
                "eos_token_id":50257,"max_length":448,
                "forced_decoder_ids":[[1,null],[2,50359]]}"#,
        )
        .expect("scalar eos_token_id");
        assert_eq!(scalar.suppress_tokens.as_deref(), Some(&[1u32, 2][..]));
        assert_eq!(
            scalar.eos_token_id.map(TokenIdField::into_vec),
            Some(vec![50257])
        );
        assert_eq!(scalar.max_length, Some(448));

        let list: HfGenerationConfig =
            serde_json::from_str(r#"{"eos_token_id":[50257,50362]}"#).expect("list eos_token_id");
        assert_eq!(
            list.eos_token_id.map(TokenIdField::into_vec),
            Some(vec![50257, 50362])
        );
        assert_eq!(list.max_length, None);
    }

    #[test]
    fn generation_config_parses_alignment_heads() {
        let raw: HfGenerationConfig =
            serde_json::from_str(r#"{"alignment_heads":[[2,2],[3,0],[3,2],[3,3],[3,4],[3,5]]}"#)
                .expect("alignment_heads");
        assert_eq!(
            raw.alignment_heads,
            Some(vec![[2, 2], [3, 0], [3, 2], [3, 3], [3, 4], [3, 5]])
        );
    }

    #[test]
    fn model_config_median_filter_width_falls_back_to_hf_default() {
        let raw: HfModelConfig = serde_json::from_str(r#"{"hidden_size": 384}"#)
            .expect("config.json without median_filter_width");
        assert_eq!(
            raw.median_filter_width
                .unwrap_or(DEFAULT_MEDIAN_FILTER_WIDTH),
            7
        );

        let raw: HfModelConfig = serde_json::from_str(r#"{"median_filter_width": 9}"#)
            .expect("config.json with median_filter_width");
        assert_eq!(
            raw.median_filter_width
                .unwrap_or(DEFAULT_MEDIAN_FILTER_WIDTH),
            9
        );
    }

    // ── Synthetic GGUF & WGPU tests ─────────────────────────────────────

    const MINI_TOKENIZER_JSON: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": null,
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "BPE",
        "dropout": null,
        "unk_token": "<unk>",
        "continuing_subword_prefix": null,
        "end_of_word_suffix": null,
        "fuse_unk": false,
        "byte_fallback": false,
        "vocab": {"<unk>": 0, "a": 1, "b": 2},
        "merges": []
      }
    }"#;

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn det_f32(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761);
                ((x >> 8) as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect()
    }

    fn write_synthetic_whisper_gguf(
        dest: &Path,
        hidden: usize,
        num_heads: u32,
        vocab: usize,
        max_src: usize,
        max_tgt: usize,
        format: boostr::quant::QuantFormat,
    ) {
        use boostr::quant::QuantFormat;
        use boostr::quant::traits::QuantizeOps;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};
        use numr::tensor::Tensor;

        const GGML_F32: u32 = 0;
        const GGML_Q5_0: u32 = 6;
        const GGML_Q8_0: u32 = 8;
        const GGML_Q4_K: u32 = 12;
        const GGUF_UINT32: u32 = 4;
        const GGUF_STRING: u32 = 8;

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        let ggml_q = match format {
            QuantFormat::Q4K => GGML_Q4_K,
            QuantFormat::Q5_0 => GGML_Q5_0,
            QuantFormat::Q8_0 => GGML_Q8_0,
            other => panic!("unsupported test format {other:?}"),
        };

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let push_f32 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                        name: &str,
                        row_major_shape: &[usize],
                        data: &[f32]| {
            let mut gguf_dims: Vec<u64> = row_major_shape.iter().map(|&d| d as u64).collect();
            gguf_dims.reverse();
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push((name.to_string(), gguf_dims, GGML_F32, bytes));
        };

        let pack_q5_0_bytes = |data: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity((data.len() / 32) * 22);
            for block in data.as_chunks::<32>().0 {
                let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let d = amax / 15.0;
                let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                let mut qh = 0u32;
                let mut qs = [0u8; 16];
                for j in 0..16 {
                    let q0 = ((block[j] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                    let q1 = ((block[j + 16] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                    qh |= ((q0 >> 4) & 1) << j;
                    qh |= ((q1 >> 4) & 1) << (j + 16);
                    qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                }
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend_from_slice(&qs);
            }
            out
        };

        let push_quant = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                          name: &str,
                          rows: usize,
                          cols: usize,
                          seed: u32| {
            let data = det_f32(rows * cols, seed);
            let bytes = if format == QuantFormat::Q5_0 {
                pack_q5_0_bytes(&data)
            } else {
                let t = Tensor::<CpuRuntime>::from_slice(&data, &[rows, cols], &device).unwrap();
                let qt = client.quantize(&t, format).unwrap();
                qt.to_bytes().unwrap()
            };
            tensors.push((
                name.to_string(),
                vec![cols as u64, rows as u64],
                ggml_q,
                bytes,
            ));
        };

        let h = hidden;
        let mel_bins = 80usize;

        push_f32(
            &mut tensors,
            "encoder.conv1.weight",
            &[h, mel_bins, 3],
            &det_f32(h * mel_bins * 3, 1),
        );
        push_f32(&mut tensors, "encoder.conv1.bias", &[h], &det_f32(h, 2));
        push_f32(
            &mut tensors,
            "encoder.conv2.weight",
            &[h, h, 3],
            &det_f32(h * h * 3, 3),
        );
        push_f32(&mut tensors, "encoder.conv2.bias", &[h], &det_f32(h, 4));
        push_f32(
            &mut tensors,
            "encoder.positional_embedding",
            &[max_src, h],
            &det_f32(max_src * h, 5),
        );

        for (i, oa) in ["attn.query", "attn.key", "attn.value", "attn.out"]
            .iter()
            .enumerate()
        {
            push_quant(
                &mut tensors,
                &format!("encoder.blocks.0.{oa}.weight"),
                h,
                h,
                100 + i as u32 * 10,
            );
            if *oa != "attn.key" {
                push_f32(
                    &mut tensors,
                    &format!("encoder.blocks.0.{oa}.bias"),
                    &[h],
                    &det_f32(h, 101 + i as u32 * 10),
                );
            }
        }
        push_f32(
            &mut tensors,
            "encoder.blocks.0.attn_ln.weight",
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            "encoder.blocks.0.attn_ln.bias",
            &[h],
            &vec![0.0f32; h],
        );
        push_quant(&mut tensors, "encoder.blocks.0.mlp.0.weight", h, h, 200);
        push_f32(
            &mut tensors,
            "encoder.blocks.0.mlp.0.bias",
            &[h],
            &det_f32(h, 201),
        );
        push_quant(&mut tensors, "encoder.blocks.0.mlp.2.weight", h, h, 210);
        push_f32(
            &mut tensors,
            "encoder.blocks.0.mlp.2.bias",
            &[h],
            &det_f32(h, 211),
        );
        push_f32(
            &mut tensors,
            "encoder.blocks.0.mlp_ln.weight",
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(
            &mut tensors,
            "encoder.blocks.0.mlp_ln.bias",
            &[h],
            &vec![0.0f32; h],
        );
        push_f32(
            &mut tensors,
            "encoder.ln_post.weight",
            &[h],
            &vec![1.0f32; h],
        );
        push_f32(&mut tensors, "encoder.ln_post.bias", &[h], &vec![0.0f32; h]);

        push_quant(
            &mut tensors,
            "decoder.token_embedding.weight",
            vocab,
            h,
            300,
        );
        push_f32(
            &mut tensors,
            "decoder.positional_embedding",
            &[max_tgt, h],
            &det_f32(max_tgt * h, 301),
        );

        for (group_idx, oa_p) in ["attn", "cross_attn"].iter().enumerate() {
            for (i, oa_s) in ["query", "key", "value", "out"].iter().enumerate() {
                let seed = 400 + group_idx as u32 * 50 + i as u32 * 10;
                push_quant(
                    &mut tensors,
                    &format!("decoder.blocks.0.{oa_p}.{oa_s}.weight"),
                    h,
                    h,
                    seed,
                );
                if *oa_s != "key" {
                    push_f32(
                        &mut tensors,
                        &format!("decoder.blocks.0.{oa_p}.{oa_s}.bias"),
                        &[h],
                        &det_f32(h, seed + 1),
                    );
                }
            }
        }
        for ln in ["attn_ln", "cross_attn_ln", "mlp_ln"] {
            push_f32(
                &mut tensors,
                &format!("decoder.blocks.0.{ln}.weight"),
                &[h],
                &vec![1.0f32; h],
            );
            push_f32(
                &mut tensors,
                &format!("decoder.blocks.0.{ln}.bias"),
                &[h],
                &vec![0.0f32; h],
            );
        }
        push_quant(&mut tensors, "decoder.blocks.0.mlp.0.weight", h, h, 500);
        push_f32(
            &mut tensors,
            "decoder.blocks.0.mlp.0.bias",
            &[h],
            &det_f32(h, 501),
        );
        push_quant(&mut tensors, "decoder.blocks.0.mlp.2.weight", h, h, 510);
        push_f32(
            &mut tensors,
            "decoder.blocks.0.mlp.2.bias",
            &[h],
            &det_f32(h, 511),
        );
        push_f32(&mut tensors, "decoder.ln.weight", &[h], &vec![1.0f32; h]);
        push_f32(&mut tensors, "decoder.ln.bias", &[h], &vec![0.0f32; h]);

        let mut buf = Vec::new();
        buf.extend_from_slice(&0x46554747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());

        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&GGUF_STRING.to_le_bytes());
        write_gguf_str(&mut buf, "whisper");

        write_gguf_str(&mut buf, "whisper.attention.head_count");
        buf.extend_from_slice(&GGUF_UINT32.to_le_bytes());
        buf.extend_from_slice(&num_heads.to_le_bytes());

        let mut offset = 0u64;
        for (name, dims, ty, data) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += (data.len() as u64).div_ceil(32) * 32;
        }
        for (_, _, _, data) in &tensors {
            buf.resize(buf.len().div_ceil(32) * 32, 0);
            buf.extend_from_slice(data);
        }

        std::fs::write(dest, &buf).expect("write synthetic GGUF");
    }

    #[test]
    fn from_gguf_q5_0_q8_0_q4_k_loads_and_transcribes_end_to_end() {
        use crate::whisper::TranscribeOptions;
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let samples = vec![0.01f32; 1600]; // 0.1 s at 16 kHz

        for (name, hidden, heads, format) in [
            ("tiny-q5_0.gguf", 64usize, 2u32, QuantFormat::Q5_0),
            ("tiny-q8_0.gguf", 64usize, 2u32, QuantFormat::Q8_0),
            ("base-q4_k.gguf", 256usize, 4u32, QuantFormat::Q4K),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let gguf_path = dir.path().join(name);
            write_synthetic_whisper_gguf(&gguf_path, hidden, heads, 51865, 1500, 448, format);

            let bundle = WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device)
                .unwrap_or_else(|e| panic!("from_gguf({name}) failed: {e}"));
            assert_eq!(bundle.variant, WhisperVariant::V2Multilingual);
            assert_eq!(bundle.num_mel_bins, 80);
            assert_eq!(bundle.checkpoint_dir, dir.path());
            assert!(bundle.generation.suppress_tokens.is_empty());
            assert_eq!(bundle.mel_frontend().sample_rate(), 16_000);

            let opts = TranscribeOptions {
                language: Some("en"),
                translate: false,
                max_new_tokens: Some(2),
                ..Default::default()
            };
            let out = bundle
                .transcribe(&client, &samples, 16_000, &opts)
                .unwrap_or_else(|e| panic!("transcribe({name}) failed: {e}"));
            assert_eq!(out.language, Some("en"));
            assert!(out.tokens.len() <= 2);
        }
    }

    #[test]
    fn audio_at_another_rate_reaches_the_model_at_its_own_speed() {
        use crate::whisper::TranscribeOptions;
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny-q8_0.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 1500, 448, QuantFormat::Q8_0);
        let bundle =
            WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device).expect("load synthetic");
        let opts = TranscribeOptions {
            language: Some("en"),
            max_new_tokens: Some(2),
            ..Default::default()
        };

        // One second of a 1 kHz tone, then silence to the end of the window.
        let tone = |rate: usize| -> Vec<f32> {
            (0..rate)
                .map(|n| (std::f32::consts::TAU * 1000.0 * n as f32 / rate as f32).sin() * 0.5)
                .collect()
        };
        // The loudest bin of one 10 ms frame.
        let peak = |mel: &[f32], frame: usize| {
            let frames = mel.len() / 80;
            (0..80)
                .max_by(|&a, &b| mel[a * frames + frame].total_cmp(&mel[b * frames + frame]))
                .unwrap()
        };
        let (want, _) = bundle.compute_mel(&tone(16_000), 16_000).unwrap();
        for rate in [8_000, 24_000, 44_100, 48_000] {
            let samples = tone(rate);
            let (mel, num_frames) = bundle.compute_mel(&samples, rate).unwrap();
            assert_eq!(mel.len(), 80 * 3000, "{rate} Hz");
            assert_eq!(num_frames, 100, "{rate} Hz");
            assert_eq!(peak(&mel, 50), peak(&want, 50), "{rate} Hz");
            bundle
                .transcribe(&client, &samples, rate, &opts)
                .unwrap_or_else(|e| panic!("transcribe at {rate} Hz: {e}"));
        }
    }

    #[test]
    fn a_decode_that_stops_inside_a_character_still_returns_its_text() {
        use crate::whisper::TranscribeOptions;
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny-q8_0.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 1500, 448, QuantFormat::Q8_0);
        let mut bundle =
            WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device).expect("load synthetic");

        // Leave the model one token to say: the first part of a crab.
        let crab = bundle.tokenizer.encode("\u{1f980}");
        assert!(crab.len() > 1, "one token holds the whole character");
        bundle.generation.suppress_tokens = (0..51865).filter(|&id| id != crab[0]).collect();
        bundle.generation.alignment_heads = Some(vec![(0, 0)]);

        let samples = vec![0.01f32; 1600];
        let opts = TranscribeOptions {
            language: Some("en"),
            max_new_tokens: Some(2),
            ..Default::default()
        };
        let out = bundle
            .transcribe(&client, &samples, 16_000, &opts)
            .expect("transcribe");
        assert_eq!(out.tokens, [crab[0]; 2]);
        assert!(out.text.contains('\u{fffd}'), "{:?}", out.text);
        let (with_words, _) = bundle
            .transcribe_words(&client, &samples, 16_000, &opts)
            .expect("transcribe with word times");
        assert_eq!(with_words.text, out.text);
    }

    #[test]
    fn allowed_languages_pins_restricts_biases_and_rejects_invalid_inputs() {
        use crate::whisper::TranscribeOptions;
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny-q8_0.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 1500, 448, QuantFormat::Q8_0);
        let bundle =
            WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device).expect("load synthetic");
        let samples = vec![0.01f32; 1600];

        // Single allowed language pins directly without running detection.
        let single_opts = TranscribeOptions {
            allowed_languages: Some(&["en"]),
            max_new_tokens: Some(1),
            ..Default::default()
        };
        let single_out = bundle
            .transcribe(&client, &samples, 16_000, &single_opts)
            .expect("single allowed language");
        assert_eq!(single_out.language, Some("en"));

        // Duplicate entries resolving to one language also pin directly.
        let dup_opts = TranscribeOptions {
            allowed_languages: Some(&["en", "en"]),
            max_new_tokens: Some(1),
            ..Default::default()
        };
        let dup_out = bundle
            .transcribe(&client, &samples, 16_000, &dup_opts)
            .expect("deduped single allowed language");
        assert_eq!(dup_out.language, Some("en"));

        // Multi-language candidate list never returns a language outside the set.
        let pair_opts = TranscribeOptions {
            allowed_languages: Some(&["en", "ms"]),
            max_new_tokens: Some(1),
            ..Default::default()
        };
        let pair_out = bundle
            .transcribe(&client, &samples, 16_000, &pair_opts)
            .expect("pair allowed languages");
        assert!(
            matches!(pair_out.language, Some("en") | Some("ms")),
            "unexpected language {:?}",
            pair_out.language
        );

        // Large positive primary bias selects allowed_languages[0].
        for primary in ["en", "ms"] {
            let candidates = if primary == "en" {
                ["en", "ms"]
            } else {
                ["ms", "en"]
            };
            let bias_opts = TranscribeOptions {
                allowed_languages: Some(&candidates),
                primary_language_bias: 1_000.0,
                max_new_tokens: Some(1),
                ..Default::default()
            };
            let bias_out = bundle
                .transcribe(&client, &samples, 16_000, &bias_opts)
                .expect("biased allowed languages");
            assert_eq!(bias_out.language, Some(primary));
        }

        // Unknown language code returns Error::InvalidArgument.
        let bad_lang_opts = TranscribeOptions {
            allowed_languages: Some(&["en", "not-a-lang"]),
            max_new_tokens: Some(1),
            ..Default::default()
        };
        let err = bundle
            .transcribe(&client, &samples, 16_000, &bad_lang_opts)
            .expect_err("unknown allowed language must fail");
        assert!(
            matches!(
                err,
                crate::error::Error::InvalidArgument {
                    arg: "allowed_languages",
                    ..
                }
            ),
            "unexpected error: {err:?}"
        );

        // Non-finite primary_language_bias returns Error::InvalidArgument.
        for bad_bias in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad_bias_opts = TranscribeOptions {
                allowed_languages: Some(&["en", "ms"]),
                primary_language_bias: bad_bias,
                max_new_tokens: Some(1),
                ..Default::default()
            };
            let err = bundle
                .transcribe(&client, &samples, 16_000, &bad_bias_opts)
                .expect_err("non-finite primary_language_bias must fail");
            assert!(
                matches!(
                    err,
                    crate::error::Error::InvalidArgument {
                        arg: "primary_language_bias",
                        ..
                    }
                ),
                "unexpected error: {err:?}"
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn from_gguf_transcribes_on_wgpu_when_adapter_present() {
        use crate::whisper::{TranscribeOptions, WhisperBackend};
        use boostr::quant::QuantFormat;
        use numr::runtime::wgpu::WgpuRuntime;

        let Ok((device, client)) = WhisperBackend::try_wgpu(0) else {
            return;
        };

        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("tiny-q5_0.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 1500, 448, QuantFormat::Q5_0);

        let bundle = WhisperBundle::<WgpuRuntime>::from_gguf(&gguf_path, &device)
            .expect("from_gguf on WgpuRuntime");
        let samples = vec![0.01f32; 1600];
        let opts = TranscribeOptions {
            language: Some("en"),
            translate: false,
            max_new_tokens: Some(2),
            ..Default::default()
        };
        let out = bundle
            .transcribe(&client, &samples, 16_000, &opts)
            .expect("transcribe on WgpuRuntime");
        assert_eq!(out.language, Some("en"));
        assert!(out.tokens.len() <= 2);
    }

    #[test]
    fn from_dir_and_from_dir_with_dtype_autodetect_gguf_and_validate_errors() {
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // Single GGUF directory: both from_dir and from_dir_with_dtype(F32) succeed.
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("model.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 1500, 448, QuantFormat::Q5_0);

        let bundle = WhisperBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .expect("from_dir on GGUF-only dir");
        assert_eq!(bundle.checkpoint_dir, dir.path());

        let bundle_f32 = WhisperBundle::<CpuRuntime>::from_dir_with_dtype(
            dir.path(),
            &device,
            &client,
            DType::F32,
        )
        .expect("from_dir_with_dtype(F32) on GGUF-only dir");
        assert_eq!(bundle_f32.num_mel_bins, 80);

        // Non-F32 cast on quantized GGUF is rejected clearly.
        let err = WhisperBundle::<CpuRuntime>::from_dir_with_dtype(
            dir.path(),
            &device,
            &client,
            DType::F64,
        )
        .err()
        .expect("non-F32 cast on GGUF must fail");
        let msg = err.to_string();
        assert!(msg.contains("GGUF"), "{msg}");
        assert!(msg.contains("DType::F32"), "{msg}");

        // Multiple GGUF files in directory fail with ambiguity error naming from_gguf.
        std::fs::write(dir.path().join("second.gguf"), b"GGUF").unwrap();
        let err = WhisperBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .err()
            .expect("ambiguous GGUF dir must fail");
        let msg = err.to_string();
        assert!(msg.contains("multiple *.gguf"), "{msg}");
        assert!(msg.contains("from_gguf"), "{msg}");

        // Empty directory fails clearly.
        let empty = tempfile::tempdir().unwrap();
        let err = WhisperBundle::<CpuRuntime>::from_dir(empty.path(), &device)
            .err()
            .expect("empty dir must fail");
        assert!(err.to_string().contains("config.json"));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn from_dir_with_dtype_rejects_f16_and_bf16_on_wgpu_upfront() {
        use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};

        struct MockWgpuClient;
        impl TypeConversionOps<WgpuRuntime> for MockWgpuClient {}

        let dir = Path::new("/nonexistent-wgpu-whisper-dir");
        let device = WgpuDevice::new(0);
        let client = MockWgpuClient;

        for dtype in [DType::F16, DType::BF16] {
            let err =
                WhisperBundle::<WgpuRuntime>::from_dir_with_dtype(dir, &device, &client, dtype)
                    .err()
                    .expect("WgpuRuntime must reject F16/BF16 upfront");
            let msg = err.to_string();
            assert!(msg.contains("DType::F32"), "{msg}");
            assert!(msg.contains("wgpu"), "{msg}");
        }
    }

    #[test]
    fn english_only_gguf_requires_tokenizer_and_accepts_sibling_or_explicit_path() {
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("whisper-tiny-en.gguf");
        // vocab_size == 51864 detects WhisperVariant::EnglishOnly
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51864, 16, 16, QuantFormat::Q5_0);

        // Without tokenizer.json: actionable error naming from_gguf_with_files.
        let err = WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device)
            .err()
            .expect("EnglishOnly GGUF without tokenizer.json must fail");
        let msg = err.to_string();
        assert!(msg.contains("from_gguf_with_files"), "{msg}");
        assert!(msg.contains("tokenizer.json"), "{msg}");

        // Explicit tokenizer_path in a separate directory succeeds.
        let tok_dir = tempfile::tempdir().unwrap();
        let explicit_tok = tok_dir.path().join("custom_tokenizer.json");
        std::fs::write(&explicit_tok, MINI_TOKENIZER_JSON).unwrap();
        let bundle = WhisperBundle::<CpuRuntime>::from_gguf_with_files(
            &gguf_path,
            Some(&explicit_tok),
            None,
            &device,
        )
        .expect("EnglishOnly GGUF with explicit tokenizer_path");
        assert_eq!(bundle.variant, WhisperVariant::EnglishOnly);

        // Sibling tokenizer.json succeeds with from_gguf.
        std::fs::write(dir.path().join("tokenizer.json"), MINI_TOKENIZER_JSON).unwrap();
        let bundle = WhisperBundle::<CpuRuntime>::from_gguf(&gguf_path, &device)
            .expect("EnglishOnly GGUF with sibling tokenizer.json");
        assert_eq!(bundle.variant, WhisperVariant::EnglishOnly);
    }

    #[test]
    fn from_gguf_with_files_uses_explicit_config_path_for_median_filter_width() {
        use boostr::quant::QuantFormat;
        use numr::runtime::cpu::{CpuDevice, CpuRuntime};

        let device = CpuDevice::new();
        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("whisper-v2.gguf");
        write_synthetic_whisper_gguf(&gguf_path, 64, 2, 51865, 16, 16, QuantFormat::Q5_0);

        let cfg_dir = tempfile::tempdir().unwrap();
        let cfg_path = cfg_dir.path().join("custom_config.json");
        std::fs::write(
            &cfg_path,
            r#"{
                "d_model": 64,
                "encoder_layers": 1,
                "encoder_attention_heads": 2,
                "decoder_layers": 1,
                "decoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "decoder_ffn_dim": 64,
                "max_source_positions": 16,
                "max_target_positions": 16,
                "num_mel_bins": 80,
                "vocab_size": 51865,
                "median_filter_width": 11
            }"#,
        )
        .unwrap();

        let bundle = WhisperBundle::<CpuRuntime>::from_gguf_with_files(
            &gguf_path,
            None,
            Some(&cfg_path),
            &device,
        )
        .expect("from_gguf_with_files with explicit config_path");
        assert_eq!(bundle.generation.median_filter_width, 11);
        assert_eq!(bundle.checkpoint_dir, dir.path());
    }
}
