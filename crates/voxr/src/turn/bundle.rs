//! Stateless bundle wrapping Smart Turn v3 loading, feature extraction, and inference.

use std::path::{Path, PathBuf};

use boostr::model::audio::smart_turn::{
    SMART_TURN_SAMPLE_RATE, SmartTurn, SmartTurnConfig, SmartTurnFeatureExtractor,
};
use boostr::quant::QuantFormat;
use boostr::quant::traits::{DequantOps, QuantMatmulOps, QuantizeOps};
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, MatmulOps, NormalizationOps, ReduceOps, ScalarOps, ShapeOps,
    TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};

use crate::error::{Error, Result};

/// Default probability threshold for classifying a turn as complete.
pub const DEFAULT_TURN_THRESHOLD: f32 = 0.5;

const CANDIDATE_FILENAMES: [&str; 5] = [
    "model.safetensors",
    "smart-turn-v3.2.safetensors",
    "smart-turn-v3.1.safetensors",
    "smart-turn-v3.0.safetensors",
    "smart-turn-v3.safetensors",
];

/// Binary turn-completion prediction paired with its raw probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnPrediction {
    /// Predicted turn-completion probability in `[0.0, 1.0]`.
    pub probability: f32,
    /// True when `probability >= threshold`.
    pub complete: bool,
}

/// Stateless Smart Turn v3 inference bundle.
///
/// Owns the model weights, reusable 8-second log-mel feature extractor, decision
/// threshold, and expected mel tensor dtype. Pass a runtime client per call.
pub struct SmartTurnBundle<R: Runtime> {
    model: SmartTurn<R>,
    extractor: SmartTurnFeatureExtractor,
    threshold: f32,
    mel_dtype: DType,
}

impl<R: Runtime<DType = DType>> std::fmt::Debug for SmartTurnBundle<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmartTurnBundle")
            .field("config", self.model.config())
            .field("threshold", &self.threshold)
            .field("mel_dtype", &self.mel_dtype)
            .finish_non_exhaustive()
    }
}

impl<R: Runtime<DType = DType>> SmartTurnBundle<R> {
    /// Wrap an already-loaded [`SmartTurn`] model with default threshold (`0.5`)
    /// and mel input dtype matching `model.dtype()`.
    pub fn new(model: SmartTurn<R>) -> Result<Self> {
        let mel_dtype = model.dtype();
        Self::with_mel_dtype(model, mel_dtype)
    }

    fn with_mel_dtype(model: SmartTurn<R>, mel_dtype: DType) -> Result<Self> {
        let extractor = SmartTurnFeatureExtractor::new()?;
        Ok(Self {
            model,
            extractor,
            threshold: DEFAULT_TURN_THRESHOLD,
            mel_dtype,
        })
    }

    /// Load a Smart Turn v3 `.safetensors` file in its stored weight dtype.
    pub fn from_safetensors<P: AsRef<Path>>(path: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let model = SmartTurn::<R>::from_safetensors(path, device)?;
        Self::new(model)
    }

    /// Load a Smart Turn v3 `.gguf` file.
    pub fn from_gguf<P: AsRef<Path>>(path: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R> + ShapeOps<R>,
    {
        let model = SmartTurn::<R>::from_gguf(path, device)?;
        Self::new(model)
    }

    /// Load a Smart Turn v3 `.safetensors` file and quantize eligible 2D
    /// encoder linear weights to `format`.
    pub fn from_safetensors_quantized<P: AsRef<Path>, C: QuantizeOps<R>>(
        path: P,
        format: QuantFormat,
        device: &R::Device,
        client: &C,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let model = SmartTurn::<R>::from_safetensors_quantized(path, format, device, client)?;
        Self::new(model)
    }

    /// Load a Smart Turn v3 `.safetensors` file and cast weights and mel inputs
    /// to `dtype`.
    ///
    /// Host-decodes `F16`/`BF16` weights to `F32` when `dtype` is `DType::F32`.
    pub fn from_safetensors_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        path: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        validate_compute_dtype::<R>(dtype)?;
        let model = SmartTurn::<R>::from_safetensors_with_dtype(path, device, client, dtype)?;
        Self::with_mel_dtype(model, dtype)
    }

    /// Load a Smart Turn v3 checkpoint from a `.safetensors`/`.gguf` file or directory.
    ///
    /// Probes `model.safetensors`, `smart-turn-v3.2.safetensors`,
    /// `smart-turn-v3.1.safetensors`, `smart-turn-v3.0.safetensors`,
    /// `smart-turn-v3.safetensors`, then a unique `*.safetensors` file, and
    /// finally a unique `*.gguf` file in that order.
    pub fn from_dir<P: AsRef<Path>>(dir: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R> + ShapeOps<R>,
    {
        let path = resolve_checkpoint(dir.as_ref())?;
        if is_extension(&path, "gguf") {
            Self::from_gguf(path, device)
        } else {
            Self::from_safetensors(path, device)
        }
    }

    /// Load a Smart Turn v3 `.safetensors` checkpoint from a file or directory,
    /// casting weights and mel inputs to `dtype`.
    ///
    /// Rejects `.gguf` checkpoints with [`Error::ModelError`]; use
    /// [`Self::from_gguf`] or [`Self::from_dir`] instead.
    pub fn from_dir_with_dtype<P: AsRef<Path>, C: TypeConversionOps<R>>(
        dir: P,
        device: &R::Device,
        client: &C,
        dtype: DType,
    ) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        validate_compute_dtype::<R>(dtype)?;
        let path = resolve_checkpoint(dir.as_ref())?;
        if is_extension(&path, "gguf") {
            return Err(Error::ModelError {
                reason: format!(
                    "SmartTurnBundle::from_dir_with_dtype supports .safetensors checkpoints only, got {}; use SmartTurnBundle::from_gguf or SmartTurnBundle::from_dir",
                    path.display()
                ),
            });
        }
        Self::from_safetensors_with_dtype(path, device, client, dtype)
    }

    /// Set the turn-completion probability threshold in `(0.0, 1.0]`.
    pub fn with_threshold(mut self, threshold: f32) -> Result<Self> {
        if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
            return Err(Error::InvalidArgument {
                arg: "threshold",
                reason: format!("must be finite and in (0, 1], got {threshold}"),
            });
        }
        self.threshold = threshold;
        Ok(self)
    }

    /// Active turn-completion probability threshold.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Model architecture config.
    pub fn config(&self) -> &SmartTurnConfig {
        self.model.config()
    }

    /// Borrow the underlying [`SmartTurn`] model.
    pub fn model(&self) -> &SmartTurn<R> {
        &self.model
    }

    /// Borrow the reusable log-mel feature extractor.
    pub fn extractor(&self) -> &SmartTurnFeatureExtractor {
        &self.extractor
    }

    /// Target tensor dtype used for mel inputs during inference.
    pub fn mel_dtype(&self) -> DType {
        self.mel_dtype
    }

    /// Consume the bundle and return the underlying [`SmartTurn`] model.
    pub fn into_inner(self) -> SmartTurn<R> {
        self.model
    }

    /// Predict turn-completion probability for mono 16 kHz audio.
    pub fn predict_probability<C>(&self, client: &C, samples_16k: &[f32]) -> Result<f32>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let mel = self
            .extractor
            .extract_tensor::<R>(samples_16k, client.device())?;
        let mel = if self.mel_dtype == DType::F32 {
            mel
        } else {
            client.cast(&mel, self.mel_dtype)?
        };
        Ok(self.model.predict_probability(client, &mel)?)
    }

    /// Predict turn-completion probabilities for a batch of mono 16 kHz clips.
    ///
    /// Extracts `[80, 800]` log-mel features for every clip and runs a single
    /// batched [`SmartTurn::forward_mel`] pass. Returns an empty `Vec` when
    /// `clips_16k` is empty.
    pub fn predict_probabilities<C>(&self, client: &C, clips_16k: &[&[f32]]) -> Result<Vec<f32>>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        if clips_16k.is_empty() {
            return Ok(Vec::new());
        }
        let bins = self.model.config().num_mel_bins;
        let mut flat = Vec::new();
        let mut frames: Option<usize> = None;
        for clip in clips_16k {
            let mel = self.extractor.extract(clip)?;
            if bins == 0 || !mel.len().is_multiple_of(bins) {
                return Err(Error::ModelError {
                    reason: format!(
                        "unexpected mel feature count {} for {} bins",
                        mel.len(),
                        bins
                    ),
                });
            }
            let clip_frames = mel.len() / bins;
            match frames {
                None => {
                    frames = Some(clip_frames);
                    flat.reserve(clips_16k.len() * mel.len());
                }
                Some(expected) if clip_frames != expected => {
                    return Err(Error::ModelError {
                        reason: format!(
                            "inconsistent mel frame count {clip_frames}, expected {expected}"
                        ),
                    });
                }
                Some(_) => {}
            }
            flat.extend_from_slice(&mel);
        }
        let Some(frames) = frames else {
            return Ok(Vec::new());
        };
        let mel = numr::tensor::Tensor::<R>::from_slice(
            &flat,
            &[clips_16k.len(), bins, frames],
            client.device(),
        )?;
        let mel = if self.mel_dtype == DType::F32 {
            mel
        } else {
            client.cast(&mel, self.mel_dtype)?
        };
        let probs = self.model.forward_mel(client, &mel)?;
        let probs_f32 = if probs.dtype() == DType::F32 {
            probs
        } else {
            client.cast(&probs, DType::F32)?
        };
        Ok(probs_f32.contiguous()?.try_to_vec::<f32>()?)
    }

    /// Predict turn completion and probability for mono 16 kHz audio.
    pub fn predict<C>(&self, client: &C, samples_16k: &[f32]) -> Result<TurnPrediction>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let probability = self.predict_probability(client, samples_16k)?;
        Ok(TurnPrediction {
            probability,
            complete: probability >= self.threshold,
        })
    }

    /// Predict turn-completion probability for mono audio at `sample_rate` Hz.
    ///
    /// Resamples to 16 kHz when `sample_rate != 16_000`. Rejects `0` Hz.
    pub fn predict_probability_with_rate<C>(
        &self,
        client: &C,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<f32>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample rate must be non-zero".to_string(),
            });
        }
        if sample_rate == SMART_TURN_SAMPLE_RATE {
            return self.predict_probability(client, samples);
        }
        let max_in_samples = ((8.0 * sample_rate as f64).ceil() as usize).saturating_add(2048);
        let tail = if samples.len() > max_in_samples {
            &samples[samples.len() - max_in_samples..]
        } else {
            samples
        };
        let resampled = crate::resample::resample(tail, sample_rate, SMART_TURN_SAMPLE_RATE)?;
        self.predict_probability(client, &resampled)
    }

    /// Predict turn completion and probability for mono audio at `sample_rate` Hz.
    pub fn predict_with_rate<C>(
        &self,
        client: &C,
        samples: &[f32],
        sample_rate: u32,
    ) -> Result<TurnPrediction>
    where
        C: RuntimeClient<R>
            + TensorOps<R>
            + ScalarOps<R>
            + MatmulOps<R>
            + BinaryOps<R>
            + ActivationOps<R>
            + NormalizationOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + ShapeOps<R>
            + TypeConversionOps<R>
            + QuantMatmulOps<R>
            + UnaryOps<R>,
        R::Client: TensorOps<R>
            + ScalarOps<R>
            + ConvOps<R>
            + ReduceOps<R>
            + BinaryOps<R>
            + DequantOps<R>
            + MatmulOps<R>,
    {
        let probability = self.predict_probability_with_rate(client, samples, sample_rate)?;
        Ok(TurnPrediction {
            probability,
            complete: probability >= self.threshold,
        })
    }
}

fn validate_compute_dtype<R: Runtime<DType = DType>>(dtype: DType) -> Result<()> {
    if !dtype.is_float() || !R::computes_float_dtype(dtype) {
        return Err(Error::InvalidArgument {
            arg: "dtype",
            reason: format!(
                "dtype {dtype:?} is not supported for floating-point compute on runtime {}; use DType::F32",
                R::name()
            ),
        });
    }
    Ok(())
}

fn is_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn resolve_checkpoint(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        return Err(Error::ModelError {
            reason: format!(
                "Smart Turn path does not exist: {}; pass a checkpoint directory, .safetensors file, or .gguf file",
                path.display()
            ),
        });
    }

    for name in CANDIDATE_FILENAMES {
        let candidate = path.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    let entries = std::fs::read_dir(path).map_err(|e| Error::ModelError {
        reason: format!("reading {}: {e}", path.display()),
    })?;
    let mut safetensors = Vec::new();
    let mut ggufs = Vec::new();
    for entry in entries {
        let entry_path = entry
            .map_err(|e| Error::ModelError {
                reason: format!("reading {}: {e}", path.display()),
            })?
            .path();
        if !entry_path.is_file() {
            continue;
        }
        if is_extension(&entry_path, "safetensors") {
            safetensors.push(entry_path);
        } else if is_extension(&entry_path, "gguf") {
            ggufs.push(entry_path);
        }
    }
    safetensors.sort();
    ggufs.sort();

    match safetensors.as_slice() {
        [single] => return Ok(single.clone()),
        [] => {}
        many => {
            return Err(Error::ModelError {
                reason: format!(
                    "multiple *.safetensors files found in {} ({}); pass the desired file directly to SmartTurnBundle::from_safetensors",
                    path.display(),
                    join_file_names(many)
                ),
            });
        }
    }

    match ggufs.as_slice() {
        [single] => Ok(single.clone()),
        [] => Err(Error::ModelError {
            reason: format!(
                "no Smart Turn checkpoint found in {}; expected {}, a single *.safetensors file, or a single *.gguf file",
                path.display(),
                CANDIDATE_FILENAMES.join(", ")
            ),
        }),
        many => Err(Error::ModelError {
            reason: format!(
                "multiple *.gguf files found in {} ({}); pass the desired file directly to SmartTurnBundle::from_gguf",
                path.display(),
                join_file_names(many)
            ),
        }),
    }
}

fn join_file_names(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map_or_else(|| p.display().to_string(), str::to_string)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use std::io::{BufWriter, Write};

    use boostr::model::audio::smart_turn::SMART_TURN_WINDOW_SAMPLES;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    use super::*;

    #[derive(Clone, Copy)]
    enum SaveDtype {
        F32,
        F16,
        BF16,
    }

    fn det_f32(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_add(seed).wrapping_mul(2_654_435_761);
                ((x >> 8) as f32 / u32::MAX as f32 - 0.5) * 0.2
            })
            .collect()
    }

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        if v.is_nan() {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb);
        (rounded >> 16) as u16
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x7f_ffff;
        if exp == 255 {
            return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let full_mant = (mant | 0x80_0000) >> (1 - new_exp);
            let round_bit = (full_mant >> 12) & 1;
            let sticky = (full_mant & 0x0fff) != 0;
            let rounded = (full_mant >> 13)
                + u32::from(round_bit != 0 && (sticky || ((full_mant >> 13) & 1) != 0));
            return sign | (rounded as u16);
        }
        let half_mant = mant >> 13;
        let round_bit = (mant >> 12) & 1;
        let sticky = (mant & 0x0fff) != 0;
        let rounded = half_mant + u32::from(round_bit != 0 && (sticky || (half_mant & 1) != 0));
        sign | (((new_exp as u16) << 10) + rounded as u16)
    }

    fn write_synthetic_smart_turn_safetensors(path: &Path, dtype: SaveDtype) {
        let cfg = SmartTurnConfig::v3_default();
        let mut seed = 1u32;
        let mut entries: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

        let mut push = |name: String, shape: &[usize], val_override: Option<f32>| {
            let n: usize = shape.iter().product();
            let vals = match val_override {
                Some(v) => vec![v; n],
                None => {
                    seed = seed.wrapping_add(17);
                    det_f32(n, seed)
                }
            };
            let mut raw = Vec::with_capacity(match dtype {
                SaveDtype::F32 => n * 4,
                SaveDtype::F16 | SaveDtype::BF16 => n * 2,
            });
            for v in vals {
                match dtype {
                    SaveDtype::F32 => raw.extend_from_slice(&v.to_le_bytes()),
                    SaveDtype::F16 => raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes()),
                    SaveDtype::BF16 => raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
                }
            }
            entries.push((name, shape.to_vec(), raw));
        };

        let ek = |suffix: &str| format!("whisper.encoder.{suffix}");
        push(
            ek("conv1.weight"),
            &[cfg.d_model, cfg.num_mel_bins, 3],
            None,
        );
        push(ek("conv1.bias"), &[cfg.d_model], None);
        push(ek("conv2.weight"), &[cfg.d_model, cfg.d_model, 3], None);
        push(ek("conv2.bias"), &[cfg.d_model], None);
        push(
            ek("embed_positions.weight"),
            &[cfg.max_source_positions, cfg.d_model],
            None,
        );
        for i in 0..cfg.num_layers {
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                push(
                    ek(&format!("layers.{i}.self_attn.{proj}.weight")),
                    &[cfg.d_model, cfg.d_model],
                    None,
                );
                push(
                    ek(&format!("layers.{i}.self_attn.{proj}.bias")),
                    &[cfg.d_model],
                    None,
                );
            }
            push(
                ek(&format!("layers.{i}.self_attn_layer_norm.weight")),
                &[cfg.d_model],
                Some(1.0),
            );
            push(
                ek(&format!("layers.{i}.self_attn_layer_norm.bias")),
                &[cfg.d_model],
                Some(0.0),
            );
            push(
                ek(&format!("layers.{i}.fc1.weight")),
                &[cfg.ffn_dim, cfg.d_model],
                None,
            );
            push(ek(&format!("layers.{i}.fc1.bias")), &[cfg.ffn_dim], None);
            push(
                ek(&format!("layers.{i}.fc2.weight")),
                &[cfg.d_model, cfg.ffn_dim],
                None,
            );
            push(ek(&format!("layers.{i}.fc2.bias")), &[cfg.d_model], None);
            push(
                ek(&format!("layers.{i}.final_layer_norm.weight")),
                &[cfg.d_model],
                Some(1.0),
            );
            push(
                ek(&format!("layers.{i}.final_layer_norm.bias")),
                &[cfg.d_model],
                Some(0.0),
            );
        }
        push(ek("layer_norm.weight"), &[cfg.d_model], Some(1.0));
        push(ek("layer_norm.bias"), &[cfg.d_model], Some(0.0));

        push(
            "pool_attention.0.weight".to_string(),
            &[cfg.pool_hidden_dim, cfg.d_model],
            None,
        );
        push(
            "pool_attention.0.bias".to_string(),
            &[cfg.pool_hidden_dim],
            None,
        );
        push(
            "pool_attention.2.weight".to_string(),
            &[1, cfg.pool_hidden_dim],
            None,
        );
        push("pool_attention.2.bias".to_string(), &[1], None);

        push(
            "classifier.0.weight".to_string(),
            &[cfg.classifier_hidden_1, cfg.d_model],
            None,
        );
        push(
            "classifier.0.bias".to_string(),
            &[cfg.classifier_hidden_1],
            None,
        );
        push(
            "classifier.1.weight".to_string(),
            &[cfg.classifier_hidden_1],
            Some(1.0),
        );
        push(
            "classifier.1.bias".to_string(),
            &[cfg.classifier_hidden_1],
            Some(0.0),
        );
        push(
            "classifier.4.weight".to_string(),
            &[cfg.classifier_hidden_2, cfg.classifier_hidden_1],
            None,
        );
        push(
            "classifier.4.bias".to_string(),
            &[cfg.classifier_hidden_2],
            None,
        );
        push(
            "classifier.6.weight".to_string(),
            &[1, cfg.classifier_hidden_2],
            None,
        );
        push("classifier.6.bias".to_string(), &[1], None);

        entries.sort_by(|a, b| a.0.cmp(&b.0));

        let dtype_tag = match dtype {
            SaveDtype::F32 => "F32",
            SaveDtype::F16 => "F16",
            SaveDtype::BF16 => "BF16",
        };
        let mut offset = 0usize;
        let mut header_map = serde_json::Map::new();
        for (name, shape, raw) in &entries {
            let end = offset + raw.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype_tag,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();

        let file = std::fs::File::create(path).expect("create safetensors");
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .expect("write header len");
        writer.write_all(&header_bytes).expect("write header");
        for (_, _, raw) in &entries {
            writer.write_all(raw).expect("write payload");
        }
        writer.flush().expect("flush safetensors");
    }

    #[test]
    fn from_dir_resolves_file_candidates_fallback_and_errors() {
        let device = CpuDevice::new();
        let dir = tempfile::tempdir().expect("tempdir");

        // Missing path -> ModelError.
        let missing = dir.path().join("does-not-exist");
        let err = SmartTurnBundle::<CpuRuntime>::from_dir(&missing, &device)
            .expect_err("missing path must fail");
        assert!(matches!(err, Error::ModelError { .. }), "{err}");

        // Empty directory -> ModelError.
        let empty = tempfile::tempdir().expect("empty tempdir");
        let err = SmartTurnBundle::<CpuRuntime>::from_dir(empty.path(), &device)
            .expect_err("empty dir must fail");
        assert!(matches!(err, Error::ModelError { .. }), "{err}");

        // Single custom *.safetensors fallback + direct file path.
        let custom_path = dir.path().join("custom-turn.safetensors");
        write_synthetic_smart_turn_safetensors(&custom_path, SaveDtype::F32);

        let by_file = SmartTurnBundle::<CpuRuntime>::from_dir(&custom_path, &device)
            .expect("load direct file via from_dir");
        assert_eq!(by_file.threshold(), DEFAULT_TURN_THRESHOLD);
        assert_eq!(by_file.mel_dtype(), DType::F32);
        assert_eq!(by_file.config(), &SmartTurnConfig::v3_default());

        let by_fallback = SmartTurnBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .expect("load single safetensors fallback");
        assert_eq!(by_fallback.mel_dtype(), DType::F32);

        // Multiple non-candidate *.safetensors files -> ModelError.
        let other_path = dir.path().join("extra.safetensors");
        std::fs::copy(&custom_path, &other_path).expect("copy safetensors");
        let err = SmartTurnBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .expect_err("ambiguous safetensors dir must fail");
        assert!(matches!(err, Error::ModelError { .. }), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("custom-turn.safetensors"), "{msg}");
        assert!(msg.contains("extra.safetensors"), "{msg}");

        // Candidate filename takes priority even when extra *.safetensors files exist.
        let candidate_path = dir.path().join("smart-turn-v3.2.safetensors");
        std::fs::rename(&other_path, &candidate_path).expect("rename to candidate");
        let by_candidate = SmartTurnBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .expect("candidate filename takes priority");
        assert_eq!(by_candidate.config(), &SmartTurnConfig::v3_default());

        // Single *.gguf fallback resolves to the .gguf file.
        let gguf_dir = tempfile::tempdir().expect("gguf tempdir");
        let gguf_a = gguf_dir.path().join("alpha.gguf");
        std::fs::write(&gguf_a, b"not-a-gguf").expect("write dummy gguf");
        assert_eq!(
            resolve_checkpoint(gguf_dir.path()).expect("resolve single gguf"),
            gguf_a
        );

        // from_dir_with_dtype rejects .gguf file and single-.gguf directory.
        let client = CpuRuntime::default_client(&device);
        for gguf_target in [gguf_a.as_path(), gguf_dir.path()] {
            let err = SmartTurnBundle::<CpuRuntime>::from_dir_with_dtype(
                gguf_target,
                &device,
                &client,
                DType::F32,
            )
            .expect_err("from_dir_with_dtype must reject gguf");
            assert!(matches!(err, Error::ModelError { .. }), "{err}");
            assert!(err.to_string().contains(".safetensors"), "{err}");
        }

        // Multiple *.gguf files -> ModelError listing both filenames.
        let gguf_b = gguf_dir.path().join("beta.gguf");
        std::fs::write(&gguf_b, b"not-a-gguf").expect("write second dummy gguf");
        let err = SmartTurnBundle::<CpuRuntime>::from_dir(gguf_dir.path(), &device)
            .expect_err("ambiguous gguf dir must fail");
        assert!(matches!(err, Error::ModelError { .. }), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("alpha.gguf"), "{msg}");
        assert!(msg.contains("beta.gguf"), "{msg}");

        // *.safetensors takes precedence over *.gguf in the same directory.
        let mixed_dir = tempfile::tempdir().expect("mixed tempdir");
        write_synthetic_smart_turn_safetensors(
            &mixed_dir.path().join("custom-turn.safetensors"),
            SaveDtype::F32,
        );
        std::fs::write(mixed_dir.path().join("fallback.gguf"), b"not-a-gguf")
            .expect("write dummy gguf");
        let by_precedence = SmartTurnBundle::<CpuRuntime>::from_dir(mixed_dir.path(), &device)
            .expect("safetensors must take precedence over gguf");
        assert_eq!(by_precedence.mel_dtype(), DType::F32);
    }

    #[test]
    fn from_dir_with_dtype_supports_f32_host_decodes_half_and_rejects_invalid_dtype() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);

        // Unsupported dtype rejected upfront even on missing path.
        let err = SmartTurnBundle::<CpuRuntime>::from_dir_with_dtype(
            Path::new("/nonexistent-smart-turn-dir"),
            &device,
            &client,
            DType::I32,
        )
        .expect_err("I32 must be rejected");
        assert!(
            matches!(err, Error::InvalidArgument { arg: "dtype", .. }),
            "{err}"
        );

        let clip: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.025).sin() * 0.3)
            .collect();

        let dir_f32 = tempfile::tempdir().expect("dir_f32");
        write_synthetic_smart_turn_safetensors(
            &dir_f32.path().join("model.safetensors"),
            SaveDtype::F32,
        );
        let bundle_f32 = SmartTurnBundle::<CpuRuntime>::from_dir_with_dtype(
            dir_f32.path(),
            &device,
            &client,
            DType::F32,
        )
        .expect("load f32");
        assert_eq!(bundle_f32.mel_dtype(), DType::F32);
        let prob_f32 = bundle_f32
            .predict_probability(&client, &clip)
            .expect("predict f32");
        assert!((0.0..=1.0).contains(&prob_f32));

        for save_dtype in [SaveDtype::F16, SaveDtype::BF16] {
            let dir_half = tempfile::tempdir().expect("dir_half");
            write_synthetic_smart_turn_safetensors(
                &dir_half.path().join("model.safetensors"),
                save_dtype,
            );
            let bundle = SmartTurnBundle::<CpuRuntime>::from_dir_with_dtype(
                dir_half.path(),
                &device,
                &client,
                DType::F32,
            )
            .expect("host decode half to f32");
            assert_eq!(bundle.mel_dtype(), DType::F32);
            let prob = bundle
                .predict_probability(&client, &clip)
                .expect("predict from host-decoded half");
            assert!((0.0..=1.0).contains(&prob));
            assert!(
                (prob - prob_f32).abs() < 0.05,
                "half-precision probability {prob} drifted too far from f32 {prob_f32}"
            );
        }
    }

    #[test]
    fn with_threshold_validates_bounds_and_predict_outputs() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("model.safetensors");
        write_synthetic_smart_turn_safetensors(&ckpt, SaveDtype::F32);

        let base = SmartTurnBundle::<CpuRuntime>::from_safetensors(&ckpt, &device).expect("load");
        let prob = base
            .predict_probability(&client, &[0.1; 16_000])
            .expect("predict");

        let custom = base.with_threshold(0.8).expect("valid threshold 0.8");
        assert_eq!(custom.threshold(), 0.8);
        let pred = custom
            .predict(&client, &[0.1; 16_000])
            .expect("predict with 0.8");
        assert_eq!(pred.probability, prob);
        assert_eq!(pred.complete, prob >= 0.8);

        let boundary = custom.with_threshold(1.0).expect("valid threshold 1.0");
        assert_eq!(boundary.threshold(), 1.0);
        let _ = boundary.into_inner();

        for bad in [0.0, -0.25, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let b = SmartTurnBundle::<CpuRuntime>::from_safetensors(&ckpt, &device).expect("load");
            let err = b
                .with_threshold(bad)
                .expect_err("invalid threshold must fail");
            assert!(
                matches!(
                    err,
                    Error::InvalidArgument {
                        arg: "threshold",
                        ..
                    }
                ),
                "threshold {bad}: {err}"
            );
        }
    }

    #[test]
    fn predict_and_predict_with_rate_handle_lengths_and_resampling() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("model.safetensors");
        write_synthetic_smart_turn_safetensors(&ckpt, SaveDtype::F32);

        let bundle = SmartTurnBundle::<CpuRuntime>::from_safetensors(&ckpt, &device).expect("load");
        let silence = vec![0.0f32; 16_000];
        let short: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        let long: Vec<f32> = (0..SMART_TURN_WINDOW_SAMPLES + 32_000)
            .map(|i| (i as f32 * 220.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.4)
            .collect();

        for clip in [&[][..], &silence[..], &short[..], &long[..]] {
            let p1 = bundle
                .predict_probability(&client, clip)
                .expect("predict_probability");
            let p2 = bundle.predict(&client, clip).expect("predict");
            assert!(p1.is_finite() && (0.0..=1.0).contains(&p1), "prob={p1}");
            assert_eq!(p1, p2.probability, "prediction must be deterministic");
            assert_eq!(p2.complete, p1 >= bundle.threshold());
        }

        // Zero sample rate rejected.
        let err = bundle
            .predict_with_rate(&client, &short, 0)
            .expect_err("0 Hz must fail");
        assert!(
            matches!(
                err,
                Error::InvalidArgument {
                    arg: "sample_rate",
                    ..
                }
            ),
            "{err}"
        );

        // 16_000 Hz matches predict directly.
        let at_16k = bundle
            .predict_with_rate(&client, &short, 16_000)
            .expect("16 kHz");
        let direct = bundle.predict(&client, &short).expect("direct");
        assert_eq!(at_16k, direct);

        // 48_000 Hz resamples cleanly and yields a valid bounded prediction.
        let audio_48k: Vec<f32> = (0..48_000)
            .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 48_000.0).sin() * 0.25)
            .collect();
        let at_48k = bundle
            .predict_with_rate(&client, &audio_48k, 48_000)
            .expect("48 kHz");
        assert!(
            at_48k.probability.is_finite() && (0.0..=1.0).contains(&at_48k.probability),
            "48k prob={}",
            at_48k.probability
        );
        assert_eq!(at_48k.complete, at_48k.probability >= bundle.threshold());
    }

    #[test]
    fn smart_turn_bundle_is_send_and_sync_and_debug() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SmartTurnBundle<CpuRuntime>>();

        let device = CpuDevice::new();
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("smart-turn-v3.1.safetensors");
        write_synthetic_smart_turn_safetensors(&ckpt, SaveDtype::F32);
        let bundle = SmartTurnBundle::<CpuRuntime>::from_dir(dir.path(), &device)
            .expect("load smart-turn-v3.1 candidate");
        let dbg = format!("{bundle:?}");
        assert!(dbg.contains("SmartTurnBundle"), "{dbg}");
    }

    #[test]
    fn predict_probabilities_batches_and_handles_empty() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("model.safetensors");
        write_synthetic_smart_turn_safetensors(&ckpt, SaveDtype::F32);

        let bundle = SmartTurnBundle::<CpuRuntime>::from_safetensors(&ckpt, &device).expect("load");
        assert!(
            bundle
                .predict_probabilities(&client, &[])
                .expect("empty batch")
                .is_empty()
        );

        let silence = vec![0.0f32; 16_000];
        let short: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        let long: Vec<f32> = (0..SMART_TURN_WINDOW_SAMPLES + 16_000)
            .map(|i| (i as f32 * 220.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.4)
            .collect();

        let clips = [&silence[..], &short[..], &long[..]];
        let batch_probs = bundle
            .predict_probabilities(&client, &clips)
            .expect("batched predict");
        assert_eq!(batch_probs.len(), clips.len());
        for (&clip, &p_batch) in clips.iter().zip(batch_probs.iter()) {
            assert!(
                p_batch.is_finite() && (0.0..=1.0).contains(&p_batch),
                "batch prob out of range: {p_batch}"
            );
            let p_single = bundle
                .predict_probability(&client, clip)
                .expect("single predict");
            assert!(
                (p_batch - p_single).abs() < 1e-4,
                "batch {p_batch} drifted from single {p_single}"
            );
        }
    }

    #[test]
    fn predict_probability_with_rate_slices_long_buffers_to_trailing_window() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let dir = tempfile::tempdir().expect("tempdir");
        let ckpt = dir.path().join("model.safetensors");
        write_synthetic_smart_turn_safetensors(&ckpt, SaveDtype::F32);

        let bundle = SmartTurnBundle::<CpuRuntime>::from_safetensors(&ckpt, &device).expect("load");
        let rate = 48_000u32;
        // 18 seconds at 48 kHz (> 16 s): distinct prefix followed by trailing 10 s tone.
        let total = (rate as usize) * 18;
        let prefix = (rate as usize) * 8;
        let mut long_48k = Vec::with_capacity(total);
        for i in 0..prefix {
            long_48k
                .push((i as f32 * 110.0 * 2.0 * std::f32::consts::PI / rate as f32).sin() * 0.4);
        }
        for i in prefix..total {
            long_48k
                .push((i as f32 * 440.0 * 2.0 * std::f32::consts::PI / rate as f32).sin() * 0.25);
        }

        let p_full = bundle
            .predict_probability_with_rate(&client, &long_48k, rate)
            .expect("long 48k predict");
        assert!(
            p_full.is_finite() && (0.0..=1.0).contains(&p_full),
            "{p_full}"
        );

        let max_in = ((8.0 * rate as f64).ceil() as usize).saturating_add(2048);
        let p_tail = bundle
            .predict_probability_with_rate(&client, &long_48k[total - max_in..], rate)
            .expect("tail 48k predict");
        assert_eq!(p_full, p_tail);
    }
}
