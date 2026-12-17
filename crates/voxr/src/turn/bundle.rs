//! Stateless bundle wrapping Smart Turn v3 loading, feature extraction, and inference.

use std::path::{Path, PathBuf};

use boostr::model::audio::smart_turn::{
    SMART_TURN_SAMPLE_RATE, SmartTurn, SmartTurnConfig, SmartTurnFeatureExtractor,
};
use boostr::quant::traits::{DequantOps, QuantMatmulOps};
use numr::dtype::DType;
use numr::ops::{
    ActivationOps, BinaryOps, ConvOps, MatmulOps, NormalizationOps, ReduceOps, ScalarOps, ShapeOps,
    TensorOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};

use crate::error::{Error, Result};

/// Default probability threshold for classifying a turn as complete.
pub const DEFAULT_TURN_THRESHOLD: f32 = 0.5;

const CANDIDATE_FILENAMES: [&str; 4] = [
    "model.safetensors",
    "smart-turn-v3.2.safetensors",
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

impl<R: Runtime<DType = DType>> SmartTurnBundle<R> {
    /// Wrap an already-loaded [`SmartTurn`] model with default threshold (`0.5`)
    /// and `F32` mel input dtype.
    pub fn new(model: SmartTurn<R>) -> Result<Self> {
        Self::with_mel_dtype(model, DType::F32)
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

    /// Load a Smart Turn v3 checkpoint from a `.safetensors` file or directory.
    ///
    /// Probes `model.safetensors`, `smart-turn-v3.2.safetensors`,
    /// `smart-turn-v3.0.safetensors`, `smart-turn-v3.safetensors`, and then a
    /// unique `*.safetensors` file in that order.
    pub fn from_dir<P: AsRef<Path>>(dir: P, device: &R::Device) -> Result<Self>
    where
        R::Client: DequantOps<R>,
    {
        let path = resolve_checkpoint(dir.as_ref())?;
        Self::from_safetensors(path, device)
    }

    /// Load a Smart Turn v3 checkpoint from a file or directory, casting weights
    /// and mel inputs to `dtype`.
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
        let resampled = crate::resample::resample(samples, sample_rate, SMART_TURN_SAMPLE_RATE)?;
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

fn resolve_checkpoint(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        return Err(Error::ModelError {
            reason: format!(
                "Smart Turn path does not exist: {}; pass a checkpoint directory or .safetensors file",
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
    for entry in entries {
        let entry_path = entry
            .map_err(|e| Error::ModelError {
                reason: format!("reading {}: {e}", path.display()),
            })?
            .path();
        let is_st = entry_path.is_file()
            && entry_path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st {
            safetensors.push(entry_path);
        }
    }
    safetensors.sort();

    match safetensors.as_slice() {
        [single] => Ok(single.clone()),
        [] => Err(Error::ModelError {
            reason: format!(
                "no Smart Turn checkpoint found in {}; expected {}, or a single *.safetensors file",
                path.display(),
                CANDIDATE_FILENAMES.join(", ")
            ),
        }),
        many => {
            let names: Vec<String> = many
                .iter()
                .map(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map_or_else(|| p.display().to_string(), str::to_string)
                })
                .collect();
            Err(Error::ModelError {
                reason: format!(
                    "multiple *.safetensors files found in {} ({}); pass the desired file directly to SmartTurnBundle::from_safetensors",
                    path.display(),
                    names.join(", ")
                ),
            })
        }
    }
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
            .err()
            .expect("missing path must fail");
        assert!(matches!(err, Error::ModelError { .. }), "{err}");

        // Empty directory -> ModelError.
        let empty = tempfile::tempdir().expect("empty tempdir");
        let err = SmartTurnBundle::<CpuRuntime>::from_dir(empty.path(), &device)
            .err()
            .expect("empty dir must fail");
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
            .err()
            .expect("ambiguous safetensors dir must fail");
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
        .err()
        .expect("I32 must be rejected");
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
                .err()
                .expect("invalid threshold must fail");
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
}
