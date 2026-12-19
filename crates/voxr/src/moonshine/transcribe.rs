//! Single-shot and streaming Moonshine v2 transcription.

use boostr::model::audio::moonshine::{EncoderCache, FrontendCache, MoonshineClient};
use numr::dtype::DType;
use numr::ops::{ShapeOps, TypeConversionOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::Result;
use crate::moonshine::bundle::MoonshineBundle;

impl<R: Runtime<DType = DType>> MoonshineBundle<R> {
    /// Run single-shot transcription on 16 kHz mono PCM samples.
    pub fn transcribe<C: MoonshineClient<R>>(
        &self,
        client: &C,
        pcm_16k: &[f32],
        max_tokens: usize,
    ) -> Result<String> {
        if max_tokens == 0 || pcm_16k.is_empty() {
            return Ok(String::new());
        }
        if pcm_16k.len() < self.config().frame_len()? {
            return Ok(String::new());
        }
        let audio = audio_tensor(client, pcm_16k, self.dtype(), &self.device)?;
        let encoder_out = self.model.encode_audio(client, &audio)?;
        let tokens = self.model.greedy_decode(client, &encoder_out, max_tokens)?;
        self.decode_tokens(&tokens)
    }

    /// Create a streaming session bound to this bundle.
    pub fn stream(&self) -> Result<MoonshineStream<'_, R>> {
        MoonshineStream::new(self)
    }
}

/// Incremental streaming transcription state for one utterance.
pub struct MoonshineStream<'a, R: Runtime<DType = DType>> {
    bundle: &'a MoonshineBundle<R>,
    frontend_cache: FrontendCache<R>,
    encoder_cache: EncoderCache<R>,
    encoder_frames: Vec<Tensor<R>>,
}

impl<'a, R: Runtime<DType = DType>> MoonshineStream<'a, R> {
    /// Allocate fresh frontend and encoder streaming caches for batch size 1.
    pub fn new(bundle: &'a MoonshineBundle<R>) -> Result<Self> {
        let encoder = bundle.model.encoder();
        let frontend_cache = encoder.embedder().new_cache(1)?;
        let encoder_cache = encoder.new_cache(1);
        Ok(Self {
            bundle,
            frontend_cache,
            encoder_cache,
            encoder_frames: Vec::new(),
        })
    }

    /// Push a chunk of 16 kHz mono PCM samples through the frontend and encoder.
    ///
    /// Returns the number of newly emitted encoder frames (`0` while buffering
    /// partial frames or sliding-window lookahead context).
    pub fn push_samples<C: MoonshineClient<R>>(
        &mut self,
        client: &C,
        pcm_16k: &[f32],
    ) -> Result<usize> {
        if pcm_16k.is_empty() {
            return Ok(0);
        }
        let audio = audio_tensor(client, pcm_16k, self.bundle.dtype(), &self.bundle.device)?;
        let encoder = self.bundle.model.encoder();
        let Some(features) =
            encoder
                .embedder()
                .push_audio(client, &audio, &mut self.frontend_cache)?
        else {
            return Ok(0);
        };
        let Some(enc_out) = encoder.push_features(client, &features, &mut self.encoder_cache)?
        else {
            return Ok(0);
        };
        let emitted = enc_out.shape()[1];
        self.encoder_frames.push(enc_out);
        Ok(emitted)
    }

    /// Total number of completed encoder frames accumulated so far.
    pub fn accumulated_frames(&self) -> usize {
        self.encoder_frames.iter().map(|t| t.shape()[1]).sum()
    }

    /// Decode accumulated encoder frames without flushing lookahead state.
    ///
    /// Returns `Ok(None)` when no encoder frames have been emitted yet.
    pub fn decode_partial<C: MoonshineClient<R>>(
        &self,
        client: &C,
        max_tokens: usize,
    ) -> Result<Option<String>> {
        if self.encoder_frames.is_empty() {
            return Ok(None);
        }
        if max_tokens == 0 {
            return Ok(Some(String::new()));
        }
        let encoder_out = cat_frames(client, &self.encoder_frames)?;
        let tokens = self
            .bundle
            .model
            .greedy_decode(client, &encoder_out, max_tokens)?;
        let text = self.bundle.decode_tokens(&tokens)?;
        Ok(Some(text))
    }

    /// Flush remaining encoder lookahead frames and decode the final transcript.
    ///
    /// Trailing partial frontend samples (`< frame_len`) are discarded, matching
    /// batch `forward` truncation.
    pub fn finalize<C: MoonshineClient<R>>(
        mut self,
        client: &C,
        max_tokens: usize,
    ) -> Result<String> {
        let encoder = self.bundle.model.encoder();
        if let Some(tail) = encoder.flush(client, &mut self.encoder_cache)? {
            self.encoder_frames.push(tail);
        }
        if self.encoder_frames.is_empty() || max_tokens == 0 {
            return Ok(String::new());
        }
        let encoder_out = cat_frames(client, &self.encoder_frames)?;
        let tokens = self
            .bundle
            .model
            .greedy_decode(client, &encoder_out, max_tokens)?;
        self.bundle.decode_tokens(&tokens)
    }

    /// Flush remaining encoder frames and return the concatenated encoder output.
    ///
    /// Returns `Ok(None)` when no frames were produced across the utterance.
    #[cfg(test)]
    fn finalize_encoder<C: MoonshineClient<R>>(mut self, client: &C) -> Result<Option<Tensor<R>>> {
        let encoder = self.bundle.model.encoder();
        if let Some(tail) = encoder.flush(client, &mut self.encoder_cache)? {
            self.encoder_frames.push(tail);
        }
        if self.encoder_frames.is_empty() {
            return Ok(None);
        }
        Ok(Some(cat_frames(client, &self.encoder_frames)?))
    }
}

fn audio_tensor<R, C>(
    client: &C,
    pcm_16k: &[f32],
    target_dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + TypeConversionOps<R>,
{
    let audio_f32 = Tensor::<R>::from_slice(pcm_16k, &[1, pcm_16k.len()], device)?;
    if target_dtype == DType::F32 {
        Ok(audio_f32)
    } else {
        Ok(client.cast(&audio_f32, target_dtype)?)
    }
}

fn cat_frames<R, C>(client: &C, frames: &[Tensor<R>]) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R> + ShapeOps<R>,
{
    if frames.len() == 1 {
        return Ok(frames[0].clone());
    }
    let refs: Vec<&Tensor<R>> = frames.iter().collect();
    Ok(client.cat(&refs, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use boostr::model::audio::moonshine::{
        BiasFreeLayerNorm, MoonshineConfig, MoonshineDecoder, MoonshineDecoderLayer,
        MoonshineDecoderLayerWeights, MoonshineEncoder, MoonshineEncoderConfig, MoonshineFrontend,
        MoonshineFrontendWeights, MoonshineModel, MoonshineRopeParameters, UnitOffsetLayerNorm,
        encoder::{DEFAULT_LAYERNORM_EPS, MoonshineEncoderLayer, MoonshineEncoderLayerWeights},
        frontend::CONV_KERNEL_SIZE,
    };
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use splintr::from_json_bytes;

    const MINI_TOKENIZER_JSON: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": null,
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "BPE",
        "dropout": null,
        "unk_token": "<pad>",
        "continuing_subword_prefix": null,
        "end_of_word_suffix": null,
        "fuse_unk": false,
        "byte_fallback": false,
        "vocab": {"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7},
        "merges": []
      }
    }"#;

    fn tiny_config(hidden_size: usize, vocab_size: usize) -> MoonshineConfig {
        MoonshineConfig {
            attention_bias: false,
            attention_dropout: 0.0,
            bos_token_id: 1,
            decoder_start_token_id: 1,
            eos_token_id: 2,
            pad_token_id: 0,
            encoder_hidden_size: hidden_size,
            ffn_mult: 2.0,
            head_dim: hidden_size,
            hidden_act: "silu".to_string(),
            hidden_size,
            intermediate_size: hidden_size * 2,
            is_encoder_decoder: true,
            max_position_embeddings: 64,
            model_type: "moonshine_streaming".to_string(),
            num_attention_heads: 1,
            num_hidden_layers: 2,
            num_key_value_heads: 1,
            pad_head_dim_to_multiple_of: None,
            rope_parameters: MoonshineRopeParameters {
                partial_rotary_factor: 0.5,
                rope_theta: 10000.0,
                rope_type: "default".to_string(),
            },
            tie_word_embeddings: true,
            use_cache: true,
            vocab_size,
            encoder_config: MoonshineEncoderConfig {
                attention_bias: false,
                attention_dropout: 0.0,
                frame_ms: 5.0,
                head_dim: hidden_size,
                hidden_act: "gelu".to_string(),
                hidden_size,
                intermediate_size: hidden_size * 2,
                max_position_embeddings: 64,
                model_type: "moonshine_streaming_encoder".to_string(),
                num_attention_heads: 1,
                num_hidden_layers: 2,
                num_key_value_heads: 1,
                sample_rate: 16000,
                sliding_windows: vec![[4, 2], [4, 0]],
            },
        }
    }

    fn build_ramp_tensor(
        shape: &[usize],
        scale: f32,
        dtype: DType,
        device: &CpuDevice,
    ) -> Tensor<CpuRuntime> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * scale).collect();
        let t = Tensor::<CpuRuntime>::from_slice(&vals, shape, device).unwrap();
        if dtype == DType::F32 {
            t
        } else {
            let client = CpuRuntime::default_client(device);
            client.cast(&t, dtype).unwrap()
        }
    }

    fn build_bundle(
        dtype: DType,
    ) -> (MoonshineBundle<CpuRuntime>, <CpuRuntime as Runtime>::Client) {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let cfg = tiny_config(4, 8);
        let h = cfg.hidden_size;
        let mid = h * 2;
        let inter = cfg.intermediate_size;
        let frame_len = cfg.frame_len().unwrap();

        let frontend = MoonshineFrontend::new(
            MoonshineFrontendWeights {
                log_k: build_ramp_tensor(&[1], 0.05, dtype, &device),
                linear_weight: build_ramp_tensor(&[h, frame_len], 0.01, dtype, &device),
                conv1_weight: build_ramp_tensor(&[mid, h, CONV_KERNEL_SIZE], 0.02, dtype, &device),
                conv1_bias: build_ramp_tensor(&[mid], 0.01, dtype, &device),
                conv2_weight: build_ramp_tensor(&[h, mid, CONV_KERNEL_SIZE], 0.02, dtype, &device),
                conv2_bias: build_ramp_tensor(&[h], 0.01, dtype, &device),
            },
            frame_len,
            h,
        )
        .unwrap();

        let mut enc_layers = Vec::new();
        for window in &cfg.encoder_config.sliding_windows {
            enc_layers.push(
                MoonshineEncoderLayer::new(
                    MoonshineEncoderLayerWeights {
                        input_layernorm_gamma: build_ramp_tensor(&[h], 0.01, dtype, &device),
                        q_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        q_proj_bias: None,
                        k_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        k_proj_bias: None,
                        v_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        v_proj_bias: None,
                        o_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        o_proj_bias: None,
                        post_attention_layernorm_gamma: build_ramp_tensor(
                            &[h],
                            0.01,
                            dtype,
                            &device,
                        ),
                        fc1_weight: build_ramp_tensor(&[inter, h], 0.02, dtype, &device),
                        fc1_bias: build_ramp_tensor(&[inter], 0.01, dtype, &device),
                        fc2_weight: build_ramp_tensor(&[h, inter], 0.02, dtype, &device),
                        fc2_bias: build_ramp_tensor(&[h], 0.01, dtype, &device),
                    },
                    &cfg.encoder_config,
                    *window,
                )
                .unwrap(),
            );
        }
        let encoder = MoonshineEncoder::new(
            frontend,
            enc_layers,
            UnitOffsetLayerNorm::new(
                build_ramp_tensor(&[h], 0.01, dtype, &device),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
        )
        .unwrap();

        let dec_cfg = cfg.decoder_config();
        let mut dec_layers = Vec::new();
        for _ in 0..cfg.num_hidden_layers {
            dec_layers.push(
                MoonshineDecoderLayer::new(
                    MoonshineDecoderLayerWeights {
                        input_layernorm_weight: Tensor::ones(&[h], dtype, &device).unwrap(),
                        self_q_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        self_q_proj_bias: None,
                        self_k_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        self_k_proj_bias: None,
                        self_v_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        self_v_proj_bias: None,
                        self_o_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        post_attention_layernorm_weight: Tensor::ones(&[h], dtype, &device)
                            .unwrap(),
                        enc_q_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        enc_q_proj_bias: None,
                        enc_k_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        enc_k_proj_bias: None,
                        enc_v_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        enc_v_proj_bias: None,
                        enc_o_proj_weight: build_ramp_tensor(&[h, h], 0.03, dtype, &device),
                        final_layernorm_weight: Tensor::ones(&[h], dtype, &device).unwrap(),
                        fc1_weight: build_ramp_tensor(&[2 * inter, h], 0.02, dtype, &device),
                        fc1_bias: build_ramp_tensor(&[2 * inter], 0.01, dtype, &device),
                        fc2_weight: build_ramp_tensor(&[h, inter], 0.02, dtype, &device),
                        fc2_bias: build_ramp_tensor(&[h], 0.01, dtype, &device),
                    },
                    &dec_cfg,
                )
                .unwrap(),
            );
        }

        let mut embed_vals = vec![0.0f32; cfg.vocab_size * h];
        // Give each token a distinct direction so F32 rounding differences between
        // batch and chunked attention never flip a near-tie argmax into EOS.
        for tok in 0..cfg.vocab_size {
            let base = tok * h;
            embed_vals[base] = (tok as f32) * 0.25 - 0.5;
            embed_vals[base + 1] = ((tok * 3) % cfg.vocab_size) as f32 * 0.1;
            embed_vals[base + 2] = if tok == 4 { 2.0 } else { -0.2 };
            embed_vals[base + 3] = 0.05 * (tok as f32);
        }
        let embed_f32 =
            Tensor::<CpuRuntime>::from_slice(&embed_vals, &[cfg.vocab_size, h], &device).unwrap();
        let embed_tokens = if dtype == DType::F32 {
            embed_f32
        } else {
            client.cast(&embed_f32, dtype).unwrap()
        };

        let decoder = MoonshineDecoder::new(
            embed_tokens,
            build_ramp_tensor(&[cfg.max_position_embeddings, h], 0.02, dtype, &device),
            None,
            dec_layers,
            BiasFreeLayerNorm::new(
                Tensor::ones(&[h], dtype, &device).unwrap(),
                h,
                DEFAULT_LAYERNORM_EPS,
            )
            .unwrap(),
            h,
            &dec_cfg,
        )
        .unwrap();

        let model = MoonshineModel::new(encoder, decoder, None, cfg).unwrap();
        let tokenizer = from_json_bytes(MINI_TOKENIZER_JSON.as_bytes()).unwrap();
        (
            MoonshineBundle {
                model,
                tokenizer,
                device,
            },
            client,
        )
    }

    fn synthetic_pcm(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 16000.0;
                0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 550.0 * t).cos()
            })
            .collect()
    }

    #[test]
    fn stream_matches_batch_f32() {
        let (bundle, client) = build_bundle(DType::F32);
        let pcm = synthetic_pcm(4000);
        let max_tokens = 6;

        let batch_text = bundle.transcribe(&client, &pcm, max_tokens).unwrap();

        let mut stream = bundle.stream().unwrap();
        assert_eq!(stream.accumulated_frames(), 0);
        assert!(
            stream
                .decode_partial(&client, max_tokens)
                .unwrap()
                .is_none()
        );

        let mut saw_partial = false;
        for chunk in pcm.chunks(237) {
            let emitted = stream.push_samples(&client, chunk).unwrap();
            if emitted > 0 && !saw_partial {
                assert!(
                    stream
                        .decode_partial(&client, max_tokens)
                        .unwrap()
                        .is_some()
                );
                saw_partial = true;
            }
        }
        assert!(saw_partial);
        let stream_text = stream.finalize(&client, max_tokens).unwrap();
        assert_eq!(stream_text, batch_text);
    }

    #[test]
    fn stream_encoder_matches_batch_f64() {
        let (bundle, client) = build_bundle(DType::F64);
        let pcm = synthetic_pcm(3200);

        let audio = audio_tensor(&client, &pcm, DType::F64, &bundle.device).unwrap();
        let batch_enc = bundle.model.encode_audio(&client, &audio).unwrap();
        let batch_vals: Vec<f64> = batch_enc.to_vec();

        let mut stream = bundle.stream().unwrap();
        for chunk in pcm.chunks(237) {
            stream.push_samples(&client, chunk).unwrap();
        }
        let stream_enc = stream.finalize_encoder(&client).unwrap().unwrap();
        assert_eq!(stream_enc.shape(), batch_enc.shape());
        let stream_vals: Vec<f64> = stream_enc.to_vec();

        let max_diff = batch_vals
            .iter()
            .zip(stream_vals.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-10, "max encoder diff too large: {max_diff}");
    }

    #[test]
    fn empty_input_returns_empty_string() {
        let (bundle, client) = build_bundle(DType::F32);
        assert_eq!(bundle.transcribe(&client, &[], 8).unwrap(), "");
        let stream = bundle.stream().unwrap();
        assert_eq!(stream.finalize(&client, 8).unwrap(), "");
    }

    #[test]
    fn subframe_input_returns_empty_string() {
        let (bundle, client) = build_bundle(DType::F32);
        let frame_len = bundle.config().frame_len().unwrap();
        assert!(frame_len > 1);
        let pcm = synthetic_pcm(frame_len - 1);

        assert_eq!(bundle.transcribe(&client, &pcm, 8).unwrap(), "");

        let mut stream = bundle.stream().unwrap();
        assert_eq!(stream.push_samples(&client, &pcm).unwrap(), 0);
        assert_eq!(stream.decode_partial(&client, 8).unwrap(), None);
        assert_eq!(stream.finalize(&client, 8).unwrap(), "");
    }

    #[test]
    fn decode_tokens_strips_special_ids() {
        let (bundle, _client) = build_bundle(DType::F32);
        let cfg = bundle.config();
        let all_special = [
            cfg.pad_token_id,
            cfg.bos_token_id,
            cfg.decoder_start_token_id,
            cfg.eos_token_id,
        ];
        assert_eq!(bundle.decode_tokens(&all_special).unwrap(), "");

        let mixed = [
            cfg.bos_token_id,
            cfg.pad_token_id,
            3,
            4,
            cfg.decoder_start_token_id,
            5,
            cfg.eos_token_id,
        ];
        let expected = bundle.decode_tokens(&[3, 4, 5]).unwrap();
        assert_eq!(bundle.decode_tokens(&mixed).unwrap(), expected);
    }

    #[test]
    fn decode_partial_is_stable_across_repeated_calls() {
        let (bundle, client) = build_bundle(DType::F32);
        let pcm = synthetic_pcm(4000);
        let max_tokens = 6;
        let batch_text = bundle.transcribe(&client, &pcm, max_tokens).unwrap();

        let mut stream = bundle.stream().unwrap();
        let mut saw_partial = false;
        for chunk in pcm.chunks(237) {
            let emitted = stream.push_samples(&client, chunk).unwrap();
            if emitted > 0 && !saw_partial {
                let first = stream.decode_partial(&client, max_tokens).unwrap().unwrap();
                let second = stream.decode_partial(&client, max_tokens).unwrap().unwrap();
                assert_eq!(first, second);
                saw_partial = true;
            }
        }
        assert!(saw_partial);
        assert_eq!(stream.finalize(&client, max_tokens).unwrap(), batch_text);
    }
}
