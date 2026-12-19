//! [`MoonshineBundle`]: a Moonshine v2 Streaming checkpoint directory loaded
//! for batch or streaming transcription.
//!
//! Expected layout:
//! ```text
//! <dir>/
//!   config.json          # architecture and decoder token ids
//!   model.safetensors    # weights (or sharded model.safetensors.index.json)
//!   tokenizer.json       # HuggingFace tokenizers JSON
//! ```

use std::path::Path;

use boostr::model::audio::moonshine::{MoonshineConfig, MoonshineModel};
use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::Runtime;
use splintr::{AnyTokenizer, from_json_path};

use crate::error::{Error, Result};

/// Loaded Moonshine v2 Streaming model, tokenizer, and target device.
pub struct MoonshineBundle<R: Runtime<DType = DType>> {
    /// Loaded encoder-decoder model.
    pub model: MoonshineModel<R>,
    /// Tokenizer loaded from the checkpoint's `tokenizer.json`.
    pub tokenizer: AnyTokenizer,
    /// Device holding the model weights.
    pub device: R::Device,
}

impl<R: Runtime<DType = DType>> MoonshineBundle<R> {
    /// Load a checkpoint directory onto `device`, preserving stored weight dtype.
    pub fn from_dir(dir: impl AsRef<Path>, device: R::Device) -> Result<Self> {
        let dir = dir.as_ref();
        let checkpoint = MoonshineModel::<R>::from_checkpoint(dir, &device)?;
        let tokenizer = load_tokenizer(dir)?;
        Ok(Self {
            model: checkpoint.model,
            tokenizer,
            device,
        })
    }

    /// Load a checkpoint directory onto `device`, casting weights to `dtype`.
    pub fn from_dir_with_dtype(
        dir: impl AsRef<Path>,
        device: R::Device,
        dtype: DType,
    ) -> Result<Self>
    where
        R::Client: TypeConversionOps<R>,
    {
        let dir = dir.as_ref();
        let client = R::default_client(&device);
        let checkpoint =
            MoonshineModel::<R>::from_checkpoint_with_dtype(dir, &device, &client, dtype)?;
        let tokenizer = load_tokenizer(dir)?;
        Ok(Self {
            model: checkpoint.model,
            tokenizer,
            device,
        })
    }

    /// Parsed checkpoint configuration.
    pub fn config(&self) -> &MoonshineConfig {
        self.model.config()
    }

    /// Compute dtype of the loaded model weights.
    pub fn dtype(&self) -> DType {
        self.model.dtype()
    }

    /// Decode token ids into text with the checkpoint tokenizer, skipping special ids.
    pub fn decode_tokens(&self, tokens: &[u32]) -> Result<String> {
        let cfg = self.config();
        let filtered: Vec<u32> = tokens
            .iter()
            .copied()
            .filter(|&id| {
                id != cfg.pad_token_id
                    && id != cfg.bos_token_id
                    && id != cfg.eos_token_id
                    && id != cfg.decoder_start_token_id
            })
            .collect();
        if filtered.is_empty() {
            return Ok(String::new());
        }
        self.tokenizer
            .decode(&filtered)
            .map_err(|e| Error::ModelError {
                reason: format!("decoding {} moonshine token ids: {e}", filtered.len()),
            })
    }
}

fn load_tokenizer(dir: &Path) -> Result<AnyTokenizer> {
    let tok_path = dir.join("tokenizer.json");
    from_json_path(&tok_path).map_err(|e| Error::ModelError {
        reason: format!("loading {}: {e}", tok_path.display()),
    })
}
