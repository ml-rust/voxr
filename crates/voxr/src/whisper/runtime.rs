//! Fallible WebGPU runtime initialization with CPU fallback.
//!
//! `WgpuRuntime::default_client` panics when no WebGPU adapter is present
//! (for example on headless Linux or CI). [`WhisperBackend::wgpu_or_cpu`]
//! initializes WebGPU through [`WgpuClient::new`] and falls back to CPU on
//! [`WgpuError::NoAdapter`] without panicking.

use numr::runtime::RuntimeClient;
use numr::runtime::cpu::{CpuClient, CpuDevice};
use numr::runtime::wgpu::{WgpuClient, WgpuDevice, WgpuError};

use crate::error::{Error, Result};

/// Initialized Whisper compute backend: WebGPU when an adapter is available,
/// otherwise CPU.
#[derive(Debug)]
pub enum WhisperBackend {
    /// WebGPU adapter initialized and ready.
    Wgpu {
        device: WgpuDevice,
        client: WgpuClient,
    },
    /// CPU fallback used when no WebGPU adapter is present.
    Cpu {
        device: CpuDevice,
        client: CpuClient,
    },
}

impl WhisperBackend {
    /// Try to initialize a WebGPU adapter at `device_index`.
    ///
    /// Returns `Ok((device, client))` when an adapter is available, or the
    /// underlying [`WgpuError`] (such as [`WgpuError::NoAdapter`]) without
    /// panicking.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_wgpu(
        device_index: usize,
    ) -> std::result::Result<(WgpuDevice, WgpuClient), WgpuError> {
        let client = WgpuClient::new(WgpuDevice::new(device_index))?;
        let device = client.device().clone();
        Ok((device, client))
    }

    /// Initialize WebGPU at `device_index`, falling back to CPU on
    /// [`WgpuError::NoAdapter`].
    ///
    /// Non-adapter WebGPU errors (for example device creation or unsupported
    /// limits) return [`Error::ModelError`] so callers can diagnose a broken
    /// driver instead of silently running on CPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wgpu_or_cpu(device_index: usize) -> Result<Self> {
        Self::from_wgpu_result(device_index, Self::try_wgpu(device_index))
    }

    fn from_wgpu_result(
        device_index: usize,
        res: std::result::Result<(WgpuDevice, WgpuClient), WgpuError>,
    ) -> Result<Self> {
        match res {
            Ok((device, client)) => Ok(Self::Wgpu { device, client }),
            Err(WgpuError::NoAdapter) => Ok(Self::cpu()),
            Err(err) => Err(Error::ModelError {
                reason: format!("initializing WebGPU adapter {device_index}: {err}"),
            }),
        }
    }

    /// Construct a CPU backend directly.
    pub fn cpu() -> Self {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        Self::Cpu { device, client }
    }

    /// Returns `true` when this backend runs on WebGPU.
    pub fn is_wgpu(&self) -> bool {
        matches!(self, Self::Wgpu { .. })
    }

    /// Returns `true` when this backend runs on CPU.
    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgpu_or_cpu_never_panics_and_returns_valid_backend() {
        let backend =
            WhisperBackend::wgpu_or_cpu(0).expect("wgpu_or_cpu must not fail on missing adapter");
        assert!(backend.is_wgpu() ^ backend.is_cpu());
    }

    #[test]
    fn no_adapter_error_falls_back_to_cpu() {
        let backend = WhisperBackend::from_wgpu_result(0, Err(WgpuError::NoAdapter))
            .expect("WgpuError::NoAdapter must fall back to CPU");
        assert!(backend.is_cpu());
        assert!(!backend.is_wgpu());
    }

    #[test]
    fn non_adapter_wgpu_error_surfaces_as_model_error() {
        let err = WhisperBackend::from_wgpu_result(
            99,
            Err(WgpuError::DeviceError("adapter 99 does not exist".into())),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("adapter 99"), "{msg}");
    }
}
