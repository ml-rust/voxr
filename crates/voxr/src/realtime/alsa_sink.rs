//! Linux ALSA / PipeWire-ALSA playback sink loaded dynamically from `libasound.so.2`.
//!
//! Loading `libasound.so.2` at runtime avoids any build-time `libasound2-dev`
//! requirement and works identically on bare ALSA, PulseAudio-ALSA, and
//! PipeWire-ALSA bridges.

use std::ffi::{CString, c_char, c_int, c_long, c_uint, c_ulong, c_void};
use std::ptr;

use libloading::Library;

use super::audio_out::{AudioOutBackendKind, AudioOutConfig, AudioOutProbe, AudioOutSink};
use crate::error::{Error, Result};

const ALSA_LIBRARY_NAME: &str = "libasound.so.2";
const SND_PCM_STREAM_PLAYBACK: c_int = 0;
const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
const SND_PCM_OPEN_BLOCKING: c_int = 0;
const SOFT_RESAMPLE_ENABLE: c_int = 1;
const MIN_LATENCY_US: u64 = 1_000;
const MAX_LATENCY_US: u64 = 500_000;
const MAX_RECOVER_RETRIES: u32 = 4;

/// Opaque ALSA PCM handle (`snd_pcm_t`).
#[repr(C)]
struct SndPcm {
    _private: [u8; 0],
}

type SndPcmOpenFn = unsafe extern "C" fn(*mut *mut SndPcm, *const c_char, c_int, c_int) -> c_int;
type SndPcmSetParamsFn =
    unsafe extern "C" fn(*mut SndPcm, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
type SndPcmWriteiFn = unsafe extern "C" fn(*mut SndPcm, *const c_void, c_ulong) -> c_long;
type SndPcmRecoverFn = unsafe extern "C" fn(*mut SndPcm, c_int, c_int) -> c_int;
type SndPcmDelayFn = unsafe extern "C" fn(*mut SndPcm, *mut c_long) -> c_int;
type SndPcmDropFn = unsafe extern "C" fn(*mut SndPcm) -> c_int;
type SndPcmCloseFn = unsafe extern "C" fn(*mut SndPcm) -> c_int;

struct AlsaApi {
    snd_pcm_open: SndPcmOpenFn,
    snd_pcm_set_params: SndPcmSetParamsFn,
    snd_pcm_writei: SndPcmWriteiFn,
    snd_pcm_recover: SndPcmRecoverFn,
    snd_pcm_delay: SndPcmDelayFn,
    snd_pcm_drop: SndPcmDropFn,
    snd_pcm_close: SndPcmCloseFn,
    // Keep the loaded shared library last so symbols remain valid until every
    // user (including `AlsaSink::drop`) finishes calling into `libasound`.
    _lib: Library,
}

impl AlsaApi {
    fn load() -> Result<Self> {
        // SAFETY: `libasound.so.2` is the standard Linux ALSA client library.
        // We only resolve well-known C ABI functions whose signatures match
        // ALSA's `pcm.h` declarations.
        let lib = unsafe { Library::new(ALSA_LIBRARY_NAME) }.map_err(|err| Error::Unsupported {
            reason: format!("failed to load {ALSA_LIBRARY_NAME}: {err}"),
        })?;

        // SAFETY: Each symbol name and function pointer signature matches the
        // stable `libasound.so.2` C ABI (`alsa/pcm.h`), and `_lib` is stored
        // alongside the copied function pointers so the mapping outlives them.
        let snd_pcm_open =
            *unsafe { lib.get::<SndPcmOpenFn>(b"snd_pcm_open\0") }.map_err(|err| {
                Error::Unsupported {
                    reason: format!("missing symbol snd_pcm_open in {ALSA_LIBRARY_NAME}: {err}"),
                }
            })?;
        // SAFETY: Signature matches `snd_pcm_set_params` in `alsa/pcm.h`.
        let snd_pcm_set_params = *unsafe { lib.get::<SndPcmSetParamsFn>(b"snd_pcm_set_params\0") }
            .map_err(|err| Error::Unsupported {
                reason: format!("missing symbol snd_pcm_set_params in {ALSA_LIBRARY_NAME}: {err}"),
            })?;
        // SAFETY: Signature matches `snd_pcm_writei` in `alsa/pcm.h`.
        let snd_pcm_writei =
            *unsafe { lib.get::<SndPcmWriteiFn>(b"snd_pcm_writei\0") }.map_err(|err| {
                Error::Unsupported {
                    reason: format!("missing symbol snd_pcm_writei in {ALSA_LIBRARY_NAME}: {err}"),
                }
            })?;
        // SAFETY: Signature matches `snd_pcm_recover` in `alsa/pcm.h`.
        let snd_pcm_recover = *unsafe { lib.get::<SndPcmRecoverFn>(b"snd_pcm_recover\0") }
            .map_err(|err| Error::Unsupported {
                reason: format!("missing symbol snd_pcm_recover in {ALSA_LIBRARY_NAME}: {err}"),
            })?;
        // SAFETY: Signature matches `snd_pcm_delay` in `alsa/pcm.h`.
        let snd_pcm_delay =
            *unsafe { lib.get::<SndPcmDelayFn>(b"snd_pcm_delay\0") }.map_err(|err| {
                Error::Unsupported {
                    reason: format!("missing symbol snd_pcm_delay in {ALSA_LIBRARY_NAME}: {err}"),
                }
            })?;
        // SAFETY: Signature matches `snd_pcm_drop` in `alsa/pcm.h`.
        let snd_pcm_drop =
            *unsafe { lib.get::<SndPcmDropFn>(b"snd_pcm_drop\0") }.map_err(|err| {
                Error::Unsupported {
                    reason: format!("missing symbol snd_pcm_drop in {ALSA_LIBRARY_NAME}: {err}"),
                }
            })?;
        // SAFETY: Signature matches `snd_pcm_close` in `alsa/pcm.h`.
        let snd_pcm_close =
            *unsafe { lib.get::<SndPcmCloseFn>(b"snd_pcm_close\0") }.map_err(|err| {
                Error::Unsupported {
                    reason: format!("missing symbol snd_pcm_close in {ALSA_LIBRARY_NAME}: {err}"),
                }
            })?;

        Ok(Self {
            snd_pcm_open,
            snd_pcm_set_params,
            snd_pcm_writei,
            snd_pcm_recover,
            snd_pcm_delay,
            snd_pcm_drop,
            snd_pcm_close,
            _lib: lib,
        })
    }
}

/// Live Linux playback sink backed by `libasound.so.2`.
///
/// Works on bare ALSA, PulseAudio-ALSA, and PipeWire-ALSA systems. Closes the
/// PCM handle cleanly on [`Drop`].
pub struct AlsaSink {
    pcm: *mut SndPcm,
    sample_rate: u32,
    channels: u16,
    api: AlsaApi,
}

// SAFETY: `AlsaSink` owns its `snd_pcm_t` handle exclusively and only touches
// it through `&mut self` methods and `Drop`.
unsafe impl Send for AlsaSink {}

impl AlsaSink {
    /// Open the `"default"` ALSA/PipeWire playback device with `config`.
    pub fn open_default(config: AudioOutConfig) -> Result<Self> {
        Self::open(config, "default")
    }

    /// Open a named ALSA playback device (for example `"default"` or
    /// `"pipewire"`) with `config`.
    pub fn open(config: AudioOutConfig, device: &str) -> Result<Self> {
        config.validate()?;
        let api = AlsaApi::load()?;
        let c_device = CString::new(device).map_err(|_| Error::InvalidArgument {
            arg: "device",
            reason: "ALSA device name contains an interior NUL byte".to_string(),
        })?;

        let mut pcm: *mut SndPcm = ptr::null_mut();
        // SAFETY: `pcm` is a valid out-pointer and `c_device` is NUL-terminated.
        let open_rc = unsafe {
            (api.snd_pcm_open)(
                &mut pcm,
                c_device.as_ptr(),
                SND_PCM_STREAM_PLAYBACK,
                SND_PCM_OPEN_BLOCKING,
            )
        };
        if open_rc < 0 || pcm.is_null() {
            return Err(Error::Unsupported {
                reason: format!("failed to open ALSA playback device '{device}' (code {open_rc})"),
            });
        }

        let latency_us = (u64::try_from(config.buffer_frames)
            .unwrap_or(u64::MAX)
            .saturating_mul(1_000_000)
            / u64::from(config.sample_rate))
        .clamp(MIN_LATENCY_US, MAX_LATENCY_US);
        let latency_us_u32 = u32::try_from(latency_us).unwrap_or(u32::MAX);

        // SAFETY: `pcm` was successfully opened by `snd_pcm_open` and has not
        // been closed yet.
        let params_rc = unsafe {
            (api.snd_pcm_set_params)(
                pcm,
                SND_PCM_FORMAT_FLOAT_LE,
                SND_PCM_ACCESS_RW_INTERLEAVED,
                c_uint::from(config.channels),
                config.sample_rate,
                SOFT_RESAMPLE_ENABLE,
                latency_us_u32,
            )
        };
        if params_rc < 0 {
            // SAFETY: `pcm` is a valid open handle owned exclusively here.
            unsafe {
                (api.snd_pcm_close)(pcm);
            }
            return Err(Error::Unsupported {
                reason: format!(
                    "failed to configure ALSA device '{device}' ({} Hz, {} ch, float32): code {params_rc}",
                    config.sample_rate, config.channels
                ),
            });
        }

        Ok(Self {
            pcm,
            sample_rate: config.sample_rate,
            channels: config.channels,
            api,
        })
    }
}

impl AudioOutSink for AlsaSink {
    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize> {
        let channels = usize::from(self.channels);
        if channels == 0 {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: "channel count must be greater than 0".to_string(),
            });
        }
        let total_frames = samples.len() / channels;
        if total_frames == 0 {
            return Ok(0);
        }

        let mut frames_written = 0usize;
        let mut recover_retries = 0u32;
        while frames_written < total_frames {
            let remaining_frames = total_frames - frames_written;
            let sample_offset = frames_written * channels;
            let slice_ptr = samples[sample_offset..].as_ptr().cast::<c_void>();
            let frames_arg = c_ulong::try_from(remaining_frames).unwrap_or(c_ulong::MAX);

            // SAFETY: `self.pcm` is an open playback handle configured for
            // `SND_PCM_FORMAT_FLOAT_LE` with `self.channels` interleaved
            // channels. `slice_ptr` points to at least
            // `remaining_frames * channels` readable `f32` samples.
            let rc = unsafe { (self.api.snd_pcm_writei)(self.pcm, slice_ptr, frames_arg) };
            if rc < 0 {
                let err_code = c_int::try_from(rc).unwrap_or(-1);
                if recover_retries >= MAX_RECOVER_RETRIES {
                    return Err(Error::Io(std::io::Error::other(format!(
                        "ALSA snd_pcm_recover exceeded {MAX_RECOVER_RETRIES} retries (last error code {err_code})"
                    ))));
                }
                recover_retries += 1;
                // SAFETY: `self.pcm` is valid and `err_code` is the negative
                // error code returned by `snd_pcm_writei`.
                let recovered = unsafe { (self.api.snd_pcm_recover)(self.pcm, err_code, 1) };
                if recovered < 0 {
                    let os_err = if recovered == c_int::MIN {
                        c_int::MAX
                    } else {
                        recovered.saturating_neg()
                    };
                    return Err(Error::Io(std::io::Error::from_raw_os_error(os_err)));
                }
                continue;
            }
            if rc == 0 {
                break;
            }
            recover_retries = 0;
            let wrote = usize::try_from(rc).unwrap_or(remaining_frames);
            frames_written = frames_written.saturating_add(wrote.min(remaining_frames));
        }

        Ok(frames_written)
    }

    fn delay_frames(&mut self) -> Option<usize> {
        let mut delay: c_long = 0;
        // SAFETY: `self.pcm` is an open playback handle and `delay` is a valid
        // out-pointer.
        let rc = unsafe { (self.api.snd_pcm_delay)(self.pcm, &mut delay) };
        // ALSA gives a negative delay after an underrun.
        (rc >= 0).then(|| usize::try_from(delay).unwrap_or(0))
    }

    fn backend_kind(&self) -> AudioOutBackendKind {
        AudioOutBackendKind::AlsaPipeWire
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }
}

impl Drop for AlsaSink {
    fn drop(&mut self) {
        if !self.pcm.is_null() {
            // SAFETY: `self.pcm` is an open handle owned exclusively by `self`.
            // Dropping queued frames instead of draining avoids blocking
            // teardown indefinitely on a stalled or disconnected device, and
            // closing before `_lib` drops guarantees valid teardown.
            unsafe {
                let _ = (self.api.snd_pcm_drop)(self.pcm);
                let _ = (self.api.snd_pcm_close)(self.pcm);
            }
            self.pcm = ptr::null_mut();
        }
    }
}

/// Probe whether Linux ALSA / PipeWire playback is available on this host.
pub(crate) fn probe_alsa_backend() -> AudioOutProbe {
    let api = match AlsaApi::load() {
        Ok(api) => api,
        Err(err) => {
            return AudioOutProbe {
                backend: AudioOutBackendKind::AlsaPipeWire,
                available: false,
                detail: err.to_string(),
            };
        }
    };

    let default_name = match CString::new("default") {
        Ok(name) => name,
        Err(_) => {
            return AudioOutProbe {
                backend: AudioOutBackendKind::AlsaPipeWire,
                available: false,
                detail: "failed to construct ALSA device name".to_string(),
            };
        }
    };

    let mut pcm: *mut SndPcm = ptr::null_mut();
    // SAFETY: `pcm` is a valid out-pointer and `default_name` is NUL-terminated.
    let rc = unsafe {
        (api.snd_pcm_open)(
            &mut pcm,
            default_name.as_ptr(),
            SND_PCM_STREAM_PLAYBACK,
            SND_PCM_OPEN_BLOCKING,
        )
    };
    if rc < 0 || pcm.is_null() {
        return AudioOutProbe {
            backend: AudioOutBackendKind::AlsaPipeWire,
            available: false,
            detail: format!("{ALSA_LIBRARY_NAME} loaded, default playback PCM unavailable ({rc})"),
        };
    }

    // SAFETY: `pcm` was opened above and is closed immediately without use.
    unsafe {
        let _ = (api.snd_pcm_close)(pcm);
    }
    AudioOutProbe {
        backend: AudioOutBackendKind::AlsaPipeWire,
        available: true,
        detail: format!("{ALSA_LIBRARY_NAME} loaded and default playback PCM opened"),
    }
}
