//! Telephony file decoding for AMR-NB (`.amr`), AMR-WB (`.awb`), G.722
//! (`.g722`), and G.729 (`.g729`) streams via `voxr-codec`.

#[cfg(any(
    feature = "codec-amr-nb",
    feature = "codec-amr-wb",
    feature = "codec-g722",
    feature = "codec-g729"
))]
use super::stream::bad;
#[cfg(not(all(
    feature = "codec-amr-nb",
    feature = "codec-amr-wb",
    feature = "codec-g722",
    feature = "codec-g729"
)))]
use crate::error::Error;
use crate::error::Result;
use crate::wav::decode::WavData;
#[cfg(any(
    feature = "codec-amr-nb",
    feature = "codec-amr-wb",
    feature = "codec-g722",
    feature = "codec-g729"
))]
use voxr_codec::PacketDecoder;

/// Storage-format magic header for AMR-NB (`.amr`).
const AMR_NB_MAGIC: &[u8] = b"#!AMR\n";
/// Storage-format magic header for AMR-WB (`.awb`).
const AMR_WB_MAGIC: &[u8] = b"#!AMR-WB\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TelephonyFormat {
    AmrNb,
    AmrWb,
    G722,
    G729,
}

fn detect_format(bytes: &[u8], hint: Option<&str>) -> Option<TelephonyFormat> {
    if bytes.starts_with(AMR_WB_MAGIC) {
        return Some(TelephonyFormat::AmrWb);
    }
    if bytes.starts_with(AMR_NB_MAGIC) {
        return Some(TelephonyFormat::AmrNb);
    }
    let hint = hint?;
    if hint.eq_ignore_ascii_case("amr") {
        Some(TelephonyFormat::AmrNb)
    } else if hint.eq_ignore_ascii_case("awb") || hint.eq_ignore_ascii_case("amr-wb") {
        Some(TelephonyFormat::AmrWb)
    } else if hint.eq_ignore_ascii_case("g722") {
        Some(TelephonyFormat::G722)
    } else if hint.eq_ignore_ascii_case("g729") {
        Some(TelephonyFormat::G729)
    } else {
        None
    }
}

/// Return `true` when `bytes` (or header prefix) or `hint` matches a known
/// telephony format.
pub(super) fn is_telephony(bytes: &[u8], hint: Option<&str>) -> bool {
    detect_format(bytes, hint).is_some()
}

/// Decode a telephony audio buffer if `bytes` or `hint` identifies one.
///
/// Returns `None` for non-telephony inputs so the caller can fall through to
/// symphonia. Returns `Some(Err(Error::Unsupported { .. }))` when a format is
/// detected without its matching `codec-*` feature enabled.
///
/// Lossy telephony codecs decode via `voxr-codec`'s `32_768.0` scaling and
/// ignore [`IntScale`](super::frames::IntScale).
pub(super) fn try_decode_telephony(bytes: &[u8], hint: Option<&str>) -> Option<Result<WavData>> {
    let format = detect_format(bytes, hint)?;
    let decoded = match format {
        TelephonyFormat::AmrNb => decode_amr_nb(bytes),
        TelephonyFormat::AmrWb => decode_amr_wb(bytes),
        TelephonyFormat::G722 => decode_g722(bytes),
        TelephonyFormat::G729 => decode_g729(bytes),
    };
    Some(decoded)
}

#[cfg(not(all(
    feature = "codec-amr-nb",
    feature = "codec-amr-wb",
    feature = "codec-g722",
    feature = "codec-g729"
)))]
fn missing_feature(format: &str, feature: &str) -> Error {
    Error::Unsupported {
        reason: format!("{format} decoding requires feature '{feature}'"),
    }
}

#[cfg(feature = "codec-amr-nb")]
fn amr_nb_payload_len(ft: u8) -> Option<usize> {
    match ft {
        0 => Some(12),
        1 => Some(13),
        2 => Some(15),
        3 => Some(17),
        4 => Some(19),
        5 => Some(20),
        6 => Some(26),
        7 => Some(31),
        8 => Some(5),
        15 => Some(0),
        _ => None,
    }
}

#[cfg(feature = "codec-amr-nb")]
fn decode_amr_nb(bytes: &[u8]) -> Result<WavData> {
    use voxr_codec::amr_nb::AmrNbDecoder;

    const SAMPLE_RATE: u32 = 8_000;
    const FRAME_SAMPLES: usize = 160;

    let Some(mut rest) = bytes.strip_prefix(AMR_NB_MAGIC) else {
        return Err(bad(
            "AMR-NB data missing '#!AMR\\n' magic header".to_string()
        ));
    };
    if rest.is_empty() {
        return Err(bad("AMR-NB file contains no frames".to_string()));
    }

    let mut decoder = AmrNbDecoder::new();
    let mut samples = Vec::with_capacity((rest.len() / 13).saturating_mul(FRAME_SAMPLES));
    let mut frame_buf = [0.0f32; FRAME_SAMPLES];
    let mut has_data = false;

    while !rest.is_empty() {
        let ft = (rest[0] >> 3) & 0x0F;
        let payload_len =
            amr_nb_payload_len(ft).ok_or_else(|| bad(format!("invalid AMR-NB frame type {ft}")))?;
        let frame_len = 1 + payload_len;
        if rest.len() < frame_len {
            return Err(bad(format!(
                "truncated AMR-NB frame: need {frame_len} bytes, got {}",
                rest.len()
            )));
        }
        if ft != 15 {
            has_data = true;
        }
        let out = decoder.decode_f32(&rest[..frame_len], &mut frame_buf)?;
        samples.extend_from_slice(&frame_buf[..out.samples_per_channel]);
        rest = &rest[frame_len..];
    }

    if !has_data || samples.is_empty() {
        return Err(bad("decoded audio is empty".to_string()));
    }

    Ok(WavData {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
        layout: None,
    })
}

#[cfg(not(feature = "codec-amr-nb"))]
fn decode_amr_nb(_bytes: &[u8]) -> Result<WavData> {
    Err(missing_feature("AMR-NB", "codec-amr-nb"))
}

#[cfg(feature = "codec-amr-wb")]
fn amr_wb_payload_len(ft: u8) -> Option<usize> {
    match ft {
        0 => Some(17),
        1 => Some(23),
        2 => Some(32),
        3 => Some(36),
        4 => Some(40),
        5 => Some(46),
        6 => Some(50),
        7 => Some(58),
        8 => Some(60),
        9 => Some(5),
        14 | 15 => Some(0),
        _ => None,
    }
}

#[cfg(feature = "codec-amr-wb")]
fn decode_amr_wb(bytes: &[u8]) -> Result<WavData> {
    use voxr_codec::amr_wb::AmrWbDecoder;

    const SAMPLE_RATE: u32 = 16_000;
    const FRAME_SAMPLES: usize = 320;

    let Some(mut rest) = bytes.strip_prefix(AMR_WB_MAGIC) else {
        return Err(bad(
            "AMR-WB data missing '#!AMR-WB\\n' magic header".to_string()
        ));
    };
    if rest.is_empty() {
        return Err(bad("AMR-WB file contains no frames".to_string()));
    }

    let mut decoder = AmrWbDecoder::new();
    let mut samples = Vec::with_capacity((rest.len() / 18).saturating_mul(FRAME_SAMPLES));
    let mut frame_buf = [0.0f32; FRAME_SAMPLES];
    let mut has_data = false;

    while !rest.is_empty() {
        let ft = (rest[0] >> 3) & 0x0F;
        let payload_len =
            amr_wb_payload_len(ft).ok_or_else(|| bad(format!("invalid AMR-WB frame type {ft}")))?;
        let frame_len = 1 + payload_len;
        if rest.len() < frame_len {
            return Err(bad(format!(
                "truncated AMR-WB frame: need {frame_len} bytes, got {}",
                rest.len()
            )));
        }
        if ft != 15 {
            has_data = true;
        }
        let out = decoder.decode_f32(&rest[..frame_len], &mut frame_buf)?;
        samples.extend_from_slice(&frame_buf[..out.samples_per_channel]);
        rest = &rest[frame_len..];
    }

    if !has_data || samples.is_empty() {
        return Err(bad("decoded audio is empty".to_string()));
    }

    Ok(WavData {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
        layout: None,
    })
}

#[cfg(not(feature = "codec-amr-wb"))]
fn decode_amr_wb(_bytes: &[u8]) -> Result<WavData> {
    Err(missing_feature("AMR-WB", "codec-amr-wb"))
}

#[cfg(feature = "codec-g722")]
fn decode_g722(bytes: &[u8]) -> Result<WavData> {
    use voxr_codec::g722::{G722Config, G722Decoder};

    const SAMPLE_RATE: u32 = 16_000;
    const CHUNK_BYTES: usize = 960;

    if bytes.is_empty() {
        return Err(bad("G.722 file contains no bytes".to_string()));
    }

    let mut decoder = G722Decoder::new(G722Config::default());
    let mut samples = Vec::with_capacity(bytes.len() * 2);
    let mut chunk_buf = [0.0f32; CHUNK_BYTES * 2];

    for chunk in bytes.chunks(CHUNK_BYTES) {
        let out = decoder.decode_f32(chunk, &mut chunk_buf)?;
        samples.extend_from_slice(&chunk_buf[..out.samples_per_channel]);
    }

    Ok(WavData {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
        layout: None,
    })
}

#[cfg(not(feature = "codec-g722"))]
fn decode_g722(_bytes: &[u8]) -> Result<WavData> {
    Err(missing_feature("G.722", "codec-g722"))
}

#[cfg(feature = "codec-g729")]
fn decode_g729(bytes: &[u8]) -> Result<WavData> {
    use voxr_codec::g729::{G729Config, G729Decoder};

    const SAMPLE_RATE: u32 = 8_000;
    const SPEECH_FRAME_BYTES: usize = 10;
    const SID_FRAME_BYTES: usize = 2;
    const FRAME_SAMPLES: usize = 80;

    if bytes.is_empty() {
        return Err(bad("G.729 file contains no bytes".to_string()));
    }
    let rem = bytes.len() % SPEECH_FRAME_BYTES;
    if rem != 0 && rem != SID_FRAME_BYTES {
        return Err(bad(format!(
            "invalid G.729 byte length {}: expected multiple of 10 (or +2 byte SID)",
            bytes.len()
        )));
    }

    let mut decoder = G729Decoder::new(G729Config { annexb: true });
    let mut samples = Vec::with_capacity((bytes.len() / SPEECH_FRAME_BYTES + 1) * FRAME_SAMPLES);
    let mut frame_buf = [0.0f32; FRAME_SAMPLES];
    let mut rest = bytes;

    while rest.len() >= SPEECH_FRAME_BYTES {
        let out = decoder.decode_f32(&rest[..SPEECH_FRAME_BYTES], &mut frame_buf)?;
        samples.extend_from_slice(&frame_buf[..out.samples_per_channel]);
        rest = &rest[SPEECH_FRAME_BYTES..];
    }

    if rest.len() == SID_FRAME_BYTES {
        let out = decoder.decode_f32(rest, &mut frame_buf)?;
        samples.extend_from_slice(&frame_buf[..out.samples_per_channel]);
    }

    Ok(WavData {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
        layout: None,
    })
}

#[cfg(not(feature = "codec-g729"))]
fn decode_g729(_bytes: &[u8]) -> Result<WavData> {
    Err(missing_feature("G.729", "codec-g729"))
}
