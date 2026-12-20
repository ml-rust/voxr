//! Packet-level G.711 PCMU and PCMA encoders and decoders implementing
//! [`PacketEncoder`] and [`PacketDecoder`].

use crate::g711::plc::{G711Plc, LOOKAHEAD_LEN};
use crate::g711::tables::{ALAW_TO_PCM16, ULAW_TO_PCM16, linear_to_alaw, linear_to_ulaw};
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder,
    f32_to_i16, i16_to_f32,
};

const SAMPLE_RATE_HZ: u32 = 8_000;
const DEFAULT_PTIME_MS: u16 = 20;
const MIN_FRAME_SAMPLES: usize = 1;
const MAX_FRAME_SAMPLES: usize = 960;

/// Configuration for G.711 decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct G711Config {
    /// Enable ITU-T G.711 Appendix I packet-loss concealment.
    pub plc: bool,
}

impl Default for G711Config {
    fn default() -> Self {
        Self { plc: true }
    }
}

fn codec_info(id: CodecId, delay_samples: usize) -> CodecInfo {
    let static_rtp_pt = match id {
        CodecId::Pcmu => Some(0),
        CodecId::Pcma => Some(8),
        _ => None,
    };
    CodecInfo {
        id,
        audio_sample_rate_hz: SAMPLE_RATE_HZ,
        rtp_clock_rate_hz: SAMPLE_RATE_HZ,
        channels: 1,
        default_ptime_ms: DEFAULT_PTIME_MS,
        min_frame_samples: MIN_FRAME_SAMPLES,
        max_frame_samples: MAX_FRAME_SAMPLES,
        max_packet_bytes: MAX_FRAME_SAMPLES,
        algorithmic_delay_samples: delay_samples,
        static_rtp_pt,
    }
}

fn check_encode_lengths(pcm_len: usize, out_len: usize) -> Result<(), Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&pcm_len) {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "1..=960",
            got: pcm_len,
        });
    }
    if out_len < pcm_len {
        return Err(Error::BufferTooSmall {
            needed: pcm_len,
            provided: out_len,
        });
    }
    Ok(())
}

fn check_decode_lengths(codec: CodecId, packet_len: usize, out_len: usize) -> Result<(), Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&packet_len) {
        return Err(Error::InvalidPacket {
            codec,
            reason: "packet length must be in 1..=960 bytes",
        });
    }
    if out_len < packet_len {
        return Err(Error::BufferTooSmall {
            needed: packet_len,
            provided: out_len,
        });
    }
    Ok(())
}

fn check_lost_lengths(samples_per_channel: usize, out_len: usize) -> Result<(), Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&samples_per_channel) {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "1..=960",
            got: samples_per_channel,
        });
    }
    if out_len < samples_per_channel {
        return Err(Error::BufferTooSmall {
            needed: samples_per_channel,
            provided: out_len,
        });
    }
    Ok(())
}

#[inline]
fn encode_i16_chunked(pcm: &[i16], out: &mut [u8], f: fn(i16) -> u8) {
    let (in_chunks, in_rem) = pcm.as_chunks::<8>();
    let (out_chunks, out_rem) = out[..pcm.len()].as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        for (dst, &src) in oc.iter_mut().zip(ic.iter()) {
            *dst = f(src);
        }
    }
    for (&s, dst) in in_rem.iter().zip(out_rem.iter_mut()) {
        *dst = f(s);
    }
}

#[inline]
fn encode_f32_chunked(pcm: &[f32], out: &mut [u8], f: fn(i16) -> u8) {
    let (in_chunks, in_rem) = pcm.as_chunks::<8>();
    let (out_chunks, out_rem) = out[..pcm.len()].as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        for (dst, &src) in oc.iter_mut().zip(ic.iter()) {
            *dst = f(f32_to_i16(src));
        }
    }
    for (&s, dst) in in_rem.iter().zip(out_rem.iter_mut()) {
        *dst = f(f32_to_i16(s));
    }
}

#[inline]
fn decode_with_lut(packet: &[u8], out: &mut [i16], lut: &[i16; 256]) {
    let (in_chunks, in_rem) = packet.as_chunks::<8>();
    let (out_chunks, out_rem) = out[..packet.len()].as_chunks_mut::<8>();
    for (ic, oc) in in_chunks.iter().zip(out_chunks.iter_mut()) {
        for (dst, &b) in oc.iter_mut().zip(ic.iter()) {
            *dst = lut[b as usize];
        }
    }
    for (&b, dst) in in_rem.iter().zip(out_rem.iter_mut()) {
        *dst = lut[b as usize];
    }
}

/// ITU-T G.711 mu-law (`PCMU`, RTP PT 0) encoder.
#[derive(Debug, Default)]
pub struct PcmuEncoder;

impl PcmuEncoder {
    /// Create a new `PCMU` encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PacketEncoder for PcmuEncoder {
    fn info(&self) -> CodecInfo {
        codec_info(CodecId::Pcmu, 0)
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        check_encode_lengths(pcm.len(), out.len())?;
        encode_i16_chunked(pcm, out, linear_to_ulaw);
        Ok(EncodeOutput {
            bytes_written: pcm.len(),
            is_dtx: false,
            rtp_timestamp_delta: pcm.len() as u32,
        })
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        check_encode_lengths(pcm.len(), out.len())?;
        encode_f32_chunked(pcm, out, linear_to_ulaw);
        Ok(EncodeOutput {
            bytes_written: pcm.len(),
            is_dtx: false,
            rtp_timestamp_delta: pcm.len() as u32,
        })
    }

    fn reset(&mut self) {}
}

/// ITU-T G.711 A-law (`PCMA`, RTP PT 8) encoder.
#[derive(Debug, Default)]
pub struct PcmaEncoder;

impl PcmaEncoder {
    /// Create a new `PCMA` encoder.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl PacketEncoder for PcmaEncoder {
    fn info(&self) -> CodecInfo {
        codec_info(CodecId::Pcma, 0)
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        check_encode_lengths(pcm.len(), out.len())?;
        encode_i16_chunked(pcm, out, linear_to_alaw);
        Ok(EncodeOutput {
            bytes_written: pcm.len(),
            is_dtx: false,
            rtp_timestamp_delta: pcm.len() as u32,
        })
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        check_encode_lengths(pcm.len(), out.len())?;
        encode_f32_chunked(pcm, out, linear_to_alaw);
        Ok(EncodeOutput {
            bytes_written: pcm.len(),
            is_dtx: false,
            rtp_timestamp_delta: pcm.len() as u32,
        })
    }

    fn reset(&mut self) {}
}

/// ITU-T G.711 mu-law (`PCMU`, RTP PT 0) decoder with optional Appendix I PLC.
pub struct PcmuDecoder {
    plc: Option<G711Plc>,
}

impl Default for PcmuDecoder {
    fn default() -> Self {
        Self::new(G711Config::default())
    }
}

impl PcmuDecoder {
    /// Create a new `PCMU` decoder with the supplied configuration.
    #[must_use]
    pub const fn new(config: G711Config) -> Self {
        let plc = if config.plc {
            Some(G711Plc::new())
        } else {
            None
        };
        Self { plc }
    }
}

impl PacketDecoder for PcmuDecoder {
    fn info(&self) -> CodecInfo {
        let delay = if self.plc.is_some() { LOOKAHEAD_LEN } else { 0 };
        codec_info(CodecId::Pcmu, delay)
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        let n = packet.len();
        check_decode_lengths(CodecId::Pcmu, n, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut tmp = [0i16; MAX_FRAME_SAMPLES];
            decode_with_lut(packet, &mut tmp[..n], &ULAW_TO_PCM16);
            plc.process_good_frame(&tmp[..n], &mut out[..n]);
        } else {
            decode_with_lut(packet, &mut out[..n], &ULAW_TO_PCM16);
        }
        Ok(DecodeOutput {
            samples_per_channel: n,
            concealed: false,
            rtp_timestamp_delta: n as u32,
        })
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        let n = packet.len();
        check_decode_lengths(CodecId::Pcmu, n, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut raw = [0i16; MAX_FRAME_SAMPLES];
            let mut delayed = [0i16; MAX_FRAME_SAMPLES];
            decode_with_lut(packet, &mut raw[..n], &ULAW_TO_PCM16);
            plc.process_good_frame(&raw[..n], &mut delayed[..n]);
            for (dst, &s) in out[..n].iter_mut().zip(delayed[..n].iter()) {
                *dst = i16_to_f32(s);
            }
        } else {
            for (dst, &b) in out[..n].iter_mut().zip(packet.iter()) {
                *dst = i16_to_f32(ULAW_TO_PCM16[b as usize]);
            }
        }
        Ok(DecodeOutput {
            samples_per_channel: n,
            concealed: false,
            rtp_timestamp_delta: n as u32,
        })
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        check_lost_lengths(samples_per_channel, out.len())?;
        if let Some(ref mut plc) = self.plc {
            plc.conceal(&mut out[..samples_per_channel]);
        } else {
            out[..samples_per_channel].fill(0);
        }
        Ok(DecodeOutput {
            samples_per_channel,
            concealed: true,
            rtp_timestamp_delta: samples_per_channel as u32,
        })
    }

    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        check_lost_lengths(samples_per_channel, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut tmp = [0i16; MAX_FRAME_SAMPLES];
            plc.conceal(&mut tmp[..samples_per_channel]);
            for (dst, &s) in out[..samples_per_channel]
                .iter_mut()
                .zip(tmp[..samples_per_channel].iter())
            {
                *dst = i16_to_f32(s);
            }
        } else {
            out[..samples_per_channel].fill(0.0);
        }
        Ok(DecodeOutput {
            samples_per_channel,
            concealed: true,
            rtp_timestamp_delta: samples_per_channel as u32,
        })
    }

    fn reset(&mut self) {
        if let Some(ref mut plc) = self.plc {
            plc.reset();
        }
    }
}

/// ITU-T G.711 A-law (`PCMA`, RTP PT 8) decoder with optional Appendix I PLC.
pub struct PcmaDecoder {
    plc: Option<G711Plc>,
}

impl Default for PcmaDecoder {
    fn default() -> Self {
        Self::new(G711Config::default())
    }
}

impl PcmaDecoder {
    /// Create a new `PCMA` decoder with the supplied configuration.
    #[must_use]
    pub const fn new(config: G711Config) -> Self {
        let plc = if config.plc {
            Some(G711Plc::new())
        } else {
            None
        };
        Self { plc }
    }
}

impl PacketDecoder for PcmaDecoder {
    fn info(&self) -> CodecInfo {
        let delay = if self.plc.is_some() { LOOKAHEAD_LEN } else { 0 };
        codec_info(CodecId::Pcma, delay)
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        let n = packet.len();
        check_decode_lengths(CodecId::Pcma, n, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut tmp = [0i16; MAX_FRAME_SAMPLES];
            decode_with_lut(packet, &mut tmp[..n], &ALAW_TO_PCM16);
            plc.process_good_frame(&tmp[..n], &mut out[..n]);
        } else {
            decode_with_lut(packet, &mut out[..n], &ALAW_TO_PCM16);
        }
        Ok(DecodeOutput {
            samples_per_channel: n,
            concealed: false,
            rtp_timestamp_delta: n as u32,
        })
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        let n = packet.len();
        check_decode_lengths(CodecId::Pcma, n, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut raw = [0i16; MAX_FRAME_SAMPLES];
            let mut delayed = [0i16; MAX_FRAME_SAMPLES];
            decode_with_lut(packet, &mut raw[..n], &ALAW_TO_PCM16);
            plc.process_good_frame(&raw[..n], &mut delayed[..n]);
            for (dst, &s) in out[..n].iter_mut().zip(delayed[..n].iter()) {
                *dst = i16_to_f32(s);
            }
        } else {
            for (dst, &b) in out[..n].iter_mut().zip(packet.iter()) {
                *dst = i16_to_f32(ALAW_TO_PCM16[b as usize]);
            }
        }
        Ok(DecodeOutput {
            samples_per_channel: n,
            concealed: false,
            rtp_timestamp_delta: n as u32,
        })
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        check_lost_lengths(samples_per_channel, out.len())?;
        if let Some(ref mut plc) = self.plc {
            plc.conceal(&mut out[..samples_per_channel]);
        } else {
            out[..samples_per_channel].fill(0);
        }
        Ok(DecodeOutput {
            samples_per_channel,
            concealed: true,
            rtp_timestamp_delta: samples_per_channel as u32,
        })
    }

    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        check_lost_lengths(samples_per_channel, out.len())?;
        if let Some(ref mut plc) = self.plc {
            let mut tmp = [0i16; MAX_FRAME_SAMPLES];
            plc.conceal(&mut tmp[..samples_per_channel]);
            for (dst, &s) in out[..samples_per_channel]
                .iter_mut()
                .zip(tmp[..samples_per_channel].iter())
            {
                *dst = i16_to_f32(s);
            }
        } else {
            out[..samples_per_channel].fill(0.0);
        }
        Ok(DecodeOutput {
            samples_per_channel,
            concealed: true,
            rtp_timestamp_delta: samples_per_channel as u32,
        })
    }

    fn reset(&mut self) {
        if let Some(ref mut plc) = self.plc {
            plc.reset();
        }
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<PcmuEncoder>();
    assert_send::<PcmuDecoder>();
    assert_send::<PcmaEncoder>();
    assert_send::<PcmaDecoder>();
};
