//! Packet-level ITU-T G.722 encoder and decoder implementing
//! [`PacketEncoder`] and [`PacketDecoder`].

use crate::g722::adpcm::{G722AdpcmDecoder, G722AdpcmEncoder, G722Mode};
use crate::g722::plc::G722Plc;
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder,
    f32_to_i16, i16_to_f32,
};

const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
const RTP_CLOCK_RATE_HZ: u32 = 8_000;
const DEFAULT_PTIME_MS: u16 = 20;
const MIN_FRAME_SAMPLES: usize = 2;
const MAX_FRAME_SAMPLES: usize = 1920;
const MAX_PACKET_BYTES: usize = MAX_FRAME_SAMPLES / 2;
const ALGORITHMIC_DELAY_SAMPLES: usize = 22;

/// Configuration for ITU-T G.722 encoders and decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct G722Config {
    /// Operating bit-rate mode (all three emit 64 kbps octet streams on the wire).
    pub mode: G722Mode,
    /// Enable ITU-T G.722 Appendix III packet-loss concealment on decode.
    pub plc: bool,
}

impl Default for G722Config {
    fn default() -> Self {
        Self {
            mode: G722Mode::Mode1_64kbps,
            plc: true,
        }
    }
}

const fn codec_info() -> CodecInfo {
    CodecInfo {
        id: CodecId::G722,
        audio_sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
        rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
        channels: 1,
        default_ptime_ms: DEFAULT_PTIME_MS,
        min_frame_samples: MIN_FRAME_SAMPLES,
        max_frame_samples: MAX_FRAME_SAMPLES,
        max_packet_bytes: MAX_PACKET_BYTES,
        algorithmic_delay_samples: ALGORITHMIC_DELAY_SAMPLES,
        static_rtp_pt: Some(9),
    }
}

fn check_encode_lengths(pcm_len: usize, out_len: usize) -> Result<usize, Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&pcm_len) || !pcm_len.is_multiple_of(2) {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "even sample count in 2..=1920",
            got: pcm_len,
        });
    }
    let needed = pcm_len / 2;
    if out_len < needed {
        return Err(Error::BufferTooSmall {
            needed,
            provided: out_len,
        });
    }
    Ok(needed)
}

fn check_decode_lengths(packet_len: usize, out_len: usize) -> Result<usize, Error> {
    if !(1..=MAX_PACKET_BYTES).contains(&packet_len) {
        return Err(Error::InvalidPacket {
            codec: CodecId::G722,
            reason: "packet length must be in 1..=960 bytes",
        });
    }
    let needed = packet_len * 2;
    if out_len < needed {
        return Err(Error::BufferTooSmall {
            needed,
            provided: out_len,
        });
    }
    Ok(needed)
}

fn check_lost_lengths(samples_per_channel: usize, out_len: usize) -> Result<(), Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&samples_per_channel)
        || !samples_per_channel.is_multiple_of(2)
    {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "even sample count in 2..=1920",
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

/// ITU-T G.722 SB-ADPCM wideband encoder (static RTP payload type 9).
pub struct G722Encoder {
    core: G722AdpcmEncoder,
}

impl Default for G722Encoder {
    fn default() -> Self {
        Self::new(G722Config::default())
    }
}

impl G722Encoder {
    /// Create a new G.722 encoder with the supplied configuration.
    #[must_use]
    pub const fn new(config: G722Config) -> Self {
        Self {
            core: G722AdpcmEncoder::new(config.mode),
        }
    }

    /// Encode one pair of lower/upper sub-band samples, bypassing the TX QMF.
    #[cfg(test)]
    pub(crate) fn encode_subbands(&mut self, xlow: i32, xhigh: i32) -> u8 {
        self.core.encode_subbands(xlow, xhigh)
    }
}

impl PacketEncoder for G722Encoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let bytes = check_encode_lengths(pcm.len(), out.len())?;
        let (pairs, _) = pcm.as_chunks::<2>();
        for (dst, &[s0, s1]) in out[..bytes].iter_mut().zip(pairs.iter()) {
            *dst = self.core.encode_pair(s0, s1);
        }
        Ok(EncodeOutput {
            bytes_written: bytes,
            is_dtx: false,
            rtp_timestamp_delta: bytes as u32,
        })
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let bytes = check_encode_lengths(pcm.len(), out.len())?;
        let (pairs, _) = pcm.as_chunks::<2>();
        for (dst, &[s0, s1]) in out[..bytes].iter_mut().zip(pairs.iter()) {
            *dst = self.core.encode_pair(f32_to_i16(s0), f32_to_i16(s1));
        }
        Ok(EncodeOutput {
            bytes_written: bytes,
            is_dtx: false,
            rtp_timestamp_delta: bytes as u32,
        })
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

/// ITU-T G.722 SB-ADPCM wideband decoder (static RTP payload type 9) with
/// optional Appendix III packet-loss concealment.
pub struct G722Decoder {
    core: G722AdpcmDecoder,
    plc: Option<G722Plc>,
}

impl Default for G722Decoder {
    fn default() -> Self {
        Self::new(G722Config::default())
    }
}

impl G722Decoder {
    /// Create a new G.722 decoder with the supplied configuration.
    #[must_use]
    pub const fn new(config: G722Config) -> Self {
        let plc = if config.plc {
            Some(G722Plc::new())
        } else {
            None
        };
        Self {
            core: G722AdpcmDecoder::new(config.mode),
            plc,
        }
    }

    /// Decode one wire octet into lower/upper sub-band samples, bypassing the RX QMF.
    #[cfg(test)]
    pub(crate) fn decode_subbands(&mut self, code: u8) -> (i32, i32) {
        self.core.decode_subbands(code)
    }

    fn decode_pairs_into(&mut self, packet: &[u8], out: &mut [i16]) {
        let (pairs, _) = out.as_chunks_mut::<2>();
        for (&code, pair) in packet.iter().zip(pairs.iter_mut()) {
            let (s0, s1) = self.core.decode_pair(code);
            pair[0] = s0;
            pair[1] = s1;
        }
    }
}

impl PacketDecoder for G722Decoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        let samples = check_decode_lengths(packet.len(), out.len())?;
        if self.plc.is_some() {
            let mut tmp = [0i16; MAX_FRAME_SAMPLES];
            self.decode_pairs_into(packet, &mut tmp[..samples]);
            if let Some(ref mut plc) = self.plc {
                plc.process_good_frame(&tmp[..samples], &mut out[..samples]);
            }
        } else {
            self.decode_pairs_into(packet, &mut out[..samples]);
        }
        Ok(DecodeOutput {
            samples_per_channel: samples,
            concealed: false,
            rtp_timestamp_delta: packet.len() as u32,
        })
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        let samples = check_decode_lengths(packet.len(), out.len())?;
        if self.plc.is_some() {
            let mut raw = [0i16; MAX_FRAME_SAMPLES];
            let mut blended = [0i16; MAX_FRAME_SAMPLES];
            self.decode_pairs_into(packet, &mut raw[..samples]);
            if let Some(ref mut plc) = self.plc {
                plc.process_good_frame(&raw[..samples], &mut blended[..samples]);
            }
            for (dst, &s) in out[..samples].iter_mut().zip(blended[..samples].iter()) {
                *dst = i16_to_f32(s);
            }
        } else {
            let (pairs, _) = out[..samples].as_chunks_mut::<2>();
            for (&code, pair) in packet.iter().zip(pairs.iter_mut()) {
                let (s0, s1) = self.core.decode_pair(code);
                pair[0] = i16_to_f32(s0);
                pair[1] = i16_to_f32(s1);
            }
        }
        Ok(DecodeOutput {
            samples_per_channel: samples,
            concealed: false,
            rtp_timestamp_delta: packet.len() as u32,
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
            rtp_timestamp_delta: (samples_per_channel / 2) as u32,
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
            rtp_timestamp_delta: (samples_per_channel / 2) as u32,
        })
    }

    fn reset(&mut self) {
        self.core.reset();
        if let Some(ref mut plc) = self.plc {
            plc.reset();
        }
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<G722Encoder>();
    assert_send::<G722Decoder>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmf_bypass_subband_roundtrip_all_modes() {
        for mode in [
            G722Mode::Mode1_64kbps,
            G722Mode::Mode2_56kbps,
            G722Mode::Mode3_48kbps,
        ] {
            let cfg = G722Config { mode, plc: false };
            let mut enc = G722Encoder::new(cfg);
            let mut dec = G722Decoder::new(cfg);

            let mut sig_energy = 0.0_f64;
            let mut err_energy = 0.0_f64;
            for i in 0..800 {
                // Smooth low-band ramp + sinusoid proxy without libm sin/cos.
                let phase = (i % 18) as f64 / 18.0;
                let tri = if phase < 0.5 {
                    4.0 * phase - 1.0
                } else {
                    3.0 - 4.0 * phase
                };
                let xlow = (tri * 3000.0) as i32;
                let code = enc.encode_subbands(xlow, 0);
                let (rlow, _rhigh) = dec.decode_subbands(code);
                if i >= 120 {
                    let s = f64::from(xlow);
                    let e = f64::from(xlow - rlow);
                    sig_energy += s * s;
                    err_energy += e * e;
                }
            }
            assert!(err_energy > 0.0);
            let min_ratio = match mode {
                // 35 dB, 28 dB, 22 dB expressed as linear power ratios.
                G722Mode::Mode1_64kbps => 3_162.0,
                G722Mode::Mode2_56kbps => 631.0,
                G722Mode::Mode3_48kbps => 158.0,
            };
            assert!(
                sig_energy > err_energy * min_ratio,
                "mode {mode:?} QMF-bypass power ratio {:.1} <= {min_ratio}",
                sig_energy / err_energy
            );
        }
    }
}
