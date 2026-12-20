//! Packet-level ITU-T G.729A/AB encoder and decoder implementing
//! [`PacketEncoder`] and [`PacketDecoder`].

use crate::g729::bitstream::{G729FrameParams, G729SidParams};
use crate::g729::decoder::G729Core;
use crate::g729::encoder::{EncodedFrame, G729EncCore};
use crate::g729::tables::{L_FRAME, SID_FRAME_BYTES, SPEECH_FRAME_BYTES};
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder,
    f32_to_i16, i16_to_f32,
};

const AUDIO_SAMPLE_RATE_HZ: u32 = 8_000;
const RTP_CLOCK_RATE_HZ: u32 = 8_000;
const DEFAULT_PTIME_MS: u16 = 20;
const MIN_FRAME_SAMPLES: usize = L_FRAME;
const MAX_FRAMES_PER_PACKET: usize = 12;
const MAX_FRAME_SAMPLES: usize = MAX_FRAMES_PER_PACKET * L_FRAME;
const MAX_PACKET_BYTES: usize = MAX_FRAMES_PER_PACKET * SPEECH_FRAME_BYTES;
const ALGORITHMIC_DELAY_SAMPLES: usize = 120; // 10 ms frame + 5 ms lookahead

/// Configuration for an ITU-T G.729A/AB encoder or decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct G729Config {
    /// Enable Annex B SID frames and zero-byte DTX continuation (`fmtp:18 annexb=yes`).
    pub annexb: bool,
}

impl Default for G729Config {
    fn default() -> Self {
        Self { annexb: true }
    }
}

const fn codec_info() -> CodecInfo {
    CodecInfo {
        id: CodecId::G729,
        audio_sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
        rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
        channels: 1,
        default_ptime_ms: DEFAULT_PTIME_MS,
        min_frame_samples: MIN_FRAME_SAMPLES,
        max_frame_samples: MAX_FRAME_SAMPLES,
        max_packet_bytes: MAX_PACKET_BYTES,
        algorithmic_delay_samples: ALGORITHMIC_DELAY_SAMPLES,
        static_rtp_pt: Some(18),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PacketPlan {
    SpeechOnly { speech_frames: usize },
    SpeechPlusSid { speech_frames: usize },
    SidOnly,
    DtxContinuation,
}

impl PacketPlan {
    const fn total_frames(self) -> usize {
        match self {
            Self::SpeechOnly { speech_frames } => speech_frames,
            Self::SpeechPlusSid { speech_frames } => speech_frames + 1,
            Self::SidOnly | Self::DtxContinuation => 1,
        }
    }

    const fn concealed(self) -> bool {
        matches!(
            self,
            Self::SpeechPlusSid { .. } | Self::SidOnly | Self::DtxContinuation
        )
    }
}

fn parse_packet_plan(packet_len: usize, annexb: bool) -> Result<PacketPlan, Error> {
    if packet_len > MAX_PACKET_BYTES {
        return Err(Error::InvalidPacket {
            codec: CodecId::G729,
            reason: "packet exceeds maximum length of 120 bytes",
        });
    }

    if packet_len == 0 {
        return if annexb {
            Ok(PacketPlan::DtxContinuation)
        } else {
            Err(Error::InvalidPacket {
                codec: CodecId::G729,
                reason: "zero-byte DTX continuation requires annexb=true",
            })
        };
    }

    let rem = packet_len % SPEECH_FRAME_BYTES;
    let speech_frames = packet_len / SPEECH_FRAME_BYTES;

    if rem == 0 {
        return Ok(PacketPlan::SpeechOnly { speech_frames });
    }

    if rem == SID_FRAME_BYTES {
        if !annexb {
            return Err(Error::InvalidPacket {
                codec: CodecId::G729,
                reason: "2-byte Annex B SID frame requires annexb=true",
            });
        }
        return if speech_frames == 0 {
            Ok(PacketPlan::SidOnly)
        } else {
            Ok(PacketPlan::SpeechPlusSid { speech_frames })
        };
    }

    Err(Error::InvalidPacket {
        codec: CodecId::G729,
        reason: "packet length must be a multiple of 10 bytes (or +2 byte SID when annexb=true)",
    })
}

fn check_lost_lengths(samples_per_channel: usize, out_len: usize) -> Result<usize, Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&samples_per_channel)
        || !samples_per_channel.is_multiple_of(L_FRAME)
    {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "non-zero multiple of 80 samples in 80..=960",
            got: samples_per_channel,
        });
    }
    if out_len < samples_per_channel {
        return Err(Error::BufferTooSmall {
            needed: samples_per_channel,
            provided: out_len,
        });
    }
    Ok(samples_per_channel / L_FRAME)
}

/// ITU-T G.729A/AB CS-ACELP narrowband decoder (static RTP payload type 18).
pub struct G729Decoder {
    config: G729Config,
    core: G729Core,
}

impl Default for G729Decoder {
    fn default() -> Self {
        Self::new(G729Config::default())
    }
}

impl G729Decoder {
    /// Create a new G.729A/AB decoder with the supplied configuration.
    #[must_use]
    pub fn new(config: G729Config) -> Self {
        Self {
            config,
            core: G729Core::new(),
        }
    }

    /// Return the active decoder configuration.
    #[must_use]
    pub const fn config(&self) -> G729Config {
        self.config
    }

    fn decode_plan(&mut self, plan: PacketPlan, packet: &[u8], out: &mut [i16]) -> DecodeOutput {
        let mut offset = 0usize;
        let mut sample_pos = 0usize;
        let mut concealed = plan.concealed();

        match plan {
            PacketPlan::SpeechOnly { speech_frames } => {
                for _ in 0..speech_frames {
                    let frame_bytes: &[u8; SPEECH_FRAME_BYTES] = packet
                        [offset..offset + SPEECH_FRAME_BYTES]
                        .try_into()
                        .expect("validated speech frame slice");
                    let params = G729FrameParams::unpack(frame_bytes);
                    let dst: &mut [i16; L_FRAME] = (&mut out[sample_pos..sample_pos + L_FRAME])
                        .try_into()
                        .expect("validated output frame slice");
                    concealed |= self.core.decode_frame(&params, false, dst);
                    offset += SPEECH_FRAME_BYTES;
                    sample_pos += L_FRAME;
                }
            }
            PacketPlan::SpeechPlusSid { speech_frames } => {
                for _ in 0..speech_frames {
                    let frame_bytes: &[u8; SPEECH_FRAME_BYTES] = packet
                        [offset..offset + SPEECH_FRAME_BYTES]
                        .try_into()
                        .expect("validated speech frame slice");
                    let params = G729FrameParams::unpack(frame_bytes);
                    let dst: &mut [i16; L_FRAME] = (&mut out[sample_pos..sample_pos + L_FRAME])
                        .try_into()
                        .expect("validated output frame slice");
                    concealed |= self.core.decode_frame(&params, false, dst);
                    offset += SPEECH_FRAME_BYTES;
                    sample_pos += L_FRAME;
                }
                let sid_bytes: &[u8; SID_FRAME_BYTES] = packet[offset..offset + SID_FRAME_BYTES]
                    .try_into()
                    .expect("validated SID slice");
                let sid = G729SidParams::unpack(sid_bytes);
                let dst: &mut [i16; L_FRAME] = (&mut out[sample_pos..sample_pos + L_FRAME])
                    .try_into()
                    .expect("validated output frame slice");
                self.core.decode_sid(&sid, dst);
                sample_pos += L_FRAME;
            }
            PacketPlan::SidOnly => {
                let sid_bytes: &[u8; SID_FRAME_BYTES] = packet[..SID_FRAME_BYTES]
                    .try_into()
                    .expect("validated SID slice");
                let sid = G729SidParams::unpack(sid_bytes);
                let dst: &mut [i16; L_FRAME] = (&mut out[..L_FRAME])
                    .try_into()
                    .expect("validated output frame slice");
                self.core.decode_sid(&sid, dst);
                sample_pos = L_FRAME;
            }
            PacketPlan::DtxContinuation => {
                let dst: &mut [i16; L_FRAME] = (&mut out[..L_FRAME])
                    .try_into()
                    .expect("validated output frame slice");
                self.core.dtx_continuation(dst);
                sample_pos = L_FRAME;
            }
        }

        DecodeOutput {
            samples_per_channel: sample_pos,
            concealed,
            rtp_timestamp_delta: sample_pos as u32,
        }
    }
}

impl PacketDecoder for G729Decoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        let plan = parse_packet_plan(packet.len(), self.config.annexb)?;
        let needed = plan.total_frames() * L_FRAME;
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }
        Ok(self.decode_plan(plan, packet, out))
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        let plan = parse_packet_plan(packet.len(), self.config.annexb)?;
        let needed = plan.total_frames() * L_FRAME;
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }
        let mut scratch = [0i16; MAX_FRAME_SAMPLES];
        let result = self.decode_plan(plan, packet, &mut scratch[..needed]);
        for (dst, &src) in out[..needed].iter_mut().zip(&scratch[..needed]) {
            *dst = i16_to_f32(src);
        }
        Ok(result)
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        let frames = check_lost_lengths(samples_per_channel, out.len())?;
        let dummy = G729FrameParams::default();
        for f in 0..frames {
            let start = f * L_FRAME;
            let dst: &mut [i16; L_FRAME] = (&mut out[start..start + L_FRAME])
                .try_into()
                .expect("validated output frame slice");
            self.core.decode_frame(&dummy, true, dst);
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
        let frames = check_lost_lengths(samples_per_channel, out.len())?;
        let dummy = G729FrameParams::default();
        let mut frame = [0i16; L_FRAME];
        for f in 0..frames {
            self.core.decode_frame(&dummy, true, &mut frame);
            let start = f * L_FRAME;
            for (dst, &src) in out[start..start + L_FRAME].iter_mut().zip(&frame) {
                *dst = i16_to_f32(src);
            }
        }
        Ok(DecodeOutput {
            samples_per_channel,
            concealed: true,
            rtp_timestamp_delta: samples_per_channel as u32,
        })
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

fn check_encode_lengths(pcm_len: usize, out_len: usize) -> Result<usize, Error> {
    if !(MIN_FRAME_SAMPLES..=MAX_FRAME_SAMPLES).contains(&pcm_len)
        || !pcm_len.is_multiple_of(L_FRAME)
    {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "non-zero multiple of 80 samples in 80..=960",
            got: pcm_len,
        });
    }
    let frames = pcm_len / L_FRAME;
    let needed = frames * SPEECH_FRAME_BYTES;
    if out_len < needed {
        return Err(Error::BufferTooSmall {
            needed,
            provided: out_len,
        });
    }
    Ok(frames)
}

/// ITU-T G.729A/AB CS-ACELP narrowband encoder (static RTP payload type 18).
///
/// Under RFC 3551 §4.5.6, a 2-byte SID frame terminates an RTP packet in
/// multi-frame `annexb: true` calls, so any subsequent frames in that same call
/// are not emitted in the packet. Callers that need exact mid-packet speech
/// onset continuity with Annex B must encode 10 ms (`80`-sample) frames
/// individually.
pub struct G729Encoder {
    config: G729Config,
    core: G729EncCore,
}

impl Default for G729Encoder {
    fn default() -> Self {
        Self::new(G729Config::default())
    }
}

impl G729Encoder {
    /// Create a new G.729A/AB encoder with the supplied configuration.
    #[must_use]
    pub fn new(config: G729Config) -> Self {
        Self {
            config,
            core: G729EncCore::new(),
        }
    }

    /// Return the active encoder configuration.
    #[must_use]
    pub const fn config(&self) -> G729Config {
        self.config
    }

    fn encode_frames(&mut self, pcm: &[i16], out: &mut [u8]) -> EncodeOutput {
        let mut written = 0usize;
        let mut saw_sid = false;
        let (frames, _) = pcm.as_chunks::<L_FRAME>();
        for frame in frames {
            match self.core.encode_frame(frame, self.config.annexb) {
                EncodedFrame::Speech(bytes) => {
                    if !saw_sid {
                        out[written..written + SPEECH_FRAME_BYTES].copy_from_slice(&bytes);
                        written += SPEECH_FRAME_BYTES;
                    }
                }
                EncodedFrame::Sid(bytes) => {
                    if !saw_sid {
                        out[written..written + SID_FRAME_BYTES].copy_from_slice(&bytes);
                        written += SID_FRAME_BYTES;
                        saw_sid = true;
                    }
                }
                EncodedFrame::Untransmitted => {}
            }
        }
        EncodeOutput {
            bytes_written: written,
            is_dtx: written == 0 || saw_sid,
            rtp_timestamp_delta: pcm.len() as u32,
        }
    }
}

impl PacketEncoder for G729Encoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let _frames = check_encode_lengths(pcm.len(), out.len())?;
        Ok(self.encode_frames(pcm, out))
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let _frames = check_encode_lengths(pcm.len(), out.len())?;
        let mut scratch = [0i16; MAX_FRAME_SAMPLES];
        for (dst, &src) in scratch[..pcm.len()].iter_mut().zip(pcm) {
            *dst = f32_to_i16(src);
        }
        Ok(self.encode_frames(&scratch[..pcm.len()], out))
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<G729Encoder>();
    assert_send::<G729Decoder>();
};
