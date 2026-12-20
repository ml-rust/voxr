//! Lossless RFC 9639 FLAC encoder for signed 16-bit PCM audio.

use crate::error::{Error, Result};

use super::bitwriter::BitWriter;
use super::crc::{crc8, crc16, md5_pcm16_le};

const MIN_SAMPLE_RATE: u32 = 1;
const MAX_SAMPLE_RATE: u32 = 655_350;
const MIN_CHANNELS: u16 = 1;
const MAX_CHANNELS: u16 = 8;
const MIN_BLOCK_SIZE: usize = 16;
const DEFAULT_BLOCK_SIZE: usize = 4096;
const BITS_PER_SAMPLE: u8 = 16;
const MAX_TOTAL_SAMPLES: u64 = (1u64 << 36) - 1;
const MAX_FIXED_ORDER: usize = 4;
const MAX_PARTITION_ORDER: usize = 4;
const STREAM_HEADER_LEN: usize = 4 + 4 + 34;

/// Encode mono `f32` samples as a lossless 16-bit PCM FLAC file.
///
/// Samples outside `[-1, 1]` are clipped and rounded using the same scaling as
/// [`encode_wav_pcm16`](crate::encode_wav_pcm16). Returns
/// [`Error::InvalidArgument`] when `sample_rate` is outside `1..=655_350` or
/// any sample is non-finite.
pub fn encode_flac_pcm16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    encode_flac_pcm16_multichannel(samples, sample_rate, 1)
}

/// Encode interleaved multi-channel `f32` samples as a lossless 16-bit PCM FLAC file.
///
/// Samples outside `[-1, 1]` are clipped and rounded using the same scaling as
/// [`encode_wav_pcm16_multichannel`](crate::wav::encode::encode_wav_pcm16_multichannel).
/// Returns [`Error::InvalidArgument`] when `sample_rate` is outside
/// `1..=655_350`, `channels` is outside `1..=8`, `samples.len()` is not
/// divisible by `channels`, or any sample is non-finite.
pub fn encode_flac_pcm16_multichannel(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>> {
    validate_params(samples.len(), sample_rate, channels)?;
    let mut values = Vec::with_capacity(samples.len());
    for &s in samples {
        if !s.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "samples",
                reason: format!("non-finite sample value {s}"),
            });
        }
        values.push(crate::wav::encode::f32_to_pcm16(s));
    }
    encode_flac_pcm16_values_unchecked(&values, sample_rate, channels)
}

/// Encode mono signed 16-bit PCM values as a lossless FLAC file.
///
/// Returns [`Error::InvalidArgument`] when `sample_rate` is outside
/// `1..=655_350`.
pub fn encode_flac_pcm16_values(values: &[i16], sample_rate: u32) -> Result<Vec<u8>> {
    encode_flac_pcm16_values_multichannel(values, sample_rate, 1)
}

/// Encode interleaved multi-channel signed 16-bit PCM values as a lossless FLAC file.
///
/// Returns [`Error::InvalidArgument`] when `sample_rate` is outside
/// `1..=655_350`, `channels` is outside `1..=8`, or `values.len()` is not
/// divisible by `channels`.
pub fn encode_flac_pcm16_values_multichannel(
    values: &[i16],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>> {
    validate_params(values.len(), sample_rate, channels)?;
    encode_flac_pcm16_values_unchecked(values, sample_rate, channels)
}

fn validate_params(len: usize, sample_rate: u32, channels: u16) -> Result<()> {
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(Error::InvalidArgument {
            arg: "sample_rate",
            reason: format!(
                "sample rate {sample_rate} Hz is outside the RFC 9639 range \
                 {MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE}"
            ),
        });
    }
    if !(MIN_CHANNELS..=MAX_CHANNELS).contains(&channels) {
        return Err(Error::InvalidArgument {
            arg: "channels",
            reason: format!(
                "channel count {channels} is outside the RFC 9639 range \
                 {MIN_CHANNELS}..={MAX_CHANNELS}"
            ),
        });
    }
    let ch = usize::from(channels);
    if !len.is_multiple_of(ch) {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: format!("sample count {len} is not divisible by channel count {channels}"),
        });
    }
    let total_frames = (len / ch) as u64;
    if total_frames > MAX_TOTAL_SAMPLES {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: format!(
                "frame count {total_frames} exceeds the 36-bit STREAMINFO limit {MAX_TOTAL_SAMPLES}"
            ),
        });
    }
    Ok(())
}

fn encode_flac_pcm16_values_unchecked(
    values: &[i16],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>> {
    let ch = usize::from(channels);
    let total_frames = values.len() / ch;
    let md5 = md5_pcm16_le(values);

    let mut out = Vec::with_capacity(STREAM_HEADER_LEN + values.len() * 2);
    out.resize(STREAM_HEADER_LEN, 0);

    if total_frames == 0 {
        write_stream_header(
            &mut out[..STREAM_HEADER_LEN],
            MIN_BLOCK_SIZE as u16,
            MIN_BLOCK_SIZE as u16,
            0,
            0,
            sample_rate,
            channels,
            0,
            md5,
        );
        return Ok(out);
    }

    let block_meta = total_frames.clamp(MIN_BLOCK_SIZE, DEFAULT_BLOCK_SIZE) as u16;
    let mut min_frame_size = usize::MAX;
    let mut max_frame_size = 0usize;

    let mut channel_bufs: Vec<Vec<i64>> = vec![Vec::with_capacity(DEFAULT_BLOCK_SIZE); ch];
    let mut mid_buf: Vec<i64> = Vec::new();
    let mut side_buf: Vec<i64> = Vec::new();
    if ch == 2 {
        mid_buf.reserve(DEFAULT_BLOCK_SIZE);
        side_buf.reserve(DEFAULT_BLOCK_SIZE);
    }

    let mut frame_index = 0u64;
    let mut frame_offset = 0usize;
    while frame_offset < total_frames {
        let block_size = (total_frames - frame_offset).min(DEFAULT_BLOCK_SIZE);
        let sample_start = frame_offset * ch;
        let sample_end = (frame_offset + block_size) * ch;
        let interleaved = &values[sample_start..sample_end];

        for buf in &mut channel_bufs {
            buf.clear();
        }
        for i in 0..block_size {
            let base = i * ch;
            for (c, buf) in channel_bufs.iter_mut().enumerate() {
                buf.push(i64::from(interleaved[base + c]));
            }
        }

        let frame = if ch == 2 {
            let indep = encode_frame(&channel_bufs, frame_index, block_size, sample_rate, 1, None);
            mid_buf.clear();
            side_buf.clear();
            for (&l, &r) in channel_bufs[0].iter().zip(channel_bufs[1].iter()) {
                mid_buf.push((l + r) >> 1);
                side_buf.push(l - r);
            }
            let mid_side = encode_frame(
                &[mid_buf.as_slice(), side_buf.as_slice()],
                frame_index,
                block_size,
                sample_rate,
                10,
                Some(1),
            );
            if mid_side.len() < indep.len() {
                mid_side
            } else {
                indep
            }
        } else {
            let assignment = (channels - 1) as u8;
            encode_frame(
                &channel_bufs,
                frame_index,
                block_size,
                sample_rate,
                assignment,
                None,
            )
        };

        min_frame_size = min_frame_size.min(frame.len());
        max_frame_size = max_frame_size.max(frame.len());
        out.extend_from_slice(&frame);

        frame_offset += block_size;
        frame_index += 1;
    }

    let min_fs = min_frame_size.min(0xFF_FFFF) as u32;
    let max_fs = max_frame_size.min(0xFF_FFFF) as u32;
    write_stream_header(
        &mut out[..STREAM_HEADER_LEN],
        block_meta,
        block_meta,
        min_fs,
        max_fs,
        sample_rate,
        channels,
        total_frames as u64,
        md5,
    );

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn write_stream_header(
    dst: &mut [u8],
    min_block_size: u16,
    max_block_size: u16,
    min_frame_size: u32,
    max_frame_size: u32,
    sample_rate: u32,
    channels: u16,
    total_samples: u64,
    md5: [u8; 16],
) {
    dst[0..4].copy_from_slice(b"fLaC");
    // Last metadata block (bit 7 = 1), type 0 (STREAMINFO), length 34 bytes.
    dst[4] = 0x80;
    dst[5] = 0x00;
    dst[6] = 0x00;
    dst[7] = 0x22;

    dst[8..10].copy_from_slice(&min_block_size.to_be_bytes());
    dst[10..12].copy_from_slice(&max_block_size.to_be_bytes());
    dst[12] = (min_frame_size >> 16) as u8;
    dst[13] = (min_frame_size >> 8) as u8;
    dst[14] = min_frame_size as u8;
    dst[15] = (max_frame_size >> 16) as u8;
    dst[16] = (max_frame_size >> 8) as u8;
    dst[17] = max_frame_size as u8;

    let packed = (u64::from(sample_rate) << 44)
        | (u64::from(channels - 1) << 41)
        | (u64::from(BITS_PER_SAMPLE - 1) << 36)
        | total_samples;
    dst[18..26].copy_from_slice(&packed.to_be_bytes());
    dst[26..42].copy_from_slice(&md5);
}

fn encode_frame<T: AsRef<[i64]>>(
    channels: &[T],
    frame_index: u64,
    block_size: usize,
    sample_rate: u32,
    channel_assignment: u8,
    extra_bit_channel: Option<usize>,
) -> Vec<u8> {
    let mut writer = BitWriter::with_capacity(16 + block_size * channels.len() * 2);

    // Sync code (14 bits = 0x3FFE), reserved (0), fixed blocking strategy (0).
    writer.write_bits(0x3FFE, 14);
    writer.write_bits(0, 1);
    writer.write_bits(0, 1);

    let (block_code, block_extra) = block_size_code(block_size);
    writer.write_bits(u64::from(block_code), 4);

    let (rate_code, rate_extra) = sample_rate_code(sample_rate);
    writer.write_bits(u64::from(rate_code), 4);

    writer.write_bits(u64::from(channel_assignment), 4);
    // 16 bits per sample = 0b100.
    writer.write_bits(0b100, 3);
    // Reserved bit = 0.
    writer.write_bits(0, 1);

    writer.write_utf8_u64(frame_index);

    match block_extra {
        BlockSizeExtra::None => {}
        BlockSizeExtra::U8(v) => writer.write_bits(u64::from(v), 8),
        BlockSizeExtra::U16(v) => writer.write_bits(u64::from(v), 16),
    }

    match rate_extra {
        SampleRateExtra::None => {}
        SampleRateExtra::U8(v) => writer.write_bits(u64::from(v), 8),
        SampleRateExtra::U16(v) => writer.write_bits(u64::from(v), 16),
    }

    let header_crc = crc8(writer.as_slice());
    writer.write_bits(u64::from(header_crc), 8);

    for (ch_idx, samples) in channels.iter().enumerate() {
        let bps = if extra_bit_channel == Some(ch_idx) {
            BITS_PER_SAMPLE + 1
        } else {
            BITS_PER_SAMPLE
        };
        encode_subframe(&mut writer, samples.as_ref(), bps);
    }

    writer.align_to_byte();
    let frame_crc = crc16(writer.as_slice());
    writer.write_bits(u64::from(frame_crc), 16);
    writer.into_vec()
}

enum BlockSizeExtra {
    None,
    U8(u8),
    U16(u16),
}

fn block_size_code(block_size: usize) -> (u8, BlockSizeExtra) {
    if block_size == DEFAULT_BLOCK_SIZE {
        (0b1100, BlockSizeExtra::None)
    } else if block_size <= 256 {
        (0b0110, BlockSizeExtra::U8((block_size - 1) as u8))
    } else {
        (0b0111, BlockSizeExtra::U16((block_size - 1) as u16))
    }
}

enum SampleRateExtra {
    None,
    U8(u8),
    U16(u16),
}

fn sample_rate_code(sample_rate: u32) -> (u8, SampleRateExtra) {
    match sample_rate {
        88_200 => (0b0001, SampleRateExtra::None),
        176_400 => (0b0010, SampleRateExtra::None),
        192_000 => (0b0011, SampleRateExtra::None),
        8_000 => (0b0100, SampleRateExtra::None),
        16_000 => (0b0101, SampleRateExtra::None),
        22_050 => (0b0110, SampleRateExtra::None),
        24_000 => (0b0111, SampleRateExtra::None),
        32_000 => (0b1000, SampleRateExtra::None),
        44_100 => (0b1001, SampleRateExtra::None),
        48_000 => (0b1010, SampleRateExtra::None),
        96_000 => (0b1011, SampleRateExtra::None),
        _ if sample_rate.is_multiple_of(1000) && sample_rate / 1000 <= 255 => {
            (0b1100, SampleRateExtra::U8((sample_rate / 1000) as u8))
        }
        _ if sample_rate <= 65_535 => (0b1101, SampleRateExtra::U16(sample_rate as u16)),
        _ if sample_rate.is_multiple_of(10) && sample_rate / 10 <= 65_535 => {
            (0b1110, SampleRateExtra::U16((sample_rate / 10) as u16))
        }
        _ => (0b0000, SampleRateExtra::None),
    }
}

const MAX_PARTITIONS: usize = 1 << MAX_PARTITION_ORDER;

#[derive(Clone, Copy)]
struct FixedPlan {
    order: usize,
    rice2: bool,
    partition_order: usize,
    part_count: usize,
    params: [u8; MAX_PARTITIONS],
    bits: u64,
}

fn encode_subframe(writer: &mut BitWriter, samples: &[i64], bps: u8) {
    let n = samples.len();
    let first = samples[0];
    if samples.iter().all(|&s| s == first) {
        // Subframe header: CONSTANT (0b000000), no wasted bits.
        writer.write_bits(0x00, 8);
        writer.write_signed(first, bps);
        return;
    }

    let verbatim_bits = 8u64 + (n as u64) * u64::from(bps);
    let mut best: Option<FixedPlan> = None;
    let mut residuals = Vec::with_capacity(n);

    for order in 0..=MAX_FIXED_ORDER {
        if n <= order {
            continue;
        }
        compute_fixed_residuals(samples, order, &mut residuals);
        if let Some(plan) = find_best_fixed_plan(order, n, bps, &residuals) {
            let better = match &best {
                None => plan.bits < verbatim_bits,
                Some(prev) => plan.bits < prev.bits,
            };
            if better {
                best = Some(plan);
            }
        }
    }

    if let Some(plan) = best {
        compute_fixed_residuals(samples, plan.order, &mut residuals);
        // Subframe header: FIXED(order) = 0b001000 | order, zero pad + wasted flag = 0.
        let header = (0b001000u64 | (plan.order as u64)) << 1;
        writer.write_bits(header, 8);
        for &warmup in &samples[..plan.order] {
            writer.write_signed(warmup, bps);
        }
        // Residual coding method: 0b00 = Rice (4-bit param), 0b01 = Rice2 (5-bit param).
        writer.write_bits(u64::from(plan.rice2), 2);
        writer.write_bits(plan.partition_order as u64, 4);

        let parts = 1usize << plan.partition_order;
        let part_len = n / parts;
        let param_bits = if plan.rice2 { 5 } else { 4 };
        let mut res_idx = 0usize;
        for (p_idx, &k) in plan.params[..plan.part_count].iter().enumerate() {
            let count = if p_idx == 0 {
                part_len - plan.order
            } else {
                part_len
            };
            writer.write_bits(u64::from(k), param_bits);
            let rem_mask = (1u64 << k) - 1;
            for &r in &residuals[res_idx..res_idx + count] {
                let u = zigzag_encode(r);
                let q = u >> k;
                debug_assert!(q <= u32::MAX as u64);
                writer.write_unary(q as u32);
                if k > 0 {
                    writer.write_bits(u & rem_mask, k);
                }
            }
            res_idx += count;
        }
    } else {
        // Subframe header: VERBATIM (0b000001), no wasted bits.
        writer.write_bits(0x02, 8);
        for &s in samples {
            writer.write_signed(s, bps);
        }
    }
}

fn compute_fixed_residuals(samples: &[i64], order: usize, out: &mut Vec<i64>) {
    out.clear();
    match order {
        0 => out.extend_from_slice(samples),
        1 => {
            for i in 1..samples.len() {
                out.push(samples[i] - samples[i - 1]);
            }
        }
        2 => {
            for i in 2..samples.len() {
                out.push(samples[i] - 2 * samples[i - 1] + samples[i - 2]);
            }
        }
        3 => {
            for i in 3..samples.len() {
                out.push(samples[i] - 3 * samples[i - 1] + 3 * samples[i - 2] - samples[i - 3]);
            }
        }
        4 => {
            for i in 4..samples.len() {
                out.push(
                    samples[i] - 4 * samples[i - 1] + 6 * samples[i - 2] - 4 * samples[i - 3]
                        + samples[i - 4],
                );
            }
        }
        _ => unreachable!("FIXED order is always in 0..=4"),
    }
}

fn zigzag_encode(r: i64) -> u64 {
    if r >= 0 {
        (r as u64) << 1
    } else {
        ((-r) as u64) * 2 - 1
    }
}

fn find_best_fixed_plan(order: usize, n: usize, bps: u8, residuals: &[i64]) -> Option<FixedPlan> {
    let mut best: Option<FixedPlan> = None;

    for p_order in 0..=MAX_PARTITION_ORDER {
        let parts = 1usize << p_order;
        if !n.is_multiple_of(parts) {
            continue;
        }
        let part_len = n / parts;
        if part_len <= order {
            continue;
        }

        for &(rice2, max_k, param_bits) in &[(false, 14u8, 4u64), (true, 30u8, 5u64)] {
            let mut total_bits = 8u64 + (order as u64) * u64::from(bps) + 2 + 4;
            let mut params = [0u8; MAX_PARTITIONS];
            let mut res_idx = 0usize;

            for (p_idx, param) in params[..parts].iter_mut().enumerate() {
                let count = if p_idx == 0 {
                    part_len - order
                } else {
                    part_len
                };
                let slice = &residuals[res_idx..res_idx + count];
                let (k, part_bits) = best_rice_param(slice, max_k, param_bits);
                *param = k;
                total_bits = total_bits.saturating_add(part_bits);
                res_idx += count;
            }

            let better = match &best {
                None => true,
                Some(prev) => total_bits < prev.bits,
            };
            if better {
                best = Some(FixedPlan {
                    order,
                    rice2,
                    partition_order: p_order,
                    part_count: parts,
                    params,
                    bits: total_bits,
                });
            }
        }
    }

    best
}

fn best_rice_param(residuals: &[i64], max_k: u8, param_bits: u64) -> (u8, u64) {
    let count = residuals.len() as u64;
    let mut best_k = 0u8;
    let mut best_bits = u64::MAX;

    for k in 0..=max_k {
        let mut bits = param_bits + count.saturating_mul(1 + u64::from(k));
        for &r in residuals {
            let q = zigzag_encode(r) >> k;
            bits = bits.saturating_add(q);
            if bits >= best_bits {
                break;
            }
        }
        if bits < best_bits {
            best_bits = bits;
            best_k = k;
        }
    }

    (best_k, best_bits)
}
