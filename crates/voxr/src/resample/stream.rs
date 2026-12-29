//! [`resample`](super::resample) for interleaved audio that arrives in pieces.

use rubato::Resampler;
use rubato::audioadapter_buffers::direct::InterleavedSlice;

use super::sinc::{CHUNK_FRAMES, Converter, DEFAULT_TAPS_PER_PHASE, rubato_error};
use crate::error::{Error, Result};

/// Highest rate a [`StreamResampler`] accepts, in Hz.
const MAX_RATE: u32 = 768_000;

/// Most channels a [`StreamResampler`] accepts.
const MAX_CHANNELS: u16 = 64;

/// Converts the sample rate of interleaved `f32` audio piece by piece.
///
/// The output does not depend on how the input is cut into pieces. For one
/// channel it equals [`resample`](super::resample) of the whole signal. Output
/// runs behind the input by about 1100 input frames, until
/// [`finish`](Self::finish) gives the rest.
///
/// Unlike [`resample`](super::resample), this accepts rates that share no common
/// factor. A player can so play audio at another speed and pitch: a source rate
/// of `rate * speed` gives audio that is `speed` times faster.
pub struct StreamResampler {
    from_rate: u32,
    to_rate: u32,
    channels: usize,
    /// `None` for equal rates.
    converter: Option<Converter>,
    /// Interleaved input that does not fill a chunk yet.
    pending: Vec<f32>,
    /// Output frames still to drop, so that output starts with the input.
    trim: usize,
    frames_in: u64,
    frames_out: u64,
}

impl StreamResampler {
    /// A converter from `from_rate` to `to_rate` for audio with `channels`
    /// interleaved channels.
    ///
    /// Returns [`Error::InvalidArgument`] when a rate is 0 or above 768 kHz, when
    /// `channels` is 0 or above 64, or when the downward ratio needs a filter
    /// table above [`MAX_FILTER_TAPS`](super::MAX_FILTER_TAPS).
    pub fn new(from_rate: u32, to_rate: u32, channels: u16) -> Result<Self> {
        for (arg, rate) in [("from_rate", from_rate), ("to_rate", to_rate)] {
            if !(1..=MAX_RATE).contains(&rate) {
                return Err(Error::InvalidArgument {
                    arg,
                    reason: format!("sample rate {rate} Hz is outside [1, {MAX_RATE}] Hz"),
                });
            }
        }
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: format!("channel count {channels} is outside [1, {MAX_CHANNELS}]"),
            });
        }
        let channels = usize::from(channels);
        let converter = if from_rate == to_rate {
            None
        } else {
            Some(Converter::new(
                from_rate,
                to_rate,
                DEFAULT_TAPS_PER_PHASE,
                channels,
            )?)
        };
        let mut stream = Self {
            from_rate,
            to_rate,
            channels,
            converter,
            pending: Vec::new(),
            trim: 0,
            frames_in: 0,
            frames_out: 0,
        };
        stream.reset();
        Ok(stream)
    }

    /// Forgets all input, so that the next piece starts a new signal.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.frames_in = 0;
        self.frames_out = 0;
        if let Some(converter) = &mut self.converter {
            converter.resampler.reset();
            self.trim = converter.resampler.output_delay() + converter.skip;
            self.pending.resize(converter.lead * self.channels, 0.0);
        }
    }

    /// Converts `input` and adds the frames that are ready to `out`.
    ///
    /// Returns [`Error::InvalidArgument`] when `input` holds a partial frame.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        if !input.len().is_multiple_of(self.channels) {
            return Err(Error::InvalidArgument {
                arg: "input",
                reason: format!(
                    "{} samples do not split into whole frames of {} channels",
                    input.len(),
                    self.channels
                ),
            });
        }
        if self.converter.is_none() {
            out.extend_from_slice(input);
            return Ok(());
        }
        self.frames_in += (input.len() / self.channels) as u64;
        self.pending.extend_from_slice(input);
        self.convert_pending(out)
    }

    /// Adds the rest of the output to `out` and resets the converter.
    ///
    /// The whole output holds `ceil(frames * to_rate / from_rate)` frames.
    pub fn finish(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let Some(converter) = &self.converter else {
            return Ok(());
        };
        let total = u128::from(self.frames_in) * u128::from(self.to_rate);
        let total = u64::try_from(total.div_ceil(u128::from(self.from_rate))).unwrap_or(u64::MAX);
        let start = out.len();
        let before = self.frames_out;
        let mut zeros = converter.tail;
        while self.frames_out < total {
            let fill = (self.pending.len() / self.channels + zeros).next_multiple_of(CHUNK_FRAMES);
            self.pending.resize(fill * self.channels, 0.0);
            self.convert_pending(out)?;
            zeros = 1;
        }
        let wanted = usize::try_from(total.saturating_sub(before)).unwrap_or(usize::MAX);
        out.truncate(start.saturating_add(wanted.saturating_mul(self.channels)));
        self.reset();
        Ok(())
    }

    /// Converts the full chunks of `pending`.
    fn convert_pending(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let Some(converter) = &mut self.converter else {
            return Ok(());
        };
        let failed = |what: &str, err: &dyn std::fmt::Display| {
            rubato_error(what, converter.sinc_len, self.from_rate, self.to_rate, err)
        };
        let chunk = CHUNK_FRAMES * self.channels;
        let mut done = 0;
        for piece in self.pending.chunks_exact(chunk) {
            let input = InterleavedSlice::new(piece, self.channels, CHUNK_FRAMES)
                .map_err(|e| failed("wrap the input", &e))?;
            let made = converter
                .resampler
                .process(&input, None)
                .map_err(|e| failed("resample", &e))?
                .take_data();
            let frames = made.len() / self.channels;
            let skip = self.trim.min(frames);
            self.trim -= skip;
            self.frames_out += (frames - skip) as u64;
            out.extend_from_slice(&made[skip * self.channels..]);
            done += chunk;
        }
        self.pending.drain(..done);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::resample;

    fn noise(frames: usize) -> Vec<f32> {
        let mut seed = 0x2545_f491_u32;
        (0..frames)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32) - 0.5
            })
            .collect()
    }

    fn in_pieces(
        stream: &mut StreamResampler,
        input: &[f32],
        sizes: &[usize],
        channels: usize,
    ) -> Vec<f32> {
        let mut out = Vec::new();
        let mut rest = input;
        for size in sizes.iter().cycle() {
            if rest.is_empty() {
                break;
            }
            let (piece, later) = rest.split_at((size * channels).min(rest.len()));
            stream.process(piece, &mut out).expect("process");
            rest = later;
        }
        stream.finish(&mut out).expect("finish");
        out
    }

    #[test]
    fn pieces_give_the_samples_of_the_whole_signal() {
        let input = noise(20_011);
        for (from, to) in [
            (44_100, 48_000),
            (48_000, 44_100),
            (22_050, 48_000),
            (96_000, 48_000),
            (8_000, 48_000),
        ] {
            let whole = resample(&input, from, to).expect("resample");
            let mut stream = StreamResampler::new(from, to, 1).expect("stream");
            for sizes in [&[1usize, 700, 13][..], &[4096], &[20_011]] {
                // The second and third round also check the reset.
                let got = in_pieces(&mut stream, &input, sizes, 1);
                assert_eq!(got, whole, "{from} to {to}, pieces {sizes:?}");
            }
        }
    }

    #[test]
    fn channels_stay_apart() {
        let left = noise(5_000);
        let right: Vec<f32> = left.iter().rev().copied().collect();
        let both: Vec<f32> = left
            .iter()
            .zip(&right)
            .flat_map(|(&l, &r)| [l, r])
            .collect();
        let mut stream = StreamResampler::new(44_100, 48_000, 2).expect("stream");
        let got = in_pieces(&mut stream, &both, &[333], 2);
        for (channel, input) in [left, right].iter().enumerate() {
            let want = resample(input, 44_100, 48_000).expect("resample");
            let one: Vec<f32> = got.iter().skip(channel).step_by(2).copied().collect();
            // rubato sums in another order for two channels.
            assert_eq!(one.len(), want.len());
            assert!(one.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }

    #[test]
    fn short_empty_and_equal_rate_signals_keep_their_length() {
        let mut stream = StreamResampler::new(44_100, 48_000, 1).expect("stream");
        assert!(in_pieces(&mut stream, &[], &[1], 1).is_empty());
        assert_eq!(in_pieces(&mut stream, &[0.5; 10], &[3], 1).len(), 11);
        let mut same = StreamResampler::new(48_000, 48_000, 1).expect("stream");
        assert_eq!(in_pieces(&mut same, &[0.5; 10], &[3], 1), [0.5; 10]);
    }

    #[test]
    fn rates_without_a_common_factor_work() {
        let mut stream = StreamResampler::new(44_101, 48_000, 1).expect("stream");
        let got = in_pieces(&mut stream, &noise(44_101), &[1000], 1);
        assert_eq!(got.len(), 48_000);
    }

    #[test]
    fn bad_arguments_are_refused() {
        for (from, to, channels) in [
            (0, 48_000, 1),
            (48_000, 0, 1),
            (48_000, 768_001, 1),
            (48_000, 44_100, 0),
            (48_000, 44_100, 65),
        ] {
            assert!(StreamResampler::new(from, to, channels).is_err());
        }
        let mut stream = StreamResampler::new(44_100, 48_000, 2).expect("stream");
        assert!(stream.process(&[0.0; 3], &mut Vec::new()).is_err());
    }
}
