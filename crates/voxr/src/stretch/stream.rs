//! Tempo change of interleaved audio that arrives in pieces.

use super::atempo::validate;
use super::sample::PcmSample;
use super::wsola::Wsola;
use crate::error::{Error, Result};

/// Smallest tempo a [`TempoStream`] accepts: quarter speed.
pub const MIN_STREAM_TEMPO: f64 = 0.25;

/// Largest tempo a [`TempoStream`] accepts: four times the speed.
pub const MAX_STREAM_TEMPO: f64 = 4.0;

/// Changes the tempo of interleaved audio piece by piece, without changing its
/// pitch.
///
/// The output does not depend on how the input is cut into pieces. A tempo of 1
/// passes the samples through. A tempo outside
/// [`MIN_TEMPO`](super::MIN_TEMPO) to [`MAX_TEMPO`](super::MAX_TEMPO) runs as
/// two changes after each other.
///
/// The memory in use does not grow with the length of the signal. Output runs
/// behind the input by about two segments of 42 ms for each change.
pub struct TempoStream<S: PcmSample> {
    channels: u16,
    rate: u32,
    tempo: f64,
    stages: Vec<Wsola<'static, S>>,
}

impl<S: PcmSample> TempoStream<S> {
    /// A stream for audio with `channels` interleaved channels at `rate` Hz.
    ///
    /// Returns [`Error::InvalidArgument`] when `tempo` is outside
    /// [`MIN_STREAM_TEMPO`] to [`MAX_STREAM_TEMPO`], when `rate` is outside
    /// 48 Hz to 768 kHz, or when `channels` is 0.
    pub fn new(channels: u16, rate: u32, tempo: f64) -> Result<Self> {
        if !(MIN_STREAM_TEMPO..=MAX_STREAM_TEMPO).contains(&tempo) {
            return Err(Error::InvalidArgument {
                arg: "tempo",
                reason: format!(
                    "tempo {tempo} is outside [{MIN_STREAM_TEMPO}, {MAX_STREAM_TEMPO}]"
                ),
            });
        }
        validate(0, channels, rate, 1.0)?;
        let mut stream = Self {
            channels,
            rate,
            tempo,
            stages: Vec::new(),
        };
        stream.reset();
        Ok(stream)
    }

    /// Forgets all input, so that the next piece starts a new signal.
    pub fn reset(&mut self) {
        let (count, tempo) = if self.tempo == 1.0 {
            (0, 1.0)
        } else if (super::MIN_TEMPO..=super::MAX_TEMPO).contains(&self.tempo) {
            (1, self.tempo)
        } else {
            (2, self.tempo.sqrt())
        };
        self.stages = (0..count)
            .map(|_| Wsola::new(&[], usize::from(self.channels), self.rate, tempo))
            .collect();
    }

    /// Stretches `input` and adds the frames that are ready to `out`.
    ///
    /// Returns [`Error::InvalidArgument`] when `input` holds a partial frame.
    pub fn process(&mut self, input: &[S], out: &mut Vec<S>) -> Result<()> {
        validate(input.len(), self.channels, self.rate, 1.0)?;
        self.run_from(0, input, out)
    }

    /// Adds the rest of the output to `out` and resets the stream.
    ///
    /// Input shorter than half a segment gives no output.
    pub fn finish(&mut self, out: &mut Vec<S>) -> Result<()> {
        for index in 0..self.stages.len() {
            let mut rest = Vec::new();
            let stage = &mut self.stages[index];
            let limit = 4 * (stage.offered() / stage.segment_len()) + 64;
            let mut passes = 0;
            let mut room = usize::MAX;
            while !stage.drain(&mut room)? {
                passes += 1;
                if passes > limit {
                    return Err(Error::DataError {
                        reason: format!(
                            "the end of a stream at tempo {} did not finish after {limit} \
                             passes; report this input as a bug",
                            self.tempo
                        ),
                    });
                }
            }
            stage.take_output(&mut rest);
            self.run_from(index + 1, &rest, out)?;
        }
        self.reset();
        Ok(())
    }

    /// Runs `input` through the stages from `first` on.
    fn run_from(&mut self, first: usize, input: &[S], out: &mut Vec<S>) -> Result<()> {
        let mut signal = input.to_vec();
        for stage in self.stages.iter_mut().skip(first) {
            stage.append(&signal);
            signal.clear();
            let mut room = usize::MAX;
            // Without a limit on the output, the engine stops only for input.
            let _ = stage.run(&mut room)?;
            stage.take_output(&mut signal);
        }
        out.append(&mut signal);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pitch::{PitchOptions, estimate_pitch};
    use crate::stretch::atempo_interleaved;

    const RATE: u32 = 48_000;

    /// A voice-like tone of 200 Hz with overtones and a slow swell.
    fn voice(frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|n| {
                let t = n as f32 / RATE as f32;
                let swell = 0.6 + 0.4 * (t * 9.0).sin();
                (1..5)
                    .map(|h| (std::f32::consts::TAU * 200.0 * h as f32 * t).sin() / h as f32)
                    .sum::<f32>()
                    * 0.3
                    * swell
            })
            .collect()
    }

    fn in_pieces(stream: &mut TempoStream<f32>, input: &[f32], size: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for piece in input.chunks(size) {
            stream.process(piece, &mut out).expect("process");
        }
        stream.finish(&mut out).expect("finish");
        out
    }

    #[test]
    fn pieces_do_not_change_the_output() {
        let input = voice(RATE as usize);
        for tempo in [0.25, 0.75, 1.0, 2.0, 3.0] {
            let mut stream = TempoStream::new(1, RATE, tempo).expect("stream");
            let whole = in_pieces(&mut stream, &input, input.len());
            for size in [480, 4801] {
                let got = in_pieces(&mut stream, &input, size);
                assert!(got == whole, "tempo {tempo}, pieces of {size}");
            }
        }
    }

    #[test]
    fn length_follows_the_tempo_and_pitch_stays() {
        let input = voice(RATE as usize);
        for tempo in [0.25, 0.5, 1.5, 4.0] {
            let mut stream = TempoStream::new(1, RATE, tempo).expect("stream");
            let got = in_pieces(&mut stream, &input, 960);
            let want = input.len() as f64 / tempo;
            assert!(
                (got.len() as f64 - want).abs() < 8192.0 / tempo.min(1.0),
                "tempo {tempo}: {} frames, about {want} expected",
                got.len()
            );
            let track = estimate_pitch(&got, RATE, PitchOptions::default()).expect("pitch");
            let pitch = track.mean_hz.expect("voiced");
            assert!((pitch - 200.0).abs() < 4.0, "tempo {tempo}: {pitch} Hz");
        }
    }

    #[test]
    fn the_steady_part_equals_atempo() {
        let input = voice(2 * RATE as usize);
        let whole = atempo_interleaved(&input, 1, RATE, 1.5).expect("atempo");
        let mut stream = TempoStream::new(1, RATE, 1.5).expect("stream");
        let mut got = Vec::new();
        for piece in input.chunks(1000) {
            stream.process(piece, &mut got).expect("process");
        }
        assert!(got.len() > RATE as usize);
        assert!(got[..] == whole[..got.len()]);
    }

    #[test]
    fn a_long_signal_keeps_a_small_window() {
        let mut stream = TempoStream::new(2, RATE, 1.25).expect("stream");
        let piece = vec![0.25f32; 9600];
        let mut out = Vec::new();
        for _ in 0..60 {
            out.clear();
            stream.process(&piece, &mut out).expect("process");
        }
        assert!(stream.stages[0].held_frames() < 40_000);
    }

    #[test]
    fn bad_arguments_are_refused() {
        for tempo in [0.2, 4.1, f64::NAN] {
            assert!(TempoStream::<f32>::new(1, RATE, tempo).is_err());
        }
        assert!(TempoStream::<f32>::new(0, RATE, 1.0).is_err());
        assert!(TempoStream::<f32>::new(1, 0, 1.0).is_err());
        let mut stream = TempoStream::new(2, RATE, 1.5).expect("stream");
        assert!(stream.process(&[0.0f32; 3], &mut Vec::new()).is_err());
    }
}
