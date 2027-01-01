//! Reading an audio file piece by piece, with seeking.

use std::io::{Read, Seek, SeekFrom};

use symphonia::core::formats::{FormatReader, SeekMode, SeekTo};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::units::{TimeBase, Timestamp};

use super::frames::IntScale;
use super::part::{Part, Step};
use super::stream::{bad, open_format, spec_change, unsupported};
use super::trims::Trims;
use crate::error::Result;

/// Audio decoded and dropped before the target of a seek, in milliseconds. Lossy
/// decoders need the packets before a position to give the right samples there:
/// Opus asks for 80 ms, and an MP3 packet can use data of the nine before it.
const PREROLL_MS: u64 = 260;

/// An MP4 edit that starts at most this far ahead is reached by decoding, and
/// one further off by a jump.
const DECODE_AHEAD_SECS: usize = 2;

/// The most often MP4 edits may open the file again in one pass. A small file
/// can hold a long list of edits that no jump reaches.
const MAX_REOPENS: u32 = 16;

/// How [`AudioReader::open`] reads a file.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioReaderOptions<'h> {
    /// File extension without its dot, such as `"mp3"`. It helps to tell formats
    /// apart.
    pub hint: Option<&'h str>,
    /// Play AAC at a core rate of 24 kHz or less, although it can carry SBR
    /// (HE-AAC). A stream that does carry SBR then plays without its upper
    /// frequencies and at half its rate. Without this, such a file gives
    /// [`Error::Unsupported`](crate::Error::Unsupported).
    pub play_aac_core: bool,
}

/// Reads the audio of a file piece by piece, without loading the file.
///
/// The samples and their trims are those of [`decode_audio`](super::decode_audio).
/// It reads the same container files. The telephony formats (AMR, G.722, G.729)
/// are not containers, so only [`decode_audio`](super::decode_audio) reads
/// them. A WAV file that is cut short plays up to its end.
///
/// ```no_run
/// # fn main() -> voxr::Result<()> {
/// let file = std::fs::File::open("song.mp3")?;
/// let mut reader = voxr::AudioReader::open(file, voxr::AudioReaderOptions::default())?;
/// // Start one minute into the song.
/// reader.seek(60 * u64::from(reader.sample_rate()))?;
/// let mut samples = Vec::new();
/// while reader.read(&mut samples)? > 0 {
///     // Play `samples`.
///     samples.clear();
/// }
/// # Ok(())
/// # }
/// ```
pub struct AudioReader<'a> {
    /// `None` only after an error while the file opened again.
    format: Option<Box<dyn FormatReader + 'a>>,
    trims: Trims,
    hint: Option<String>,
    play_aac_core: bool,
    part: Part,
    sample_rate: u32,
    channels: u16,
    layout: Option<u64>,
    /// Frames that the streams of a joined file before this one played, or the
    /// edits of an MP4 track before the present one.
    base: u64,
    /// Decoded samples that did not play yet.
    held: Vec<f32>,
    /// Frame of the stream, priming included, that `held` starts at.
    held_at: usize,
    /// Time stamp, in frames, of the first frame of the stream.
    origin: i64,
    /// Frames before this one do not play. Counts from the start of the stream.
    play_from: usize,
    /// The stream has no more packets.
    ended: bool,
    /// Another stream follows this one.
    another: bool,
    /// Times that MP4 edits opened the file again since the last seek.
    reopened: u32,
}

/// A file and its length, for symphonia.
struct Source<R> {
    inner: R,
    len: u64,
}

impl<R: Read> Read for Source<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<R: Seek> Seek for Source<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl<R: Read + Seek + Send + Sync> MediaSource for Source<R> {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.len)
    }
}

/// `pts` in ticks of `base` as frames at `rate`, rounded.
fn ticks_to_frames(pts: i64, base: TimeBase, rate: u32) -> i64 {
    let num = i128::from(pts) * i128::from(base.numer.get()) * i128::from(rate);
    let den = i128::from(base.denom.get());
    i64::try_from((num + den / 2).div_euclid(den)).unwrap_or(i64::MAX)
}

/// `frames` at `rate` as ticks of `base`, rounded down.
fn frames_to_ticks(frames: i64, base: TimeBase, rate: u32) -> i64 {
    let num = i128::from(frames) * i128::from(base.denom.get());
    let den = i128::from(base.numer.get()) * i128::from(rate.max(1));
    i64::try_from(num.div_euclid(den)).unwrap_or(i64::MAX)
}

impl<'a> AudioReader<'a> {
    /// Open the first audio track of the file that `source` holds.
    ///
    /// Returns [`Error::Unsupported`](crate::Error::Unsupported) for a format or
    /// codec that voxr does not decode, and
    /// [`Error::InvalidArgument`](crate::Error::InvalidArgument) for a file that
    /// does not read or holds no audio.
    pub fn open<R: Read + Seek + Send + Sync + 'a>(
        mut source: R,
        options: AudioReaderOptions<'_>,
    ) -> Result<Self> {
        let len = source.seek(SeekFrom::End(0))?;
        source.rewind()?;
        let mut head = Vec::new();
        source.by_ref().take(12).read_to_end(&mut head)?;
        let trims = Trims::of(&mut source, &head, options.hint);
        source.rewind()?;
        let stream =
            MediaSourceStream::new(Box::new(Source { inner: source, len }), Default::default());
        let format = open_format(stream, options.hint)?;
        let part = Part::open(
            format.as_ref(),
            trims.clone(),
            IntScale::FullScale,
            options.play_aac_core,
        )?;
        let mut reader = Self {
            format: Some(format),
            trims,
            hint: options.hint.map(str::to_owned),
            play_aac_core: options.play_aac_core,
            part,
            sample_rate: 0,
            channels: 0,
            layout: None,
            base: 0,
            held: Vec::new(),
            held_at: 0,
            origin: 0,
            play_from: 0,
            ended: false,
            another: false,
            reopened: 0,
        };
        reader.start_part()?;
        if reader.sample_rate == 0 {
            return Err(bad("decoded audio is empty".to_string()));
        }
        Ok(reader)
    }

    /// Sample rate in Hz.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Number of interleaved channels.
    #[must_use]
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// The ffmpeg channel layout bitmask (`AV_CH_*`), when the file names one.
    #[must_use]
    pub fn layout(&self) -> Option<u64> {
        self.layout
    }

    /// Length in frames as the file declares it. `None` when the file does not
    /// say. A raw AAC file (`.aac`) and an MP3 file without a length header give
    /// an estimate. [`measure`](Self::measure) finds the exact length. For a joined Ogg file this
    /// counts the present stream only.
    #[must_use]
    pub fn frames(&self) -> Option<u64> {
        self.part
            .edited_frames()
            .or(self.part.declared_frames)
            .filter(|frames| *frames > 0)
    }

    /// Frame that the next [`read`](Self::read) starts with.
    #[must_use]
    pub fn position(&self) -> u64 {
        let at = self.play_from.saturating_sub(self.part.window().skip);
        self.base + at as u64
    }

    /// Find the length in frames by decoding the whole file. The position stays.
    pub fn measure(&mut self) -> Result<u64> {
        let position = self.position();
        let mut dropped = Vec::new();
        while self.read(&mut dropped)? > 0 {
            dropped.clear();
        }
        let frames = self.position();
        self.seek(position)?;
        Ok(frames)
    }

    /// Decode the next piece to the end of `out` and return its number of
    /// frames. 0 means the end of the file.
    pub fn read(&mut self, out: &mut Vec<f32>) -> Result<usize> {
        loop {
            let frames = self.take_ready(out);
            if frames > 0 {
                return Ok(frames);
            }
            if !self.ended && !self.edit_over() {
                self.decode_packet()?;
            } else if self.part.has_next_edit() {
                self.next_edit()?;
            } else if self.another {
                self.next_part()?;
            } else {
                return Ok(0);
            }
        }
    }

    /// Continue at `frame`. A frame past the end gives the end of the file.
    ///
    /// The position is exact for every format whose time stamps count frames.
    /// Matroska and WebM count milliseconds, so there it can be off by one.
    pub fn seek(&mut self, frame: u64) -> Result<()> {
        if frame == self.position() {
            return Ok(());
        }
        self.reopened = 0;
        if !self.jump(frame) {
            self.restart(0, 0)?;
        }
        // Only a restart is not at `frame` now. It decodes up to there.
        while self.position() < frame {
            self.drop_played();
            let target = usize::try_from(frame - self.position()).unwrap_or(usize::MAX);
            let ready = self.ready_frames().min(target);
            if ready > 0 {
                self.play_from += ready;
                continue;
            }
            if !self.ended && !self.edit_over() {
                self.decode_packet()?;
            } else if self.part.has_next_edit() {
                self.next_edit()?;
            } else if self.another {
                self.next_part()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Jump to `frame` with the demuxer. `false` when only a restart gets there.
    fn jump(&mut self, frame: u64) -> bool {
        let (edit, base) = match self.part.edit_at(frame) {
            Some(at) => at,
            None if !self.part.has_edits() && self.base == 0 => (0, 0),
            None => return false,
        };
        self.part.edit = edit;
        self.base = base;
        usize::try_from(frame - base)
            .ok()
            .and_then(|frame| frame.checked_add(self.part.window().skip))
            .is_some_and(|target| self.jump_in_part(target))
    }

    /// Jump to frame `target` of the stream, priming included. `false` leaves
    /// the reader at no place: a restart must follow.
    fn jump_in_part(&mut self, target: usize) -> bool {
        let (Some(base), Some(format)) = (self.part.time_base, self.format.as_mut()) else {
            return false;
        };
        let preroll = if self.part.lossless {
            0
        } else {
            (u64::from(self.sample_rate) * PREROLL_MS / 1000) as usize
        };
        let Some(start) = target.checked_sub(preroll).filter(|start| *start > 0) else {
            return false;
        };
        let at = i64::try_from(start)
            .unwrap_or(i64::MAX)
            .saturating_add(self.origin);
        let to = SeekTo::Timestamp {
            ts: Timestamp::new(frames_to_ticks(at, base, self.sample_rate)),
            track_id: self.part.track_id(),
        };
        if format.seek(SeekMode::Accurate, to).is_err() {
            return false;
        }
        self.part.reset_decoder();
        self.held.clear();
        self.held_at = 0;
        self.ended = false;
        self.another = false;
        let rate = self.sample_rate;
        // Time stamps give the place until the target, because the decoder can
        // drop packets that need audio from before the jump.
        while self.held_at + self.held_frames() <= target {
            self.held.clear();
            let Some(format) = self.format.as_mut() else {
                return false;
            };
            let Ok(Step::Packet { pts, .. }) =
                self.part.decode_next(format.as_mut(), &mut self.held)
            else {
                return false;
            };
            let place = ticks_to_frames(pts.get(), base, rate).saturating_sub(self.origin);
            // A place past the target is a jump that landed wrong.
            match usize::try_from(place) {
                Ok(place) if place <= target => self.held_at = place,
                _ => return false,
            }
        }
        self.play_from = target;
        self.drop_played();
        true
    }

    /// Open the file again and go to the start of MP4 edit `edit`, before which
    /// `base` frames play. Both are 0 for the start of the file.
    fn restart(&mut self, edit: usize, base: u64) -> Result<()> {
        let format = self
            .format
            .take()
            .ok_or_else(|| bad("the file did not open again after an error".to_string()))?;
        let mut stream = format.into_inner();
        stream.rewind()?;
        let format = open_format(stream, self.hint.as_deref())?;
        self.part = Part::open(
            format.as_ref(),
            self.trims.clone(),
            IntScale::FullScale,
            self.play_aac_core,
        )?;
        self.format = Some(format);
        self.part.edit = edit;
        self.base = base;
        self.start_part()
    }

    /// Go on with the next edit of an MP4 track.
    fn next_edit(&mut self) -> Result<()> {
        let base = self.position();
        self.part.edit += 1;
        let start = self.part.window().skip;
        let near = start
            .checked_sub(self.held_at)
            .is_some_and(|gap| gap <= self.sample_rate as usize * DECODE_AHEAD_SECS);
        if !near && self.reopened == MAX_REOPENS {
            self.part.edit -= 1;
            return Err(unsupported(format!(
                "the edit list needs the file opened again more than {MAX_REOPENS} times"
            )));
        }
        self.base = base;
        if near {
            self.play_from = start;
        } else if !self.jump_in_part(start) {
            self.reopened += 1;
            self.restart(self.part.edit, base)?;
        }
        Ok(())
    }

    /// Go on with the next stream of a joined file.
    fn next_part(&mut self) -> Result<()> {
        self.base = self.position();
        let format = self
            .format
            .as_ref()
            .ok_or_else(|| bad("the file did not open again after an error".to_string()))?;
        self.part = Part::open(
            format.as_ref(),
            self.trims.clone(),
            IntScale::FullScale,
            self.play_aac_core,
        )?;
        self.start_part()
    }

    /// Decode the first packets of a stream, which name its format and trims.
    fn start_part(&mut self) -> Result<()> {
        self.held.clear();
        self.held_at = 0;
        self.play_from = 0;
        self.ended = false;
        self.another = false;
        self.decode_packet()?;
        // The second packet shows how time stamps and decoded frames relate: a
        // time stamp counts no frames for the first packet of some codecs.
        let first = self.held_frames();
        let second = self.decode_packet()?;
        let Some((rate, channels)) = self.part.spec() else {
            return Ok(());
        };
        if self.sample_rate == 0 {
            (self.sample_rate, self.channels) = (rate, channels);
            self.layout = self.part.layout();
        } else if (self.sample_rate, self.channels) != (rate, channels) {
            return Err(spec_change(
                (self.sample_rate, usize::from(self.channels)),
                (rate, usize::from(channels)),
            ));
        }
        self.origin = match (second, self.part.time_base) {
            (Some(pts), Some(base)) => {
                let at = ticks_to_frames(pts.get(), base, rate);
                at.saturating_sub(i64::try_from(first).unwrap_or(i64::MAX))
            }
            _ => 0,
        };
        self.play_from = self.part.window().skip;
        self.drop_played();
        Ok(())
    }

    /// Decode one packet into `held` and return its time stamp.
    fn decode_packet(&mut self) -> Result<Option<Timestamp>> {
        if self.ended {
            return Ok(None);
        }
        let format = self
            .format
            .as_mut()
            .ok_or_else(|| bad("the file did not open again after an error".to_string()))?;
        match self.part.decode_next(format.as_mut(), &mut self.held)? {
            Step::Packet { pts, .. } => Ok(Some(pts)),
            step => {
                self.ended = true;
                self.another = step == Step::NextPart;
                Ok(None)
            }
        }
    }

    /// Whether an MP4 edit ends in the audio decoded so far. The track can go on
    /// after it, but none of that plays.
    fn edit_over(&self) -> bool {
        let window = self.part.window();
        window.keep.is_some_and(|keep| {
            self.held_at + self.held_frames() >= window.skip.saturating_add(keep)
        })
    }

    fn held_frames(&self) -> usize {
        self.held.len() / usize::from(self.part.spec().map_or(1, |(_, channels)| channels))
    }

    /// Decoded frames from `play_from` on that are not padding.
    fn ready_frames(&self) -> usize {
        let decoded = self.held_at + self.held_frames();
        self.part
            .window()
            .end(decoded, self.ended)
            .saturating_sub(self.play_from)
    }

    fn take_ready(&mut self, out: &mut Vec<f32>) -> usize {
        self.drop_played();
        let frames = self.ready_frames();
        if frames == 0 || self.play_from < self.held_at {
            return 0;
        }
        out.extend(self.held.drain(..frames * usize::from(self.channels)));
        self.held_at += frames;
        self.play_from += frames;
        frames
    }

    /// Free the held samples before `play_from`.
    fn drop_played(&mut self) {
        let frames = self
            .play_from
            .saturating_sub(self.held_at)
            .min(self.held_frames());
        let channels = self.held.len() / self.held_frames().max(1);
        self.held.drain(..frames * channels);
        self.held_at += frames;
    }
}
