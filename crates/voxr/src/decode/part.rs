//! One audio stream of a file: its decoder, and the frames to trim from it.

use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_AAC, CODEC_ID_ALAC, CODEC_ID_FLAC, CODEC_ID_OPUS, CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::units::{TimeBase, Timestamp};

use super::frames::{IntScale, push_frame};
use super::layout::ffmpeg_layout;
use super::opus::pre_skip;
use super::stream::{
    SBR_CORE_MAX, bad, codecs, decodable, refuse_huge_packet, refuse_wide_flac, spec_change,
    symphonia_error, unsupported,
};
use super::trims::{Edit, Trims};
use crate::error::Result;

/// What [`Part::decode_next`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// One decoded packet of `frames` frames.
    Packet {
        /// The packet's time stamp in ticks of [`Part::time_base`].
        pts: Timestamp,
        frames: usize,
    },
    /// The file ended.
    End,
    /// The next stream of a joined file starts, with its own headers.
    NextPart,
}

/// The frames of a decoded stream that play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Window {
    /// Frames to drop at the start.
    pub(super) skip: usize,
    /// Frames to keep after `skip`. `None` keeps all but `padding`.
    pub(super) keep: Option<usize>,
    /// Frames to drop at the end when `keep` names no length.
    padding: usize,
}

impl Window {
    /// The frames that `edit` plays, at `rate`.
    fn of_edit(edit: &Edit, rate: u32) -> Self {
        Self {
            skip: edit.skip_frames(rate),
            keep: edit.keep_frames(rate),
            padding: 0,
        }
    }

    /// End of the frames that play, when `frames` are decoded so far. Until
    /// the stream is `complete`, `padding` can still turn out to start here.
    pub(super) fn end(&self, frames: usize, complete: bool) -> usize {
        let end = match self.keep {
            Some(keep) => self.skip.saturating_add(keep).min(frames),
            None => frames.saturating_sub(self.padding),
        };
        if complete {
            end.max(self.skip.min(frames))
        } else {
            end
        }
    }
}

/// The audio track that a demuxer is at, with its decoder.
pub(super) struct Part {
    track_id: u32,
    pub(super) time_base: Option<TimeBase>,
    /// Frames the header declares, without priming and padding.
    pub(super) declared_frames: Option<u64>,
    decoder: Box<dyn AudioDecoder>,
    trims: Trims,
    /// The MP4 edit that plays, when the track has any.
    pub(super) edit: usize,
    int_scale: IntScale,
    /// Play the core of an AAC stream that can carry SBR.
    play_aac_core: bool,
    opus: bool,
    vorbis: bool,
    aac: bool,
    /// Every packet decodes on its own.
    pub(super) lossless: bool,
    delay: usize,
    padding: usize,
    /// The rate and channels the decoded audio carries.
    spec: Option<(u32, usize)>,
    /// The ffmpeg layout, and the plane each interleaved channel reads.
    layout: Option<(Option<u64>, Vec<usize>)>,
    /// The frames the first decoded packet yields.
    first_packet: Option<usize>,
}

impl Part {
    /// Prepare the stream `format` is at.
    pub(super) fn open(
        format: &dyn FormatReader,
        trims: Trims,
        int_scale: IntScale,
        play_aac_core: bool,
    ) -> Result<Self> {
        // The default audio track when it decodes, else the first audio track
        // that does: a video file's default track is its picture.
        let (track, codec_params) = format
            .default_track(TrackType::Audio)
            .and_then(decodable)
            .or_else(|| format.tracks().iter().find_map(decodable))
            .ok_or_else(|| {
                unsupported("audio file has no audio track symphonia decodes".to_string())
            })?;

        refuse_huge_packet(&codec_params)?;

        // Gapless off: the decoder yields every frame, priming and padding
        // included, and the trims below cut them as ffmpeg does.
        let decoder = codecs()
            .make_audio_decoder(
                &codec_params,
                &AudioDecoderOptions::default().gapless(false),
            )
            .map_err(|e| {
                let what = format!(
                    "creating the {} decoder",
                    codecs()
                        .get_audio_decoder(codec_params.codec)
                        .map_or("audio", |d| d.codec.info.short_name)
                );
                symphonia_error(&what, e)
            })?;
        refuse_wide_flac(decoder.codec_params())?;
        let codec = codec_params.codec;
        let opus = codec == CODEC_ID_OPUS;
        let pcm = decoder.codec_info().short_name.starts_with("pcm");
        // What ffmpeg drops: the encoder's priming at the start (Opus pre-skip,
        // an MP3's LAME delay, a Matroska codec delay), and its padding at the
        // end (the demuxer's padding, a WebM's discard padding), or all that
        // an MP4's edits leave out. The demuxer's own per-packet trims are not
        // read: they disagree across demuxers.
        let delay = if opus {
            pre_skip(&codec_params, track.delay)
        } else {
            track.delay.map_or(0, |d| d as usize)
        };
        Ok(Self {
            track_id: track.id,
            time_base: track.time_base,
            // symphonia takes an Ogg Opus length from the last page, whose
            // position counts the pre-skip.
            declared_frames: track.num_frames.map(|frames| match track.delay {
                Some(delay) if opus => frames.saturating_sub(u64::from(delay)),
                _ => frames,
            }),
            decoder,
            trims,
            edit: 0,
            int_scale,
            play_aac_core,
            opus,
            vorbis: codec == CODEC_ID_VORBIS,
            aac: codec == CODEC_ID_AAC,
            lossless: pcm || codec == CODEC_ID_FLAC || codec == CODEC_ID_ALAC,
            delay,
            padding: track.padding.map_or(0, |p| p as usize),
            spec: None,
            layout: None,
            first_packet: None,
        })
    }

    /// The track that plays.
    pub(super) fn track_id(&self) -> u32 {
        self.track_id
    }

    /// Rate and channels, known after the first packet with audio.
    pub(super) fn spec(&self) -> Option<(u32, u16)> {
        let (rate, channels) = self.spec?;
        Some((rate, u16::try_from(channels).ok()?))
    }

    /// The ffmpeg channel layout, known after the first packet with audio.
    pub(super) fn layout(&self) -> Option<u64> {
        self.layout.as_ref().and_then(|(mask, _)| *mask)
    }

    /// Forget the audio before a jump in the file.
    pub(super) fn reset_decoder(&mut self) {
        self.decoder.reset();
    }

    /// Decode the next packet that yields audio to the end of `samples`.
    pub(super) fn decode_next(
        &mut self,
        format: &mut dyn FormatReader,
        samples: &mut Vec<f32>,
    ) -> Result<Step> {
        loop {
            let packet = match format.next_packet() {
                Ok(Some(p)) => p,
                Ok(None) => return Ok(Step::End),
                // The next stream of a joined file starts, with its own headers.
                Err(SymphoniaError::ResetRequired) => return Ok(Step::NextPart),
                // A file cut short mid-packet ends at its last whole packet.
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(Step::End);
                }
                Err(e) => return Err(symphonia_error("reading packet", e)),
            };
            if packet.track_id != self.track_id {
                continue;
            }
            let audio = match self.decoder.decode(&packet) {
                Ok(a) => a,
                Err(SymphoniaError::DecodeError(_)) => continue, // skip corrupt frames
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(Step::End);
                }
                Err(e) => return Err(symphonia_error("decoding packet", e)),
            };
            let here = (audio.spec().rate(), audio.spec().channels().count());
            match self.spec {
                None => {
                    if here.0 == 0 || here.1 == 0 {
                        continue;
                    }
                    let can_carry_sbr = self.aac
                        && here.0 <= SBR_CORE_MAX
                        && self.trims.media_scale != Some(here.0);
                    if can_carry_sbr && !self.play_aac_core {
                        return Err(unsupported(format!(
                            "AAC at a core rate of {} Hz can carry SBR (HE-AAC), which symphonia does not decode: it would play at half the rate. Decode it with another decoder",
                            here.0
                        )));
                    }
                    if u16::try_from(here.1).is_err() {
                        return Err(bad(format!(
                            "audio file declares {} channels, too many",
                            here.1
                        )));
                    }
                    self.spec = Some(here);
                }
                Some(s) if s != here => return Err(spec_change(s, here)),
                Some(_) => {}
            }
            let wav = self.trims.wav;
            let (_, order) = self.layout.get_or_insert_with(|| match wav {
                // A WAV file's planes are its channels in file order.
                Some(header) => (header.layout, (0..here.1).collect()),
                None => ffmpeg_layout(audio.spec().channels(), here.1),
            });
            let frames = audio.frames();
            self.first_packet.get_or_insert(frames);
            push_frame(&audio, order, self.int_scale, 0, frames, samples);
            return Ok(Step::Packet {
                pts: packet.pts,
                frames,
            });
        }
    }

    /// The frames that play now: those of the present MP4 edit, else all but
    /// priming and padding. Known after the first packet with audio.
    pub(super) fn window(&self) -> Window {
        let rate = self.rate();
        if let Some(edit) = self.trims.edits.get(self.edit) {
            return Window::of_edit(edit, rate);
        }
        let at_rate = |ns: u64| {
            usize::try_from((u128::from(ns) * u128::from(rate) + 500_000_000) / 1_000_000_000)
                .unwrap_or(usize::MAX)
        };
        let mkv = self.trims.matroska.unwrap_or_default();
        // Opus primes by its pre-skip, which a Matroska codec delay repeats.
        // Vorbis's first packet yields its first window, which ffmpeg's
        // decoder drops. A Matroska codec delay is not applied on top.
        let skip = if self.opus {
            self.delay
        } else if self.vorbis {
            self.delay.max(self.first_packet.unwrap_or(0))
        } else {
            self.delay.max(at_rate(mkv.codec_delay_ns))
        };
        Window {
            skip,
            keep: None,
            padding: self.padding.saturating_add(at_rate(mkv.discard_ns)),
        }
    }

    /// Whether an MP4 edit list says what plays.
    pub(super) fn has_edits(&self) -> bool {
        !self.trims.edits.is_empty()
    }

    /// Every window of the stream, in the order they play.
    pub(super) fn windows(&self) -> Vec<Window> {
        if self.has_edits() {
            self.edit_windows().collect()
        } else {
            vec![self.window()]
        }
    }

    /// Whether another MP4 edit plays after the present one.
    pub(super) fn has_next_edit(&self) -> bool {
        self.edit + 1 < self.trims.edits.len()
    }

    /// The MP4 edit that plays `frame`, and the frames that the edits before it
    /// play. `None` when only decoding tells: an edit can go past the end of
    /// the track, and then plays less than it says.
    pub(super) fn edit_at(&self, frame: u64) -> Option<(usize, u64)> {
        let mut before = 0;
        for (index, window) in self.edit_windows().enumerate() {
            let Some(keep) = window.keep.map(|keep| keep as u64) else {
                return Some((index, before));
            };
            if frame - before < keep {
                return Some((index, before));
            }
            if (window.skip as u64).saturating_add(keep) > self.declared_frames? {
                return None;
            }
            before += keep;
        }
        None
    }

    /// Frames that the MP4 edits say they play. `None` without edits, and when
    /// the last one plays to the end of a track of unknown length.
    pub(super) fn edited_frames(&self) -> Option<u64> {
        if !self.has_edits() {
            return None;
        }
        self.edit_windows().try_fold(0, |sum: u64, window| {
            let frames = match window.keep {
                Some(keep) => keep as u64,
                None => self.declared_frames?.saturating_sub(window.skip as u64),
            };
            Some(sum.saturating_add(frames))
        })
    }

    fn edit_windows(&self) -> impl Iterator<Item = Window> {
        let rate = self.rate();
        self.trims
            .edits
            .iter()
            .map(move |edit| Window::of_edit(edit, rate))
    }

    fn rate(&self) -> u32 {
        self.spec.map_or(0, |(rate, _)| rate)
    }
}
