//! Integration tests for WebM, Matroska (MKV), and MP4 Opus audio muxing.

use std::f64::consts::TAU;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use tempfile::Builder;
use voxr::decode::decode_audio;
use voxr::opus::{OpusFileOptions, encode_mkv_opus, encode_mp4_opus, encode_webm_opus};
use voxr::snr_db;

type EncodeFn = fn(&[f32], u32, u16, OpusFileOptions) -> voxr::Result<Vec<u8>>;

const FORMATS: [(&str, EncodeFn); 3] = [
    ("webm", encode_webm_opus),
    ("mkv", encode_mkv_opus),
    ("mp4", encode_mp4_opus),
];

fn sine_interleaved(freq_hz: f64, sample_rate: u32, frames: usize, channels: u16) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * usize::from(channels));
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let left = (0.5 * (TAU * freq_hz * t).sin()) as f32;
        out.push(left);
        if channels == 2 {
            let right = (0.5 * (TAU * (freq_hz * 1.25) * t).sin()) as f32;
            out.push(right);
        }
    }
    out
}

fn aligned_snr_db(reference: &[f32], decoded: &[f32], channels: u16) -> f64 {
    let ch = usize::from(channels);
    let len = reference.len().min(decoded.len());
    let trim = (480 * ch).min(len / 8);
    let start = trim;
    let end = len.saturating_sub(trim);
    snr_db(&reference[start..end], &decoded[start..end]).expect("snr_db")
}

#[test]
fn roundtrip_webm_mkv_mp4_mono_and_stereo() {
    let rate = 48_000u32;
    // Non-frame-aligned length exercises tail padding and container trim metadata.
    let input_frames = 51_234usize;

    for &(ext, encode) in &FORMATS {
        for channels in [1u16, 2] {
            let pcm = sine_interleaved(440.0, rate, input_frames, channels);
            let encoded = encode(&pcm, rate, channels, OpusFileOptions::default())
                .unwrap_or_else(|e| panic!("encode {ext} ch={channels}: {e}"));

            let decoded = decode_audio(&encoded, Some(ext))
                .unwrap_or_else(|e| panic!("decode {ext} ch={channels}: {e}"));
            assert_eq!(decoded.sample_rate, 48_000, "{ext} ch={channels}");
            assert_eq!(decoded.channels, channels, "{ext} ch={channels}");

            let out_frames = decoded.samples.len() / usize::from(channels);
            let frame_diff = (out_frames as i64 - input_frames as i64).abs();
            // Matroska DiscardPadding is stored in integer nanoseconds (<= 1 sample rounding).
            assert!(
                frame_diff <= 2,
                "{ext} ch={channels}: got {out_frames} frames, expected {input_frames} (diff {frame_diff})"
            );

            let snr = aligned_snr_db(&pcm, &decoded.samples, channels);
            assert!(
                snr > 18.0,
                "{ext} ch={channels}: SNR {snr:.2} dB below 18.0 dB"
            );
        }
    }
}

#[test]
fn ffmpeg_decode_parity_webm_mkv_mp4() {
    let ffmpeg = Path::new("/usr/bin/ffmpeg");
    if !ffmpeg.exists() {
        eprintln!("skipping ffmpeg_decode_parity_webm_mkv_mp4: /usr/bin/ffmpeg not found");
        return;
    }

    let rate = 48_000u32;
    let input_frames = 51_234usize;

    for &(ext, encode) in &FORMATS {
        for channels in [1u16, 2] {
            let pcm = sine_interleaved(440.0, rate, input_frames, channels);
            let encoded = encode(&pcm, rate, channels, OpusFileOptions::default())
                .unwrap_or_else(|e| panic!("encode {ext} ch={channels}: {e}"));

            let mut tmp = Builder::new()
                .suffix(&format!(".{ext}"))
                .tempfile()
                .expect("create temp container file");
            std::io::Write::write_all(&mut tmp, &encoded).expect("write temp container file");

            let ch_str = channels.to_string();
            let mut child = Command::new(ffmpeg)
                .args([
                    "-loglevel",
                    "error",
                    "-i",
                    tmp.path().to_str().expect("utf-8 temp path"),
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    &ch_str,
                    "-",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn ffmpeg");

            let mut raw_pcm = Vec::new();
            child
                .stdout
                .take()
                .expect("ffmpeg stdout")
                .read_to_end(&mut raw_pcm)
                .expect("read ffmpeg stdout");
            let status = child.wait().expect("wait ffmpeg");
            assert!(
                status.success(),
                "ffmpeg decode failed for {ext} ch={channels}: {status}"
            );

            let (sample_bytes, _) = raw_pcm.as_chunks::<2>();
            let decoded: Vec<f32> = sample_bytes
                .iter()
                .map(|&pair| f32::from(i16::from_le_bytes(pair)) / 32_768.0)
                .collect();

            let out_frames = decoded.len() / usize::from(channels);
            if ext == "mp4" {
                // ffmpeg's MP4 demuxer trims elst pre-skip but leaves up to one final packet tail.
                assert!(
                    out_frames >= input_frames && out_frames <= input_frames + 960,
                    "ffmpeg {ext} ch={channels}: got {out_frames} frames, expected {input_frames}..={}",
                    input_frames + 960
                );
            } else {
                let frame_diff = (out_frames as i64 - input_frames as i64).abs();
                assert!(
                    frame_diff <= 2,
                    "ffmpeg {ext} ch={channels}: got {out_frames} frames, expected {input_frames} (diff {frame_diff})"
                );
            }

            let snr = aligned_snr_db(&pcm, &decoded, channels);
            assert!(
                snr > 18.0,
                "ffmpeg {ext} ch={channels}: SNR {snr:.2} dB below 18.0 dB"
            );
        }
    }
}

/// A file in memory that counts the bytes read from it.
struct Counted {
    file: std::io::Cursor<Vec<u8>>,
    read: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl std::io::Read for Counted {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buf)?;
        self.read.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        Ok(n)
    }
}

impl std::io::Seek for Counted {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.file.seek(pos)
    }
}

#[test]
fn a_reader_stops_where_an_mp4_edit_ends_before_its_track() {
    // One minute of audio, of which the edit plays the first second.
    let pcm = sine_interleaved(440.0, 48_000, 48_000 * 60, 1);
    let mut file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    let elst = file
        .windows(4)
        .position(|w| w == b"elst")
        .expect("an edit list");
    // The kind, version 0 with its flags, and the count come before the duration.
    assert_eq!(file[elst + 4..elst + 12], [0, 0, 0, 0, 0, 0, 0, 1]);
    file[elst + 12..elst + 16].copy_from_slice(&48_000u32.to_be_bytes());
    let size = file.len();
    let whole = decode_audio(&file, Some("mp4")).expect("decode").samples;
    assert_eq!(whole.len(), 48_000);

    let read = std::sync::Arc::default();
    let source = Counted {
        file: std::io::Cursor::new(file),
        read: std::sync::Arc::clone(&read),
    };
    let mut reader =
        voxr::AudioReader::open(source, voxr::AudioReaderOptions::default()).expect("open");
    let opened = read.load(std::sync::atomic::Ordering::Relaxed);
    let mut samples = Vec::new();
    while reader.read(&mut samples).expect("read") > 0 {}
    assert!(samples == whole, "the pieces differ");
    let played = read.load(std::sync::atomic::Ordering::Relaxed) - opened;
    assert!(played < size / 4, "read {played} of {size} bytes");

    // Inside the track, past the end of the edit.
    reader.seek(1_000_000).expect("seek past the end");
    assert_eq!(reader.position(), 48_000);
    assert_eq!(reader.measure().expect("measure"), 48_000);
}

/// A tone that rises all the time, so that every moment sounds different.
fn rising(frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|n| {
            let t = n as f64 / 48_000.0;
            (0.4 * (TAU * (200.0 * t + 150.0 * t * t)).sin()) as f32
        })
        .collect()
}

/// `file`, an MP4 with its `moov` last, playing `edits` instead of its own:
/// pairs of a duration and a media start, at 48 kHz.
fn with_edits(file: &[u8], edits: &[(u32, u32)]) -> Vec<u8> {
    let at = |kind: &[u8; 4]| {
        file.windows(4)
            .position(|w| w == kind)
            .unwrap_or_else(|| panic!("no {kind:?} box"))
            - 4
    };
    let size = |start: usize| {
        let bytes = file[start..start + 4].try_into().expect("four bytes");
        u32::from_be_bytes(bytes) as usize
    };
    let elst = at(b"elst");
    assert!(at(b"mdat") < at(b"moov"), "the sample offsets would move");

    let mut body = Vec::new();
    body.extend_from_slice(&(16 + 12 * edits.len() as u32).to_be_bytes());
    body.extend_from_slice(b"elst");
    body.extend_from_slice(&[0; 4]);
    body.extend_from_slice(&(edits.len() as u32).to_be_bytes());
    for (duration, start) in edits {
        body.extend_from_slice(&duration.to_be_bytes());
        body.extend_from_slice(&start.to_be_bytes());
        body.extend_from_slice(&[0, 1, 0, 0]);
    }

    let old = size(elst);
    let mut out = file.to_vec();
    for kind in [b"moov", b"trak", b"edts"] {
        let start = at(kind);
        let grown = (size(start) + body.len() - old) as u32;
        out[start..start + 4].copy_from_slice(&grown.to_be_bytes());
    }
    out.splice(elst..elst + old, body);
    out
}

/// The rest of `reader`, and the largest difference from `want`.
fn rest_against(reader: &mut voxr::AudioReader<'_>, want: &[f32]) -> f32 {
    let mut got = Vec::new();
    while reader.read(&mut got).expect("read") > 0 {}
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn open_mp4(file: &[u8]) -> voxr::AudioReader<'_> {
    voxr::AudioReader::open(
        std::io::Cursor::new(file),
        voxr::AudioReaderOptions::default(),
    )
    .expect("open")
}

#[test]
fn an_mp4_with_its_middle_cut_out_plays_what_follows_the_cut() {
    let pcm = rising(288_000);
    let file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    let whole = decode_audio(&with_edits(&file, &[(288_000, 0)]), Some("mp4"))
        .expect("decode the whole track")
        .samples;

    let file = with_edits(&file, &[(72_000, 1_000), (96_000, 150_000)]);
    let cut = decode_audio(&file, Some("mp4")).expect("decode").samples;
    assert_eq!(cut.len(), 168_000);
    assert!(cut[..72_000] == whole[1_000..73_000], "before the cut");
    assert!(cut[72_000..] == whole[150_000..246_000], "after the cut");

    let mut reader = open_mp4(&file);
    assert_eq!(reader.frames(), Some(168_000));
    assert_eq!(rest_against(&mut reader, &cut), 0.0);
    for frame in [100_000, 30_000, 71_999, 72_000, 72_001, 167_000, 5] {
        reader.seek(frame as u64).expect("seek");
        assert_eq!(reader.position(), frame as u64);
        let apart = rest_against(&mut reader, &cut[frame..]);
        assert!(apart < 0.02, "{apart} apart after a seek to {frame}");
    }
    reader.seek(200_000).expect("seek past the end");
    assert_eq!(reader.position(), 168_000);
    reader.seek(5).expect("seek back");
    assert_eq!(reader.measure().expect("measure"), 168_000);
    assert_eq!(reader.position(), 5);
}

#[test]
fn mp4_edits_play_in_their_own_order() {
    let pcm = rising(288_000);
    let file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    let whole = decode_audio(&with_edits(&file, &[(288_000, 0)]), Some("mp4"))
        .expect("decode the whole track")
        .samples;

    // Back by a jump, back to where only a restart gets, and a repeat.
    let edits = [
        (24_000, 200_000),
        (24_000, 100_000),
        (24_000, 1_000),
        (500, 24_900),
        (500, 24_900),
    ];
    let file = with_edits(&file, &edits);
    let want: Vec<f32> = edits
        .iter()
        .flat_map(|&(frames, start)| &whole[start as usize..(start + frames) as usize])
        .copied()
        .collect();
    let played = decode_audio(&file, Some("mp4")).expect("decode").samples;
    assert!(played == want, "the edits differ");

    let mut reader = open_mp4(&file);
    let apart = rest_against(&mut reader, &want);
    assert!(apart < 0.02, "{apart} apart");
    for frame in [30_000, 60_000, 72_700, 10] {
        reader.seek(frame as u64).expect("seek");
        assert_eq!(reader.position(), frame as u64);
        let apart = rest_against(&mut reader, &want[frame..]);
        assert!(apart < 0.02, "{apart} apart after a seek to {frame}");
    }
}

#[test]
fn an_mp4_edit_past_the_end_of_its_track_plays_what_is_there() {
    let pcm = rising(96_000);
    let file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    // The first edit says more than the track holds, and the second nothing of it.
    let file = with_edits(
        &file,
        &[(96_000, 50_000), (1_000, 500_000), (24_000, 1_000)],
    );
    let played = decode_audio(&file, Some("mp4")).expect("decode").samples;
    assert!(played.len() > 24_000 && played.len() < 96_000);

    let mut reader = open_mp4(&file);
    let apart = rest_against(&mut reader, &played);
    assert!(apart < 0.02, "{apart} apart");
    let frame = played.len() - 10_000;
    reader.seek(frame as u64).expect("seek");
    assert_eq!(reader.position(), frame as u64);
    let apart = rest_against(&mut reader, &played[frame..]);
    assert!(apart < 0.02, "{apart} apart after a seek");
}

#[test]
fn an_mp4_edit_list_cannot_repeat_its_track_without_end() {
    let pcm = sine_interleaved(440.0, 48_000, 48_000, 1);
    let file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    let file = with_edits(&file, &[(48_000, 0); 100]);
    let error = decode_audio(&file, Some("mp4")).expect_err("100 times over");
    assert!(error.to_string().contains("edit list"), "{error}");

    // A reader opens the file again for each of these edits.
    let mut reader = open_mp4(&file);
    let mut out = Vec::new();
    let error = loop {
        match reader.read(&mut out) {
            Ok(frames) => assert!(frames > 0, "played to the end"),
            Err(error) => break error,
        }
    };
    assert!(error.to_string().contains("edit list"), "{error}");
    reader.read(&mut out).expect_err("the same place again");
    reader.seek(10).expect("seek after the error");
    assert!(reader.read(&mut out).expect("read after the seek") > 0);
}

#[test]
fn a_reader_jumps_between_mp4_edits_that_are_far_apart() {
    let pcm = rising(480_000);
    let file = encode_mp4_opus(&pcm, 48_000, 1, OpusFileOptions::default()).expect("encode");
    let edits = [(2_000, 20_000), (2_000, 450_000)].repeat(20);
    let file = with_edits(&file, &edits);
    let want = decode_audio(&file, Some("mp4")).expect("decode").samples;
    assert_eq!(want.len(), 80_000);
    let apart = rest_against(&mut open_mp4(&file), &want);
    assert!(apart < 0.02, "{apart} apart");
}
