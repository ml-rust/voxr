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
