//! `AudioReader` against `decode_audio` on clips that ffmpeg encodes here: the
//! same samples in pieces, and the same samples after a seek.
//!
//! ffmpeg is `$FFMPEG`, else `ffmpeg` on `PATH`. The ffmpeg tests skip with a
//! notice when it does not run.

use std::io::Cursor;
use std::process::Command;

use voxr::wav::encode_wav_pcm16_multichannel;
use voxr::{AudioReader, AudioReaderOptions, decode_audio};

const RATE: u32 = 44_100;

/// Three seconds of stereo sweeps, so that every moment sounds different.
fn sweeps() -> Vec<f32> {
    (0..RATE as usize * 3)
        .flat_map(|n| {
            let t = n as f64 / f64::from(RATE);
            let left = (std::f64::consts::TAU * (200.0 * t + 300.0 * t * t)).sin() * 0.4;
            let right = (std::f64::consts::TAU * (900.0 * t - 100.0 * t * t)).sin() * 0.3;
            [left as f32, right as f32]
        })
        .collect()
}

fn options(hint: &str) -> AudioReaderOptions<'_> {
    AudioReaderOptions {
        hint: Some(hint),
        play_aac_core: false,
    }
}

fn read_all(reader: &mut AudioReader<'_>) -> Vec<f32> {
    let mut out = Vec::new();
    while reader.read(&mut out).expect("read") > 0 {}
    out
}

/// Largest difference of two signals over their common length.
fn difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Check one file. `exact` formats give the same samples after every seek.
fn check(name: &str, bytes: &[u8], exact: bool) {
    let hint = name.rsplit('.').next().expect("extension");
    let whole = decode_audio(bytes, Some(hint)).expect("decode");
    let channels = usize::from(whole.channels);
    let frames = whole.samples.len() / channels;
    let mut reader = AudioReader::open(Cursor::new(bytes), options(hint)).expect("open");
    assert_eq!(reader.sample_rate(), whole.sample_rate, "{name}");
    assert_eq!(reader.channels(), whole.channels, "{name}");
    assert_eq!(reader.layout(), whole.layout, "{name}");
    assert!(
        read_all(&mut reader) == whole.samples,
        "{name}: pieces differ"
    );
    assert_eq!(reader.position(), frames as u64, "{name}");
    if let Some(declared) = reader.frames() {
        // A raw AAC file has no length, and Matroska counts milliseconds.
        let limit = if hint == "aac" { 20 } else { 500 };
        assert!(
            declared.abs_diff(frames as u64) <= u64::from(whole.sample_rate) / limit,
            "{name}: {declared} frames declared, {frames} decoded"
        );
    }
    for frame in [
        frames / 2,
        17,
        frames - 5_000,
        0,
        frames / 3,
        frames / 3 + 1,
    ] {
        reader.seek(frame as u64).expect("seek");
        assert_eq!(reader.position(), frame as u64, "{name}");
        let got = read_all(&mut reader);
        let want = &whole.samples[frame * channels..];
        let off = got.len().abs_diff(want.len()) / channels;
        if exact {
            assert_eq!(off, 0, "{name}: length after a seek to {frame}");
            let apart = difference(&got, want);
            assert!(
                apart < 0.02,
                "{name}: {apart} apart after a seek to {frame}"
            );
        } else {
            assert!(
                off <= 48,
                "{name}: {off} frames off after a seek to {frame}"
            );
        }
    }
    reader.seek(u64::MAX).expect("seek past the end");
    assert!(read_all(&mut reader).is_empty(), "{name}");
    reader.seek(5).expect("seek back");
    assert_eq!(reader.measure().expect("measure"), frames as u64, "{name}");
    assert_eq!(reader.position(), 5, "{name}");
}

#[test]
fn a_wav_file_reads_in_pieces_and_seeks() {
    let wav = encode_wav_pcm16_multichannel(&sweeps(), RATE, 2).expect("encode");
    check("clip.wav", &wav, true);
}

#[test]
fn compressed_files_read_in_pieces_and_seek() {
    let ffmpeg = std::env::var("FFMPEG").unwrap_or_else(|_| "ffmpeg".to_owned());
    if Command::new(&ffmpeg).arg("-version").output().is_err() {
        eprintln!("skipped: ffmpeg does not run");
        return;
    }
    let dir = tempfile::tempdir().expect("directory");
    let source = dir.path().join("source.wav");
    let wav = encode_wav_pcm16_multichannel(&sweeps(), RATE, 2).expect("encode");
    std::fs::write(&source, wav).expect("write");
    for (name, args, exact) in [
        (
            "clip.mp3",
            &["-c:a", "libmp3lame", "-b:a", "128k"][..],
            true,
        ),
        ("clip.flac", &["-c:a", "flac"], true),
        ("vorbis.ogg", &["-c:a", "libvorbis"], true),
        ("opus.ogg", &["-c:a", "libopus"], true),
        ("clip.m4a", &["-c:a", "aac", "-b:a", "128k"], true),
        ("clip.aac", &["-c:a", "aac", "-b:a", "128k"], true),
        ("clip.webm", &["-c:a", "libopus"], false),
    ] {
        let file = dir.path().join(name);
        let run = Command::new(&ffmpeg)
            .args(["-v", "error", "-y", "-i"])
            .arg(&source)
            .args(args)
            .arg(&file)
            .output()
            .expect("run ffmpeg");
        if !run.status.success() {
            eprintln!(
                "skipped {name}: {}",
                String::from_utf8_lossy(&run.stderr).trim()
            );
            continue;
        }
        check(name, &std::fs::read(&file).expect("read"), exact);
    }
}

#[test]
fn files_without_audio_give_errors() {
    for bytes in [&b""[..], b"<!doctype html>", &[0; 4096]] {
        assert!(AudioReader::open(Cursor::new(bytes), AudioReaderOptions::default()).is_err());
    }
}

#[test]
fn broken_files_end_or_give_errors() {
    let wav = encode_wav_pcm16_multichannel(&sweeps()[..8_000], RATE, 2).expect("encode");
    for cut in (0..wav.len()).step_by(331) {
        if let Ok(mut reader) = AudioReader::open(Cursor::new(&wav[..cut]), options("wav")) {
            let mut out = Vec::new();
            while reader.read(&mut out).is_ok_and(|frames| frames > 0) {}
            let _ = reader.seek(100);
        }
    }
}
