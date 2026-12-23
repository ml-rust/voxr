//! Refuses a WAV file that ends before its `data` chunk does.
//!
//! symphonia plays such a file to its last whole packet and reports no error,
//! so a half-copied recording would decode as a whole one.
//! [`crate::wav::decode_wav`] refuses the same files.

use std::io::{Read, Seek, SeekFrom};

use super::stream::bad;
use crate::error::Result;

/// From this size up, a `data` size is a placeholder. A writer that streams to
/// a pipe cannot come back to fill the size in: voxr and ffmpeg leave
/// `u32::MAX`, and SoX leaves `0x7FFF_F000` rounded down to a whole number of
/// blocks. `fmt ` stores the block size in 16 bits, so the rounding takes off
/// less than `u16::MAX` bytes.
const PLACEHOLDER_SIZE: u64 = 0x7FFF_F000 - u16::MAX as u64;

/// Chunks read in search of `data`. A real file has a handful before it. The
/// limit keeps a file of empty chunks from costing one read each.
const MAX_CHUNKS: usize = 1024;

/// An error when `r` holds a WAV file whose `data` chunk declares more bytes
/// than the file has. `head` is the start of the file.
///
/// A size of [`PLACEHOLDER_SIZE`] or more is a streamed file, which runs to
/// its end. Anything else wrong with the file is left for the decoder to report.
pub(super) fn refuse_cut_short_wav<R: Read + Seek>(r: &mut R, head: &[u8]) -> Result<()> {
    if head.get(0..4) != Some(b"RIFF") || head.get(8..12) != Some(b"WAVE") {
        return Ok(());
    }
    match data_chunk(r) {
        Ok(Some((declared, present))) if declared < PLACEHOLDER_SIZE && declared > present => {
            Err(bad(format!(
                "the WAV file is cut short: its 'data' chunk declares {declared} bytes and {present} are present"
            )))
        }
        _ => Ok(()),
    }
}

/// The size the first `data` chunk declares, and the bytes that follow its
/// header. `None` when the first [`MAX_CHUNKS`] chunks hold no `data` chunk.
fn data_chunk<R: Read + Seek>(r: &mut R) -> std::io::Result<Option<(u64, u64)>> {
    let end = r.seek(SeekFrom::End(0))?;
    // Past `RIFF`, its size and `WAVE`.
    let mut pos = 12u64;
    for _ in 0..MAX_CHUNKS {
        if pos + 8 > end {
            break;
        }
        r.seek(SeekFrom::Start(pos))?;
        let mut header = [0u8; 8];
        r.read_exact(&mut header)?;
        let [a, b, c, d, size @ ..] = header;
        let size = u64::from(u32::from_le_bytes(size));
        let body = pos + 8;
        if [a, b, c, d] == *b"data" {
            return Ok(Some((size, end - body)));
        }
        // An odd-sized chunk is followed by one pad byte.
        pos = body + size + (size & 1);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::PLACEHOLDER_SIZE;
    use crate::decode::{decode_audio, decode_audio_file_mono_at, decode_audio_like_ffmpeg};
    use crate::wav::{STREAM_SIZE_UNKNOWN, encode_wav_pcm16};

    const RATE: u32 = 16_000;

    /// One second of a ramp, as a mono 16-bit WAV file with a 44-byte header.
    fn one_second() -> Vec<u8> {
        let samples: Vec<f32> = (0..RATE).map(|i| i as f32 / RATE as f32 - 0.5).collect();
        encode_wav_pcm16(&samples, RATE).expect("encode")
    }

    /// `wav` with a chunk of `body` between its `fmt ` and `data` chunks.
    fn with_chunk(wav: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = wav[..36].to_vec();
        out.extend_from_slice(b"junk");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out.extend_from_slice(&wav[36..]);
        let riff_size = out.len() as u32 - 8;
        out[4..8].copy_from_slice(&riff_size.to_le_bytes());
        out
    }

    #[test]
    fn a_whole_file_decodes_and_a_cut_one_is_refused() {
        let whole = one_second();
        for wav in [whole.clone(), with_chunk(&whole, b"abc")] {
            let decoded = decode_audio(&wav, Some("wav")).expect("whole file");
            assert_eq!(decoded.samples.len(), RATE as usize);

            for missing in [1, 2, 16_000] {
                let cut = &wav[..wav.len() - missing];
                let err = decode_audio(cut, Some("wav")).expect_err("cut file");
                assert!(err.to_string().contains("cut short"), "{err}");
            }
        }
    }

    #[test]
    fn the_file_path_refuses_what_the_byte_path_refuses() {
        let whole = one_second();
        let dir = tempfile::tempdir().expect("create scratch dir");
        let path = dir.path().join("a.wav");

        std::fs::write(&path, &whole).expect("write");
        let samples = decode_audio_file_mono_at(&path, RATE).expect("whole file");
        assert_eq!(samples.len(), RATE as usize);

        std::fs::write(&path, &whole[..whole.len() / 2]).expect("write");
        let err = decode_audio_file_mono_at(&path, RATE).expect_err("cut file");
        assert!(err.to_string().contains("cut short"), "{err}");
    }

    /// `one_second` cut to a quarter, with `size` as the size of its `data` chunk.
    fn quarter_declaring(size: u32) -> Vec<u8> {
        let mut wav = one_second();
        wav[4..8].copy_from_slice(&size.saturating_add(36).to_le_bytes());
        wav[40..44].copy_from_slice(&size.to_le_bytes());
        wav.truncate(44 + 8_000);
        wav
    }

    #[test]
    fn a_streamed_file_runs_to_its_end() {
        // What SoX leaves for blocks of 2 bytes, 6 (24-bit stereo), 1024 (ADPCM)
        // and the largest `fmt ` can hold.
        let sox = [2, 6, 1024, u32::from(u16::MAX)].map(|block| 0x7FFF_F000 / block * block);
        for size in sox.into_iter().chain([STREAM_SIZE_UNKNOWN]) {
            let decoded = decode_audio(&quarter_declaring(size), Some("wav"))
                .unwrap_or_else(|e| panic!("size {size:#x}: {e}"));
            assert_eq!(decoded.samples.len(), 4_000, "size {size:#x}");
        }
    }

    #[test]
    fn a_cut_file_just_below_the_placeholders_is_refused() {
        let size = PLACEHOLDER_SIZE as u32 - 1;
        let err = decode_audio(&quarter_declaring(size), Some("wav")).expect_err("cut file");
        assert!(err.to_string().contains("cut short"), "{err}");
    }

    #[test]
    fn the_ffmpeg_path_still_plays_a_cut_file() {
        let whole = one_second();
        let decoded = decode_audio_like_ffmpeg(&whole[..44 + 8_000], Some("wav")).expect("decode");
        assert_eq!(decoded.samples.len(), 4_000);
    }
}
