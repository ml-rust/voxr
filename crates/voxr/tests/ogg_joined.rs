//! An Ogg file that joins several streams end to end (RFC 3533 chaining).

use std::f64::consts::TAU;

use voxr::decode::decode_audio;
use voxr::opus::{encode_opus, encode_opus_multichannel};

fn sine(freq_hz: f64, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|i| (0.5 * (TAU * freq_hz * i as f64 / 48_000.0).sin()) as f32)
        .collect()
}

/// Runs `edit` on every Ogg page of `file`, with the page's index and
/// whether it is the last, then writes the page's checksum again.
fn edit_pages(file: &mut [u8], mut edit: impl FnMut(usize, bool, &mut [u8])) {
    let (mut at, mut index) = (0, 0);
    while at < file.len() {
        assert_eq!(&file[at..at + 4], b"OggS");
        let segments = usize::from(file[at + 26]);
        let body: usize = file[at + 27..at + 27 + segments]
            .iter()
            .map(|&s| usize::from(s))
            .sum();
        let end = at + 27 + segments + body;
        let last = end == file.len();
        let page = &mut file[at..end];
        edit(index, last, page);
        page[22..26].fill(0);
        let mut crc = 0u32;
        for &byte in page.iter() {
            crc ^= u32::from(byte) << 24;
            for _ in 0..8 {
                crc = (crc << 1) ^ if crc >> 31 == 1 { 0x04C1_1DB7 } else { 0 };
            }
        }
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        at = end;
        index += 1;
    }
}

/// Each stream of a joined file carries its own serial number.
fn renumber(file: &mut [u8]) {
    edit_pages(file, |_, _, page| {
        page[14..18].copy_from_slice(&7_777u32.to_le_bytes());
    });
}

#[test]
fn a_joined_file_plays_every_part() {
    let first = encode_opus(&sine(440.0, 48_000), 48_000).expect("encode the first part");
    let mut second = encode_opus(&sine(660.0, 24_000), 48_000).expect("encode the second part");
    renumber(&mut second);

    let mut expected = decode_audio(&first, Some("ogg")).expect("first").samples;
    expected.extend(decode_audio(&second, Some("ogg")).expect("second").samples);
    assert_eq!(expected.len(), 72_000);

    let joined = decode_audio(&[first, second].concat(), Some("ogg")).expect("joined");
    assert_eq!(joined.sample_rate, 48_000);
    assert_eq!(joined.samples.len(), expected.len());
    assert!(
        joined.samples == expected,
        "the parts must decode as they do alone"
    );
}

#[test]
fn a_part_with_other_channels_is_refused() {
    let first = encode_opus(&sine(440.0, 48_000), 48_000).expect("encode the mono part");
    let mut second =
        encode_opus_multichannel(&sine(660.0, 48_000), 48_000, 2).expect("encode the stereo part");
    renumber(&mut second);
    let error = decode_audio(&[first, second].concat(), Some("ogg"))
        .expect_err("a mono part and a stereo one do not join");
    assert!(error.to_string().contains("channel(s)"), "{error}");
}

#[test]
fn a_part_that_does_not_decode_is_refused() {
    let first = encode_opus(&sine(440.0, 48_000), 48_000).expect("encode the first part");
    let mut second = encode_opus(&sine(660.0, 24_000), 48_000).expect("encode the second part");
    renumber(&mut second);
    // Three channels by the Vorbis mapping: Opus voxr has no decoder for.
    edit_pages(&mut second, |index, _, page| {
        if index == 0 {
            page[28 + 9] = 3;
            page[28 + 18] = 1;
        }
    });
    let error = decode_audio(&[first, second].concat(), Some("ogg"))
        .expect_err("the second part does not decode");
    assert!(error.to_string().contains("mono and stereo"), "{error}");
}
