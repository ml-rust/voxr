//! RFC 3533 Ogg page writer and RFC 7845 Opus header builders.

/// Ogg page header flag: continuation of a packet from the previous page.
pub(crate) const FLAG_CONTINUED: u8 = 0x01;
/// Ogg page header flag: beginning of logical bitstream.
pub(crate) const FLAG_BOS: u8 = 0x02;
/// Ogg page header flag: end of logical bitstream.
pub(crate) const FLAG_EOS: u8 = 0x04;

/// Maximum number of lacing segments permitted in one Ogg page.
const MAX_PAGE_SEGMENTS: usize = 255;

/// Ogg CRC-32 generator polynomial (non-reflected, init 0, no final XOR).
const OGG_CRC_POLY: u32 = 0x04C1_1DB7;

/// Sentinel granule position for a page that finishes no packet (`-1` as `i64`).
const GRANULE_NONE: u64 = u64::MAX;

/// Precomputed 256-entry lookup table for Ogg CRC-32.
const CRC_TABLE: [u32; 256] = make_crc_table();

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ OGG_CRC_POLY;
            } else {
                crc <<= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Compute the RFC 3533 Ogg CRC-32 checksum over `page`.
///
/// The four checksum bytes at offsets `22..26` must be zero before calling.
pub(crate) fn ogg_crc32(page: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in page {
        let idx = ((crc >> 24) as u8 ^ byte) as usize;
        crc = (crc << 8) ^ CRC_TABLE[idx];
    }
    crc
}

/// Build an RFC 7845 §5.1 `OpusHead` identification header (channel mapping family 0).
///
/// Stores `channels`, `pre_skip_48k` (encoder lookahead in 48 kHz samples), and
/// `input_sample_rate` (the original caller sample rate in Hz). Output gain is `0`.
pub fn build_opus_head(channels: u8, pre_skip_48k: u16, input_sample_rate: u32) -> [u8; 19] {
    let mut head = [0u8; 19];
    head[0..8].copy_from_slice(b"OpusHead");
    head[8] = 1; // version
    head[9] = channels;
    head[10..12].copy_from_slice(&pre_skip_48k.to_le_bytes());
    head[12..16].copy_from_slice(&input_sample_rate.to_le_bytes());
    // bytes 16..18: output gain (0 dB, Q7.8 little-endian)
    // byte 18: channel mapping family 0 (mono / stereo)
    head
}

/// Build an RFC 7845 §5.2 `OpusTags` comment header with zero user comments.
pub(crate) fn build_opus_tags(vendor: &str) -> Vec<u8> {
    let vendor_bytes = vendor.as_bytes();
    let vendor_len = u32::try_from(vendor_bytes.len()).unwrap_or(u32::MAX);
    let mut tags = Vec::with_capacity(8 + 4 + vendor_bytes.len() + 4);
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&vendor_len.to_le_bytes());
    tags.extend_from_slice(&vendor_bytes[..vendor_len as usize]);
    tags.extend_from_slice(&0u32.to_le_bytes()); // user comment list length
    tags
}

/// Pure-Rust RFC 3533 Ogg bitstream page writer.
pub(crate) struct OggWriter {
    out: Vec<u8>,
    serial: u32,
    sequence: u32,
    segments: Vec<u8>,
    body: Vec<u8>,
    page_flags: u8,
    page_granule: u64,
    has_completed_packet: bool,
}

impl OggWriter {
    /// Create a writer for a logical bitstream identified by `serial`.
    pub(crate) fn new(serial: u32) -> Self {
        Self {
            out: Vec::new(),
            serial,
            sequence: 0,
            segments: Vec::with_capacity(MAX_PAGE_SEGMENTS),
            body: Vec::with_capacity(4096),
            page_flags: 0,
            page_granule: GRANULE_NONE,
            has_completed_packet: false,
        }
    }

    /// Write a single packet on its own page(s) with the given flags and granule position.
    pub(crate) fn write_standalone_packet(&mut self, packet: &[u8], flags: u8, granule_pos: u64) {
        self.flush_page(0, false);
        self.page_flags = flags & !FLAG_EOS;
        let is_eos = (flags & FLAG_EOS) != 0;
        self.append_packet_bytes(packet, granule_pos, is_eos);
        self.flush_page(if is_eos { FLAG_EOS } else { 0 }, is_eos);
    }

    /// Append a packet to the current audio page, flushing as needed for segment limits.
    pub(crate) fn push_packet(&mut self, packet: &[u8], granule_pos: u64) {
        self.append_packet_bytes(packet, granule_pos, false);
    }

    /// Flush buffered audio packets and finalize the logical bitstream with `FLAG_EOS`.
    ///
    /// Sets the final page granule position to `final_granule_pos` so decoders
    /// trim trailing padding to the exact intended stream length.
    pub(crate) fn finish(mut self, final_granule_pos: u64) -> Vec<u8> {
        self.page_granule = final_granule_pos;
        self.has_completed_packet = true;
        self.flush_page(FLAG_EOS, true);
        self.out
    }

    /// Flush the current page when at least one segment is buffered or `force` is set.
    pub(crate) fn flush_page(&mut self, extra_flags: u8, force: bool) {
        if self.segments.is_empty() && !force {
            return;
        }
        let header_type = self.page_flags | extra_flags;
        let granule = if self.has_completed_packet {
            self.page_granule
        } else {
            GRANULE_NONE
        };
        let page_start = self.out.len();
        self.out.extend_from_slice(b"OggS");
        self.out.push(0); // stream structure version
        self.out.push(header_type);
        self.out.extend_from_slice(&granule.to_le_bytes());
        self.out.extend_from_slice(&self.serial.to_le_bytes());
        self.out.extend_from_slice(&self.sequence.to_le_bytes());
        self.out.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        self.out.push(self.segments.len() as u8);
        self.out.extend_from_slice(&self.segments);
        self.out.extend_from_slice(&self.body);

        let crc = ogg_crc32(&self.out[page_start..]);
        self.out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());

        self.sequence = self.sequence.wrapping_add(1);
        self.segments.clear();
        self.body.clear();
        self.page_flags = 0;
        self.page_granule = GRANULE_NONE;
        self.has_completed_packet = false;
    }

    fn append_packet_bytes(&mut self, packet: &[u8], granule_pos: u64, is_eos: bool) {
        let mut remaining = packet;
        loop {
            if self.segments.len() == MAX_PAGE_SEGMENTS {
                self.flush_page(0, false);
            }
            let room = MAX_PAGE_SEGMENTS - self.segments.len();
            if remaining.len() < 255 {
                self.segments.push(remaining.len() as u8);
                self.body.extend_from_slice(remaining);
                self.page_granule = granule_pos;
                self.has_completed_packet = true;
                if is_eos {
                    self.page_flags |= FLAG_EOS;
                }
                break;
            }
            let full_segs = remaining.len() / 255;
            if full_segs < room {
                self.segments.resize(self.segments.len() + full_segs, 255);
                let byte_count = full_segs * 255;
                self.body.extend_from_slice(&remaining[..byte_count]);
                remaining = &remaining[byte_count..];
                // Loop once more to write the terminating `< 255` segment.
            } else {
                self.segments.resize(MAX_PAGE_SEGMENTS, 255);
                let byte_count = room * 255;
                self.body.extend_from_slice(&remaining[..byte_count]);
                remaining = &remaining[byte_count..];
                // More data or the terminating 0-length segment belongs on the next page.
                self.flush_page(0, false);
                self.page_flags |= FLAG_CONTINUED;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ParsedPage<'a> {
        header_type: u8,
        granule_pos: u64,
        sequence: u32,
        segments: &'a [u8],
        body: &'a [u8],
    }

    fn parse_pages(stream: &[u8]) -> Vec<ParsedPage<'_>> {
        let mut pages = Vec::new();
        let mut pos = 0usize;
        while pos < stream.len() {
            assert_eq!(&stream[pos..pos + 4], b"OggS");
            assert_eq!(stream[pos + 4], 0);
            let header_type = stream[pos + 5];
            let granule_pos = u64::from_le_bytes(stream[pos + 6..pos + 14].try_into().unwrap());
            let sequence = u32::from_le_bytes(stream[pos + 18..pos + 22].try_into().unwrap());
            let stored_crc = u32::from_le_bytes(stream[pos + 22..pos + 26].try_into().unwrap());
            let seg_count = usize::from(stream[pos + 26]);
            let seg_start = pos + 27;
            let seg_end = seg_start + seg_count;
            let segments = &stream[seg_start..seg_end];
            let body_len: usize = segments.iter().map(|&s| usize::from(s)).sum();
            let body_end = seg_end + body_len;

            let mut page_copy = stream[pos..body_end].to_vec();
            page_copy[22..26].fill(0);
            assert_eq!(ogg_crc32(&page_copy), stored_crc, "Ogg CRC mismatch");

            pages.push(ParsedPage {
                header_type,
                granule_pos,
                sequence,
                segments,
                body: &stream[seg_end..body_end],
            });
            pos = body_end;
        }
        pages
    }

    fn reassemble_packets(pages: &[ParsedPage<'_>]) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut current = Vec::new();
        for (idx, page) in pages.iter().enumerate() {
            if idx == 0 {
                assert_eq!(page.header_type & FLAG_CONTINUED, 0);
            }
            let mut body_pos = 0usize;
            for &seg in page.segments {
                let len = usize::from(seg);
                current.extend_from_slice(&page.body[body_pos..body_pos + len]);
                body_pos += len;
                if seg < 255 {
                    packets.push(std::mem::take(&mut current));
                }
            }
        }
        assert!(current.is_empty(), "trailing incomplete packet");
        packets
    }

    #[test]
    fn lacing_boundaries_roundtrip_exactly() {
        for &len in &[0usize, 254, 255, 510, 65_025, 65_035] {
            let payload: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut writer = OggWriter::new(0x1234_5678);
            writer.push_packet(&payload, 960);
            let stream = writer.finish(960);

            let pages = parse_pages(&stream);
            assert!(!pages.is_empty());
            assert_eq!(pages.last().unwrap().header_type & FLAG_EOS, FLAG_EOS);
            assert_eq!(pages.last().unwrap().granule_pos, 960);
            for (i, page) in pages.iter().enumerate() {
                assert_eq!(page.sequence, i as u32);
                if i == 0 {
                    assert_eq!(page.header_type & FLAG_CONTINUED, 0);
                } else {
                    assert_eq!(page.header_type & FLAG_CONTINUED, FLAG_CONTINUED);
                }
            }

            let packets = reassemble_packets(&pages);
            assert_eq!(packets.len(), 1, "len={len}");
            assert_eq!(packets[0], payload, "len={len}");
        }
    }

    #[test]
    fn fresh_packet_after_full_255_segment_page_clears_continued_flag() {
        let mut writer = OggWriter::new(0xCAFE_BABE);
        let small = [0x5Au8; 10];
        for i in 0..255u64 {
            writer.push_packet(&small, (i + 1) * 960);
        }
        let fresh = [0xA5u8; 42];
        writer.push_packet(&fresh, 256 * 960);
        let stream = writer.finish(256 * 960);

        let pages = parse_pages(&stream);
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].segments.len(), 255);
        assert_eq!(pages[0].header_type & FLAG_CONTINUED, 0);
        assert_eq!(
            pages[1].header_type & FLAG_CONTINUED,
            0,
            "fresh packet on new page must not set FLAG_CONTINUED"
        );
        assert_eq!(pages[1].header_type & FLAG_EOS, FLAG_EOS);

        let packets = reassemble_packets(&pages);
        assert_eq!(packets.len(), 256);
        assert_eq!(packets[254], small);
        assert_eq!(packets[255], fresh);
    }
}
