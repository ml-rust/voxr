//! MSB-first bit writer with extended UTF-8 coded numbers (RFC 9639 §9.1.5).

/// MSB-first bit buffer for FLAC headers, subframes, and Rice residuals.
#[derive(Debug, Default, Clone)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    /// Unflushed bits stored in the lowest `pending_bits` positions (`0..8`).
    pending: u8,
    pending_bits: u8,
}

impl BitWriter {
    /// Create a writer with pre-allocated byte capacity.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            pending: 0,
            pending_bits: 0,
        }
    }

    /// Write the lowest `bits` bits of `value`, most-significant bit first.
    pub(crate) fn write_bits(&mut self, value: u64, bits: u8) {
        debug_assert!(bits <= 64);
        if bits == 0 {
            return;
        }
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let mut val = value & mask;
        let mut remaining = bits;

        if self.pending_bits > 0 {
            let space = 8 - self.pending_bits;
            if remaining < space {
                self.pending = (self.pending << remaining) | (val as u8);
                self.pending_bits += remaining;
                return;
            }
            let top = (val >> (remaining - space)) as u8;
            self.bytes.push((self.pending << space) | top);
            self.pending = 0;
            self.pending_bits = 0;
            remaining -= space;
            if remaining == 0 {
                return;
            }
            val &= (1u64 << remaining) - 1;
        }

        while remaining >= 8 {
            remaining -= 8;
            self.bytes.push((val >> remaining) as u8);
        }

        if remaining > 0 {
            self.pending = (val & ((1u64 << remaining) - 1)) as u8;
            self.pending_bits = remaining;
        }
    }

    /// Write a two's-complement signed integer truncated to `bits` bits.
    pub(crate) fn write_signed(&mut self, value: i64, bits: u8) {
        self.write_bits(value as u64, bits);
    }

    /// Write `zeros` zero bits followed by a single `1` bit.
    pub(crate) fn write_unary(&mut self, mut zeros: u32) {
        while zeros >= 64 {
            self.write_bits(0, 64);
            zeros -= 64;
        }
        if zeros > 0 {
            self.write_bits(0, zeros as u8);
        }
        self.write_bits(1, 1);
    }

    /// Write an extended UTF-8 coded integer per RFC 9639 §9.1.5 (up to 36 bits).
    pub(crate) fn write_utf8_u64(&mut self, value: u64) {
        if value <= 0x7F {
            self.write_bits(value, 8);
        } else if value <= 0x7FF {
            self.write_bits(0xC0 | (value >> 6), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        } else if value <= 0xFFFF {
            self.write_bits(0xE0 | (value >> 12), 8);
            self.write_bits(0x80 | ((value >> 6) & 0x3F), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        } else if value <= 0x1F_FFFF {
            self.write_bits(0xF0 | (value >> 18), 8);
            self.write_bits(0x80 | ((value >> 12) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 6) & 0x3F), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        } else if value <= 0x3FF_FFFF {
            self.write_bits(0xF8 | (value >> 24), 8);
            self.write_bits(0x80 | ((value >> 18) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 12) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 6) & 0x3F), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        } else if value <= 0x7FFF_FFFF {
            self.write_bits(0xFC | (value >> 30), 8);
            self.write_bits(0x80 | ((value >> 24) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 18) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 12) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 6) & 0x3F), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        } else {
            debug_assert!(value <= 0x0F_FFFF_FFFF);
            self.write_bits(0xFE, 8);
            self.write_bits(0x80 | ((value >> 30) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 24) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 18) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 12) & 0x3F), 8);
            self.write_bits(0x80 | ((value >> 6) & 0x3F), 8);
            self.write_bits(0x80 | (value & 0x3F), 8);
        }
    }

    /// Zero-pad the current partial byte to the next byte boundary.
    pub(crate) fn align_to_byte(&mut self) {
        if self.pending_bits > 0 {
            let pad = 8 - self.pending_bits;
            self.bytes.push(self.pending << pad);
            self.pending = 0;
            self.pending_bits = 0;
        }
    }

    /// Flushed bytes written so far.
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the writer and return the flushed byte buffer.
    pub(crate) fn into_vec(self) -> Vec<u8> {
        self.bytes
    }
}
