//! Bit-exact ITU-T G.711 A-law (Tables 1a/1b) and mu-law (Tables 2a/2b)
//! companding conversions and 256-entry decode lookup tables.

const ULAW_BIAS: u16 = 0x84;
const ULAW_CLIP: i32 = 32_635;

/// Decode a single A-law byte to its ITU-T G.711 linear 16-bit PCM value.
#[inline]
#[must_use]
pub const fn alaw_to_linear(code: u8) -> i16 {
    let x = code ^ 0x55;
    let sign = x & 0x80;
    let seg = ((x >> 4) & 0x07) as u32;
    let q = (x & 0x0F) as i32;
    let mut val = (q << 4) + 8;
    if seg > 0 {
        val = (val + 0x100) << (seg - 1);
    }
    if sign != 0 { val as i16 } else { (-val) as i16 }
}

/// Decode a single mu-law byte to its ITU-T G.711 linear 16-bit PCM value.
#[inline]
#[must_use]
pub const fn ulaw_to_linear(code: u8) -> i16 {
    let x = !code;
    let sign = x & 0x80;
    let seg = ((x >> 4) & 0x07) as u32;
    let q = (x & 0x0F) as i32;
    let t = (((q << 3) + 0x84) << seg) - 0x84;
    if sign != 0 { (-t) as i16 } else { t as i16 }
}

/// Full ITU-T G.711 Table 1a/1b A-law decode lookup table.
pub const ALAW_TO_PCM16: [i16; 256] = {
    let mut table = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = alaw_to_linear(i as u8);
        i += 1;
    }
    table
};

/// Full ITU-T G.711 Table 2a/2b mu-law decode lookup table.
pub const ULAW_TO_PCM16: [i16; 256] = {
    let mut table = [0i16; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = ulaw_to_linear(i as u8);
        i += 1;
    }
    table
};

/// Encode a linear 16-bit PCM sample to an ITU-T G.711 A-law byte.
///
/// Uses branchless `leading_zeros` chord selection without a 16 KiB LUT.
#[inline]
#[must_use]
pub fn linear_to_alaw(sample: i16) -> u8 {
    let neg = sample < 0;
    let mag = if neg { (!sample) as u16 } else { sample as u16 } >> 3;
    let lz = (mag | 0x1F).leading_zeros();
    let seg = 11u32 - lz;
    let shift = if seg == 0 { 1 } else { seg };
    let q = ((mag >> shift) & 0x0F) as u8;
    let sign_bit = if neg { 0x00u8 } else { 0x80u8 };
    let code = sign_bit | ((seg as u8) << 4) | q;
    code ^ 0x55
}

/// Encode a linear 16-bit PCM sample to an ITU-T G.711 mu-law byte.
///
/// Uses branchless `leading_zeros` segment selection without a 16 KiB LUT.
#[inline]
#[must_use]
pub fn linear_to_ulaw(sample: i16) -> u8 {
    let neg = sample < 0;
    let clamped = (sample as i32).clamp(-ULAW_CLIP, ULAW_CLIP);
    let mag = (clamped.unsigned_abs() as u16) + ULAW_BIAS;
    let seg = (8u32 - mag.leading_zeros()) as u8;
    let q = ((mag >> (seg + 3)) & 0x0F) as u8;
    let sign_bit = if neg { 0x80u8 } else { 0x00u8 };
    !(sign_bit | (seg << 4) | q)
}
