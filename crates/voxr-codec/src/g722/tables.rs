//! Exact ITU-T G.722 QMF and SB-ADPCM quantization/adaptation tables.

/// Even-indexed taps `h[0], h[2], ..., h[22]` of the symmetric 24-tap QMF
/// (ITU-T G.722 Tables 11 and 12).
///
/// Sum equals `4096`.
pub(super) const QMF_EVEN: [i32; 12] = [3, -11, 12, 32, -210, 951, 3876, -805, 362, -156, 53, -11];

/// Odd-indexed taps `h[1], h[3], ..., h[23]` of the symmetric 24-tap QMF.
/// Reverse of [`QMF_EVEN`]; sum equals `4096`.
pub(super) const QMF_ODD: [i32; 12] = [-11, 53, -156, 362, -805, 3876, 951, -210, 32, 12, -11, 3];

/// Lower sub-band 6-bit quantizer decision levels (`rl6` / `q6`, scaled by `2^12`).
pub(super) const Q6_DECISION: [i32; 30] = [
    0, 35, 72, 110, 150, 190, 233, 276, 323, 370, 422, 473, 530, 587, 650, 714, 786, 858, 940,
    1023, 1121, 1219, 1339, 1458, 1612, 1765, 1980, 2195, 2557, 2919,
];

/// Lower sub-band 4-bit inverse quantizer table (`qq4_code4_table`, scaled by `2^15`).
///
/// Used in predictor feedback for all three G.722 bit-rate modes and for
/// Mode 3 (48 kbps) output reconstruction.
pub(super) const QQ4_CODE4: [i32; 16] = [
    0, -20456, -12896, -8968, -6288, -4240, -2584, -1200, 20456, 12896, 8968, 6288, 4240, 2584,
    1200, 0,
];

/// Lower sub-band 5-bit inverse quantizer table (`qq5_code5_table`, scaled by `2^15`).
///
/// Used for Mode 2 (56 kbps) output reconstruction.
pub(super) const QQ5_CODE5: [i32; 32] = [
    -280, -280, -23352, -17560, -14120, -11664, -9752, -8184, -6864, -5712, -4696, -3784, -2960,
    -2208, -1520, -880, 23352, 17560, 14120, 11664, 9752, 8184, 6864, 5712, 4696, 3784, 2960, 2208,
    1520, 880, 280, -280,
];

/// Lower sub-band 6-bit inverse quantizer table (`qq6_code6_table`, scaled by `2^15`).
///
/// Used for Mode 1 (64 kbps) output reconstruction.
pub(super) const QQ6_CODE6: [i32; 64] = [
    -136, -136, -136, -136, -24808, -21904, -19008, -16704, -14984, -13512, -12280, -11192, -10232,
    -9360, -8576, -7856, -7192, -6576, -6000, -5456, -4944, -4464, -4008, -3576, -3168, -2776,
    -2400, -2040, -1696, -1360, -1040, -728, 24808, 21904, 19008, 16704, 14984, 13512, 12280,
    11192, 10232, 9360, 8576, 7856, 7192, 6576, 6000, 5456, 4944, 4464, 4008, 3576, 3168, 2776,
    2400, 2040, 1696, 1360, 1040, 728, 432, 136, -432, -136,
];

/// Lower sub-band log scale factor multiplier table (`wl_table`).
pub(super) const WL_TABLE: [i32; 8] = [-60, -30, 58, 172, 334, 538, 1198, 3042];

/// Mapping from 4-bit lower sub-band codeword (`il >> 2`) to [`WL_TABLE`] index.
pub(super) const WL_IDX: [usize; 16] = [0, 7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 1, 0];

/// Upper sub-band 2-bit quantizer decision threshold (`qh`, scaled by `2^12`).
pub(super) const QH_THRESHOLD: i32 = 564;

/// Upper sub-band 2-bit inverse quantizer table (`qq2_code2_table`, scaled by `2^15`).
pub(super) const QQ2_CODE2: [i32; 4] = [-7408, -1616, 7408, 1616];

/// Upper sub-band log scale factor multiplier table (`wh_table`).
///
/// Index `1` is used for the inner magnitude bins (`ih & 1 == 1`) and index `2`
/// for the outer magnitude bins (`ih & 1 == 0`).
pub(super) const WH_TABLE: [i32; 3] = [0, -214, 798];

/// Inverse base-2 logarithm table (`ilb_table`) for scale-factor adaptation.
pub(super) const ILB_TABLE: [i32; 32] = [
    2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774, 2834,
    2896, 2960, 3025, 3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838, 3922, 4008,
];

/// Saturate a signed 32-bit value to the signed 15-bit range `[-16384, 16383]`.
#[inline]
pub(super) const fn saturate_15(x: i32) -> i32 {
    if x > 16_383 {
        16_383
    } else if x < -16_384 {
        -16_384
    } else {
        x
    }
}

/// Saturate a signed 32-bit value to the signed 16-bit range `[-32768, 32767]`.
#[inline]
pub(super) const fn saturate_16(x: i32) -> i16 {
    if x > 32_767 {
        32_767
    } else if x < -32_768 {
        -32_768
    } else {
        x as i16
    }
}
