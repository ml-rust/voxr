//! ITU-T G.722 SB-ADPCM core and 24-tap symmetric QMF filterbanks.

use crate::g722::tables::{
    ILB_TABLE, Q6_DECISION, QH_THRESHOLD, QMF_EVEN, QMF_ODD, QQ2_CODE2, QQ4_CODE4, QQ5_CODE5,
    QQ6_CODE6, WH_TABLE, WL_IDX, WL_TABLE, saturate_15, saturate_16,
};

const LOWER_DET_INIT: i32 = 32;
const UPPER_DET_INIT: i32 = 8;
const LOWER_NB_MAX: i32 = 18_432;
const UPPER_NB_MAX: i32 = 22_528;

/// Operating bit-rate mode for ITU-T G.722.
///
/// Per RFC 3551 section 4.5.2, all three modes transmit a 64 kbps octet stream
/// (one byte per two 16 kHz samples). Modes 2 and 3 zero (on encode) and ignore
/// (on decode) the 1 or 2 least-significant bits of the 6-bit lower sub-band
/// codeword rather than bit-packing the stream.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum G722Mode {
    /// Mode 1: 64 kbps (6-bit lower + 2-bit upper sub-band).
    #[default]
    Mode1_64kbps,
    /// Mode 2: 56 kbps (5-bit lower + 2-bit upper sub-band).
    Mode2_56kbps,
    /// Mode 3: 48 kbps (4-bit lower + 2-bit upper sub-band).
    Mode3_48kbps,
}

impl G722Mode {
    #[inline]
    pub(super) const fn low_mask(self) -> u8 {
        match self {
            Self::Mode1_64kbps => 0x3F,
            Self::Mode2_56kbps => 0x3E,
            Self::Mode3_48kbps => 0x3C,
        }
    }
}

/// Adaptive 2-pole / 6-zero predictor and log scale-factor state for one sub-band.
struct BandState {
    /// Predicted signal `s = sat16(sz + sp)`.
    s: i32,
    /// Pole predictor output.
    sp: i32,
    /// Zero predictor output.
    sz: i32,
    /// Reconstructed signal history `r[0..=2]`.
    r: [i32; 3],
    /// Pole predictor coefficients `a[1..=2]` (index 0 unused).
    a: [i32; 3],
    /// Partially reconstructed signal history `p[0..=2]`.
    p: [i32; 3],
    /// Quantized difference history `d[1..=6]` (index 0 unused).
    d: [i32; 7],
    /// Zero predictor coefficients `b[1..=6]` (index 0 unused).
    b: [i32; 7],
    /// Logarithmic quantizer scale factor.
    nb: i32,
    /// Linear quantizer scale factor.
    det: i32,
}

impl BandState {
    const fn new(det_init: i32) -> Self {
        Self {
            s: 0,
            sp: 0,
            sz: 0,
            r: [0; 3],
            a: [0; 3],
            p: [0; 3],
            d: [0; 7],
            b: [0; 7],
            nb: 0,
            det: det_init,
        }
    }

    fn reset(&mut self, det_init: i32) {
        *self = Self::new(det_init);
    }

    /// Update the 6-zero and 2-pole adaptive predictors (ITU-T G.722 Block 4)
    /// and compute the next predicted signal.
    fn adapt(&mut self, d: i32) {
        // Zero-predictor coefficient update (UPZERO).
        let mut bp = [0i32; 7];
        let mut i = 1;
        while i <= 6 {
            let decayed = (self.b[i] * 255) >> 8;
            bp[i] = if d != 0 {
                decayed + if (d ^ self.d[i]) < 0 { -128 } else { 128 }
            } else {
                decayed
            };
            i += 1;
        }

        // Pole-predictor coefficient update (UPPOL1 / UPPOL2).
        let p0 = i32::from(saturate_16(d.saturating_add(self.sz)));
        let wd1_a1 = if (p0 ^ self.p[0]) < 0 { -192 } else { 192 };
        let mut ap1 = wd1_a1 + ((self.a[1] * 255) >> 8);

        let fa = self.a[1].saturating_mul(4).clamp(-32_767, 32_767);
        let wd1_a2 = if (p0 ^ self.p[0]) < 0 { fa } else { -fa } >> 7;
        let wd2_a2 = if (p0 ^ self.p[1]) < 0 { -128 } else { 128 };
        let ap2 = (wd1_a2 + wd2_a2 + ((self.a[2] * 127) >> 7)).clamp(-12_288, 12_288);
        let lim1 = 15_360 - ap2;
        ap1 = ap1.clamp(-lim1, lim1);

        // Shift delay lines and store updated coefficients.
        let r0 = i32::from(saturate_16(self.s.saturating_add(d)));
        self.r[2] = self.r[1];
        self.r[1] = self.r[0];
        self.r[0] = r0;
        self.p[2] = self.p[1];
        self.p[1] = self.p[0];
        self.p[0] = p0;

        self.d.copy_within(1..6, 2);
        self.d[1] = i32::from(saturate_16(d.saturating_mul(2)));
        self.b = bp;
        self.a[1] = ap1;
        self.a[2] = ap2;

        // Compute zero- and pole-section predictions (FILTEZ / FILTEP).
        let mut sz = 0i32;
        let mut j = 1;
        while j <= 6 {
            sz = sz.saturating_add((self.b[j] * self.d[j]) >> 15);
            j += 1;
        }
        self.sz = sz;

        let sp = ((self.a[1] * self.r[0]) >> 14) + ((self.a[2] * self.r[1]) >> 14);
        self.sp = sp;
        self.s = i32::from(saturate_16(self.sz.saturating_add(self.sp)));
    }

    #[inline]
    fn update_scale_low(&mut self, il4: usize) {
        let nb = (((self.nb * 127) >> 7) + WL_TABLE[WL_IDX[il4]]).clamp(0, LOWER_NB_MAX);
        self.nb = nb;
        self.det = inverse_log_scale(nb, 8, LOWER_DET_INIT);
    }

    #[inline]
    fn update_scale_high(&mut self, ih: usize) {
        let wh_idx = if (ih & 1) != 0 { 1 } else { 2 };
        let nb = (((self.nb * 127) >> 7) + WH_TABLE[wh_idx]).clamp(0, UPPER_NB_MAX);
        self.nb = nb;
        self.det = inverse_log_scale(nb, 10, UPPER_DET_INIT);
    }
}

#[inline]
fn inverse_log_scale(nb: i32, bias: i32, det_min: i32) -> i32 {
    let w1 = ((nb >> 6) & 31) as usize;
    let shift = bias - (nb >> 11);
    let mant = ILB_TABLE[w1];
    let scaled = if shift >= 0 {
        mant >> shift
    } else {
        mant << (-shift)
    };
    (scaled << 2).max(det_min)
}

#[inline]
fn quantize_low(el: i32, det: i32) -> u8 {
    let limit = ((el ^ (el >> 31)) + 1) << 12;
    let mut mil = 1usize;
    while mil < 30 && limit > Q6_DECISION[mil] * det {
        mil += 1;
    }
    mil -= 1;
    if el >= 0 {
        (61 - mil) as u8
    } else {
        ((if mil < 2 { 63 } else { 33 }) - mil) as u8
    }
}

#[inline]
fn quantize_high(eh: i32, det: i32) -> u8 {
    let limit = ((eh ^ (eh >> 31)) + 1) << 12;
    let thresh = QH_THRESHOLD * det;
    if eh >= 0 {
        if limit > thresh { 2 } else { 3 }
    } else if limit > thresh {
        0
    } else {
        1
    }
}

/// Low-level G.722 SB-ADPCM encoder with 24-tap transmit QMF.
pub(super) struct G722AdpcmEncoder {
    mode: G722Mode,
    tx_x: [i32; 24],
    lo: BandState,
    hi: BandState,
}

impl G722AdpcmEncoder {
    pub(super) const fn new(mode: G722Mode) -> Self {
        Self {
            mode,
            tx_x: [0; 24],
            lo: BandState::new(LOWER_DET_INIT),
            hi: BandState::new(UPPER_DET_INIT),
        }
    }

    pub(super) fn reset(&mut self) {
        self.tx_x.fill(0);
        self.lo.reset(LOWER_DET_INIT);
        self.hi.reset(UPPER_DET_INIT);
    }

    /// Encode one pair of 16 kHz `i16` PCM samples into one G.722 wire octet.
    #[inline]
    pub(super) fn encode_pair(&mut self, s0: i16, s1: i16) -> u8 {
        self.tx_x.copy_within(0..22, 2);
        self.tx_x[0] = i32::from(s1);
        self.tx_x[1] = i32::from(s0);

        let mut sum_even = 0i32;
        let mut sum_odd = 0i32;
        let mut i = 0;
        while i < 12 {
            sum_even += QMF_EVEN[i] * self.tx_x[2 * i];
            sum_odd += QMF_ODD[i] * self.tx_x[2 * i + 1];
            i += 1;
        }
        let xlow = saturate_15((sum_even + sum_odd) >> 14);
        let xhigh = saturate_15((sum_even - sum_odd) >> 14);

        self.encode_subbands(xlow, xhigh)
    }

    /// Encode one lower/upper sub-band sample pair, bypassing the TX QMF.
    #[inline]
    pub(crate) fn encode_subbands(&mut self, xlow: i32, xhigh: i32) -> u8 {
        let el = i32::from(saturate_16(xlow.saturating_sub(self.lo.s)));
        let il = quantize_low(el, self.lo.det);
        let il4 = (il >> 2) as usize;
        let dlt = (self.lo.det * QQ4_CODE4[il4]) >> 15;
        self.lo.update_scale_low(il4);
        self.lo.adapt(dlt);

        let eh = i32::from(saturate_16(xhigh.saturating_sub(self.hi.s)));
        let ih = quantize_high(eh, self.hi.det);
        let ih_idx = ih as usize;
        let dh = (self.hi.det * QQ2_CODE2[ih_idx]) >> 15;
        self.hi.update_scale_high(ih_idx);
        self.hi.adapt(dh);

        (ih << 6) | (il & self.mode.low_mask())
    }
}

/// Low-level G.722 SB-ADPCM decoder with 24-tap receive QMF.
pub(super) struct G722AdpcmDecoder {
    mode: G722Mode,
    rx_u: [i32; 12],
    rx_v: [i32; 12],
    lo: BandState,
    hi: BandState,
}

impl G722AdpcmDecoder {
    pub(super) const fn new(mode: G722Mode) -> Self {
        Self {
            mode,
            rx_u: [0; 12],
            rx_v: [0; 12],
            lo: BandState::new(LOWER_DET_INIT),
            hi: BandState::new(UPPER_DET_INIT),
        }
    }

    pub(super) fn reset(&mut self) {
        self.rx_u.fill(0);
        self.rx_v.fill(0);
        self.lo.reset(LOWER_DET_INIT);
        self.hi.reset(UPPER_DET_INIT);
    }

    /// Decode one G.722 wire octet into one pair of 16 kHz `i16` PCM samples.
    #[inline]
    pub(super) fn decode_pair(&mut self, code: u8) -> (i16, i16) {
        let (rlow, rhigh) = self.decode_subbands(code);

        self.rx_u.copy_within(0..11, 1);
        self.rx_v.copy_within(0..11, 1);
        self.rx_u[0] = rlow.saturating_add(rhigh);
        self.rx_v[0] = rlow.saturating_sub(rhigh);

        let mut acc_even = 0i32;
        let mut acc_odd = 0i32;
        let mut i = 0;
        while i < 12 {
            acc_even += QMF_EVEN[i] * self.rx_v[i];
            acc_odd += QMF_ODD[i] * self.rx_u[i];
            i += 1;
        }
        (saturate_16(acc_even >> 11), saturate_16(acc_odd >> 11))
    }

    /// Decode one G.722 wire octet into lower/upper sub-band samples, bypassing the RX QMF.
    #[inline]
    pub(crate) fn decode_subbands(&mut self, code: u8) -> (i32, i32) {
        let ih = ((code >> 6) & 0x03) as usize;
        let il = (code & 0x3F) as usize;
        let il4 = il >> 2;

        let qval = match self.mode {
            G722Mode::Mode1_64kbps => QQ6_CODE6[il],
            G722Mode::Mode2_56kbps => QQ5_CODE5[il >> 1],
            G722Mode::Mode3_48kbps => QQ4_CODE4[il4],
        };
        let rlow = i32::from(saturate_16(
            self.lo.s.saturating_add((self.lo.det * qval) >> 15),
        ));
        let dlt = (self.lo.det * QQ4_CODE4[il4]) >> 15;
        self.lo.update_scale_low(il4);
        self.lo.adapt(dlt);

        let dh = (self.hi.det * QQ2_CODE2[ih]) >> 15;
        let rhigh = i32::from(saturate_16(self.hi.s.saturating_add(dh)));
        self.hi.update_scale_high(ih);
        self.hi.adapt(dh);

        (rlow, rhigh)
    }
}
