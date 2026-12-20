//! Core ITU-T G.729A decoder with Annex B SID/DTX comfort noise generation
//! and bad-frame concealment (`bfi = 1`).

use crate::fixed_ops::{
    add, extract_h, l_add, l_mac, l_mult, l_shl, l_shr, l_sub, log2, mult, pow2, round_s, saturate,
    shl, shr, sub,
};
use crate::g729::bitstream::{G729FrameParams, G729SidParams};
use crate::g729::lsp::{int_lpc, lsf_to_lsp, lsp_dequant, lsp_stability, lsp_to_az};
use crate::g729::tables::{
    A100, B100, FREQ_PREV_RESET, GBK1, GBK2, IMAP1, IMAP2, INTER_3L, L_FRAME, L_INTER10, L_SUBFR,
    M, MA_NP, MEAN_ENER_Q10, PIT_MAX, PIT_MIN, PRED, UP_SAMP,
};

const EXC_BUF_LEN: usize = PIT_MAX as usize + L_INTER10 + L_FRAME;
const EXC_BASE: usize = PIT_MAX as usize + L_INTER10;
const SHARP_MIN: i16 = 3277; // 0.2 in Q14
const SHARP_MAX: i16 = 13017; // 0.7945 in Q14
const INITIAL_PAST_QUA_EN: i16 = -2381; // -14.0 dB in log2 Q10 units

/// Internal fixed-point state for one ITU-T G.729A/AB decoder instance.
pub struct G729Core {
    old_exc: [i16; EXC_BUF_LEN],
    mem_syn: [i16; M],
    lsp_old: [i16; M],
    freq_prev: [[i16; M]; MA_NP],
    past_qua_en: [i16; 4],
    old_t0: i16,
    sharp: i16,
    past_gain_pitch: i16,
    past_gain_code: i16,
    seed: u32,
    hpf_x: [i16; 2],
    hpf_y: [i32; 2],
    sid_lsf: [i16; M],
    sid_gain: i16,
    cur_cng_gain: i16,
    bfi_count: u8,
}

impl Default for G729Core {
    fn default() -> Self {
        Self::new()
    }
}

impl G729Core {
    /// Create a freshly initialized G.729A/AB decoder core.
    #[must_use]
    pub fn new() -> Self {
        let mut core = Self {
            old_exc: [0; EXC_BUF_LEN],
            mem_syn: [0; M],
            lsp_old: [0; M],
            freq_prev: [FREQ_PREV_RESET; MA_NP],
            past_qua_en: [INITIAL_PAST_QUA_EN; 4],
            old_t0: 60,
            sharp: SHARP_MIN,
            past_gain_pitch: 0,
            past_gain_code: 0,
            seed: 21_845,
            hpf_x: [0; 2],
            hpf_y: [0; 2],
            sid_lsf: FREQ_PREV_RESET,
            sid_gain: 0,
            cur_cng_gain: 0,
            bfi_count: 0,
        };
        lsf_to_lsp(&FREQ_PREV_RESET, &mut core.lsp_old);
        core
    }

    /// Reset all decoder filter memories, LSP history, and RNG state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Decode one 10 ms speech frame (`bfi = false`) or conceal one lost frame
    /// (`bfi = true`) into `out`.
    ///
    /// Returns `true` when bad-frame concealment ran (either because `bfi` was
    /// `true` or because the received `P0` parity bit failed verification).
    pub fn decode_frame(
        &mut self,
        params: &G729FrameParams,
        bfi: bool,
        out: &mut [i16; L_FRAME],
    ) -> bool {
        let bad = bfi || !params.p0_parity_ok();

        let mut lsp_new = self.lsp_old;
        if !bad {
            let mut lsf_new = [0i16; M];
            lsp_dequant(
                params.l0,
                params.l1,
                params.l2,
                params.l3,
                &mut self.freq_prev,
                &mut lsf_new,
            );
            lsf_to_lsp(&lsf_new, &mut lsp_new);
            self.bfi_count = 0;
        } else {
            self.bfi_count = self.bfi_count.saturating_add(1);
        }

        let mut a_t = [0i16; 2 * (M + 1)];
        int_lpc(&self.lsp_old, &lsp_new, &mut a_t);
        self.lsp_old = lsp_new;

        let mut syn = [0i16; L_FRAME];
        let mut t0_prev = self.old_t0;

        for sf in 0..2 {
            let exc_offset = EXC_BASE + sf * L_SUBFR;
            let (t0, t0_frac) = if bad {
                let lag = self.old_t0.clamp(PIT_MIN, PIT_MAX);
                self.old_t0 = add(self.old_t0, 1).min(PIT_MAX);
                (lag, 0)
            } else if sf == 0 {
                let (lag, frac) = decode_pitch_sf1(params.p1);
                t0_prev = lag;
                self.old_t0 = lag;
                (lag, frac)
            } else {
                let (lag, frac) = decode_pitch_sf2(params.p2, t0_prev);
                self.old_t0 = lag;
                (lag, frac)
            };

            // Adaptive codebook prediction.
            pred_lt_3(&mut self.old_exc, exc_offset, t0, t0_frac);

            // Algebraic fixed codebook vector.
            let mut code = [0i16; L_SUBFR];
            if bad {
                let c_rand = (self.next_rand() as u16) & 0x1FFF;
                let s_rand = (self.next_rand() as u8) & 0x0F;
                decod_acep(c_rand, s_rand, &mut code);
            } else if sf == 0 {
                decod_acep(params.c1, params.s1, &mut code);
            } else {
                decod_acep(params.c2, params.s2, &mut code);
            }

            // Pitch sharpening on fixed codebook contribution.
            pitch_sharp(&mut code, t0, self.sharp);

            // Gain decoding or concealment attenuation.
            let (gain_pitch, gain_code) = if bad {
                let gp = mult(self.past_gain_pitch, 29491); // * 0.90
                let gc = mult(self.past_gain_code, 32113); // * 0.98
                self.past_gain_pitch = gp;
                self.past_gain_code = gc;
                // Attenuate MA energy history softly (~1 dB per subframe in log2 Q10).
                for e in &mut self.past_qua_en {
                    *e = sub(*e, 170).max(INITIAL_PAST_QUA_EN);
                }
                (gp, gc)
            } else {
                let (ga, gb) = if sf == 0 {
                    (params.ga1, params.gb1)
                } else {
                    (params.ga2, params.gb2)
                };
                let (gp, gc) = dec_gain(ga, gb, &code, &mut self.past_qua_en);
                self.past_gain_pitch = gp;
                self.past_gain_code = gc;
                (gp, gc)
            };

            // Update sharpness factor for the next subframe.
            self.sharp = gain_pitch.clamp(SHARP_MIN, SHARP_MAX);

            // Combine adaptive (Q15 << 1 = Q16) and fixed (Q14 << 2 = Q16) excitation.
            for i in 0..L_SUBFR {
                let adapt = l_mult(self.old_exc[exc_offset + i], gain_pitch);
                let fixed = l_mult(code[i], gain_code);
                let total = l_add(l_shl(adapt, 1), l_shl(fixed, 2));
                self.old_exc[exc_offset + i] = round_s(total);
            }

            // All-pole LP synthesis filter.
            let a_slice = &a_t[sf * (M + 1)..(sf + 1) * (M + 1)];
            syn_filt(
                a_slice,
                &self.old_exc[exc_offset..exc_offset + L_SUBFR],
                &mut syn[sf * L_SUBFR..(sf + 1) * L_SUBFR],
                &mut self.mem_syn,
            );
        }

        // Shift excitation history left by one frame.
        self.old_exc.copy_within(L_FRAME..EXC_BUF_LEN, 0);

        // Post-process with 100 Hz high-pass filter.
        self.post_process(&syn, out);
        bad
    }

    /// Decode one 15-bit Annex B SID frame and synthesize 10 ms of comfort noise.
    pub fn decode_sid(&mut self, sid: &G729SidParams, out: &mut [i16; L_FRAME]) {
        // Update SID LSF target deterministically from (l0, l1, l2).
        let mut lsf = [0i16; M];
        let l1 = (sid.l1 as usize) & 0x1F;
        let l2 = (sid.l2 as usize) & 0x0F;
        for i in 0..M {
            let delta = ((l1 as i16 - 16) * 18) + ((l2 as i16 - 8) * 12) + ((sid.l0 as i16) * 24);
            lsf[i] = add(FREQ_PREV_RESET[i], delta);
        }
        lsp_stability(&mut lsf);
        self.sid_lsf = lsf;

        // Map 5-bit SID gain index to a smooth linear comfort-noise amplitude.
        self.sid_gain = sid_gain_from_index(sid.gain);
        self.cur_cng_gain = add(mult(self.cur_cng_gain, 24576), mult(self.sid_gain, 8192));
        self.synthesize_cng(out);
    }

    /// Continue Annex B DTX comfort-noise synthesis using the latest SID parameters.
    pub fn dtx_continuation(&mut self, out: &mut [i16; L_FRAME]) {
        self.cur_cng_gain = add(mult(self.cur_cng_gain, 28672), mult(self.sid_gain, 4096));
        self.synthesize_cng(out);
    }

    fn synthesize_cng(&mut self, out: &mut [i16; L_FRAME]) {
        let mut lsp_new = [0i16; M];
        lsf_to_lsp(&self.sid_lsf, &mut lsp_new);

        let mut a = [0i16; M + 1];
        lsp_to_az(&lsp_new, &mut a);
        self.lsp_old = lsp_new;

        let mut exc = [0i16; L_FRAME];
        for s in &mut exc {
            let n = self.next_rand();
            *s = mult(n, self.cur_cng_gain);
        }

        self.old_exc.copy_within(L_FRAME..EXC_BUF_LEN, 0);
        self.old_exc[EXC_BUF_LEN - L_FRAME..].copy_from_slice(&exc);

        let mut syn = [0i16; L_FRAME];
        syn_filt(&a, &exc[..L_SUBFR], &mut syn[..L_SUBFR], &mut self.mem_syn);
        syn_filt(&a, &exc[L_SUBFR..], &mut syn[L_SUBFR..], &mut self.mem_syn);

        self.past_gain_pitch = 0;
        self.past_gain_code = self.cur_cng_gain;
        self.post_process(&syn, out);
    }

    fn post_process(&mut self, input: &[i16; L_FRAME], output: &mut [i16; L_FRAME]) {
        for i in 0..L_FRAME {
            let x0 = input[i];
            let x1 = self.hpf_x[0];
            let x2 = self.hpf_x[1];
            let y1 = self.hpf_y[0];
            let y2 = self.hpf_y[1];

            let mut acc = l_mult(x0, B100[0]);
            acc = l_mac(acc, x1, B100[1]);
            acc = l_mac(acc, x2, B100[2]);
            // Feedback poles in Q12.
            let fb1 = ((y1 as i64) * (A100[1] as i64)) >> 12;
            let fb2 = ((y2 as i64) * (A100[2] as i64)) >> 12;
            let total = (acc as i64) + fb1 + fb2;
            let y0 = total.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

            self.hpf_x[1] = x1;
            self.hpf_x[0] = x0;
            self.hpf_y[1] = y1;
            self.hpf_y[0] = y0;

            output[i] = saturate(l_shr(l_add(y0, 1 << 12), 13));
        }
    }

    #[inline]
    fn next_rand(&mut self) -> i16 {
        // Classic G.729 linear congruential PRNG (mod 2^32, upper 16 bits).
        self.seed = self.seed.wrapping_mul(31_821).wrapping_add(13_849);
        (self.seed >> 16) as i16
    }
}

fn decode_pitch_sf1(p1: u8) -> (i16, i16) {
    let idx = p1 as i16;
    if idx < 197 {
        let t0 = (idx + 2) / 3 + 19;
        let t0_frac = idx - t0 * 3 + 58;
        (t0.clamp(PIT_MIN, PIT_MAX), t0_frac.clamp(-1, 1))
    } else {
        let t0 = idx - 112;
        (t0.clamp(PIT_MIN, PIT_MAX), 0)
    }
}

fn decode_pitch_sf2(p2: u8, t0_sf1: i16) -> (i16, i16) {
    let t0_min = (t0_sf1 - 5).clamp(PIT_MIN, PIT_MAX - 9);
    let idx = p2 as i16;
    let t0 = (idx + 2) / 3 - 1 + t0_min;
    let t0_frac = idx - 2 - (t0 - t0_min) * 3;
    (t0.clamp(PIT_MIN, PIT_MAX), t0_frac.clamp(-1, 1))
}

fn pred_lt_3(exc: &mut [i16; EXC_BUF_LEN], offset: usize, t0: i16, frac: i16) {
    let mut t = t0 as usize;
    let mut f = -frac;
    if f < 0 {
        f += UP_SAMP as i16;
        t = t.saturating_add(1);
    }
    let f_u = (f as usize) % UP_SAMP;

    for j in 0..L_SUBFR {
        let pos = (offset + j).saturating_sub(t);
        let mut s = 0i32;
        for k in 0..L_INTER10 {
            let idx_f = f_u + k * UP_SAMP;
            let idx_r = (UP_SAMP - f_u) + k * UP_SAMP;
            if idx_f < INTER_3L.len() && pos >= k {
                s = l_mac(s, exc[pos - k], INTER_3L[idx_f]);
            }
            if idx_r < INTER_3L.len() && pos + 1 + k < offset + j {
                s = l_mac(s, exc[pos + 1 + k], INTER_3L[idx_r]);
            }
        }
        exc[offset + j] = round_s(s);
    }
}

fn decod_acep(index: u16, signs: u8, cod: &mut [i16; L_SUBFR]) {
    cod.fill(0);
    let m0 = ((index & 7) * 5) as usize;
    let m1 = (((index >> 3) & 7) * 5 + 1) as usize;
    let m2 = (((index >> 6) & 7) * 5 + 2) as usize;
    let t3 = ((index >> 9) & 1) as usize;
    let m3 = (((index >> 10) & 7) * 5 + 3) as usize + t3;

    let pos = [m0, m1, m2, m3];
    for (p, &slot) in pos.iter().enumerate() {
        let amp = if ((signs >> p) & 1) != 0 {
            8191i16
        } else {
            -8192i16
        };
        if slot < L_SUBFR {
            cod[slot] = add(cod[slot], amp);
        }
    }
}

fn pitch_sharp(code: &mut [i16; L_SUBFR], t0: i16, sharp: i16) {
    let lag = t0.max(1) as usize;
    if lag < L_SUBFR {
        for i in lag..L_SUBFR {
            let tmp = mult(code[i - lag], sharp);
            code[i] = add(code[i], shl(tmp, 1));
        }
    }
}

fn dec_gain(ga: u8, gb: u8, code: &[i16; L_SUBFR], past_qua_en: &mut [i16; 4]) -> (i16, i16) {
    let idx1 = IMAP1[(ga as usize) & 0x07] as usize;
    let idx2 = IMAP2[(gb as usize) & 0x0F] as usize;

    // Predict mean innovation energy in log2 Q10 units via 4th-order MA filter.
    // past_qua_en is log2 Q10, PRED is Q14, l_mac yields Q25; << 1 -> Q26, extract_h -> Q10.
    let mut ener_pred = 0i32;
    for i in 0..4 {
        ener_pred = l_mac(ener_pred, past_qua_en[i], PRED[i]);
    }
    let pred_log2_q10 = extract_h(l_shl(ener_pred, 1)) as i32;

    // Mean per-sample energy of the fixed codebook vector (code is Q13; >> 3 = Q10;
    // sum of squares via l_mac is Q21). Subtract log2(L_SUBFR = 40) * 1024 = 5450.
    let mut code_ener = 1i32;
    for &c in code {
        code_ener = l_mac(code_ener, shr(c, 3), shr(c, 3));
    }
    let (exp_c, frac_c) = log2(code_ener);
    let log_code_en_q10 = (((exp_c as i32) - 21) << 10) + ((frac_c as i32) >> 5) - 5450;

    let log2_gcode0_q10 = (MEAN_ENER_Q10 as i32) + pred_log2_q10 - (log_code_en_q10 >> 1);
    let exp_part = (log2_gcode0_q10 >> 10).clamp(-14, 15) as i16;
    let frac_g = ((log2_gcode0_q10 & 0x3FF) << 5) as i16;
    // Keep pow2 output in Q14 so small gcode0 values do not truncate before scaling.
    let gcode0_q14 = pow2(add(exp_part, 14), frac_g);

    let gp = ((GBK1[idx1][0] as i32) + (GBK2[idx2][0] as i32)).clamp(0, 19661) as i16;
    let gc_corr_q13 = ((GBK1[idx1][1] as i32) + (GBK2[idx2][1] as i32)).max(256);
    // gcode0_q14 * gc_corr_q13 is Q27 -> shift right by 27 for Q0 gain_code.
    let gc = (((gcode0_q14 as i64) * (gc_corr_q13 as i64)) >> 27).clamp(0, i16::MAX as i64) as i16;

    // Update MA energy history in log2 Q10 units (clamped to [-14 dB, +24 dB]).
    let (exp_q, frac_q) = log2(gc_corr_q13);
    let qua_en = ((((exp_q as i32) - 13) << 10) + ((frac_q as i32) >> 5))
        .clamp(INITIAL_PAST_QUA_EN as i32, 4096) as i16;
    past_qua_en.rotate_right(1);
    past_qua_en[0] = qua_en;

    (gp, gc)
}

fn syn_filt(a: &[i16], exc: &[i16], out: &mut [i16], mem: &mut [i16; M]) {
    let mut buf = [0i16; L_SUBFR + M];
    buf[..M].copy_from_slice(mem);

    for i in 0..exc.len() {
        let mut s = l_mult(exc[i], a[0]);
        for j in 1..=M {
            s = l_sub(s, l_mult(a[j], buf[M + i - j]));
        }
        buf[M + i] = round_s(l_shl(s, 3));
        out[i] = buf[M + i];
    }

    mem.copy_from_slice(&buf[exc.len()..exc.len() + M]);
}

#[inline]
const fn sid_gain_from_index(gain_idx: u8) -> i16 {
    let idx = (gain_idx & 0x1F) as i32;
    // Smooth exponential ramp across 5-bit SID gain range (~-60 dBov to -18 dBov).
    let amp = 8 + (idx * idx * 4) / 3;
    if amp > 4096 { 4096 } else { amp as i16 }
}
