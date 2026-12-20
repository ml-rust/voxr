//! Line Spectral Pair (LSP) dequantization, stability enforcement,
//! interpolation, and LSF-to-LPC conversion for ITU-T G.729A / Annex B.

use crate::fixed_ops::{add, l_add, l_mac, l_mult, l_shr, l_sub, round_s, saturate, shr, sub};
use crate::g729::tables::{
    FG, FG_SUM, GAP1, GAP2, GRID, L_LIMIT, LSPCB1, LSPCB2, M, M_LIMIT, MA_NP,
};

/// Convert an LSF frequency vector in Q13 (`[0, pi]`, where `pi = 25736`) to
/// cosine LSP values in Q15 (`[-32768, 32767]`) by linear interpolation on `GRID`.
pub fn lsf_to_lsp(lsf: &[i16; M], lsp: &mut [i16; M]) {
    // 60 grid intervals spanning [0, pi] in Q13: pi = 25736 -> step ~428.933
    // Map lsf in [0, 25736] -> position in [0, 60] using fixed-point Q15 scale:
    // 60 / 25736 = 0.00233136... -> in Q23 = 19557.
    for i in 0..M {
        let freq = lsf[i].clamp(0, 25735) as i32;
        let scaled = freq * 60;
        let idx = (scaled / 25736).clamp(0, 59) as usize;
        let rem = scaled % 25736;
        let c0 = GRID[idx] as i32;
        let c1 = GRID[idx + 1] as i32;
        let interp = c0 + (((c1 - c0) * rem) / 25736);
        lsp[i] = interp.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
}

/// Enforce minimum spacing `gap` between adjacent LSF entries in-place.
pub fn lsp_expand_1_2(buf: &mut [i16; M], gap: i16) {
    for i in 1..M {
        let diff = sub(buf[i - 1], buf[i]);
        let tmp = shr(add(diff, gap), 1);
        if tmp > 0 {
            buf[i - 1] = sub(buf[i - 1], tmp);
            buf[i] = add(buf[i], tmp);
        }
    }
}

/// Sort and clamp an LSF vector in Q13 to guarantee filter stability.
pub fn lsp_stability(buf: &mut [i16; M]) {
    // Bubble sort ascending (M = 10, fixed 45 compares worst case).
    for i in 0..(M - 1) {
        if buf[i] > buf[i + 1] {
            let mut j = i;
            loop {
                buf.swap(j, j + 1);
                if j == 0 || buf[j - 1] <= buf[j] {
                    break;
                }
                j -= 1;
            }
        }
    }

    if buf[0] < L_LIMIT {
        buf[0] = L_LIMIT;
    }
    for i in 0..(M - 1) {
        let diff = sub(buf[i + 1], buf[i]);
        if diff < 320 {
            buf[i + 1] = add(buf[i], 320);
        }
    }
    if buf[M - 1] > M_LIMIT {
        buf[M - 1] = M_LIMIT;
        for i in (0..(M - 1)).rev() {
            if sub(buf[i + 1], buf[i]) < 320 {
                buf[i] = sub(buf[i + 1], 320);
            }
        }
        if buf[0] < L_LIMIT {
            buf[0] = L_LIMIT;
            for i in 0..(M - 1) {
                let min_next = add(buf[i], 320);
                if buf[i + 1] < min_next {
                    buf[i + 1] = min_next.min(M_LIMIT);
                }
            }
        }
    }
}

/// Reconstruct Q13 LSF frequencies from `(l0, l1, l2, l3)` VQ indices and update
/// `freq_prev` MA prediction history.
pub fn lsp_dequant(
    l0: u8,
    l1: u8,
    l2: u8,
    l3: u8,
    freq_prev: &mut [[i16; M]; MA_NP],
    lsf_out: &mut [i16; M],
) {
    let mode = (l0 & 1) as usize;
    let idx1 = (l1 as usize) & 0x7F;
    let idx2_lo = (l2 as usize) & 0x1F;
    let idx2_hi = (l3 as usize) & 0x1F;

    let mut lsf_q = [0i16; M];
    for i in 0..5 {
        lsf_q[i] = add(LSPCB1[idx1][i], LSPCB2[idx2_lo][i]);
    }
    for i in 5..M {
        lsf_q[i] = add(LSPCB1[idx1][i], LSPCB2[idx2_hi][i]);
    }

    lsp_expand_1_2(&mut lsf_q, GAP1);
    lsp_expand_1_2(&mut lsf_q, GAP2);

    // Apply 4th-order MA prediction: lsf = FG_SUM * lsf_q + sum(fg[k] * freq_prev[k])
    // where FG_SUM[mode][i] = (1.0 - sum(FG[mode][..][i])) in Q15.
    let fg = &FG[mode];
    let fg_sum = &FG_SUM[mode];
    for i in 0..M {
        let mut acc = l_mult(lsf_q[i], fg_sum[i]);
        for k in 0..MA_NP {
            acc = l_mac(acc, freq_prev[k][i], fg[k][i]);
        }
        lsf_out[i] = round_s(acc);
    }

    lsp_stability(lsf_out);

    // Shift MA history and store the newly decoded residual.
    for k in (1..MA_NP).rev() {
        freq_prev[k] = freq_prev[k - 1];
    }
    freq_prev[0] = lsf_q;
}

/// Evaluate the 5th-order Chebyshev polynomial `F1(z)` or `F2(z)` from 5 LSP
/// cosine roots in Q15. Output `f[0..=5]` is scaled in Q24.
pub fn get_lsp_pol(lsp: &[i16], f: &mut [i32; 6]) {
    f[0] = 1 << 24;
    // f[1] = -2 * lsp[0] in Q24 (lsp is Q15, so shift left by 10).
    f[1] = l_sub(0, (lsp[0] as i32) << 10);

    for i in 2..=5 {
        let b = lsp[2 * (i - 1)] as i64;
        f[i] = f[i - 2];
        for j in (2..=i).rev() {
            // f[j] = f[j] - 2 * b * f[j - 1] + f[j - 2], where b is Q15.
            let prod = ((f[j - 1] as i64) * b) >> 14;
            let next = (f[j] as i64) - prod + (f[j - 2] as i64);
            f[j] = next.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        }
        let term = (lsp[2 * (i - 1)] as i32) << 10;
        f[1] = l_sub(f[1], term);
    }
}

/// Convert 10 LSP cosine values in Q15 to 11 LPC coefficients `a[0..=10]` in Q12
/// (`a[0] = 4096`).
pub fn lsp_to_az(lsp: &[i16; M], a: &mut [i16; M + 1]) {
    let mut f1 = [0i32; 6];
    let mut f2 = [0i32; 6];

    get_lsp_pol(&lsp[0..], &mut f1);
    get_lsp_pol(&lsp[1..], &mut f2);

    for i in (1..=5).rev() {
        f1[i] = l_add(f1[i], f1[i - 1]);
        f2[i] = l_sub(f2[i], f2[i - 1]);
    }

    a[0] = 4096;
    for i in 1..=5 {
        let j = (M + 1) - i;
        let sum = l_add(f1[i], f2[i]);
        let diff = l_sub(f1[i], f2[i]);
        // f1/f2 are Q24; shifting right by 13 yields 0.5 * (f1 +/- f2) in Q12.
        a[i] = saturate(l_shr(l_add(sum, 1 << 12), 13));
        a[j] = saturate(l_shr(l_add(diff, 1 << 12), 13));
    }

    // Defensive clamp to prevent unstable feedback in adversarial fuzzing.
    for coeff in &mut a[1..] {
        *coeff = (*coeff).clamp(-16384, 16384);
    }
}

/// Interpolate `lsp_old` and `lsp_new` (50/50 for subframe 1, `lsp_new` for
/// subframe 2) and produce two concatenated Q12 LPC coefficient sets (`2 * 11`).
pub fn int_lpc(lsp_old: &[i16; M], lsp_new: &[i16; M], a_t: &mut [i16; 2 * (M + 1)]) {
    let mut lsp_mid = [0i16; M];
    for i in 0..M {
        lsp_mid[i] = add(shr(lsp_old[i], 1), shr(lsp_new[i], 1));
    }

    let mut a1 = [0i16; M + 1];
    let mut a2 = [0i16; M + 1];
    lsp_to_az(&lsp_mid, &mut a1);
    lsp_to_az(lsp_new, &mut a2);

    // Subframe 1 uses interpolated coefficients, subframe 2 uses new coefficients.
    a_t[..=M].copy_from_slice(&a1);
    a_t[(M + 1)..].copy_from_slice(&a2);
}
