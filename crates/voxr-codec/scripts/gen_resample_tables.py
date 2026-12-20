#!/usr/bin/env python3
"""Generate static const polyphase FIR tables for voxr-codec StreamingResampler.

Pure Python standard library (math only). Generates Kaiser-windowed sinc
low-pass prototype filters normalized per polyphase branch for exact unity DC
gain, stored in forward-convolution (reversed-tap) order so inner dot products
walk both input and coefficient slices contiguously.
"""

from __future__ import annotations

import math
from pathlib import Path

RATES = (8000, 12000, 16000, 24000, 48000)

# (variant_name, taps_per_low_rate_sample K, kaiser_beta, pb_edge_frac, sb_edge_frac, max_pb_ripple_db, min_sb_atten_db)
PROFILES = (
    ("VOIP", 32, 7.2, 0.400, 0.550, 0.05, 72.0),
    ("HIGH", 64, 9.7, 0.425, 0.525, 0.01, 96.0),
)


def bessel_i0(x: float) -> float:
    """Modified Bessel function of the first kind, order 0."""
    ax = abs(x)
    half = 0.5 * ax
    term = 1.0
    total = 1.0
    for k in range(1, 100):
        term *= (half / k) ** 2
        total += term
        if term <= total * 1e-17:
            break
    return total


def sinc(x: float) -> float:
    if x == 0.0:
        return 1.0
    px = math.pi * x
    return math.sin(px) / px


def design_prototype(l_factor: int, m_factor: int, k_taps: int, beta: float) -> tuple[list[float], int, int]:
    """Design Kaiser-windowed sinc prototype and return (polyphase_rev_coeffs, proto_len, taps_per_phase)."""
    n_proto = k_taps * max(l_factor, m_factor)
    taps_per_phase = math.ceil(n_proto / l_factor)
    center = 0.5 * (n_proto - 1)
    half_win = 0.5 * (n_proto - 1)
    # Cutoff f_c = 0.475 * f_low; f_c / f_proto = 0.475 / max(L, M).
    fc_norm = 0.475 / max(l_factor, m_factor)
    inv_i0_beta = 1.0 / bessel_i0(beta)

    proto = [0.0] * n_proto
    for i in range(n_proto):
        x = i - center
        ratio = x / half_win if half_win > 0.0 else 0.0
        radicand = max(0.0, 1.0 - ratio * ratio)
        win = bessel_i0(beta * math.sqrt(radicand)) * inv_i0_beta
        proto[i] = 2.0 * fc_norm * sinc(2.0 * fc_norm * x) * win

    # Split into L polyphase branches, normalize each branch to unity DC gain,
    # and store taps in reversed order for forward dot-product traversal.
    table = [0.0] * (l_factor * taps_per_phase)
    for p in range(l_factor):
        branch = [0.0] * taps_per_phase
        branch_sum = 0.0
        for t in range(taps_per_phase):
            idx = p + t * l_factor
            val = proto[idx] if idx < n_proto else 0.0
            branch[t] = val
            branch_sum += val
        inv_sum = 1.0 / branch_sum
        base = p * taps_per_phase
        for t in range(taps_per_phase):
            # Reversed order: table[base + j] multiplies input[n - taps + 1 + j].
            table[base + (taps_per_phase - 1 - t)] = branch[t] * inv_sum

    return table, n_proto, taps_per_phase


def measure_response(
    l_factor: int,
    m_factor: int,
    k_taps: int,
    beta: float,
    pb_edge_frac: float,
    sb_edge_frac: float,
) -> tuple[float, float]:
    """Compute passband ripple (dB) and stopband attenuation (dB) via direct DFT."""
    n_proto = k_taps * max(l_factor, m_factor)
    center = 0.5 * (n_proto - 1)
    half_win = 0.5 * (n_proto - 1)
    fc_norm = 0.475 / max(l_factor, m_factor)
    inv_i0_beta = 1.0 / bessel_i0(beta)

    proto = []
    for i in range(n_proto):
        x = i - center
        ratio = x / half_win if half_win > 0.0 else 0.0
        radicand = max(0.0, 1.0 - ratio * ratio)
        win = bessel_i0(beta * math.sqrt(radicand)) * inv_i0_beta
        proto.append(2.0 * fc_norm * sinc(2.0 * fc_norm * x) * win)

    total = sum(proto)
    proto = [h / total for h in proto]

    f_low_norm = 1.0 / max(l_factor, m_factor)
    pb_end = pb_edge_frac * f_low_norm
    sb_start = sb_edge_frac * f_low_norm

    def mag_db(f_norm: float) -> float:
        re = 0.0
        im = 0.0
        w = 2.0 * math.pi * f_norm
        for i, h in enumerate(proto):
            ang = w * i
            re += h * math.cos(ang)
            im -= h * math.sin(ang)
        m = math.hypot(re, im)
        return 20.0 * math.log10(max(m, 1e-15))

    pb_vals = [mag_db(pb_end * i / 120) for i in range(121)]
    pb_ripple = max(pb_vals) - min(pb_vals)

    sb_vals = [mag_db(sb_start + (0.5 - sb_start) * i / 360) for i in range(361)]
    sb_atten = -max(sb_vals)

    return pb_ripple, sb_atten


def unique_ratios() -> list[tuple[int, int]]:
    ratios = set()
    for src in RATES:
        for dst in RATES:
            if src == dst:
                continue
            g = math.gcd(src, dst)
            ratios.add((dst // g, src // g))
    return sorted(ratios)


def fmt_f32(v: float) -> str:
    s = f"{v:.9e}"
    return f"{s}_f32"


def main() -> None:
    ratios = unique_ratios()
    out_path = Path(__file__).resolve().parent.parent / "src" / "resample" / "tables.rs"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_taps = max(
        math.ceil(k_taps * max(l_fac, m_fac) / l_fac)
        for _, k_taps, _, _, _, _, _ in PROFILES
        for l_fac, m_fac in ratios
    )

    lines = [
        "//! Precomputed Kaiser-windowed sinc polyphase FIR filter tables.",
        "//!",
        "//! Generated by `crates/voxr-codec/scripts/gen_resample_tables.py`.",
        "//! Each polyphase branch is normalized for exact unity DC gain and stored",
        "//! in reversed tap order for forward contiguous dot-product iteration.",
        "",
        "#![allow(clippy::excessive_precision)]",
        "",
        "/// Maximum taps per polyphase branch across all profiles and ratios.",
        f"pub(super) const MAX_TAPS_PER_PHASE: usize = {max_taps};",
        "",
        "/// Filter descriptor for one rational `(L, M)` ratio and quality profile.",
        "#[derive(Debug, Clone, Copy)]",
        "pub(super) struct PolyTable {",
        "    pub(super) proto_len: usize,",
        "    pub(super) taps_per_phase: usize,",
        "    pub(super) coeffs: &'static [f32],",
        "}",
        "",
    ]

    for profile_name, k_taps, beta, pb_edge, sb_edge, max_ripple, min_atten in PROFILES:
        print(f"=== Profile {profile_name}: K={k_taps}, beta={beta} ===")
        for l_fac, m_fac in ratios:
            pb_ripple, sb_atten = measure_response(l_fac, m_fac, k_taps, beta, pb_edge, sb_edge)
            print(
                f"  L={l_fac}, M={m_fac}: passband_ripple={pb_ripple:.5f} dB "
                f"(limit {max_ripple}), stopband_atten={sb_atten:.2f} dB (min {min_atten})"
            )
            if pb_ripple > max_ripple:
                raise RuntimeError(
                    f"{profile_name} {l_fac}:{m_fac} passband ripple {pb_ripple:.5f} > {max_ripple}"
                )
            if sb_atten < min_atten:
                raise RuntimeError(
                    f"{profile_name} {l_fac}:{m_fac} stopband atten {sb_atten:.2f} < {min_atten}"
                )

            table, proto_len, taps_per_phase = design_prototype(l_fac, m_fac, k_taps, beta)
            const_name = f"{profile_name}_{l_fac}_{m_fac}_COEFFS"
            lines.append("#[rustfmt::skip]")
            lines.append(f"const {const_name}: &[f32] = &[")
            for i in range(0, len(table), 4):
                chunk = ", ".join(fmt_f32(v) for v in table[i : i + 4])
                lines.append(f"    {chunk},")
            lines.append("];")
            lines.append("")

        lines.append(
            f"pub(super) fn lookup_{profile_name.lower()}(l: u32, m: u32) -> Option<PolyTable> {{"
        )
        lines.append("    match (l, m) {")
        for l_fac, m_fac in ratios:
            proto_len = k_taps * max(l_fac, m_fac)
            taps_per_phase = math.ceil(proto_len / l_fac)
            const_name = f"{profile_name}_{l_fac}_{m_fac}_COEFFS"
            lines.append(
                f"        ({l_fac}, {m_fac}) => Some(PolyTable {{"
            )
            lines.append(f"            proto_len: {proto_len},")
            lines.append(f"            taps_per_phase: {taps_per_phase},")
            lines.append(f"            coeffs: {const_name},")
            lines.append("        }),")
        lines.append("        _ => None,")
        lines.append("    }")
        lines.append("}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path} ({len(lines)} lines, MAX_TAPS_PER_PHASE={max_taps})")


if __name__ == "__main__":
    main()
