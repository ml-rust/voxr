//! Bit-level packing and unpacking for ITU-T G.729 speech frames (80 bits)
//! and Annex B SID frames (15 bits, padded to 2 octets).

use crate::g729::tables::{BITS_PRM, BITS_SID, SID_FRAME_BYTES, SPEECH_FRAME_BYTES};

/// Unpacked parameters of one 10 ms (80-bit) G.729 speech frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G729FrameParams {
    /// LSP MA predictor switch (`L0`, 1 bit).
    pub l0: u8,
    /// Stage-1 LSP VQ index (`L1`, 7 bits).
    pub l1: u8,
    /// Stage-2 lower LSP VQ index (`L2`, 5 bits).
    pub l2: u8,
    /// Stage-2 upper LSP VQ index (`L3`, 5 bits).
    pub l3: u8,
    /// Subframe 1 adaptive codebook pitch index (`P1`, 8 bits).
    pub p1: u8,
    /// Subframe 1 pitch parity bit (`P0`, 1 bit).
    pub p0: u8,
    /// Subframe 1 fixed codebook pulse index (`C1`, 13 bits).
    pub c1: u16,
    /// Subframe 1 fixed codebook sign index (`S1`, 4 bits).
    pub s1: u8,
    /// Subframe 1 gain codebook stage-1 index (`GA1`, 3 bits).
    pub ga1: u8,
    /// Subframe 1 gain codebook stage-2 index (`GB1`, 4 bits).
    pub gb1: u8,
    /// Subframe 2 differential pitch index (`P2`, 5 bits).
    pub p2: u8,
    /// Subframe 2 fixed codebook pulse index (`C2`, 13 bits).
    pub c2: u16,
    /// Subframe 2 fixed codebook sign index (`S2`, 4 bits).
    pub s2: u8,
    /// Subframe 2 gain codebook stage-1 index (`GA2`, 3 bits).
    pub ga2: u8,
    /// Subframe 2 gain codebook stage-2 index (`GB2`, 4 bits).
    pub gb2: u8,
}

impl G729FrameParams {
    /// Compute the expected ITU-T G.729 odd-parity bit `P0` over the 6 MSBs of `P1`.
    #[inline]
    #[must_use]
    pub const fn expected_p0(p1: u8) -> u8 {
        let mut s = 1u8;
        let mut v = p1 >> 2;
        let mut i = 0;
        while i < 6 {
            s ^= v & 1;
            v >>= 1;
            i += 1;
        }
        s
    }

    /// Return `true` when the received `P0` parity bit matches the 6 MSBs of `P1`.
    #[inline]
    #[must_use]
    pub const fn p0_parity_ok(&self) -> bool {
        self.p0 == Self::expected_p0(self.p1)
    }

    /// Unpack an 80-bit (10-byte) big-endian G.729 speech frame.
    #[must_use]
    pub fn unpack(bytes: &[u8; SPEECH_FRAME_BYTES]) -> Self {
        let mut reader = BitReader::new(bytes);
        let l0 = reader.read(BITS_PRM[0]) as u8;
        let l1 = reader.read(BITS_PRM[1]) as u8;
        let l2 = reader.read(BITS_PRM[2]) as u8;
        let l3 = reader.read(BITS_PRM[3]) as u8;
        let p1 = reader.read(BITS_PRM[4]) as u8;
        let p0 = reader.read(BITS_PRM[5]) as u8;
        let c1 = reader.read(BITS_PRM[6]);
        let s1 = reader.read(BITS_PRM[7]) as u8;
        let ga1 = reader.read(BITS_PRM[8]) as u8;
        let gb1 = reader.read(BITS_PRM[9]) as u8;
        let p2 = reader.read(BITS_PRM[10]) as u8;
        let c2 = reader.read(BITS_PRM[11]);
        let s2 = reader.read(BITS_PRM[12]) as u8;
        let ga2 = reader.read(BITS_PRM[13]) as u8;
        let gb2 = reader.read(BITS_PRM[14]) as u8;
        Self {
            l0,
            l1,
            l2,
            l3,
            p1,
            p0,
            c1,
            s1,
            ga1,
            gb1,
            p2,
            c2,
            s2,
            ga2,
            gb2,
        }
    }

    /// Pack these parameters into an 80-bit (10-byte) big-endian G.729 speech frame.
    #[must_use]
    pub fn pack(&self) -> [u8; SPEECH_FRAME_BYTES] {
        let mut out = [0u8; SPEECH_FRAME_BYTES];
        let mut writer = BitWriter::new(&mut out);
        writer.write(self.l0 as u16, BITS_PRM[0]);
        writer.write(self.l1 as u16, BITS_PRM[1]);
        writer.write(self.l2 as u16, BITS_PRM[2]);
        writer.write(self.l3 as u16, BITS_PRM[3]);
        writer.write(self.p1 as u16, BITS_PRM[4]);
        writer.write(self.p0 as u16, BITS_PRM[5]);
        writer.write(self.c1, BITS_PRM[6]);
        writer.write(self.s1 as u16, BITS_PRM[7]);
        writer.write(self.ga1 as u16, BITS_PRM[8]);
        writer.write(self.gb1 as u16, BITS_PRM[9]);
        writer.write(self.p2 as u16, BITS_PRM[10]);
        writer.write(self.c2, BITS_PRM[11]);
        writer.write(self.s2 as u16, BITS_PRM[12]);
        writer.write(self.ga2 as u16, BITS_PRM[13]);
        writer.write(self.gb2 as u16, BITS_PRM[14]);
        out
    }
}

/// Unpacked parameters of one 15-bit Annex B SID frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct G729SidParams {
    /// LSP MA predictor switch (`L0`, 1 bit).
    pub l0: u8,
    /// Stage-1 LSP SID index (`L1`, 5 bits).
    pub l1: u8,
    /// Stage-2 LSP SID index (`L2`, 4 bits).
    pub l2: u8,
    /// Fixed comfort-noise gain index (`Gain`, 5 bits).
    pub gain: u8,
}

impl G729SidParams {
    /// Unpack a 15-bit Annex B SID frame from 2 bytes (MSB-first, trailing pad ignored).
    #[must_use]
    pub fn unpack(bytes: &[u8; SID_FRAME_BYTES]) -> Self {
        let mut reader = BitReader::new(bytes);
        let l0 = reader.read(BITS_SID[0]) as u8;
        let l1 = reader.read(BITS_SID[1]) as u8;
        let l2 = reader.read(BITS_SID[2]) as u8;
        let gain = reader.read(BITS_SID[3]) as u8;
        Self { l0, l1, l2, gain }
    }

    /// Pack these SID parameters into 2 bytes (MSB-first, trailing LSB zero-padded).
    #[must_use]
    pub fn pack(&self) -> [u8; SID_FRAME_BYTES] {
        let mut out = [0u8; SID_FRAME_BYTES];
        let mut writer = BitWriter::new(&mut out);
        writer.write(self.l0 as u16, BITS_SID[0]);
        writer.write(self.l1 as u16, BITS_SID[1]);
        writer.write(self.l2 as u16, BITS_SID[2]);
        writer.write(self.gain as u16, BITS_SID[3]);
        out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    const fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn read(&mut self, bits: u8) -> u16 {
        let mut val = 0u16;
        for _ in 0..bits {
            let byte_idx = self.bit_pos >> 3;
            let bit_idx = 7 - (self.bit_pos & 7);
            let bit = ((self.data[byte_idx] >> bit_idx) & 1) as u16;
            val = (val << 1) | bit;
            self.bit_pos += 1;
        }
        val
    }
}

struct BitWriter<'a> {
    data: &'a mut [u8],
    bit_pos: usize,
}

impl<'a> BitWriter<'a> {
    #[inline]
    fn new(data: &'a mut [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    fn write(&mut self, value: u16, bits: u8) {
        for shift in (0..bits).rev() {
            let bit = ((value >> shift) & 1) as u8;
            let byte_idx = self.bit_pos >> 3;
            let bit_idx = 7 - (self.bit_pos & 7);
            self.data[byte_idx] |= bit << bit_idx;
            self.bit_pos += 1;
        }
    }
}
