//! Bounded, lock-free, zero-`unsafe` SPSC ring buffer for `f32` audio samples.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::error::{Error, Result};

/// Cache-line-padded wrapper to keep producer and consumer indices on separate
/// cache lines.
#[repr(align(64))]
struct CachePadded<T>(T);

struct RingInner {
    buf: Box<[AtomicU32]>,
    mask: usize,
    capacity: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

/// Producer half of a bounded SPSC audio ring buffer.
///
/// Send this to the thread writing decoded or synthesized samples. Not
/// `Clone` so single-producer ownership is enforced by the type system.
pub struct AudioRingProducer {
    inner: Arc<RingInner>,
}

/// Consumer half of a bounded SPSC audio ring buffer.
///
/// Send this to the real-time audio output or mixer thread. Not `Clone` so
/// single-consumer ownership is enforced by the type system.
pub struct AudioRingConsumer {
    inner: Arc<RingInner>,
}

/// Create a bounded, lock-free SPSC audio ring buffer holding up to
/// `capacity_samples` `f32` values.
///
/// Returns [`Error::InvalidArgument`] when `capacity_samples` is 0 or overflows
/// the internal power-of-two buffer sizing.
pub fn audio_ring(capacity_samples: usize) -> Result<(AudioRingProducer, AudioRingConsumer)> {
    if capacity_samples == 0 {
        return Err(Error::InvalidArgument {
            arg: "capacity_samples",
            reason: "ring buffer capacity must be greater than 0".to_string(),
        });
    }
    let backing_len = capacity_samples
        .checked_next_power_of_two()
        .ok_or_else(|| Error::InvalidArgument {
            arg: "capacity_samples",
            reason: format!("capacity {capacity_samples} overflows power-of-two allocation"),
        })?;
    let mut vec = Vec::with_capacity(backing_len);
    vec.resize_with(backing_len, || AtomicU32::new(0));
    let inner = Arc::new(RingInner {
        buf: vec.into_boxed_slice(),
        mask: backing_len - 1,
        capacity: capacity_samples,
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
    });
    Ok((
        AudioRingProducer {
            inner: Arc::clone(&inner),
        },
        AudioRingConsumer { inner },
    ))
}

impl AudioRingProducer {
    /// Maximum number of `f32` samples the ring can hold simultaneously.
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Number of samples currently buffered and ready for the consumer.
    pub fn available_read(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Number of free sample slots available for writing.
    pub fn available_write(&self) -> usize {
        self.inner.capacity.saturating_sub(self.available_read())
    }

    /// Returns `true` when no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.available_read() == 0
    }

    /// Returns `true` when no free sample slots remain.
    pub fn is_full(&self) -> bool {
        self.available_write() == 0
    }

    /// Push as many samples from `samples` as fit without blocking or
    /// allocating. Returns the number of samples written.
    pub fn push_slice(&mut self, samples: &[f32]) -> usize {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        let len = head.wrapping_sub(tail);
        let free = self.inner.capacity.saturating_sub(len);
        let count = samples.len().min(free);
        if count == 0 {
            return 0;
        }
        let mask = self.inner.mask;
        for (i, &sample) in samples[..count].iter().enumerate() {
            let slot = head.wrapping_add(i) & mask;
            self.inner.buf[slot].store(sample.to_bits(), Ordering::Relaxed);
        }
        self.inner
            .head
            .0
            .store(head.wrapping_add(count), Ordering::Release);
        count
    }
}

impl AudioRingConsumer {
    /// Maximum number of `f32` samples the ring can hold simultaneously.
    pub fn capacity(&self) -> usize {
        self.inner.capacity
    }

    /// Number of samples currently buffered and ready to pop.
    pub fn available_read(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Acquire);
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        head.wrapping_sub(tail)
    }

    /// Number of free sample slots available for the producer.
    pub fn available_write(&self) -> usize {
        self.inner.capacity.saturating_sub(self.available_read())
    }

    /// Returns `true` when no samples are buffered.
    pub fn is_empty(&self) -> bool {
        self.available_read() == 0
    }

    /// Returns `true` when no free sample slots remain.
    pub fn is_full(&self) -> bool {
        self.available_write() == 0
    }

    /// Pop as many buffered samples as fit into `out` without blocking or
    /// allocating. Returns the number of samples read.
    pub fn pop_slice(&mut self, out: &mut [f32]) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        let available = head.wrapping_sub(tail);
        let count = out.len().min(available);
        if count == 0 {
            return 0;
        }
        let mask = self.inner.mask;
        for (i, dst) in out[..count].iter_mut().enumerate() {
            let slot = tail.wrapping_add(i) & mask;
            *dst = f32::from_bits(self.inner.buf[slot].load(Ordering::Relaxed));
        }
        self.inner
            .tail
            .0
            .store(tail.wrapping_add(count), Ordering::Release);
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn rejects_zero_capacity() {
        assert!(audio_ring(0).is_err());
    }

    #[test]
    fn push_pop_exact_capacity_and_wrap() {
        let (mut tx, mut rx) = audio_ring(5).expect("create ring");
        assert_eq!(tx.capacity(), 5);
        assert!(tx.is_empty());
        assert_eq!(tx.available_write(), 5);

        assert_eq!(tx.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 5);
        assert!(tx.is_full());
        assert_eq!(tx.available_write(), 0);

        let mut out = [0.0f32; 3];
        assert_eq!(rx.pop_slice(&mut out), 3);
        assert_eq!(out, [1.0, 2.0, 3.0]);
        assert_eq!(rx.available_read(), 2);

        // Wrap around non-power-of-two logical capacity.
        assert_eq!(tx.push_slice(&[6.0, 7.0, 8.0, 9.0]), 3);
        let mut rest = [0.0f32; 5];
        assert_eq!(rx.pop_slice(&mut rest), 5);
        assert_eq!(rest, [4.0, 5.0, 6.0, 7.0, 8.0]);
        assert!(rx.is_empty());
    }

    #[test]
    fn spsc_multithreaded_stress() {
        const TOTAL: usize = 200_000;
        let (mut tx, mut rx) = audio_ring(1023).expect("create ring");

        let producer = thread::spawn(move || {
            let mut sent = 0usize;
            let mut scratch = [0.0f32; 128];
            while sent < TOTAL {
                let batch = (TOTAL - sent).min(scratch.len());
                for (i, s) in scratch[..batch].iter_mut().enumerate() {
                    *s = (sent + i) as f32;
                }
                let wrote = tx.push_slice(&scratch[..batch]);
                sent += wrote;
                if wrote == 0 {
                    thread::yield_now();
                }
            }
        });

        let consumer = thread::spawn(move || {
            let mut recv = 0usize;
            let mut scratch = [0.0f32; 97];
            while recv < TOTAL {
                let read = rx.pop_slice(&mut scratch);
                for (i, &s) in scratch[..read].iter().enumerate() {
                    assert_eq!(s, (recv + i) as f32, "mismatch at index {}", recv + i);
                }
                recv += read;
                if read == 0 {
                    thread::yield_now();
                }
            }
        });

        producer.join().expect("producer thread");
        consumer.join().expect("consumer thread");
    }
}
