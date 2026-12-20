use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use voxr_codec::resample::{ResampleQuality, StreamingResampler};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|track| {
            if track.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    f();
    TRACK_ALLOCS.with(|t| t.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn streaming_resampler_zero_alloc_steady_state() {
    let pairs = [
        (16_000, 8_000, ResampleQuality::Voip),
        (48_000, 8_000, ResampleQuality::Voip),
        (24_000, 16_000, ResampleQuality::High),
        (16_000, 16_000, ResampleQuality::Voip),
    ];

    for (from, to, quality) in pairs {
        let mut r_f32 = StreamingResampler::new(from, to, quality).unwrap();
        let mut r_i16 = StreamingResampler::new(from, to, quality).unwrap();
        let frame_len = (from / 50) as usize; // 20 ms
        let in_f32 = vec![0.1_f32; frame_len];
        let in_i16 = vec![3276_i16; frame_len];
        let mut out_f32 = vec![0.0_f32; frame_len * 6];
        let mut out_i16 = vec![0_i16; frame_len * 6];

        let allocs = count_allocs(|| {
            for _ in 0..10_000 {
                let _ = r_f32.process_f32(&in_f32, &mut out_f32).unwrap();
                let _ = r_i16.process_i16(&in_i16, &mut out_i16).unwrap();
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for {from}->{to} {quality:?}, got {allocs}"
        );
    }
}
