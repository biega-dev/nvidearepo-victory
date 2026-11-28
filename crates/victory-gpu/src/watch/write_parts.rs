//! Exact 4 KiB parts of a known runtime write inside a 64 KiB software page.
//! Only the journal changes. An eligible later refresh can avoid reading an
//! unchanged part from title memory into the CPU side and sending it to a
//! shader's card copy. Concurrent unknown writers keep the whole-page note.

use super::{KERNEL_PAGE, PAGE, WHOLE};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_EXPLICIT_WRITE_PARTS") && super::parts_on())
}

pub(super) fn mask(from: usize, end: usize, page: usize) -> u16 {
    let base = page * PAGE;
    let first = from.saturating_sub(base).min(PAGE) / KERNEL_PAGE;
    let past = end.saturating_sub(base).min(PAGE).div_ceil(KERNEL_PAGE);
    if first >= past { return WHOLE; }
    ((WHOLE as u32 >> (16 - (past - first))) << first) as u16
}

/// Successful reductions only. These are bounds narrowed, rather than bytes
/// moved: a later overlapping write may still mark a part of the same page.
static SPARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) fn count(kind: usize, skipped_parts: u64) {
    if skipped_parts != 0 { SPARED[kind].fetch_add(skipped_parts, Ordering::Relaxed); }
}
pub(super) fn line(frames: f64) {
    if !enabled() { return; }
    let [owned, title, aliases] = SPARED.each_ref().map(|s| s.swap(0, Ordering::Relaxed) as f64 * KERNEL_PAGE as f64 / frames.max(1.0) / 1e6);
    tracing::info!("bounds of explicit writes narrowed per frame: {owned:.2} MB of runtime-owned memory, {title:.2} MB of guarded title memory, {aliases:.2} MB of physical aliases");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_write_masks_match_byte_intersections_including_cross_page_ends() {
        for from in (0..3*PAGE).step_by(1501) {
            for n in [1, 3, 4095, 4096, 4097, 65535, 2*PAGE] {
                let end = from + n;
                for page in from/PAGE..end.div_ceil(PAGE) {
                    let mut expected = 0;
                    for part in 0..16 {
                        let a = page*PAGE + part*KERNEL_PAGE;
                        if from < a+KERNEL_PAGE && a < end { expected |= 1 << part; }
                    }
                    assert_eq!(mask(from,end,page), expected);
                }
            }
        }
    }
}
