//! Refresh planning for a byte range already taken whole by a host copy.
//! The journal gives the submitting worker the pages modified since that
//! receipt. The shader receives the same bytes from the same copy. No game
//! data is stored here and there is no extra transfer to or from the card.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use super::PAGE;

/// VICTORY_REFRESH_DIRTY_PAGES=1 uses the write journal's block index to
/// avoid materializing or scanning old page stamps on a wide repeat.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_DIRTY_PAGES"))
}

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) fn count(pages: usize, visited: usize, time: std::time::Duration) {
    for (c, n) in COUNTS.iter().zip([1, pages as u64, visited as u64, time.as_micros() as u64]) {
        c.fetch_add(n, Ordering::Relaxed);
    }
}

pub(super) fn counts() -> [u64; 4] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// The caller locked the host copy and rechecked its nonzero receipt for
/// the entire requested byte range. A partial end is taken only for those
/// bytes. Its whole-page stamp stays as it was, so a wider alias still asks.
pub(super) fn plan(
    copy: Range<usize>, bytes: Range<usize>, taken: &mut [u64], receipt: u64,
    now: u64, writes: &[(usize, u64)],
) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
    debug_assert_ne!(receipt, 0);
    let mut runs: Vec<(usize, usize, bool)> = Vec::new();
    let mut pages = Vec::new();
    for &(page, epoch) in writes {
        let stamp = &mut taken[page - copy.start / PAGE];
        let before = (*stamp).max(receipt);
        if epoch <= before { continue; }
        let page_start = page * PAGE;
        let page_end = page_start + PAGE;
        if page_start.max(copy.start) >= bytes.start && page_end.min(copy.end) <= bytes.end {
            *stamp = now;
        }
        pages.push((page, before));
        let from = page_start.max(bytes.start);
        let to = page_end.min(bytes.end);
        match runs.last_mut() {
            Some((_, end, _)) if *end == from => *end = to,
            _ => runs.push((from, to, true)),
        }
    }
    (runs, pages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_plans_match_the_full_scan_including_partial_end_pages() {
        let copy = PAGE + 19..133 * PAGE - 7;
        let mut seed = 11u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed as usize };
        for _ in 0..600 {
            let start = copy.start + next() % (copy.len() - 1);
            let bytes = start..start + 1 + next() % (copy.end - start);
            let receipt = 1 + (next() % 70) as u64;
            let full: Vec<u64> = (0..132).map(|_| (next() % 84) as u64).collect();
            let mut stamps: Vec<u64> = (0..132).map(|_| (next() % 64) as u64).collect();
            let mut expected = stamps.clone();
            let first = bytes.start / PAGE;
            let last = bytes.end.div_ceil(PAGE);
            let base = copy.start / PAGE;
            let writes: Vec<_> = (first..last).filter_map(|page| {
                let epoch = full[page - base];
                (epoch > receipt).then_some((page, epoch))
            }).collect();
            let (runs, pages) = plan(copy.clone(), bytes.clone(), &mut stamps, receipt, 100, &writes);
            let mut target_pages = Vec::new();
            let mut target_runs: Vec<(usize, usize, bool)> = Vec::new();
            for page in first..last {
                let i = page - base;
                let known = expected[i].max(receipt);
                if full[i] <= known { continue; }
                let a = (page * PAGE).max(bytes.start);
                let b = ((page + 1) * PAGE).min(bytes.end);
                target_pages.push((page, known));
                if a == (page * PAGE).max(copy.start) && b == ((page + 1) * PAGE).min(copy.end) {
                    expected[i] = 100;
                }
                if let Some(last) = target_runs.last_mut() && last.1 == a {
                    last.1 = b;
                } else { target_runs.push((a, b, true)); }
            }
            assert_eq!((runs, pages, stamps), (target_runs, target_pages, expected));
        }
    }
}
