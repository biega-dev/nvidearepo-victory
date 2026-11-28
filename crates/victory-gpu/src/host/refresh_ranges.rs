//! Bounds of the ranges actually read from each host copy. The submission
//! still uses its original enclosing range at every ordering boundary. Only
//! the work done inside that range may be narrowed, and only for a host copy
//! never written by shaders. No GPU commands or guest memory live here.

use super::ByCopy;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) type Part = (usize, usize);
const GAP: usize = 256 << 10;
const MAX_PARTS: usize = 8;

pub(crate) fn on() -> bool {
    // VICTORY_REFRESH_SPARSE_RANGES=1 keeps the large holes between
    // disjoint shader input views out of write-watch askings and CPU-side
    // refreshes. The shader still reads the same upload/card copy.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_SPARSE_RANGES"))
}

/// The usual case (one contiguous view or several nearby views) needs no
/// entry. Keys are the identities of live host copies, not guest addresses.
#[derive(Default)]
pub(crate) struct Groups(ByCopy<Vec<Part>>);

impl Groups {
    pub(crate) fn observe(&mut self, key: usize, old: Part, part: Part) {
        if old.0 >= old.1 || part.0 >= part.1 { return; }
        if let Some(parts) = self.0.get_mut(&key) {
            if parts.iter().any(|&(a,b)| a <= part.0 && part.1 <= b) { return; }
            let i = parts.partition_point(|&(_, b)| b.saturating_add(GAP) < part.0);
            let j = i + parts[i..].partition_point(|&(a, _)| a <= part.1.saturating_add(GAP));
            if i == j { parts.insert(i, part); }
            else {
                parts[i] = (parts[i].0.min(part.0), parts[j - 1].1.max(part.1));
                parts.drain(i + 1..j);
            }
            // Keep the largest holes when there are more islands than are
            // economical to ask about independently. Filling a hole is safe.
            if parts.len() > MAX_PARTS {
                let i = (1..parts.len()).min_by_key(|&i| parts[i].0 - parts[i-1].1).unwrap();
                parts[i-1].1 = parts.remove(i).1;
            }
            if parts.len() == 1 { self.0.remove(&key); }
        } else if old.1.saturating_add(GAP) < part.0 {
            self.0.insert(key, vec![old, part]);
        } else if part.1.saturating_add(GAP) < old.0 {
            self.0.insert(key, vec![part, old]);
        }
    }

    pub(crate) fn take(&mut self, key: usize) -> Option<Box<[Part]>> {
        self.0.remove(&key).map(Vec::into_boxed_slice)
    }

    pub(super) fn is_empty(&self) -> bool { self.0.is_empty() }

    pub(super) fn parts(&self, key: usize, bounds: Part, safe: impl FnOnce() -> bool) -> Option<impl Iterator<Item = Part> + '_> {
        let parts = self.0.get(&key)?;
        if !safe() || parts.iter().any(|&(a, b)| a <= bounds.0 && bounds.1 <= b) {
            return None;
        }
        Some(parts.iter().filter_map(move |&(a, b)| {
            let part = (a.max(bounds.0), b.min(bounds.1));
            (part.0 < part.1).then_some(part)
        }))
    }

    /// Intersect the proven union of ALL recorded reads with this flush's
    /// bounds. A later request overlapping the boundary is conservatively
    /// covered in both flushes. Each copy's parts stay on the same worker.
    pub(super) fn visit(&self, key: usize, bounds: Part, safe: impl FnOnce() -> bool, mut apply: impl FnMut(Part)) {
        let Some(parts) = self.parts(key, bounds, safe) else { apply(bounds); return; };
        let mut visited = 0;
        for part in parts {
            visited += part.1 - part.0;
            apply(part);
        }
        if visited < bounds.1 - bounds.0 {
            SAVED[0].fetch_add(1, Ordering::Relaxed);
            SAVED[1].fetch_add((bounds.1 - bounds.0 - visited) as u64, Ordering::Relaxed);
        }
    }
}

// Counts update ranges as well as kernel-asking input ranges, not actual
// bytes uploaded. Byte savings and FPS are measured independently.
static SAVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(super) fn line(frames: f64) {
    let [calls, bytes] = SAVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if calls > 0 {
        tracing::info!("sparse buffer refresh ranges per frame: {:.1} asking or update bounds narrowed, {:.1} MB of holes left out of their bounds", calls as f64/frames, bytes as f64/frames/1e6);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_views_cover_every_request_after_clipping_and_limiting_the_count() {
        let mut seed = 42u32;
        let mut next = || { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); seed as usize };
        for _ in 0..100 {
            let mut g = Groups::default();
            let mut old = (usize::MAX, 0);
            let mut requests = Vec::new();
            for _ in 0..60 {
                let lo = (next() % 40) * (2 * GAP) + next() % 2048;
                let part = (lo, lo + 1 + next() % 7000);
                g.observe(17, old, part);
                old = (old.0.min(part.0), old.1.max(part.1));
                requests.push(part);
                let mut parts = Vec::new();
                g.visit(17, old, || true, |p| parts.push(p));
                assert!(parts.len() <= MAX_PARTS);
                assert!(parts.windows(2).all(|p| p[0].1 < p[1].0));
                assert!(requests.iter().all(|&(a,b)| parts.iter().any(|&(l,h)| l <= a && b <= h)));
            }
            let explicit = (old.0 + 1, old.1 - 1);
            let mut all = Vec::new();
            g.visit(17, explicit, || false, |part| all.push(part));
            assert_eq!(all, [explicit]);
            g.observe(17, old, old);
            assert!(g.is_empty(), "a genuine whole view must restore the whole range");
        }
    }
}
