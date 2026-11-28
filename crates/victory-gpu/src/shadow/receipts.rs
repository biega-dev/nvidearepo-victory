//! Which bytes in a host copy already hold title memory as of an asking.
//! A partial 64 KiB page cannot have a whole-page stamp. Keeping separate
//! receipts for distant shader input views avoids reading the title's same
//! bytes back into the CPU side on each flush. No GPU transfer is added.

type Receipt = (usize, usize, u64);
const ISLANDS: usize = 8;

#[derive(Default)]
pub(super) struct Receipts {
    // Preserve the common dense path's last and longest covered intervals.
    usual: [Receipt; 2],
    // Allocated only after a copy actually refreshes separate input views.
    islands: Option<Box<[Receipt; ISLANDS]>>,
}

impl Receipts {
    pub(super) fn enable_islands(&mut self) {
        self.islands.get_or_insert_with(Default::default);
    }

    pub(super) fn covering(&self, from: usize, to: usize) -> u64 {
        let covers = |r: &&Receipt| r.0 <= from && to <= r.1;
        let dense = self.usual.iter().filter(covers).map(|r| r.2).max().unwrap_or(0);
        let Some(islands) = &self.islands else { return dense };
        islands.iter().filter(covers).map(|r| r.2).max().unwrap_or(0).max(dense)
    }

    pub(super) fn note(&mut self, from: usize, to: usize, now: u64) {
        let next = (from, to, now);
        self.usual[0] = next;
        if to - from >= self.usual[1].1 - self.usual[1].0 {
            self.usual[1] = next;
        }
        let Some(islands) = &mut self.islands else { return };
        // Only a receipt from at least this asking can subsume another one.
        // Losing one drops a proof; it never makes an unowned gap current.
        if islands.iter().any(|r| r.0 <= from && to <= r.1 && now <= r.2) { return; }
        for r in islands.iter_mut() {
            if from <= r.0 && r.1 <= to && r.2 <= now { *r = (0, 0, 0); }
        }
        let mut oldest = 0;
        for (i, r) in islands.iter().enumerate() {
            if r.2 == 0 { oldest = i; break; }
            if r.2 < islands[oldest].2 { oldest = i; }
        }
        islands[oldest] = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_island_receipts_never_bridge_a_gap_or_promote_an_earlier_asking() {
        let mut book = Receipts::default();
        book.note(98, 103, 80);
        assert!(book.islands.is_none());
        book.enable_islands();
        for i in 1..=ISLANDS { book.note(i*10, i*10 + 4, i as u64); }
        for i in 1..=ISLANDS { assert_eq!(book.covering(i*10 + 1, i*10 + 3), i as u64); }
        assert_eq!(book.covering(10, 24), 0);
        book.note(90, 94, 9);
        assert_eq!(book.covering(10, 14), 0);
        assert_eq!(book.covering(20, 24), 2);
        book.note(15, 55, 2);
        assert_eq!(book.covering(15, 55), 2);
        assert_eq!(book.covering(51, 52), 5);
        assert_eq!(book.covering(49, 51), 2);
    }
}
