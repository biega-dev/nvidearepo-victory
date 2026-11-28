use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

type Owner = Option<ID3D12Resource>;
const WIDTH: usize = u32::BITS as usize;

/// Shader-indexed title slots are independently mutable. Dynamic slots are
/// reserved as disjoint table ranges until the list has run. Keep their
/// references in small blocks so publishing a table takes one lock per block.
pub(super) struct SlotOwners {
    single: Box<[Mutex<Owner>]>,
    blocks: Box<[Mutex<[Owner; WIDTH]>]>,
    count: usize,
}

impl SlotOwners {
    pub(super) fn new(title: u32, dynamic: u32, grouped: bool) -> Self {
        let count = title as usize + dynamic as usize;
        let single = if grouped { title as usize } else { count };
        Self {
            single: (0..single).map(|_| Mutex::new(None)).collect(),
            blocks: (0..(count - single).div_ceil(WIDTH))
                .map(|_| Mutex::new([const { None }; WIDTH])).collect(),
            count,
        }
    }

    fn with<R>(&self, index: usize, f: impl FnOnce(&mut Owner) -> R) -> Option<R> {
        if let Some(slot) = self.single.get(index) {
            return Some(f(&mut slot.lock().unwrap_or_else(|e| e.into_inner())));
        }
        if index >= self.count { return None; }
        let n = index - self.single.len();
        let mut block = self.blocks[n / WIDTH].lock().unwrap_or_else(|e| e.into_inner());
        Some(f(&mut block[n % WIDTH]))
    }

    pub(super) fn put(&self, index: u32, owner: Owner) {
        let old = self.with(index as usize, |slot| {
            if same(slot, &owner) { None } else { std::mem::replace(slot, owner) }
        });
        if let Some(Some(old)) = old { crate::host::retire_resource(old); }
    }

    pub(super) fn get(&self, index: u32) -> Owner {
        self.with(index as usize, |slot| slot.clone()).flatten()
    }

    pub(super) fn table(&self) -> Option<TableOwners<'_>> {
        (!self.blocks.is_empty()).then(|| TableOwners {
            slots: self, block: 0, writes: 0, pending: [const { None }; WIDTH],
            retired: crate::host::ListedRetirements::new(),
        })
    }
}

fn same(a: &Owner, b: &Owner) -> bool {
    a.as_ref().map(Interface::as_raw) == b.as_ref().map(Interface::as_raw)
}

/// Holds both sides of a descriptor replacement until the old reference has
/// been handed to the fence queue. No block lock spans a GPU call or another
/// slot write. Unwritten entries in a partially shared block stay untouched.
pub(crate) struct TableOwners<'a> {
    slots: &'a SlotOwners,
    block: usize,
    writes: u32,
    pending: [Owner; WIDTH],
    retired: crate::host::ListedRetirements,
}

impl TableOwners<'_> {
    pub(super) fn put(&mut self, index: u32, owner: &Owner) {
        let index = index as usize;
        if index < self.slots.single.len() || index >= self.slots.count {
            self.slots.put(index as u32, owner.clone());
            return;
        }
        let n = index - self.slots.single.len();
        let slot = n % WIDTH;
        if self.block != n / WIDTH || self.writes & (1 << slot) != 0 { self.flush(); }
        self.block = n / WIDTH;
        self.pending[slot] = owner.clone();
        self.writes |= 1 << slot;
    }

    pub(super) fn flush(&mut self) {
        if self.writes == 0 { return; }
        let writes = std::mem::take(&mut self.writes);
        let mut changed = 0;
        {
            let mut block = self.slots.blocks[self.block].lock().unwrap_or_else(|e| e.into_inner());
            let mut bits = writes;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if !same(&block[i], &self.pending[i]) {
                    std::mem::swap(&mut block[i], &mut self.pending[i]);
                    changed |= 1 << i;
                }
            }
        }
        let mut bits = writes;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(owner) = self.pending[i].take() && changed & (1 << i) != 0 {
                self.retired.push(owner);
            }
        }
    }
}

impl Drop for TableOwners<'_> {
    fn drop(&mut self) { self.flush(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::{Duration, Instant};
    use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};
    use windows::core::IUnknown;

    // Temporary reference, balanced before returning. COM exposes its count
    // for tests. The probe resource is independent of the graphics commands.
    fn refs(resource: &ID3D12Resource) -> u32 {
        let object = resource.cast::<IUnknown>().unwrap();
        // SAFETY: object is held across both calls on its own IUnknown.
        unsafe {
            (object.vtable().AddRef)(object.as_raw());
            (object.vtable().Release)(object.as_raw())
        }
    }

    #[test]
    #[ignore = "requires D3D12 and exclusive use of the process host queue, with VICTORY_BURY_LAG=0"]
    fn adjacent_dynamic_tables_keep_unwritten_slots_and_inflight_owners() {
        use crate::host;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        let host = host::host().expect("D3D12 device");
        // SAFETY: the LUID identifies this device's live DXGI adapter.
        let adapter = unsafe {
            CreateDXGIFactory1::<IDXGIFactory4>().unwrap()
                .EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()).unwrap().GetDesc1().unwrap()
        };
        let end = adapter.Description.iter().position(|&c| c == 0).unwrap_or(adapter.Description.len());
        eprintln!("owner fixture adapter: {}", String::from_utf16_lossy(&adapter.Description[..end]));
        if crate::switch::on("VICTORY_D3D12_WARP") {
            assert_ne!(adapter.Flags & 2, 0, "a diagnostics build is required for the WARP control");
        }
        assert_eq!(std::env::var("VICTORY_BURY_LAG").as_deref(), Ok("0"));
        let slots = SlotOwners::new(3, 65, true);
        let left = host.uav_buffer(256).unwrap();
        let right = host.uav_buffer(256).unwrap();
        let previous = host.uav_buffer(256).unwrap();
        let untouched = host.uav_buffer(256).unwrap();
        let direct = host.uav_buffer(256).unwrap();
        let base = refs(&previous);
        slots.put(14, Some(previous.clone()));
        slots.put(12, Some(untouched.clone()));
        slots.put(34, Some(untouched.clone()));
        slots.put(67, Some(untouched.clone()));
        assert_eq!(refs(&previous), base + 1);
        let (source, data) = host.shared_buffer(256).unwrap();
        let (back, result) = host.shared_buffer(256).unwrap();
        // SAFETY: both CPU-visible buffers are live, before any GPU access.
        unsafe { data.cast::<u32>().write(0x57a3_c19b); result.cast::<u32>().write(0); }
        let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        struct Release(ID3D12Fence);
        impl Drop for Release {
            fn drop(&mut self) { unsafe { let _ = self.0.Signal(1); } }
        }
        let (started, _) = host::submissions();
        std::thread::scope(|scope| {
            unsafe { host.queue().Wait(&gate, 1).unwrap(); }
            let release = Release(gate);
            let target = back.clone();
            scope.spawn(move || {
                let list = host.new_list().unwrap();
                // SAFETY: the synthetic buffers remain alive through the
                // synchronous fence; the two 4-byte ranges are in bounds.
                unsafe { list.list.CopyBufferRegion(&target, 0, &source, 0, 4); }
                list.close();
                host.execute_sync_internal(&list);
            });
            let until = Instant::now() + Duration::from_secs(5);
            while host::submissions().0 == started {
                assert!(Instant::now() < until, "submission never started");
                std::thread::yield_now();
            }
            assert!(host::submissions().1 < started + 1);

            let ready = Barrier::new(2);
            std::thread::scope(|workers| {
                workers.spawn(|| {
                    let mut table = slots.table().unwrap();
                    table.put(13, &Some(left.clone()));
                    table.put(14, &Some(left.clone()));
                    ready.wait();
                    table.put(14, &Some(left.clone())); // commit previous writes before replacing a duplicate
                    table.put(15, &None);
                    table.put(2, &Some(direct.clone())); // title slot uses the single-owner path
                });
                workers.spawn(|| {
                    let mut table = slots.table().unwrap();
                    table.put(16, &Some(right.clone()));
                    table.put(17, &Some(right.clone()));
                    ready.wait();
                    table.put(17, &None);
                    table.put(35, &Some(right.clone())); // first index in the next block
                    table.put(66, &Some(right.clone()));
                    table.put(68, &Some(right.clone())); // past the partially occupied final block
                });
            });
            for (slot, expected) in [
                (2, &direct), (12, &untouched), (13, &left), (14, &left),
                (16, &right), (34, &untouched), (35, &right), (66, &right), (67, &untouched),
            ] {
                assert_eq!(slots.get(slot).as_ref(), Some(expected), "slot {slot}");
            }
            for slot in [0, 15, 17, 33, 36, 68] { assert!(slots.get(slot).is_none(), "slot {slot}"); }
            assert_eq!(refs(&previous), base + 1, "displaced owner still held before completion");
            drop(release);
        });
        assert_eq!(refs(&previous), base, "old owner released after the fenced submission");
        // SAFETY: the host thread waited for completion before returning.
        assert_eq!(unsafe { result.cast::<u32>().read() }, 0x57a3_c19b);
    }
}
