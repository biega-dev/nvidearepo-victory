//! Materialize the cached descriptors of a private draw table together. The
//! source heap is CPU-only and leased until D3D12 has finished copying from
//! it. All destinations have been reserved for the same recording.
use super::*;
use crate::descriptor::owners::TableOwners;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;

const MAX: usize = 32;
type Handle = D3D12_CPU_DESCRIPTOR_HANDLE;

#[derive(Default)]
struct Runs {
    starts: [Handle; MAX],
    sizes: [u32; MAX],
    len: usize,
}

impl Runs {
    fn push(&mut self, handle: Handle, step: usize) {
        if self.len != 0 {
            let i = self.len - 1;
            if self.starts[i].ptr + self.sizes[i] as usize * step == handle.ptr {
                self.sizes[i] += 1;
                return;
            }
        }
        self.starts[self.len] = handle;
        self.sizes[self.len] = 1;
        self.len += 1;
    }
}

#[derive(Default)]
struct Copies {
    bank: Option<Rc<ID3D12DescriptorHeap>>,
    src: Runs,
    dst: Runs,
    count: usize,
    last: u32,
}

impl Copies {
    fn append(&mut self, heap: &HostHeap, address: u32, source: Handle) {
        #[cfg(feature = "diagnostics")]
        if let Some(written) = heap.written.get(address as usize) {
            written.store(crate::host::coarse_ms() as u32, Ordering::Relaxed);
        }
        self.src.push(source, heap.step as usize);
        self.dst.push(heap.cpu(address), heap.step as usize);
        self.count += 1;
    }

    fn flush(&mut self) {
        if self.count == 0 { return; }
        if let Some(host) = host() {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: each set of ranges covers exactly count descriptors.
            // The CPU-only source bank stays alive and unmodified through
            // this call. Primary and raw destinations are disjoint.
            unsafe {
                if self.src.len == 1 && self.dst.len == 1 {
                    host.device.CopyDescriptorsSimple(self.count as u32, self.dst.starts[0], self.src.starts[0], kind);
                } else {
                    host.device.CopyDescriptors(self.dst.len as u32, self.dst.starts.as_ptr(), Some(self.dst.sizes.as_ptr()),
                        self.src.len as u32, self.src.starts.as_ptr(), Some(self.src.sizes.as_ptr()), kind);
                }
            }
            COPY_TOTALS[0].fetch_add(self.count as u64, Ordering::Relaxed);
            COPY_TOTALS[1].fetch_add(1, Ordering::Relaxed);
        }
        self.bank = None;
        self.count = 0;
        self.src.len = 0;
        self.dst.len = 0;
    }
}

static COPY_TOTALS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn line(frames: f64) {
    let [descriptors, calls] = COPY_TOTALS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if calls != 0 {
        tracing::info!(target: "victory_gpu::host", "listed table copies per frame: {:.1} descriptors in {:.1} native calls", descriptors as f64 / frames, calls as f64 / frames);
    }
}

pub(crate) struct ListedTable<'a> {
    heap: &'a HostHeap,
    owners: Option<TableOwners<'a>>,
    copies: Option<Copies>,
}

impl<'a> ListedTable<'a> {
    pub(super) fn new(heap: &'a HostHeap) -> Option<Self> {
        let owners = heap.kept.table();
        let copies = crate::asked_for!("VICTORY_LISTED_COPY_BATCH").then(Copies::default);
        (owners.is_some() || copies.is_some()).then_some(Self { heap, owners, copies })
    }

    pub(super) fn write(&mut self, index: u32, source: Handle, twin: Option<Handle>, bank: &Rc<ID3D12DescriptorHeap>, owner: &Kept) {
        if let Some(copies) = &mut self.copies {
            let n = 1 + usize::from(twin.is_some());
            if copies.count != 0 && (copies.count + n > MAX || index <= copies.last
                || !copies.bank.as_ref().is_some_and(|old| Rc::ptr_eq(old, bank))) {
                copies.flush();
            }
            if copies.bank.is_none() { copies.bank = Some(bank.clone()); }
            copies.append(self.heap, index, source);
            if let Some(raw) = twin { copies.append(self.heap, self.heap.raw + index, raw); }
            copies.last = index;
        } else {
            self.heap.copy_from(index, source);
            if let Some(raw) = twin { self.heap.copy_from(self.heap.raw + index, raw); }
        }
        if let Some(owners) = &mut self.owners { owners.put(index, owner); }
        else { self.heap.keep(index, owner.clone()); }
    }
}

impl Drop for ListedTable<'_> {
    fn drop(&mut self) {
        if let Some(copies) = &mut self.copies { copies.flush(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
    use windows::core::s;

    fn reader(device: &ID3D12Device, raw: bool) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let source = format!(r#"
            {} b : register(t0);
            RWByteAddressBuffer outbuf : register(u0);
            cbuffer Params : register(b0) {{ uint at; }};
            [RootSignature("DescriptorTable(SRV(t0)),UAV(u0),RootConstants(num32BitConstants=1,b0)")]
            [numthreads(1,1,1)] void main() {{
                uint n; b.GetDimensions(n); outbuf.Store2(at*8, uint2(n,b.Load(0)));
            }}"#, if raw { "ByteAddressBuffer" } else { "Buffer<uint>" });
        let mut compiled: Option<ID3DBlob> = None;
        // SAFETY: compile the synthetic source, using its embedded signature.
        unsafe {
            D3DCompile(source.as_ptr().cast(), source.len(), s!("listed"), None, None, s!("main"),
                s!("cs_5_1"), 0, 0, &mut compiled, None).unwrap();
            let code = compiled.unwrap();
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root = device.CreateRootSignature(0, bytes).unwrap();
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(ID3D12RootSignature::clone(&root))),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            };
            let pipeline = device.CreateComputePipelineState(&desc);
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
            (root, pipeline.unwrap())
        }
    }

    #[test]
    #[ignore = "requires an isolated D3D12 device; run both settings of VICTORY_LISTED_COPY_BATCH"]
    fn nested_listed_tables_read_the_recorded_values_on_the_card() {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
        const N: usize = 80;
        const TWINS: usize = 40;
        const BYTES: usize = 64 << 10;
        let host = host().expect("D3D12 host");
        let adapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().unwrap()
            .EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()).unwrap().GetDesc1().unwrap() };
        let end = adapter.Description.iter().position(|&c| c == 0).unwrap_or(adapter.Description.len());
        eprintln!("listed fixture adapter: {}", String::from_utf16_lossy(&adapter.Description[..end]));
        if crate::switch::on("VICTORY_D3D12_WARP") { assert_ne!(adapter.Flags & 2, 0); }

        let mut heap = HostHeap::new(false, 4).unwrap();
        let first = heap.dynamic(N as u32).unwrap();
        let twins = heap.dynamic(N as u32).unwrap();
        // Reserve a separate run within this real heap. Capped adapters can
        // then exercise both shapes without allocating millions of twins.
        heap.raw = twins - first;
        heap.twins = (0..first as usize + TWINS).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        let memory = vec![0u8; 2 * BYTES];
        let address = (memory.as_ptr() as u64).next_multiple_of(BYTES as u64);
        crate::shadow::register(address as usize, address, BYTES as u64);
        let shadow = crate::shadow::find(address, BYTES as u64).unwrap();
        let mut rig = crate::inplace::Rig::new(&host.device).unwrap();
        let payload: Vec<_> = (0..1024u32).flat_map(|i| (0x51cf_0000 + i).to_le_bytes()).collect();
        rig.store(&shadow.buffer, shadow.offset(address), &payload).unwrap();
        let record = |id: usize| {
            let resource = [1, 0, 0, 0, BYTES as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0; 16];
            desc[..10].copy_from_slice(&[42, 1, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 4*id as u32, 0, 9+id as u32, 0, 0, 0]);
            desc[10] = address as u32; desc[11] = (address >> 32) as u32;
            let [i, generation] = crate::descriptor::words_for(View::Placed(false, resource, desc));
            [VIEW_TAG, i, generation]
        };
        let records: Vec<_> = (0..112).map(record).collect();
        let mut wanted = [0usize; N];
        for i in 0..N { assert!(heap.make_listed(1, records[0], first+i as u32, None).is_some()); }
        let batching = crate::asked_for!("VICTORY_LISTED_COPY_BATCH");
        let counts = || COPY_TOTALS.each_ref().map(|c| c.load(Ordering::Relaxed));
        let before = counts();
        {
            let mut outer = heap.listed_table();
            let mut write = |table: &mut Option<ListedTable<'_>>, generation, i: usize, id| {
                assert!(heap.make_listed(generation, records[id], first+i as u32, table.as_mut()).is_some());
                wanted[i] = id;
            };
            for i in 0..6 { write(&mut outer, 2, i, 1+i); }
            // The first bank has live, unwritten-to-GPU entries when the
            // second recording begins; its first descriptors MUST survive.
            let bank = || LIST_VIEWS.with(|v| Rc::as_ptr(&v.borrow().as_ref().unwrap().heap));
            let first_bank = bank();
            {
                let mut inner = heap.listed_table();
                for i in 66..N { write(&mut inner, 3, i, 20+i); }
                if batching { assert_ne!(first_bank, bank()); }
            }
            for i in 6..66 { if i % 7 != 0 { write(&mut outer, 2, i, 1+i); } }
            write(&mut outer, 2, 8, 106); // backwards and duplicate writes
            write(&mut outer, 2, 8, 107);
        }
        let [copied, calls] = std::array::from_fn(|i| counts()[i]-before[i]);
        if batching { assert!(copied > N as u64 && calls < copied/2); } else { assert_eq!([copied,calls],[0,0]); }
        // Each dispatch reads the primary (and, for the first 40, its raw
        // twin). The CPU checks the actual descriptor dimensions and data.
        let (output, words) = host.shared_buffer(((N+TWINS)*8) as u64).unwrap();
        let list = host.new_list().unwrap();
        let shaders = [reader(&host.device, false), reader(&host.device, true)];
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            for (mode, (root, pso)) in shaders.iter().enumerate() {
                list.list.SetComputeRootSignature(root);
                list.list.SetPipelineState(pso);
                list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                let (base, count, dst) = if mode == 0 { (first, N, 0) } else { (twins, TWINS, N) };
                for i in 0..count {
                    list.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(base+i as u32));
                    list.list.SetComputeRoot32BitConstant(2, (dst+i) as u32, 0);
                    list.list.Dispatch(1,1,1);
                }
            }
        }
        list.close(); host.execute_sync_internal(&list);
        for i in 0..N+TWINS {
            let id = wanted[i%N] as u32;
            let expected = [(9+id) * if i<N {1} else {4}, 0x51cf_0000+4*id];
            assert_eq!(unsafe { words.cast::<[u32;2]>().add(i).read() }, expected, "slot {i}");
        }
        eprintln!("listed copies {copied} descriptors in {calls} calls; {} verified GPU reads",N+TWINS);
        assert_eq!(host.log_messages(), None);
        crate::shadow::unregister(address as usize, address);
    }
}
