//! Fence-owned batches of the existing card-piece hash/compare work.
//!
//! Preparation is fallible and changes no command list. Recording only binds
//! immutable objects and dispatches. A recorded batch cannot reenter the pool
//! until its covering native fence is proved complete, including on error paths.
//! Sources, flags and hashes stay in their original GPU buffers. Only 32 bytes
//! of lookup metadata per 64 KiB piece are written into a mapped upload table
//! for its thread group; no title bytes are staged, read back or copied again.

use std::sync::Arc;

use super::*;
use crate::shadow::CardSpan;

const VIEWS: usize = 32;
const SLOTS: u32 = (VIEWS * 2) as u32;
const ROW_BYTES: u64 = 32;
const MOST: usize = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION as usize;
const FREE_BYTES: u64 = 32 << 20;
const FREE_HEAPS: usize = 256;

pub(super) struct Job {
    pub(super) source: ID3D12Resource,
    pub(super) hashes: ID3D12Resource,
    pub(super) span: CardSpan,
    pub(super) size: u32,
    /// DWORD offset, exactly as passed to the legacy `card_pass`.
    pub(super) out_at: u32,
    pub(super) mode: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Spec {
    source: usize,
    hashes: usize,
    span: CardSpan,
    size: u32,
    out_at: u32,
    mode: u32,
}

#[derive(Default)]
struct Part {
    sources: Vec<usize>,
    hashes: Vec<usize>,
    runs: Vec<([u32; 8], u32)>,
    count: usize,
}

impl Part {
    fn rows(&self) -> impl Iterator<Item = [u32; 8]> + '_ {
        self.runs.iter().flat_map(|&(first, count)| {
            (0..count).map(move |i| {
                let mut row = first;
                row[2] += i;
                if row[6] != 0 {
                    row[5] += 4 * i;
                }
                row
            })
        })
    }
}

/// Check the shader's complete footprint, rather than just the guest range.
fn footprint(s: &Spec) -> Option<(u64, u64)> {
    if s.mode > 2 || s.span.pieces == 0 || s.size == 0 || s.size % 16 != 0 || s.span.skew >= 65536 {
        return None;
    }
    if s.span.from >= s.span.to || s.span.to > s.size {
        return None;
    }
    let end = s.span.first.checked_add(s.span.pieces)?;
    // The legacy shader multiplies (piece + 1) in 32 bits.
    if u64::from(end) * 65536 > u64::from(u32::MAX) {
        return None;
    }
    let lo = (u64::from(s.span.first) * 65536).saturating_sub(u64::from(s.span.skew)) & !15;
    let last_lo = (u64::from(end - 1) * 65536).saturating_sub(u64::from(s.span.skew));
    let hi = (u64::from(end) * 65536 - u64::from(s.span.skew))
        .min(u64::from(s.size))
        .next_multiple_of(16);
    (last_lo < u64::from(s.size) && lo < hi && hi <= u64::from(s.size)).then_some((lo, hi))
}

/// Read-only repeats are independent. Any repeat involving a hash write falls
/// back as a whole phase: its flags may otherwise acquire different semantics.
fn plan(specs: &[Spec], differs_bytes: u64) -> Option<Vec<Part>> {
    if specs.is_empty() {
        return None;
    }
    let mut ranges = Vec::with_capacity(specs.len());
    let mut outputs = Vec::new();
    for s in specs {
        footprint(s)?;
        if s.mode != 0 {
            let end = u64::from(s.out_at)
                .checked_add(u64::from(s.span.pieces))?
                .checked_mul(4)?;
            if end > differs_bytes || end > u64::from(u32::MAX) {
                return None;
            }
            outputs.push((u64::from(s.out_at) * 4, end));
        }
        ranges.push((
            s.hashes,
            s.span.first,
            s.span.first + s.span.pieces,
            s.mode != 1,
        ));
    }
    // Compare intervals, not every 64 KiB piece. Read-only overlap is safe.
    // Keep both ends: a long read may enclose a short read before a later write.
    ranges.sort_unstable();
    let mut previous = None;
    let (mut any_end, mut write_end) = (0, 0);
    for (hash, start, end, writes) in ranges {
        if previous != Some(hash) {
            previous = Some(hash);
            (any_end, write_end) = (0, 0);
        }
        if (writes && start < any_end) || start < write_end {
            return None;
        }
        any_end = any_end.max(end);
        if writes {
            write_end = end;
        }
    }
    outputs.sort_unstable();
    if outputs.windows(2).any(|p| p[0].1 > p[1].0) {
        return None;
    }
    let mut parts = Vec::new();
    let mut part = Part::default();
    for s in specs {
        let mut i = 0;
        while i < s.span.pieces {
            let mut source = part.sources.iter().position(|&r| r == s.source);
            let mut hash = part.hashes.iter().position(|&r| r == s.hashes);
            if part.count == MOST
                || source.is_none() && part.sources.len() == VIEWS
                || hash.is_none() && part.hashes.len() == VIEWS
            {
                parts.push(std::mem::take(&mut part));
                source = None;
                hash = None;
            }
            let source = match source {
                Some(at) => at,
                None => {
                    part.sources.push(s.source);
                    part.sources.len() - 1
                }
            };
            let hash = match hash {
                Some(at) => at,
                None => {
                    part.hashes.push(s.hashes);
                    part.hashes.len() - 1
                }
            };
            let count = (s.span.pieces - i).min((MOST - part.count) as u32);
            let out = if s.mode == 0 { 0 } else { (s.out_at + i) * 4 };
            part.runs.push((
                [
                    source as u32,
                    hash as u32,
                    s.span.first + i,
                    s.span.skew,
                    s.size,
                    out,
                    s.mode,
                    0,
                ],
                count,
            ));
            part.count += count as usize;
            i += count;
        }
    }
    if part.count != 0 {
        parts.push(part);
    }
    Some(parts)
}

const HEADER: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0), SRV(t32), DescriptorTable(SRV(t0, numDescriptors=32)), DescriptorTable(UAV(u0, numDescriptors=32)), UAV(u32)"
cbuffer Batch : register(b0) { uint first_job; uint job_count; uint output_delta; };
ByteAddressBuffer jobs : register(t32);
ByteAddressBuffer sources[32] : register(t0);
RWByteAddressBuffer hashes[32] : register(u0);
RWByteAddressBuffer differs : register(u32);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    if (id.x >= job_count) return;
    uint4 a = jobs.Load4((first_job + id.x) * 32u);
    uint4 b = jobs.Load4((first_job + id.x) * 32u + 16u);
    uint source = a.x, hash = a.y, piece = a.z, skew = a.w;
    uint size = b.x, out_at = b.y, compare = b.z;
"#;

/// Reuse the legacy reduction verbatim, including its load ordering and hash
/// folding. Only resource selection and the already-expanded output offset differ.
fn shader_source() -> Option<String> {
    const START: &str = "    uint lo = piece * 65536u;";
    let (_, body) = CARD_COMPARE.split_once(START)?;
    let body = body
        .replace(
            "now.Load4(",
            "sources[NonUniformResourceIndex(source)].Load4(",
        )
        .replace("hashes.", "hashes[NonUniformResourceIndex(hash)].")
        .replace("out_at + id.x * 4u", "out_at + output_delta");
    Some(format!("{HEADER}{START}{body}"))
}

struct Pass {
    _device: ID3D12Device,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// A per-device result. Until the worker publishes it, submissions can use
/// the existing pipeline immediately. No title or submission lock is held
/// while compiling a shader or asking the driver to create a pipeline.
pub(super) struct Pipeline(Option<Arc<OnceLock<Option<Arc<Pass>>>>>, Mutex<PhaseCache>);

impl Pipeline {
    pub(super) fn new(device: &ID3D12Device) -> Self {
        // A diagnostics A/B starts in the off phase. Warm the pipeline now
        // if a later phase will enable it, so the measured phase can use it.
        #[cfg(feature = "diagnostics")]
        let rotating = crate::ab::bit("VICTORY_MAINTENANCE_BATCHES").is_some();
        #[cfg(not(feature = "diagnostics"))]
        let rotating = false;
        if !super::maintenance_batches() && !rotating {
            return Self(None, Mutex::default());
        }
        let cell = Arc::new(OnceLock::new());
        let result = cell.clone();
        let device = device.clone();
        if let Err(error) = std::thread::Builder::new()
            .name("victory-hash-pipeline".into())
            .spawn(move || {
                let pass = make_pass(&device)
                    .map_err(|reason| {
                        tracing::warn!(
                            reason,
                            "GPU maintenance batches unavailable; retaining legacy passes"
                        );
                    })
                    .ok();
                let _ = result.set(pass);
            })
        {
            tracing::warn!(%error, "GPU maintenance pipeline worker unavailable; retaining legacy passes");
            return Self(None, Mutex::default());
        }
        Self(Some(cell), Mutex::default())
    }

    #[cfg(all(test, feature = "diagnostics"))]
    pub(super) fn for_test(device: &ID3D12Device) -> Self {
        Self(
            Some(Arc::new(OnceLock::from(Some(
                make_pass(device).expect("maintenance pipeline"),
            )))),
            Mutex::default(),
        )
    }
}

fn make_pass(device: &ID3D12Device) -> Result<Arc<Pass>, String> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the feature structure has exactly the advertised layout/size.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .map_err(|_| "resource binding capability query failed")?;
    }
    if options.ResourceBindingTier.0 < D3D12_RESOURCE_BINDING_TIER_2.0 {
        return Err("resource binding tier below tier 2".into());
    }
    let source = shader_source().ok_or("legacy hash shader body unavailable")?;
    // Keep compiler diagnostics in the single cached warning, rather than the
    // generic compile helper's separate warning plus another phase warning.
    let code = compile_batch(&source)?;
    // SAFETY: live compiled bytecode, containing its root signature.
    let pass = unsafe {
        let root: ID3D12RootSignature = device
            .CreateRootSignature(0, &code)
            .map_err(|_| "batched hash root signature creation failed")?;
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .map_err(|_| "batched hash pipeline creation failed")?;
        Arc::new(Pass {
            _device: device.clone(),
            root,
            pso,
        })
    };
    Ok(pass)
}

fn compile_batch(source: &str) -> Result<Vec<u8>, String> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: all source/name arguments and output storage live through the
    // call. Returned blobs own their bytes until they have been copied below.
    unsafe {
        let compiled = D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("maintenance batches"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        );
        if let Err(error) = compiled {
            let detail = errors
                .as_ref()
                .map(|blob| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        blob.GetBufferPointer().cast::<u8>(),
                        blob.GetBufferSize(),
                    ))
                    .into_owned()
                })
                .unwrap_or_default();
            return Err(format!(
                "batched hash shader compilation failed: {error}; {detail}"
            ));
        }
        let code = code.ok_or("batched hash compiler returned no bytecode")?;
        Ok(
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
                .to_vec(),
        )
    }
}

/// The nonempty Execute ranges inside one existing submission part. Opening
/// timestamp lists must finish before producer work can start; the checker must
/// likewise follow every producer. Neither split needs another fence or wait.
pub(super) fn submission_ranges(
    from: usize,
    to: usize,
    opening: usize,
    checker: Option<usize>,
) -> impl Iterator<Item = (usize, usize)> {
    let opening = opening.clamp(from, to);
    let checker = checker.unwrap_or(to).clamp(opening, to);
    [(from, opening), (opening, checker), (checker, to)]
        .into_iter()
        .filter(|&(a, b)| a < b)
}

/// Existing cuts are in list order. Keep that order in the worker's owned
/// schedule, and never issue an empty Execute when an endpoint is repeated.
pub(super) fn add_ordering_cuts(
    cuts: &mut Vec<usize>,
    len: usize,
    opening: usize,
    checker: Option<usize>,
) {
    cuts.retain(|&at| at > 0 && at < len);
    cuts.dedup();
    for at in [Some(opening), checker].into_iter().flatten() {
        if at > 0
            && at < len
            && let Err(index) = cuts.binary_search(&at)
        {
            cuts.insert(index, at);
        }
    }
}

#[cfg(test)]
mod submission_range_tests {
    use super::{add_ordering_cuts, submission_ranges};

    #[test]
    fn async_jobs_match_inline_ranges_for_every_stamp_and_checker_position() {
        for opening in 0..=2 {
            for checker in (opening..=8).map(Some).chain([None]) {
                for parts in [vec![], vec![1, 2, 4], vec![0, 2, 2, 4, 8]] {
                    let expected: Vec<_> = parts
                        .iter()
                        .copied()
                        .chain([8])
                        .scan(0, |start, end| {
                            let from = *start;
                            *start = end;
                            Some(submission_ranges(from, end, opening, checker))
                        })
                        .flatten()
                        .collect();
                    let mut cuts = parts;
                    add_ordering_cuts(&mut cuts, 8, opening, checker);
                    let actual: Vec<_> = cuts
                        .into_iter()
                        .chain([8])
                        .scan(0, |start, end| {
                            let range = (*start, end);
                            *start = end;
                            Some(range)
                        })
                        .collect();
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn no_opening_stamp_preserves_producer_and_checker() {
        assert_eq!(
            submission_ranges(0, 5, 0, None).collect::<Vec<_>>(),
            [(0, 5)]
        );
        assert_eq!(
            submission_ranges(0, 5, 0, Some(3)).collect::<Vec<_>>(),
            [(0, 3), (3, 5)]
        );
        assert!(submission_ranges(0, 0, 0, None).next().is_none());
    }

    #[test]
    fn one_or_two_opening_stamps_finish_before_producers() {
        for opening in 1..=2 {
            assert_eq!(
                submission_ranges(0, 8, opening, Some(6)).collect::<Vec<_>>(),
                [(0, opening), (opening, 6), (6, 8)],
            );
            assert_eq!(
                submission_ranges(0, 8, opening, None).collect::<Vec<_>>(),
                [(0, opening), (opening, 8)],
            );
        }
    }

    #[test]
    fn existing_parts_and_checker_boundaries_are_kept() {
        let parts = [(0, 0), (0, 4), (4, 7), (7, 11), (11, 12)];
        let calls: Vec<_> = parts
            .into_iter()
            .flat_map(|(a, b)| submission_ranges(a, b, 2, Some(9)))
            .collect();
        assert_eq!(calls, [(0, 2), (2, 4), (4, 7), (7, 9), (9, 11), (11, 12)]);
        assert_eq!(
            calls
                .into_iter()
                .flat_map(|(a, b)| a..b)
                .collect::<Vec<_>>(),
            (0..12).collect::<Vec<_>>()
        );
    }

    #[test]
    fn serial_timing_groups_keep_prefix_once_and_never_resubmit_it() {
        let groups = [(0, 5), (5, 10)];
        let calls: Vec<_> = groups
            .into_iter()
            .flat_map(|(a, b)| submission_ranges(a, b, 2, Some(8)))
            .collect();
        assert_eq!(calls, [(0, 2), (2, 5), (5, 8), (8, 10)]);
        assert_eq!(
            submission_ranges(2, 8, 2, Some(8)).collect::<Vec<_>>(),
            [(2, 8)]
        );
    }
}

struct Storage {
    device: ID3D12Device,
    table: ID3D12Resource,
    data: usize,
    bytes: u64,
    heap: ID3D12DescriptorHeap,
    // Slots beyond each watermark already hold null descriptors. A fresh
    // heap uses VIEWS so the first recording initializes every slot.
    used_sources: usize,
    used_hashes: usize,
}

// SAFETY: free-threaded native objects; the mapping has one CPU owner and is
// never modified while recorded GPU work may read it.
unsafe impl Send for Storage {}

struct Chunk {
    storage: Storage,
    rows: u32,
}

struct Pending {
    native: Arc<Native>,
    fence: Option<(ID3D12Fence, u64)>,
}

#[derive(Default)]
struct Pool {
    free: Vec<Storage>,
    pending: Vec<Pending>,
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    free: Vec::new(),
    pending: Vec::new(),
});

impl Pool {
    fn retire(&mut self, native: Arc<Native>) {
        if let Ok(native) = Arc::try_unwrap(native) {
            for chunk in native.chunks {
                self.put(chunk.storage);
            }
        }
    }
    fn put(&mut self, storage: Storage) {
        if self.free.len() < FREE_HEAPS
            && self.free.iter().map(|m| m.bytes).sum::<u64>() + storage.bytes <= FREE_BYTES
        {
            self.free.push(storage);
        }
    }

    fn collect(&mut self) {
        let mut i = 0;
        while i < self.pending.len() {
            let complete = self.pending[i].fence.as_ref().is_some_and(|(f, target)| {
                // SAFETY: the fence is retained by this pending allocation.
                let value = unsafe { f.GetCompletedValue() };
                value != u64::MAX && value >= *target
            });
            if complete {
                let pending = self.pending.swap_remove(i);
                self.retire(pending.native);
            } else {
                i += 1;
            }
        }
    }
}

fn storage(host: &Host, bytes: u64) -> Option<Storage> {
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.collect();
        let at = pool
            .free
            .iter()
            .enumerate()
            .filter(|(_, s)| s.device.as_raw() == host.device.as_raw() && s.bytes >= bytes)
            .min_by_key(|(_, s)| s.bytes)
            .map(|(i, _)| i);
        if let Some(at) = at {
            return Some(pool.free.swap_remove(at));
        }
    }
    let bytes = bytes.max(4096).next_power_of_two();
    let (table, data) = host.upload_buffer(bytes)?;
    // SAFETY: an ordinary bounded shader-visible descriptor heap.
    let heap = unsafe {
        host.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
    }
    .ok()?;
    Some(Storage {
        device: host.device.clone(),
        table,
        data: data as usize,
        bytes,
        heap,
        used_sources: VIEWS,
        used_hashes: VIEWS,
    })
}

/// Immutable native objects held from preparation through actual completion.
struct Native {
    chunks: Vec<Chunk>,
    _pins: Vec<ID3D12Resource>,
    pass: Arc<Pass>,
    differs: ID3D12Resource,
    result_bytes: u64,
    output_range: (u32, u32),
    anchor: u32,
    retained_bytes: u64,
}

// Idle cache limits include the resources whose COM identities are pinned.
// A cold signature costs only a few sampled pointers. Never retain title
// bytes in host memory or recreate GPU descriptors on a continually changing phase.
const PHASE_SLOTS: usize = 16;
const PHASE_BYTES: u64 = 64 << 20;
pub(super) const MIN_JOBS: usize = 16;
const MAX_JOBS: usize = 1024;

#[derive(PartialEq, Eq, Copy, Clone)]
struct Tag {
    len: usize,
    differs: usize,
    // Filtering only. Full ordered metadata equality is required for every hit.
    samples: [(usize, usize, u32); 3],
}

enum State {
    Cold,
    Sampled,
    Building(u64),
    Refused,
    Ready(Arc<Native>),
}

struct Slot {
    tag: Tag,
    stamp: u64,
    keys: Vec<Spec>,
    state: State,
    misses: u32,
}

#[derive(Default)]
struct PhaseCache {
    slots: Vec<Slot>,
    clock: u64,
}

fn output_anchor(jobs: &[Job]) -> u32 {
    jobs.first().filter(|j| j.mode != 0).map_or(0, |j| j.out_at)
}

fn relative(job: &Job, anchor: u32) -> Spec {
    Spec {
        source: job.source.as_raw() as usize,
        hashes: job.hashes.as_raw() as usize,
        span: job.span,
        size: job.size,
        out_at: if job.mode == 0 {
            0
        } else {
            job.out_at.wrapping_sub(anchor)
        },
        mode: job.mode,
    }
}

enum Lookup {
    Miss,
    Build(u64),
    Hit(Batch),
}

impl Native {
    fn relocate(&self, anchor: u32) -> Option<u32> {
        let (first, end) = self.output_range;
        if end == 0 {
            return Some(0);
        }
        let delta = i64::from(anchor) - i64::from(self.anchor);
        let start = i64::from(first) + delta;
        let end = (i64::from(end) + delta) * 4;
        (start >= 0 && end >= 0 && end as u64 <= self.result_bytes.min(u64::from(u32::MAX)))
            .then(|| (delta * 4) as u32)
    }
}

impl PhaseCache {
    fn lookup(&mut self, tag: Tag, jobs: &[Job], anchor: u32) -> Lookup {
        self.clock += 1;
        let Some(slot) = self.slots.iter_mut().find(|s| s.tag == tag) else {
            if self.slots.len() >= PHASE_SLOTS {
                let i = self
                    .slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, s)| s.stamp)
                    .unwrap()
                    .0;
                self.slots.swap_remove(i);
            }
            self.slots.push(Slot {
                tag,
                stamp: self.clock,
                keys: Vec::new(),
                state: State::Cold,
                misses: 0,
            });
            return Lookup::Miss;
        };
        slot.stamp = self.clock;
        if matches!(slot.state, State::Building(_)) {
            return Lookup::Miss;
        }
        if matches!(slot.state, State::Cold) {
            slot.keys.extend(jobs.iter().map(|j| relative(j, anchor)));
            slot.state = State::Sampled;
            return Lookup::Miss;
        }
        if !jobs
            .iter()
            .zip(&slot.keys)
            .all(|(j, key)| relative(j, anchor) == *key)
        {
            // A matching sample with a changed middle is common. Do not rebuild
            // its table. Occasionally take a new CPU-only sample, so a new
            // stable pattern can earn admission after this scene changes.
            slot.misses += 1;
            if slot.misses >= 8 {
                slot.keys.clear();
                slot.state = State::Cold;
                slot.misses = 0;
            }
            return Lookup::Miss;
        }
        slot.misses = 0;
        match &slot.state {
            State::Sampled => {
                slot.state = State::Building(self.clock);
                Lookup::Build(self.clock)
            }
            State::Ready(native) => native.relocate(anchor).map_or(Lookup::Miss, |delta| {
                Lookup::Hit(Batch::lease(native.clone(), delta))
            }),
            _ => Lookup::Miss,
        }
    }

    fn publish(&mut self, tag: Tag, ticket: u64, native: Option<&Arc<Native>>) {
        // Native creation happened outside this mutex. A concurrent submission
        // could have evicted the slot and admitted a different full signature.
        let Some(index) = self.slots.iter().position(|s| {
            s.tag == tag && matches!(s.state, State::Building(token) if token == ticket)
        }) else {
            return;
        };
        let mut reserved = self
            .slots
            .iter()
            .filter_map(|s| match &s.state {
                State::Ready(native) => Some(native.retained_bytes),
                _ => None,
            })
            .sum::<u64>();
        let size = native.map_or(0, |n| n.retained_bytes);
        if size <= PHASE_BYTES {
            while reserved + size > PHASE_BYTES {
                // Do not evict another recently hit phase for this admission.
                // Two alternating 40 MiB tables must not rebuild each other.
                let Some(victim) = self
                    .slots
                    .iter_mut()
                    .filter(|s| {
                        matches!(s.state, State::Ready(_))
                            && self.clock - s.stamp >= PHASE_SLOTS as u64
                    })
                    .min_by_key(|s| s.stamp)
                else {
                    break;
                };
                if let State::Ready(previous) = std::mem::replace(&mut victim.state, State::Cold) {
                    reserved -= previous.retained_bytes;
                }
                victim.keys.clear();
            }
        }
        self.slots[index].state = match native {
            Some(n) if reserved + size <= PHASE_BYTES => State::Ready(n.clone()),
            _ => State::Refused,
        };
    }
}

static PHASE_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(super) fn phase_counts(frames: f64) -> [f64; 3] {
    PHASE_COUNTS
        .each_ref()
        .map(|v| v.swap(0, Ordering::Relaxed) as f64 / frames)
}

pub(super) fn prepare_repeated(
    host: &Host,
    jobs: &[Job],
    differs: &ID3D12Resource,
) -> Option<Batch> {
    if !(MIN_JOBS..=MAX_JOBS).contains(&jobs.len()) {
        return None;
    }
    let cell = host.maintenance_pipeline.0.as_ref()?;
    cell.get()?.as_ref()?;
    let tag = Tag {
        len: jobs.len(),
        differs: differs.as_raw() as usize,
        samples: [0, jobs.len() / 2, jobs.len() - 1].map(|i| {
            let j = &jobs[i];
            (
                j.source.as_raw() as usize,
                j.hashes.as_raw() as usize,
                j.mode,
            )
        }),
    };
    let cache = &host.maintenance_pipeline.1;
    let lookup =
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lookup(tag, jobs, output_anchor(jobs));
    match lookup {
        Lookup::Hit(batch) => {
            PHASE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            Some(batch)
        }
        Lookup::Miss => {
            PHASE_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            None
        }
        Lookup::Build(ticket) => {
            PHASE_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            let batch = prepare(host, jobs, differs);
            cache.lock().unwrap_or_else(|e| e.into_inner()).publish(
                tag,
                ticket,
                batch.as_ref().and_then(|b| b.native.as_ref()),
            );
            batch
        }
    }
}

pub(super) struct Batch {
    native: Option<Arc<Native>>,
    output_delta: u32,
    recorded: bool,
    fence: Option<(ID3D12Fence, u64)>,
}

impl Batch {
    fn lease(native: Arc<Native>, output_delta: u32) -> Self {
        Self {
            native: Some(native),
            output_delta,
            recorded: false,
            fence: None,
        }
    }

    pub(super) fn dispatches(&self) -> usize {
        self.native.as_ref().unwrap().chunks.len()
    }

    /// # Safety
    /// `list` is open; producer and alias barriers have already been recorded;
    /// resources have the same states required by the legacy `card_pass`.
    /// A batch is recorded exactly once.
    pub(super) unsafe fn record(&mut self, list: &ID3D12GraphicsCommandList) {
        assert!(!self.recorded, "a maintenance batch was recorded twice");
        self.recorded = true;
        // SAFETY: the caller's command list and states; every descriptor/table
        // and complete footprint was validated and pinned during preparation.
        unsafe {
            let native = self.native.as_ref().unwrap();
            list.SetComputeRootSignature(&native.pass.root);
            list.SetPipelineState(&native.pass.pso);
            list.SetComputeRootUnorderedAccessView(4, native.differs.GetGPUVirtualAddress());
            for chunk in &native.chunks {
                let s = &chunk.storage;
                list.SetDescriptorHeaps(&[Some(s.heap.clone())]);
                let start = s.heap.GetGPUDescriptorHandleForHeapStart();
                let step = s
                    .device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                list.SetComputeRootShaderResourceView(1, s.table.GetGPUVirtualAddress());
                list.SetComputeRootDescriptorTable(2, start);
                list.SetComputeRootDescriptorTable(
                    3,
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + u64::from(step) * VIEWS as u64,
                    },
                );
                let constants = [0u32, chunk.rows, self.output_delta];
                list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
                list.Dispatch(chunk.rows, 1, 1);
            }
        }
    }

    /// Tag before native submission, with a freshly reserved fence value which
    /// will be signalled after every command recorded from this batch.
    ///
    /// # Safety
    /// No command from this batch may execute after that signal. `target` must
    /// be the future native value reserved for those commands, not a logical
    /// guest/flight number. Missing signals intentionally retain the objects.
    pub(super) unsafe fn submitted(&mut self, fence: &ID3D12Fence, target: u64) {
        self.fence = None;
        // SAFETY: a live retained native fence.
        let completed = unsafe { fence.GetCompletedValue() };
        if self.recorded && target > completed && completed != u64::MAX {
            self.fence = Some((fence.clone(), target));
        }
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        let native = self.native.take().unwrap();
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if self.recorded {
            // None means quarantine: work was recorded without a proved native
            // retirement point, so neither storage nor pins can be discarded.
            pool.pending.push(Pending {
                native,
                fence: self.fence.take(),
            });
        } else {
            pool.retire(native);
        }
        pool.collect();
    }
}

struct View<'a> {
    resource: &'a ID3D12Resource,
    width: u64,
    hash: bool,
}

// A source must never alias a hash or flag destination, even in another
// job. Validate each native resource description only once per phase.
fn view_width<'a>(
    views: &mut ByCopy<View<'a>>,
    resource: &'a ID3D12Resource,
    hash: bool,
    result: usize,
) -> Option<u64> {
    let key = resource.as_raw() as usize;
    if key == result {
        return None;
    }
    let view = match views.entry(key) {
        std::collections::hash_map::Entry::Occupied(existing) => {
            let view = existing.into_mut();
            if view.hash != hash {
                return None;
            }
            view
        }
        std::collections::hash_map::Entry::Vacant(empty) => {
            // SAFETY: the job retains the live resource throughout preparation.
            let desc = unsafe { resource.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                || desc.Width % 4 != 0
                || desc.Width / 4 > u64::from(u32::MAX)
                || (hash
                    && !desc
                        .Flags
                        .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                || (!hash
                    && desc
                        .Flags
                        .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
            {
                return None;
            }
            empty.insert(View {
                resource,
                width: desc.Width,
                hash,
            })
        }
    };
    Some(view.width)
}

#[derive(Clone, Copy)]
enum Declined {
    Pipeline,
    Footprint,
    Resource,
    OverlapOrOutput,
    Allocation,
}

static DECLINED: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(super) fn declines(frames: f64) -> [f64; 5] {
    DECLINED
        .each_ref()
        .map(|v| v.swap(0, Ordering::Relaxed) as f64 / frames)
}

/// All validation, compilation and allocation precede the first mutation of a
/// command list. Any unsupported plan simply uses the existing implementation.
pub(super) fn prepare(host: &Host, jobs: &[Job], differs: &ID3D12Resource) -> Option<Batch> {
    prepare_inner(host, jobs, differs)
        .map_err(|reason| {
            DECLINED[reason as usize].fetch_add(1, Ordering::Relaxed);
        })
        .ok()
}

fn prepare_inner(host: &Host, jobs: &[Job], differs: &ID3D12Resource) -> Result<Batch, Declined> {
    let pass = host
        .maintenance_pipeline
        .0
        .as_ref()
        .and_then(|cell| cell.get())
        .and_then(Clone::clone)
        .ok_or(Declined::Pipeline)?;
    // SAFETY: resources are live COM references throughout this function.
    let differs_desc = unsafe { differs.GetDesc() };
    if differs_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || !differs_desc
            .Flags
            .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        return Err(Declined::Resource);
    }
    let mut resources = ByCopy::default();
    let result = differs.as_raw() as usize;
    let mut specs = Vec::with_capacity(jobs.len());
    for job in jobs {
        let source = job.source.as_raw() as usize;
        let hashes = job.hashes.as_raw() as usize;
        let spec = Spec {
            source,
            hashes,
            span: job.span,
            size: job.size,
            out_at: job.out_at,
            mode: job.mode,
        };
        let (_, hi) = footprint(&spec).ok_or(Declined::Footprint)?;
        let source_bytes =
            view_width(&mut resources, &job.source, false, result).ok_or(Declined::Resource)?;
        let hash_bytes =
            view_width(&mut resources, &job.hashes, true, result).ok_or(Declined::Resource)?;
        if source_bytes < hi || u64::from(job.span.first + job.span.pieces) * 16 > hash_bytes {
            return Err(Declined::Footprint);
        }
        specs.push(spec);
    }
    let parts = plan(&specs, differs_desc.Width).ok_or(Declined::OverlapOrOutput)?;
    let mut native = Native {
        chunks: Vec::with_capacity(parts.len()),
        _pins: resources.values().map(|r| r.resource.clone()).collect(),
        pass,
        differs: differs.clone(),
        result_bytes: differs_desc.Width,
        output_range: specs
            .iter()
            .filter(|j| j.mode != 0)
            .fold((u32::MAX, 0), |(lo, hi), j| {
                (lo.min(j.out_at), hi.max(j.out_at + j.span.pieces))
            }),
        anchor: output_anchor(jobs),
        retained_bytes: differs_desc.Width.next_multiple_of(65536)
            + resources
                .values()
                .map(|r| r.width.next_multiple_of(65536))
                .sum::<u64>(),
    };
    for part in parts {
        let mut storage =
            storage(host, part.count as u64 * ROW_BYTES).ok_or(Declined::Allocation)?;
        for (index, row) in part.rows().enumerate() {
            // SAFETY: unique CPU ownership of an aligned mapping with room
            // for exactly part.count rows. Each row is written once, in place.
            unsafe { (storage.data as *mut [u32; 8]).add(index).write(row) };
        }
        // SAFETY: the heap has exactly two bounded 32-descriptor ranges. Null
        // descriptors initialize every unused slot, including tier2 requirements.
        unsafe {
            let start = storage.heap.GetCPUDescriptorHandleForHeapStart();
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            for i in 0..storage.used_sources.max(part.sources.len()) {
                let source = part.sources.get(i).map(|k| &resources[k]);
                let width = source.map_or(4, |view| view.width);
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: (width / 4) as u32,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                host.device.CreateShaderResourceView(
                    source.map(|view| view.resource),
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + i * step,
                    },
                );
            }
            for i in 0..storage.used_hashes.max(part.hashes.len()) {
                let hash = part.hashes.get(i).map(|k| &resources[k]);
                let width = hash.map_or(4, |view| view.width);
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: (width / 4) as u32,
                            StructureByteStride: 0,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        },
                    },
                };
                host.device.CreateUnorderedAccessView(
                    hash.map(|view| view.resource),
                    None,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + (VIEWS + i) * step,
                    },
                );
            }
        }
        storage.used_sources = part.sources.len();
        storage.used_hashes = part.hashes.len();
        native.retained_bytes += storage.bytes.next_multiple_of(65536) + 65536;
        native.chunks.push(Chunk {
            storage,
            rows: part.count as u32,
        });
    }
    Ok(Batch::lease(Arc::new(native), 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_evicted_build_cannot_publish_over_its_replacement() {
        let tag = Tag {
            len: 16,
            differs: 1,
            samples: [(7, 8, 1); 3],
        };
        let mut cache = PhaseCache::default();
        cache.slots.push(Slot {
            tag,
            stamp: 4,
            keys: vec![],
            state: State::Building(4),
            misses: 0,
        });
        cache.publish(tag, 1, None);
        assert!(matches!(cache.slots[0].state, State::Building(4)));
        cache.publish(tag, 4, None);
        assert!(matches!(cache.slots[0].state, State::Refused));
    }

    fn spec(source: usize, hashes: usize, first: u32, pieces: u32, mode: u32, out_at: u32) -> Spec {
        Spec {
            source,
            hashes,
            span: CardSpan {
                from: 0,
                to: 4 << 20,
                first,
                pieces,
                skew: 0,
            },
            size: 4 << 20,
            out_at,
            mode,
        }
    }

    #[test]
    fn keeps_each_piece_and_output_slot() {
        let p = plan(&[spec(1, 2, 3, 2, 2, 11), spec(7, 8, 9, 1, 1, 20)], 1024).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(
            p[0].rows().collect::<Vec<_>>(),
            vec![
                [0, 0, 3, 0, 4 << 20, 44, 2, 0],
                [0, 0, 4, 0, 4 << 20, 48, 2, 0],
                [1, 1, 9, 0, 4 << 20, 80, 1, 0]
            ]
        );
    }

    #[test]
    fn writable_piece_repeats_fall_back_even_for_disjoint_guest_ranges() {
        for a in 0..=2 {
            for b in 0..=2 {
                let mut second = spec(3, 2, 3, 1, b, 20);
                second.span.from = 65536;
                let p = plan(&[spec(1, 2, 3, 1, a, 11), second], 1024);
                assert_eq!(p.is_some(), a == 1 && b == 1);
            }
        }
    }

    #[test]
    fn overlapping_result_slots_and_invalid_footprints_fall_back() {
        assert!(plan(&[spec(1, 2, 3, 2, 1, 11), spec(3, 4, 7, 1, 1, 12)], 1024).is_none());
        assert!(plan(&[spec(1, 2, 3, 2, 1, 11)], 48).is_none());
        assert!(plan(&[spec(1, 2, 64, 1, 1, 0)], 1024).is_none());
        assert!(plan(&[spec(1, 2, 0, 0, 1, 0)], 1024).is_none());
        assert!(plan(&[spec(1, 2, 0, 1, 3, 0)], 1024).is_none());
    }

    #[test]
    fn interval_validator_matches_a_piece_by_piece_oracle() {
        // Exhaust triples including contained reads, equal starts, touching
        // intervals, distinct hash buffers and mixed read/write modes.
        let candidates = [(0, 5), (0, 1), (1, 1), (2, 2), (4, 2), (5, 1)];
        for (a, alen) in candidates {
            for (b, blen) in candidates {
                for (c, clen) in candidates {
                    for mode in 0u8..16 {
                        let jobs = [
                            spec(1, 2, a, alen, u32::from(mode & 1), 0),
                            spec(1, 2, b, blen, u32::from((mode >> 1) & 1), 8),
                            spec(
                                1,
                                if mode & 8 == 0 { 2 } else { 3 },
                                c,
                                clen,
                                u32::from((mode >> 2) & 1),
                                16,
                            ),
                        ];
                        let mut seen = std::collections::HashMap::new();
                        let mut valid = true;
                        for j in &jobs {
                            for piece in j.span.first..j.span.first + j.span.pieces {
                                let write = j.mode != 1;
                                valid &= !seen
                                    .insert((j.hashes, piece), write)
                                    .is_some_and(|old| write || old);
                            }
                        }
                        assert_eq!(plan(&jobs, 128).is_some(), valid);
                    }
                }
            }
        }
    }

    #[test]
    fn preserves_skew_and_the_complete_widened_last_piece() {
        let mut s = spec(1, 2, 64, 1, 1, 0);
        s.span.skew = 65535;
        assert_eq!(
            footprint(&s),
            Some(((63 * 65536) as u64, (64 * 65536) as u64))
        );
        let p = plan(&[s], 1024).unwrap();
        assert_eq!(p[0].rows().next().unwrap()[3], 65535);
    }

    #[test]
    fn small_title_buffers_hash_their_rounded_logical_size() {
        let mut s = spec(1, 2, 0, 1, 1, 0);
        s.size = 288;
        s.span.to = 281;
        assert_eq!(footprint(&s), Some((0, 288)));
        assert_eq!(plan(&[s], 1024).unwrap()[0].rows().next().unwrap()[4], 288);
    }

    #[test]
    fn descriptor_capacity_splits_without_losing_work() {
        let specs: Vec<_> = (0..33).map(|i| spec(i + 1, i + 100, 0, 1, 0, 0)).collect();
        let parts = plan(&specs, 0).unwrap();
        assert_eq!(parts.iter().map(|p| p.count).collect::<Vec<_>>(), [32, 1]);
        assert!(
            parts
                .iter()
                .all(|p| p.sources.len() <= VIEWS && p.hashes.len() <= VIEWS)
        );
    }

    #[test]
    fn dispatch_capacity_splits_without_losing_work() {
        let mut full = spec(1, 2, 0, MOST as u32, 0, 0);
        full.size = MOST as u32 * 65536;
        full.span.to = full.size;
        let parts = plan(&[full, spec(3, 4, 0, 1, 0, 0)], 0).unwrap();
        assert_eq!(parts.iter().map(|p| p.count).collect::<Vec<_>>(), [MOST, 1]);
        assert_eq!(parts[0].rows().last().unwrap()[2], MOST as u32 - 1);
        assert_eq!(parts[1].rows().next().unwrap()[2], 0);
    }

    #[test]
    fn shader_keeps_legacy_hash_reduction_verbatim() {
        let source = shader_source().unwrap();
        let body = source
            .split_once("    uint lo = piece * 65536u;")
            .unwrap()
            .1
            .replace(
                "sources[NonUniformResourceIndex(source)].Load4(",
                "now.Load4(",
            )
            .replace("hashes[NonUniformResourceIndex(hash)].", "hashes.")
            .replace(
                "differs.Store(out_at + output_delta,",
                "differs.Store(out_at + id.x * 4u,",
            );
        assert_eq!(
            body,
            CARD_COMPARE
                .split_once("    uint lo = piece * 65536u;")
                .unwrap()
                .1
        );
        assert!(source.contains("if (id.x >= job_count) return;"));
    }
}
