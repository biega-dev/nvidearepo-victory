//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

mod layout;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(
            SCATTER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare
            .iter()
            .enumerate()
            .filter(|(_, m)| m.size >= size)
            .min_by_key(|(_, m)| m.size)
            .map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() {
        host.mapped_card_buffer(size, false)
    } else {
        None
    };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds until the snapshot is ready, and lists recorded during it.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// A frozen layout and a GPU reference to its immutable upload. The card
/// plan holds the matching Memory until its final native fence completes.
pub(super) struct Frozen {
    upload: ID3D12Resource,
    copies: Vec<Copy>,
}

impl Own {
    pub(super) fn split(self) -> (Memory, Frozen) {
        let frozen = Frozen {
            upload: self.memory.buffer.clone(),
            copies: self.copies,
        };
        (self.memory, frozen)
    }
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Take the CPU sides into this submission's upload and record the commands
/// that will read it. The submitting thread keeps the sources frozen until
/// return. `record` can use the offsets and GPU addresses, but may not read
/// the snapshot, execute the list, or call back into the packing workers.
pub(super) fn take_and_record<R>(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
    record: impl FnOnce(Option<&Own>) -> R,
) -> (Option<Own>, R) {
    let began = std::time::Instant::now();
    let taking = crate::timeline::span("copies in the card's memory: taken");
    let took = || {
        lean::card_part(lean::CardPart::Take, began);
        taking.end();
    };
    if !own() || pass(host).is_none() {
        took();
        return (None, record(None));
    }
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let resources = dirty
        .iter()
        .map(|(shadow, ranges)| (shadow.card_data() as usize, ranges.as_slice()));
    let grouped = crate::asked_for!("VICTORY_SUBMIT_UPLOAD_BATCH");
    let (at, copies, work) = if grouped {
        layout::plan(resources)
    } else {
        layout::separate(resources)
    };
    let Some(memory) = (at != 0).then(|| memory(host, at)).flatten() else {
        took();
        return (None, record(None));
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(
            copy.runs
                .iter()
                .map(|&(a, to, n)| (from + a, memory.data + to as usize, n)),
        );
    }
    let mapping = memory.data;
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = (mapping + to) as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    let bulk_bytes = moves.iter().map(|m| m.2 as u64).sum();
    STATS[0].fetch_add(bulk_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(
        copies.iter().map(|c| u64::from(c.pairs.1)).sum(),
        Ordering::Relaxed,
    );
    let snapshot = Own { memory, copies };
    // The frozen CPU sides feed disjoint offsets in one upload mapping.
    // Pack the scatter words and copy the long runs in one worker round.
    // The card still reads every byte from this submission's own mapping.
    // Wide projection tuning can write the source, so it keeps its order.
    // A lone scatter job with less than a worker's share of bulk runs stays
    // inline, as it did before; waking helpers for these stalls short lists.
    let share_workers = work.len() > 1 || bulk_bytes >= layout::BULK_BYTES as u64;
    if grouped
        && share_workers
        && !work.is_empty()
        && !moves.is_empty()
        && crate::aspect::target().is_none()
    {
        let bulk = layout::bulk_parts(&moves);
        let fill = |i: usize| {
            if let Some(part) = bulk.get(i) {
                for &(src, dst, n) in part {
                    // SAFETY: each range is inside the shadow and its disjoint
                    // upload slot; both are held until all workers return.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
                }
            } else {
                one(i - bulk.len());
            }
        };
        let jobs = bulk.len() + work.len();
        // The card cannot see this upload until the caller executes the
        // closed list after the workers join. One MiB of bulk gives the
        // helpers useful work while the caller records. The up-copy probe
        // inspects the source and keeps the original ordering.
        if crate::asked_for!("VICTORY_SEND_RECORD_OVERLAP")
            && bulk_bytes >= layout::BULK_BYTES as u64
            && !upcheck::on()
        {
            let result = crate::land::each_under_while(jobs, &fill, || record(Some(&snapshot)));
            STATS[4].fetch_add(1, Ordering::Relaxed);
            STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            took();
            return (Some(snapshot), result);
        }
        crate::land::each_under(jobs, &fill);
    } else {
        crate::land::each_under(work.len(), &one);
        crate::shadow::copy_all(moves);
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    took();
    let result = record(Some(&snapshot));
    (Some(snapshot), result)
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        // SAFETY: the caller established the shadow states and upload lifetime.
        unsafe {
            record_layout(
                host,
                list,
                &self.memory.buffer,
                &self.copies,
                dirty,
                |(s, _)| &s.buffer,
                |(s, _)| s.card_sides().is_some_and(|(_, hash, _)| hash.is_some()),
                |(s, _)| looked(s),
            )
        };
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

impl Frozen {
    #[cfg(all(test, feature = "diagnostics"))]
    pub(super) fn fixture(upload: ID3D12Resource, bytes: usize) -> Self {
        Self {
            upload,
            copies: vec![Copy {
                runs: vec![(0, 0, bytes)],
                pairs: (bytes as u64, 1),
            }],
        }
    }

    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        inputs: &[super::prefix::Input],
    ) {
        // SAFETY: the prefix owns an immutable upload layout and frozen target
        // references. The upcheck path, which may change initial states, is excluded.
        unsafe {
            record_layout(
                host,
                list,
                &self.upload,
                &self.copies,
                inputs,
                |input| &input.buffer,
                |input| input.hashes.is_some(),
                |_| false,
            )
        };
    }
}

/// # Safety
/// The list is open, each target is in the indicated incoming state, and the
/// upload slots and target references stay live until native completion.
unsafe fn record_layout<T>(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    upload: &ID3D12Resource,
    copies: &[Copy],
    targets: &[T],
    buffer: impl Fn(&T) -> &ID3D12Resource,
    has_hash: impl Fn(&T) -> bool,
    looked: impl Fn(&T) -> bool,
) {
    debug_assert_eq!(targets.len(), copies.len());
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let (mut first, mut last) = (Vec::new(), Vec::new());
    for (target, copy) in targets.iter().zip(copies) {
        let dst = buffer(target);
        for &(a, from, n) in &copy.runs {
            // SAFETY: the caller's; live buffers, ranges inside them.
            unsafe { list.CopyBufferRegion(dst, a as u64, upload, from, n as u64) };
        }
        let mut state = (looked(target) || !copy.runs.is_empty()).then_some(dest);
        if copy.pairs.1 > 0 {
            if let Some(was) = state {
                first.push(transition(dst, was, write));
            }
            state = Some(write);
        }
        let hashed = has_hash(target);
        if let Some(was) = state
            && hashed
            && (!copy.runs.is_empty() || copy.pairs.1 > 0)
        {
            last.push(transition(dst, was, read));
        }
    }
    // SAFETY: the caller's; live objects.
    unsafe {
        if !first.is_empty() {
            list.ResourceBarrier(&first);
        }
        if let Some(pass) = pass(host)
            && copies.iter().any(|c| c.pairs.1 > 0)
        {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootShaderResourceView(1, upload.GetGPUVirtualAddress());
            for (target, copy) in targets.iter().zip(copies).filter(|(_, c)| c.pairs.1 > 0) {
                list.SetComputeRootUnorderedAccessView(2, buffer(target).GetGPUVirtualAddress());
                const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                let (at, words) = copy.pairs;
                let mut done = 0;
                while done < words {
                    let n = (words - done).min(MOST);
                    let constants = [at as u32 + done * 8, n];
                    list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                    list.Dispatch(n.div_ceil(64), 1, 1);
                    done += n;
                }
            }
        }
        if !last.is_empty() {
            list.ResourceBarrier(&last);
        }
    }
}
