//! Frozen CPU-to-card prefix carried on the native send FIFO. The title's
//! bytes still move once from the shadow's CPU side to the submission-owned
//! upload. This object carries only the upload resource and recording metadata;
//! it never reads mutable shadow memory or takes submission/relay locks.

use super::*;
use crate::shadow::{CardSpan, Shadow};
use std::sync::Arc;

pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_SEND_PREFIX_THREAD") && send_thread::on()
}

pub(super) struct Input {
    pub(super) buffer: ID3D12Resource,
    pub(super) hashes: Option<ID3D12Resource>,
    size: u32,
    spans: std::ops::Range<usize>,
}

pub(super) struct Recipe {
    targets: Vec<Input>,
    spans: Vec<CardSpan>,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    flags: ID3D12Resource,
    use_batches: bool,
    fence: u64,
}

impl Recipe {
    pub(super) fn may_batch(&self) -> bool {
        self.use_batches && self.spans.len() >= maintenance::MIN_JOBS
    }

    pub(super) fn capture(
        dirty: &[(Arc<Shadow>, Vec<(usize, usize)>)],
        whole: &[Arc<Shadow>],
        work: &CardWork,
        use_batches: bool,
        fence: u64,
    ) -> Self {
        let mut targets = Vec::with_capacity(dirty.len());
        let mut spans = Vec::with_capacity(dirty.len());
        let (mut pieces, mut bytes, mut runs) = (0, 0, 0);
        for (shadow, ranges) in dirty {
            let hashes = shadow.card_sides().and_then(|(_, h, _)| h);
            let first = spans.len();
            if hashes.is_some() {
                card_hash_ranges(
                    shadow,
                    ranges,
                    whole.iter().any(|s| Arc::ptr_eq(s, shadow)),
                    true,
                    |range| {
                        pieces += u64::from(range.pieces);
                        spans.push(range);
                    },
                );
            }
            bytes += ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>();
            runs += ranges.len() as u64;
            #[cfg(feature = "diagnostics")]
            traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
            targets.push(Input {
                buffer: shadow.buffer.clone(),
                hashes,
                size: shadow.card_hash_size() as u32,
                spans: first..spans.len(),
            });
        }
        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
        crate::shadow::CARD_STATS[1].fetch_add(runs, Ordering::Relaxed);
        CARD_PASSES[0].fetch_add(spans.len() as u64, Ordering::Relaxed);
        CARD_PASSES[1].fetch_add(pieces, Ordering::Relaxed);
        Self {
            targets,
            spans,
            root: work.root.clone(),
            pso: work.pso.clone(),
            flags: work.differs.0.clone(),
            use_batches,
            fence,
        }
    }
}

pub(super) struct Packet {
    pub(super) epoch: u64,
    pub(super) pair: Prelude,
    pub(super) recipe: Recipe,
    pub(super) send: send::Frozen,
}

impl Packet {
    /// Retry is safe only before ExecuteCommandLists; a failing recording
    /// never submits a partial list. Any recorded leases are quarantined by
    /// the maintenance allocator if no physical signal can be guaranteed.
    pub(super) fn issue(self, host: &Host) -> windows::core::Result<()> {
        let began = std::time::Instant::now();
        let Self {
            pair: (allocator, list),
            recipe,
            send,
            ..
        } = self;
        let mut leases = Vec::new();
        // SAFETY: the submission reserved this idle allocator/list until its
        // final fence; all sources were joined before publishing this packet.
        // The worker is the sole recorder. Its following Execute calls retain
        // the same producer, checker and signal boundaries as the inline path.
        unsafe {
            allocator.Reset()?;
            list.Reset(&allocator, None)?;
            send.record(host, &list, &recipe.targets);
            list.SetComputeRootSignature(&recipe.root);
            list.SetPipelineState(&recipe.pso);
            list.SetComputeRootUnorderedAccessView(3, recipe.flags.GetGPUVirtualAddress());
            let count = recipe.spans.len();
            if recipe.may_batch() {
                let mut jobs = Vec::with_capacity(count);
                for t in &recipe.targets {
                    if let Some(hashes) = &t.hashes {
                        jobs.extend(recipe.spans[t.spans.clone()].iter().map(|&span| {
                            maintenance::Job {
                                source: t.buffer.clone(),
                                hashes: hashes.clone(),
                                span,
                                size: t.size,
                                out_at: 0,
                                mode: 0,
                            }
                        }));
                    }
                }
                host.record_maintenance(&list, &jobs, &recipe.flags, &mut leases, 0);
            } else {
                let mut launches = 0;
                for t in &recipe.targets {
                    let Some(hashes) = &t.hashes else { continue };
                    if t.spans.is_empty() {
                        continue;
                    }
                    list.SetComputeRootShaderResourceView(1, t.buffer.GetGPUVirtualAddress());
                    list.SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
                    for span in &recipe.spans[t.spans.clone()] {
                        card_pass(&list, span, t.size, 0, 0);
                        if recipe.use_batches {
                            launches += u64::from(
                                span.pieces
                                    .div_ceil(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION),
                            );
                        }
                    }
                }
                if launches != 0 {
                    CARD_LAUNCHES[0].fetch_add(launches, Ordering::Relaxed);
                    CARD_LAUNCHES[2].fetch_add(1, Ordering::Relaxed);
                }
            }
            list.Close()?;
            let native: ID3D12CommandList = list.cast()?;
            for lease in &mut leases {
                lease.submitted(&host.fence, recipe.fence);
            }
            host.queue.ExecuteCommandLists(&[Some(native)]);
        }
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        COUNTS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }
}

static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(super) fn line(frames: f64) {
    let [issued, nanos] = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    if issued > 0.0 {
        tracing::info!(
            "immutable upload prefixes issued per frame: {issued:.1}, {:.2} ms to record and issue on the sender (VICTORY_SEND_PREFIX_THREAD)",
            nanos / 1e6
        );
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;
    use windows::Win32::Foundation::WAIT_OBJECT_0;

    const BYTES: usize = 4096;
    const ROUNDS: usize = 8;

    struct ReleaseGate(ID3D12Fence);

    impl Drop for ReleaseGate {
        fn drop(&mut self) {
            // SAFETY: release the test-only dependency even on unwind.
            let _ = unsafe { self.0.Signal(1) };
        }
    }

    fn recipe(work: &CardWork, buffer: &ID3D12Resource, fence: u64) -> Recipe {
        Recipe {
            targets: vec![Input {
                buffer: buffer.clone(),
                hashes: None,
                size: BYTES as u32,
                spans: 0..0,
            }],
            spans: Vec::new(),
            root: work.root.clone(),
            pso: work.pso.clone(),
            flags: work.differs.0.clone(),
            use_batches: false,
            fence,
        }
    }

    fn capture(
        host: &Host,
        source: &ID3D12Resource,
        back: &ID3D12Resource,
        slot: usize,
    ) -> Prelude {
        let pair = host.make_prelude().unwrap();
        // SAFETY: fresh list; all buffers stay live through the final fence,
        // the caller issues this observation in its own Execute after the prefix.
        unsafe {
            pair.0.Reset().unwrap();
            pair.1.Reset(&pair.0, None).unwrap();
            pair.1
                .CopyBufferRegion(back, (slot * BYTES) as u64, source, 0, BYTES as u64);
            pair.1.Close().unwrap();
        }
        pair
    }

    #[test]
    #[ignore = "native D3D12; intentionally asks the driver to reject an occupied allocator"]
    fn failed_recording_has_no_native_prefix_or_completion() {
        let host = host().expect("D3D12 host");
        let work = host.make_card_work().unwrap();
        let target = host.uav_buffer(BYTES as u64).unwrap();
        let (upload, _) = host.upload_buffer((BYTES + 8) as u64).unwrap();
        let pair = host.make_prelude().unwrap();
        let fence = unsafe { host.fence.GetCompletedValue() };
        let issued = COUNTS[0].load(Ordering::Acquire);
        // Intentionally violate the reset precondition with a recorder that
        // is still open. The native allocator must reject it before the
        // worker can queue even the first copy or tag a batch lease.
        unsafe {
            pair.0.Reset().unwrap();
            pair.1.Reset(&pair.0, None).unwrap();
        }
        let result = Packet {
            epoch: 1,
            pair: pair.clone(),
            recipe: recipe(&work, &target, fence + 1),
            send: send::Frozen::fixture(upload, BYTES),
        }
        .issue(host);
        assert!(result.is_err());
        assert_eq!(COUNTS[0].load(Ordering::Acquire), issued);
        unsafe {
            assert_eq!(host.fence.GetCompletedValue(), fence);
            host.device.GetDeviceRemovedReason().unwrap();
            pair.1.Close().unwrap();
        }
    }

    #[test]
    #[ignore = "native D3D12, fresh process with the send thread enabled"]
    fn fifo_prefixes_precede_title_and_direct_readers_while_gpu_is_blocked() {
        assert!(
            on(),
            "requires VICTORY_SEND_PREFIX_THREAD=1 and VICTORY_SEND_THREAD=1 with flights"
        );
        let host = host().expect("D3D12 host");
        let work = host.make_card_work().unwrap();
        let target = host.uav_buffer(BYTES as u64).unwrap();
        let back = host.read_back_buffer((2 * ROUNDS * BYTES) as u64).unwrap();
        assert!(
            host.messages.is_some(),
            "the native fixture requires D3D12 debug"
        );
        let desc = unsafe { host.adapter.as_ref().unwrap().GetDesc1().unwrap() };
        let end = desc
            .Description
            .iter()
            .position(|&v| v == 0)
            .unwrap_or(desc.Description.len());
        let adapter = String::from_utf16_lossy(&desc.Description[..end]);
        assert_eq!(
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
            crate::switch::on("VICTORY_D3D12_WARP")
        );
        let mut uploads = Vec::new();
        let mut lists = Vec::new();
        let mut expected = Vec::new();
        let mut last = 0;
        // SAFETY: only this fixture signals this fence. Retain GPU resources
        // outside the gate's scope so they still exist on every normal exit.
        let gate =
            ReleaseGate(unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() });
        unsafe { host.queue.Wait(&gate.0, 1).unwrap() };
        for round in 0..ROUNDS {
            let (upload, mapped) = host.upload_buffer((BYTES + 8) as u64).unwrap();
            let value = (round * 17 + 3) as u8;
            let word = 0xeecc_3300u32 + round as u32;
            let mut answer = vec![value; BYTES];
            answer[20..24].copy_from_slice(&word.to_le_bytes());
            expected.extend_from_slice(&answer);
            expected.extend_from_slice(&answer);
            // SAFETY: mapped upload has a complete bulk buffer followed by one
            // scatter pair; later iterations get different physical allocations.
            unsafe {
                std::ptr::write_bytes(mapped, value, BYTES);
                mapped
                    .add(BYTES)
                    .cast::<[u32; 2]>()
                    .write_unaligned([20, word]);
            }
            let mut next = host.submitted.lock().unwrap();
            *next += 1;
            last = *next;
            let sync = host.make_prelude().unwrap();
            let direct = capture(host, &target, &back, round * 2);
            let title = capture(host, &target, &back, round * 2 + 1);
            let mut order = QUEUE_ORDER.lock().unwrap();
            *order += 1;
            let epoch = *order;
            let packet = Packet {
                epoch,
                pair: sync.clone(),
                recipe: recipe(&work, &target, last),
                send: send::Frozen::fixture(upload.clone(), BYTES),
            };
            if round == 3 {
                // Deliberately use the synchronous fallback after other queued
                // prefixes, just as when a packet has to execute inline.
                send_thread::wait_idle();
                packet.issue(host).unwrap();
            } else {
                assert!(send_thread::hand_over_prefix(packet).is_ok());
            }
            send_thread::wait_prefix();
            // SAFETY: the worker published the native prefix while this
            // queue epoch was held. GPU completion is still impossible.
            unsafe {
                assert!(host.fence.GetCompletedValue() < last);
                host.queue
                    .ExecuteCommandLists(&[Some(direct.1.cast().unwrap())]);
            }
            drop(order);
            let tails = vec![Some(title.1.cast().unwrap())];
            assert!(
                send_thread::hand_over(send_thread::Job::new(tails, vec![], last, epoch)).is_ok()
            );
            drop(next);
            uploads.push(upload);
            lists.extend([sync, direct, title]);
        }
        send_thread::wait_idle();
        drop(gate);
        // SAFETY: tail signals cover both reads in every round. Capture the
        // result from each reuse of the same destination, not just its last use.
        unsafe {
            host.fence.SetEventOnCompletion(last, host.event).unwrap();
            assert_eq!(WaitForSingleObject(host.event, 30_000), WAIT_OBJECT_0);
            host.device.GetDeviceRemovedReason().unwrap();
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).unwrap();
            let bytes = std::slice::from_raw_parts(p.cast::<u8>(), expected.len());
            let mismatch = bytes.iter().zip(&expected).position(|(a, b)| a != b);
            back.Unmap(0, None);
            assert_eq!(mismatch, None, "CPU/GPU mismatch");
        }
        assert_eq!(
            host.log_messages(),
            None,
            "D3D12 validation of all queued prefixes"
        );
        println!(
            "PREFIX_FIFO_EQ adapter={adapter:?} rounds={ROUNDS} native_reads={} bytes={} inline_fallbacks=1",
            2 * ROUNDS,
            expected.len()
        );
    }
}
