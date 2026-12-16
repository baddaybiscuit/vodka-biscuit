//! `LARP_HEAP_DIRECT` (automatic; LarpCity #5707, after Nipeno's
//! `RicerBoy/DropItLikeItsHot#289` design): the fed heap's card buffer in
//! card memory the CPU maps (GPU_UPLOAD, `Shadow::fed_copy`), and an
//! announcement written into it in place where that is as safe as the
//! queued copy it replaces.
//!
//! The queued copy (`Feed::queue`) puts the bytes up on the copy queue just
//! ahead of the next submission, and every submission waits for the copy
//! queue (`Host::behind_copies`): much of the graphics queue's idle a frame
//! is that wait. Written in place, the bytes need no copy and no wait.
//!
//! The cut. A queued copy goes with the first host submission that takes
//! the feed's copies after it was queued (`heapfeed::send`, inside
//! `Host::submit`, under the submission lock). Since submit-ahead the
//! title's `ExecuteCommandLists` usually returns before that: its calls wait
//! in submit-ahead's line or on a queue held at a wait for a memory value,
//! and `Host::submit` runs later on the submit thread. So the moment that
//! decides which submission sees a queued copy is the host submission's cut,
//! not the title's call. Writes in place are numbered by the same moment:
//! [`cut_locked`] is called in every `Host::submit` right after its last
//! take of the feed's copies, under the feed's lock, and it waits for the
//! bytes of every write in place decided before it. A write in place decided
//! before submission `n`'s cut is seen by `n` whole, exactly as a copy queued
//! then would be.
//!
//! Per [`SPAN`]-byte stripe of the heap, two marks, each a host submission
//! number:
//! - `COPY`: the submission whose cut took the newest queued copy into the
//!   stripe, or [`PENDING`] while that copy waits for a cut. Its copy has run
//!   once that submission has finished (`crate::host::finished`). Until then
//!   a write in place could be overwritten by that older copy, so the stripe
//!   is queued.
//! - `DIRECT`: the first submission that can see the stripe's newest write
//!   in place: the one after the newest cut when the write was decided. While
//!   that submission is cut and not finished, a write in place could change
//!   bytes it reads, so the stripe is queued instead, as today: its copy goes
//!   with the next cut.
//!
//! Title submissions waiting in submit-ahead's line (or held at a memory
//! wait) are not counted as in flight, on purpose: none of them is cut yet,
//! so a write in place before their cut reaches each of them whole, and the
//! queued copy that would replace it would be taken by the very same cut and
//! reach the same submission.
//!
//! Needs GPU upload heaps: Windows 11 24H2 or later with a large BAR (on
//! older releases the runtime has none, and the heap is fed through the copy
//! queue whatever the switch says).
//!
//! Local adaptation: announcements travel the single-lock feed path while in
//! use (never the shard path), so every queue, mark and cut meets under the
//! feed's lock exactly as above. The write-combining drain after bytes land
//! uses an `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence); other
//! architectures keep the `SeqCst` fence.

use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release, Ordering::SeqCst};

/// Bytes of a stripe: the heap's title range is cut into stripes of this
/// size from address 0.
const SPAN: usize = 64 << 10;

/// Stripe size when `VODKA_HEAP_DIRECT_V2=1` is active (4 KiB): shrinks false
/// stripe contention for bump-allocated writes.
const V2_SPAN: usize = 4 << 10;
const V3_SPAN: usize = 256;
const COPY_FENCE: u64 = 1 << 63;
static COPIES_DONE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn v3_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| v3_requested(std::env::var("VODKA_HEAP_DIRECT_V3").ok().as_deref()))
}

fn v3_requested(value: Option<&str>) -> bool {
    value.is_some_and(parse_bool_env)
}

fn parse_bool_env(val: &str) -> bool {
    let v = val.trim();
    v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
}

/// Opt-in CPU-mapped card memory (`LARP_HEAP_DIRECT=1|on|true|auto`;
/// adapted from VGLALALA/vodka-rdna#79, @ddxsuperman). Defaults off because
/// the parallel `written_sharded` path measured higher mean/1%-low FPS and
/// lower P95/P99 latency on 6C/12T CPU-bound city runs. Read once.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::var("LARP_HEAP_DIRECT").ok().as_deref()))
}

fn requested(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("auto")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
    })
}

/// `VODKA_HEAP_DIRECT_V2=1` (opt-in, default off; composes with `LARP_HEAP_DIRECT=1`):
/// enables conflict-guarded `Feed::put_direct`, 4 KiB stripes, lock-free write-order
/// tickets, and late `heapfeed::cut` immediately before `send_groups`. Read once.
pub(crate) fn v2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    v3_enabled() || *ON.get_or_init(|| std::env::var("VODKA_HEAP_DIRECT_V2").is_ok_and(|v| parse_bool_env(&v)))
}

pub(crate) fn span_for_v2(v2: bool) -> usize {
    if v2 { V2_SPAN } else { SPAN }
}

fn span_for_modes(v2: bool, v3: bool) -> usize {
    if v3 { V3_SPAN } else { span_for_v2(v2) }
}

fn active_span() -> usize {
    span_for_modes(v2_enabled(), v3_enabled())
}

/// Whether the fed heap may be made in CPU-mapped card memory: requires
/// D3D12 GPU upload heap support (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    upload_heaps
}

/// A stripe's `COPY` mark while its newest queued copy waits for a cut.
const PENDING: u64 = u64::MAX;

/// Whether a write in place is safe for a stripe whose marks are `copy` and
/// `direct`, with submissions up to `cut` cut and up to `finished` done.
pub(crate) fn may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    let copy_landed = copy <= finished;
    let seen_in_flight = direct > finished && direct <= cut;
    copy_landed && !seen_in_flight
}

/// Why a range may not be written in place ([`Marks::check`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    InPlace,
    /// A queued copy into a stripe has not run (or not been cut).
    CopyPending,
    /// A submission in flight is the first to see a stripe's newest write in place.
    InFlight,
}

/// The copy and graphics dependencies of every stripe of the heap.
struct Marks {
    span_shift: u32,
    copy: Box<[AtomicU64]>,
    direct: Box<[AtomicU64]>,
    // The graphics submission retained when a V3 copy mark becomes a copy fence.
    copy_graphics: Box<[AtomicU64]>,
}

impl Marks {
    #[inline]
    fn stripes_of(&self, from: usize, to: usize) -> std::ops::RangeInclusive<usize> {
        (from >> self.span_shift)..=((to - 1) >> self.span_shift)
    }

    /// For a heap of `heap_len` bytes with explicit power-of-two `span` bytes
    /// per stripe, whose first fill is queued: every stripe waits for its cut.
    fn with_span(heap_len: usize, span: usize) -> Marks {
        debug_assert!(span.is_power_of_two());
        let stripes = heap_len.div_ceil(span);
        Marks {
            span_shift: span.trailing_zeros(),
            copy: (0..stripes).map(|_| AtomicU64::new(PENDING)).collect(),
            direct: (0..stripes).map(|_| AtomicU64::new(0)).collect(),
            copy_graphics: if span == V3_SPAN {
                (0..stripes).map(|_| AtomicU64::new(0)).collect()
            } else {
                Box::new([])
            },
        }
    }

    /// For a heap of `heap_len` bytes whose first fill is queued: every
    /// stripe waits for its cut.
    fn new(heap_len: usize) -> Marks {
        Self::with_span(heap_len, active_span())
    }

    /// Heap offsets `[from, to)` (`from < to`) against submissions cut up to
    /// `cut` and finished up to `finished`.
    #[cfg(test)]
    fn check(&self, from: usize, to: usize, finished: u64, cut: u64) -> Verdict {
        self.check_with_copies(from, to, finished, cut, |_| 0)
    }

    fn check_with_copies(
        &self, from: usize, to: usize, finished: u64, cut: u64, mut copies_done: impl FnMut(u64) -> u64,
    ) -> Verdict {
        let mut verdict = Verdict::InPlace;
        for s in self.stripes_of(from, to) {
            let (Some(c), Some(d)) = (self.copy.get(s), self.direct.get(s)) else { return Verdict::CopyPending };
            let (c, d) = (c.load(Relaxed), d.load(Relaxed));
            let landed = if c == PENDING {
                false
            } else if c & COPY_FENCE != 0 {
                c & !COPY_FENCE <= copies_done(c & !COPY_FENCE)
            } else {
                c <= finished
            };
            if !landed {
                return Verdict::CopyPending;
            }
            if (c & COPY_FENCE != 0 && self.copy_graphics[s].load(Relaxed) > finished)
                || !may_write(0, d, finished, cut)
            {
                verdict = Verdict::InFlight;
            }
        }
        verdict
    }

    /// `[from, to)` written in place with submissions up to `cut` cut: the
    /// next one is the first to see it.
    fn wrote(&self, from: usize, to: usize, cut: u64) {
        for s in self.stripes_of(from, to) {
            if let Some(d) = self.direct.get(s) {
                d.fetch_max(cut + 1, Relaxed);
            }
        }
    }

    /// `[from, to)` queued for a copy: pending until a cut takes it.
    fn queued(&self, from: usize, to: usize) {
        for s in self.stripes_of(from, to) {
            if let Some(c) = self.copy.get(s) {
                c.store(PENDING, Relaxed);
            }
        }
    }

    /// Submission `number`'s cut took the queued copies into `[at, at + len)`
    /// of `ranges`: every copy queued so far (a take empties the feed's list, all
    /// under its lock), so each stripe's newest copy is among them.
    fn sent(&self, ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
        for (at, len) in ranges.filter(|&(_, len)| len > 0) {
            for s in self.stripes_of(at as usize, (at + len) as usize) {
                if let Some(c) = self.copy.get(s) {
                    if let Some(graphics) = self.copy_graphics.get(s) {
                        graphics.store(number, Relaxed);
                    }
                    c.store(number, Relaxed);
                }
            }
        }
    }
}

static MARKS: OnceLock<Marks> = OnceLock::new();

/// The newest host submission past its cut ([`cut_locked`]). Set under the
/// feed's lock.
static CUT: AtomicU64 = AtomicU64::new(0);

/// The newest host submission whose lists were handed to the card
/// ([`executed`], fired from `Host::submit` right after `send_groups` /
/// `send_lists`, on every path past the cut via a guard). P0 (#5707): a
/// write in place decided while `CUT > EXECUTED` would be stamped
/// `CUT + 1` ("first seen by N+1") yet land in card memory ahead of
/// submission N's GPU reads, tearing across them; while the window is open
/// every write falls back to its queued copy instead.
static EXECUTED: AtomicU64 = AtomicU64::new(0);

/// Serializes the card-buffer memcpys of writes decided in place, in
/// announcement order. P1 (#5707): concurrent `written` calls otherwise race
/// each other's write-combining stores over overlapping ranges. Taken while
/// the feed's lock is still held (so memcpy order matches decision order)
/// and released after the bytes land and drain; never the reverse order
/// (the feed's lock is never acquired while this is held).
static WRITE_ORDER: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Lock-free FIFO ticket queue for `VODKA_HEAP_DIRECT_V2=1`: tickets are
/// reserved with a single atomic increment under `FEED` (never blocking while
/// holding `FEED`) and waited on outside `FEED`.
///
/// Fast path (uncontended or brief contention): atomic load + short spin/yield,
/// zero syscalls. Slow path (e.g. ticket holder preempted): blocks on a
/// `Condvar` and is woken immediately by `release()` instead of polling with
/// `thread::sleep(1ms)` (which caused 100-450ms serial sleep convoys on Windows).
pub(crate) struct WriteTicketQueue {
    next: AtomicU64,
    serving: AtomicU64,
    waiters: AtomicU32,
    slow_mu: Mutex<()>,
    slow_cv: Condvar,
}

impl WriteTicketQueue {
    pub(crate) const fn new() -> Self {
        Self {
            next: AtomicU64::new(0),
            serving: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            slow_mu: Mutex::new(()),
            slow_cv: Condvar::new(),
        }
    }

    #[inline]
    pub(crate) fn take(&self) -> u64 {
        self.next.fetch_add(1, Relaxed)
    }

    pub(crate) fn wait(&self, ticket: u64) {
        if self.serving.load(Acquire) == ticket {
            return;
        }
        for _ in 0..2_000 {
            if self.serving.load(Acquire) == ticket {
                return;
            }
            std::hint::spin_loop();
        }
        for _ in 0..16 {
            if self.serving.load(Acquire) == ticket {
                return;
            }
            std::thread::yield_now();
        }
        let mut guard = self.slow_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, SeqCst);
        while self.serving.load(Acquire) != ticket {
            guard = self.slow_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.waiters.fetch_sub(1, Relaxed);
    }

    #[inline]
    pub(crate) fn release(&self, ticket: u64) {
        self.serving.store(ticket + 1, Release);
        std::sync::atomic::fence(SeqCst);
        if self.waiters.load(Relaxed) != 0 {
            let _guard = self.slow_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.slow_cv.notify_all();
        }
    }
}

static WRITE_TICKETS: WriteTicketQueue = WriteTicketQueue::new();

pub(super) enum WriteOrder {
    Mutex(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>),
    Ticket(u64),
}

pub(super) struct WriteOrderActive(Option<WriteOrder>);

impl WriteOrder {
    pub(super) fn wait(self) -> WriteOrderActive {
        if let WriteOrder::Ticket(ticket) = self {
            WRITE_TICKETS.wait(ticket);
        }
        WriteOrderActive(Some(self))
    }
}

impl Drop for WriteOrderActive {
    fn drop(&mut self) {
        if let Some(WriteOrder::Ticket(ticket)) = self.0.take() {
            WRITE_TICKETS.release(ticket);
        }
    }
}

/// Raised at each cut, under the feed's lock; writes in place decided under
/// it are counted in [`WRITING`] by its parity until their bytes are written.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static WRITING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Writes in place and bytes; announcements queued instead because of a
/// mark (copy pending, submission in flight) and bytes; since the last line.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether writes in place are in use (the heap is in card memory the CPU
/// maps and was filled): one load.
pub(super) fn in_use() -> bool {
    MARKS.get().is_some()
}

/// The heap's `heap_len` bytes went up whole by a queued copy (the first
/// fill): every stripe waits for its cut.
pub(super) fn start(heap_len: usize) {
    let _ = MARKS.set(Marks::new(heap_len));
}

/// Whether a cut submission has not been handed to the card yet (P0,
/// #5707): writes in place must fall back to their queued copies meanwhile.
pub(super) fn post_cut() -> bool {
    CUT.load(Acquire) != EXECUTED.load(Acquire)
}

/// Heap offsets `[from, to)` (`from < to`): whether they may be written in
/// place now. Under the feed's lock. Counted.
pub(super) fn may(from: usize, to: usize) -> bool {
    let Some(m) = MARKS.get() else { return false };
    // P0: decided after a cut but before its execute, a write stamped
    // `CUT + 1` would land ahead of that submission's GPU reads.
    if post_cut() {
        COUNTS[4].fetch_add(1, Relaxed);
        COUNTS[5].fetch_add((to - from) as u64, Relaxed);
        return false;
    }
    let mut done = None;
    let cached = COPIES_DONE.load(Relaxed);
    let verdict = m.check_with_copies(from, to, crate::host::finished(), CUT.load(Relaxed), |fence| {
        if fence <= cached {
            return cached;
        }
        *done.get_or_insert_with(|| {
            let value = cached.max(crate::host::copies_completed());
            COPIES_DONE.fetch_max(value, Relaxed);
            value
        })
    });
    let bytes = (to - from) as u64;
    match verdict {
        Verdict::InPlace => {}
        Verdict::CopyPending => {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(bytes, Relaxed);
        }
        Verdict::InFlight => {
            COUNTS[4].fetch_add(1, Relaxed);
            COUNTS[5].fetch_add(bytes, Relaxed);
        }
    }
    verdict == Verdict::InPlace
}

/// Heap offsets `[from, to)` are to be written in place: marked, under the
/// feed's lock.
pub(super) fn wrote(from: usize, to: usize) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add((to - from) as u64, Relaxed);
    if let Some(m) = MARKS.get() {
        m.wrote(from, to, CUT.load(Relaxed));
    }
}

/// Heap offsets `[from, to)` were queued for a copy. Under the feed's lock.
pub(super) fn queued(from: usize, to: usize) {
    if let Some(m) = MARKS.get() {
        m.queued(from, to);
    }
}

/// Submission `number`'s take of the queued copies (heap-relative offsets).
/// The graphics submission can still read these sectors after the copy lands.
/// Convert only marks still owned by this drain. A producer may already
/// have queued a newer write while the copy list was being recorded.
pub(super) fn sent_copy_fence(ranges: impl Iterator<Item = (u64, u64)>, number: u64, fence: u64) {
    if let Some(marks) = MARKS.get() {
        marks.use_copy_fence(ranges, number, fence);
    }
}

impl Marks {
    fn use_copy_fence(&self, ranges: impl Iterator<Item = (u64, u64)>, number: u64, fence: u64) {
        debug_assert!(fence < COPY_FENCE - 1);
        for (at, len) in ranges.filter(|&(_, len)| len != 0) {
            for sector in self.stripes_of(at as usize, (at + len) as usize) {
                if let Some(mark) = self.copy.get(sector) {
                    let _ = mark.compare_exchange(number, COPY_FENCE | fence, Relaxed, Relaxed);
                }
            }
        }
    }
}

pub(super) fn sent(ranges: impl Iterator<Item = (u64, u64)>, number: u64) {
    if let Some(m) = MARKS.get() {
        m.sent(ranges, number);
    }
}

/// `n` writes in place decided under the feed's lock (held): counted until
/// their bytes are written ([`written`]); the epoch to give it.
pub(super) fn writing(n: usize) -> u64 {
    let epoch = EPOCH.load(Relaxed);
    WRITING[(epoch & 1) as usize].fetch_add(n as u64, Release);
    epoch
}

static EPOCH_WAITERS: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
static EPOCH_MU: [Mutex<()>; 2] = [Mutex::new(()), Mutex::new(())];
static EPOCH_CV: [Condvar; 2] = [Condvar::new(), Condvar::new()];

/// The `n` writes of `epoch` ([`writing`]) have their bytes in the card
/// buffer. The fence drains the processor's write-combining buffers first:
/// an `SFENCE` on x86-64 (cheaper than a full `SeqCst` fence, and enough:
/// only the CPU's WC stores must land before the GPU is told), a `SeqCst`
/// fence elsewhere.
pub(super) fn written(epoch: u64, n: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` only orders the CPU's own stores; no memory is
    // touched.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    let slot = (epoch & 1) as usize;
    let prev = WRITING[slot].fetch_sub(n as u64, Release);
    if prev == n as u64 {
        std::sync::atomic::fence(SeqCst);
        if EPOCH_WAITERS[slot].load(Relaxed) != 0 {
            let _guard = EPOCH_MU[slot].lock().unwrap_or_else(|e| e.into_inner());
            EPOCH_CV[slot].notify_all();
        }
    }
}

/// Submission `number` is past its last take of the feed's copies, under the
/// feed's lock (held when the heap is written in place; with buffer objects'
/// writes in place alone, not needed: theirs are decided under their own
/// lock and written inside the close's call): from here on a write in place
/// is first seen by the next one. The epoch whose writes the cut waits for
/// ([`wait_written`]).
pub(super) fn cut_locked(number: u64) -> u64 {
    CUT.fetch_max(number, Relaxed);
    EPOCH.fetch_add(1, Relaxed)
}

/// The newest host submission past its cut ([`cut_locked`]).
pub(super) fn cut_now() -> u64 {
    CUT.load(Relaxed)
}

/// Submission `number`'s lists were handed to the card: from here on a write
/// decided in place is first seen by a later submission, so the post-cut
/// window closes. Fired on every path past the cut (a guard in
/// `Host::submit`); `fetch_max` so a stale fire can never move it back.
pub(super) fn executed(number: u64) {
    EXECUTED.fetch_max(number, Relaxed);
}

/// The cut's second epoch bump, for object-direct closes: call while holding
/// `OWNED_SENDS` (`crate::shadow`), after [`cut_locked`]. Closes enter their
/// write epoch under that same lock, so one is either counted in an epoch
/// the cut waits for or enters the next one (decided after the cut, hence
/// covered by the [`post_cut`] gate). Returns the waited epoch.
pub(super) fn bump_epoch_locked() -> u64 {
    EPOCH.fetch_add(1, Relaxed)
}

/// The card-buffer memcpy order of writes decided in place (P1, #5707):
/// take while the feed's lock is still held, hold across the bytes landing
/// and draining. Never acquire the feed's lock while this is held.
pub(super) fn write_order() -> WriteOrder {
    if v2_enabled() {
        WriteOrder::Ticket(WRITE_TICKETS.take())
    } else {
        WriteOrder::Mutex(WRITE_ORDER.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

/// Waits until the writes in place of `epoch` (decided before its cut) have
/// their bytes in the card buffer: a short spin and yield fast path with zero
/// syscalls when uncontended, then a `Condvar` wait woken immediately by the
/// last writer on epoch completion. The feed's lock is not held.
pub(super) fn wait_written(epoch: u64) {
    let slot = (epoch & 1) as usize;
    let writing = &WRITING[slot];
    if writing.load(Acquire) == 0 {
        return;
    }
    for _ in 0..2_000 {
        if writing.load(Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    for _ in 0..16 {
        if writing.load(Acquire) == 0 {
            return;
        }
        std::thread::yield_now();
    }
    let mut guard = EPOCH_MU[slot].lock().unwrap_or_else(|e| e.into_inner());
    EPOCH_WAITERS[slot].fetch_add(1, SeqCst);
    while writing.load(Acquire) != 0 {
        guard = EPOCH_CV[slot].wait(guard).unwrap_or_else(|e| e.into_inner());
    }
    EPOCH_WAITERS[slot].fetch_sub(1, Relaxed);
}

/// The meter's line (`heapfeed::line`), when in use.
pub(super) fn line(frames: f64) {
    let c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    if MARKS.get().is_none() {
        return;
    }
    let all = c[0] + c[2] + c[4];
    tracing::info!(
        "the fed graphics heap written in place (LARP_HEAP_DIRECT) per frame: {:.0} ranges ({:.2} MB); \
         queued instead, a copy into the stripe still pending {:.1} ({:.3} MB), \
         the stripe seen by a submission in flight {:.1} ({:.3} MB); {:.2} % in place",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
    );
}

#[cfg(test)]
mod tests {
    use super::{Marks, PENDING, SPAN, Verdict, mapped_heap_allowed, may_write};

    #[test]
    fn v3_is_opt_in_and_uses_independent_copy_and_graphics_fences() {
        assert!(!super::v3_requested(None));
        assert!(!super::v3_requested(Some("0")));
        assert!(super::v3_requested(Some("1")));
        assert!(super::v3_requested(Some(" true ")));

        assert_eq!(super::span_for_modes(true, false), 4096);
        let span = super::span_for_modes(true, true);
        assert_eq!(span, 256);
        let marks = Marks::with_span(4096, span);
        marks.sent([(0, 4096)].into_iter(), 0);
        marks.wrote(256, 512, 10);
        marks.queued(0, 256);
        marks.sent([(0, 256)].into_iter(), 11);
        marks.use_copy_fence([(0, 256)].into_iter(), 11, 5);
        assert_eq!(marks.check_with_copies(0, 256, 10, 11, |_| 4), Verdict::CopyPending);
        assert_eq!(marks.check_with_copies(0, 256, 10, 11, |_| 5), Verdict::InFlight);
        assert_eq!(marks.check_with_copies(0, 256, 11, 11, |_| 5), Verdict::InPlace);
        assert_eq!(marks.check_with_copies(256, 512, 10, 11, |_| 5), Verdict::InFlight);
        assert_eq!(marks.check_with_copies(512, 768, 10, 11, |_| 5), Verdict::InPlace);

        marks.queued(0, 256);
        marks.use_copy_fence([(0, 256)].into_iter(), 11, 5);
        assert_eq!(marks.check_with_copies(0, 256, 11, 11, |_| 5), Verdict::CopyPending);
    }

    #[test]
    fn extending_a_staged_copy_marks_the_next_stripe_until_completion() {
        let marks = Marks::new(2 * SPAN);
        marks.sent([(0, (2 * SPAN) as u64)].into_iter(), 0);
        let at = SPAN - 6;
        let mut len = 5u64;
        marks.queued(at, at + len as usize);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::InPlace);
        let offset = super::super::extend_staged(at as u64, &mut len, 16, (SPAN - 2) as u64, 3, |a, b| marks.queued(a, b));
        assert_eq!((offset, len), (Some(4), 7));
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::CopyPending);
        marks.sent([(at as u64, len)].into_iter(), 5);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 5), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN, SPAN + 1, 5, 5), Verdict::InPlace);
    }

    #[test]
    fn a_pending_copy_keeps_the_stripe_queued() {
        // Copy cut by submission 10; 9 finished: not yet run.
        assert!(!may_write(10, 0, 9, 9));
        assert!(!may_write(10, 0, 9, 12));
        // 10 finished: the copy has run.
        assert!(may_write(10, 0, 10, 12));
        // Not cut yet: never landed, whatever has finished.
        assert!(!may_write(PENDING, 0, u64::MAX - 1, u64::MAX - 1));
    }

    #[test]
    fn a_submission_in_flight_that_sees_the_stripe_keeps_it_queued() {
        // Written in place for submission 7, which is cut (7) and not finished (6).
        assert!(!may_write(0, 7, 6, 7));
        // Not yet cut (waiting in submit-ahead's line, say): more writes for it are fine.
        assert!(may_write(0, 7, 6, 6));
        // Finished: fine.
        assert!(may_write(0, 7, 7, 9));
    }

    #[test]
    fn untouched_stripes_are_written_in_place() {
        assert!(may_write(0, 0, 0, 0));
        assert!(may_write(3, 2, 5, 8));
    }

    #[test]
    fn a_copy_not_cut_yet_holds_past_finished_submissions() {
        let m = Marks::new(4 * SPAN);
        m.sent([(0, 4 * SPAN as u64)].into_iter(), 10);
        m.queued(SPAN + 5, SPAN + 9);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 11), Verdict::CopyPending);
        assert_eq!(m.check(0, 16, 11, 11), Verdict::InPlace);
        m.sent([((SPAN + 5) as u64, 4)].into_iter(), 12);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 12), Verdict::CopyPending);
        assert_eq!(m.check(SPAN, SPAN + 16, 12, 12), Verdict::InPlace);
        // A range over two stripes is held by either.
        assert_eq!(m.check(SPAN - 4, SPAN + 4, 11, 12), Verdict::CopyPending);
    }

    #[test]
    fn the_first_fill_holds_every_stripe_until_it_has_run() {
        let m = Marks::new(3 * SPAN + 1);
        assert_eq!(m.check(0, 1, 50, 50), Verdict::CopyPending);
        assert_eq!(m.check(3 * SPAN, 3 * SPAN + 1, 50, 50), Verdict::CopyPending);
        m.sent([(0, (3 * SPAN + 1) as u64)].into_iter(), 51);
        assert_eq!(m.check(0, 3 * SPAN + 1, 50, 51), Verdict::CopyPending);
        assert_eq!(m.check(0, 3 * SPAN + 1, 51, 51), Verdict::InPlace);
        // Past the heap: not in place.
        assert_eq!(m.check(4 * SPAN, 4 * SPAN + 1, 51, 51), Verdict::CopyPending);
    }

    #[test]
    fn a_write_in_place_holds_its_stripe_while_its_first_viewer_runs() {
        let m = Marks::new(2 * SPAN);
        m.sent([(0, 2 * SPAN as u64)].into_iter(), 1);
        // Written with submissions cut up to 7: 8 sees it first.
        m.wrote(10, 20, 7);
        // 8 not cut (its call waits in submit-ahead's line): still in place.
        assert_eq!(m.check(0, 30, 7, 7), Verdict::InPlace);
        // 8 cut and running: queued.
        assert_eq!(m.check(0, 30, 7, 8), Verdict::InFlight);
        // The other stripe is free.
        assert_eq!(m.check(SPAN, SPAN + 30, 7, 8), Verdict::InPlace);
        // 8 finished.
        assert_eq!(m.check(0, 30, 8, 9), Verdict::InPlace);
        // A copy queued meanwhile wins over the in-flight reason.
        m.wrote(10, 20, 9);
        m.queued(0, 4);
        assert_eq!(m.check(0, 30, 9, 10), Verdict::CopyPending);
    }

    #[test]
    fn the_first_viewer_is_the_queued_copys_submission_under_submit_ahead() {
        let m = Marks::new(SPAN);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let (mut cut, mut calls) = (0u64, 0u64);
        let mut line: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
        let mut waiting: Vec<(u64, Option<u64>)> = Vec::new();
        let mut seen_by_waiting_call = 0;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match x % 7 {
                0 | 1 => {
                    calls += 1;
                    line.push_back(calls);
                }
                2..=4 if !line.is_empty() || x.is_multiple_of(5) => {
                    let call = line.pop_front();
                    cut += 1;
                    for (marked, oldest) in waiting.drain(..) {
                        assert_eq!(marked, cut, "the queued copy would go with cut {cut}");
                        if oldest.is_some() {
                            assert_eq!(call, oldest, "a call made before the write gets its bytes");
                            seen_by_waiting_call += 1;
                        }
                    }
                }
                _ => {
                    m.wrote(0, 8, cut);
                    waiting.push((m.direct[0].load(std::sync::atomic::Ordering::Relaxed), line.front().copied()));
                }
            }
        }
        assert!(seen_by_waiting_call > 0);
    }

    #[test]
    fn direct_is_opt_in_by_default() {
        assert!(!super::requested(None));
        for value in ["auto", "1", "on", " TRUE "] {
            assert!(super::requested(Some(value)), "{value}");
        }
        for value in ["0", "off", " false ", "OFF", "unknown"] {
            assert!(!super::requested(Some(value)), "{value}");
        }
    }

    #[test]
    fn no_upload_heaps_falls_back_to_the_copy_queue() {
        assert!(!mapped_heap_allowed(false));
        assert!(mapped_heap_allowed(true));
    }

    #[test]
    fn post_cut_window_and_epoch_wait() {
        use std::sync::atomic::Ordering::Relaxed;
        // P0: CUT past EXECUTED reads as post-cut until the execute fires.
        // (Kept in one test so no other test can interleave on the globals.)
        let cut = super::CUT.load(Relaxed).max(super::EXECUTED.load(Relaxed)) + 1;
        super::cut_locked(cut);
        assert!(super::post_cut(), "a cut without an execute must read as post-cut");
        super::executed(cut);
        assert!(!super::post_cut(), "the execute must close the window");
        // P2: the shared epoch carries an in-flight write past a cut: the
        // cut's waited epoch is the entered one, and its wait blocks until
        // the bytes land. (This is the exact pattern `objdirect::written`
        // and `heapfeed::cut` use.)
        let epoch = super::writing(1);
        let waited = super::cut_locked(super::CUT.load(Relaxed) + 1);
        assert_eq!(waited, epoch);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| super::wait_written(waited));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!waiter.is_finished(), "the cut must wait for the entered write's bytes");
            super::written(epoch, 1);
            waiter.join().unwrap();
        });
        // Leave no trace: close the second cut's window again.
        super::executed(super::CUT.load(Relaxed));
        assert!(!super::post_cut());
    }

    #[test]
    fn v2_env_parsing_and_span_selection() {
        assert!(super::parse_bool_env("1"));
        assert!(super::parse_bool_env(" 1 "));
        assert!(super::parse_bool_env("true"));
        assert!(super::parse_bool_env("TRUE"));
        assert!(super::parse_bool_env("on"));
        assert!(super::parse_bool_env("ON"));
        assert!(!super::parse_bool_env("0"));
        assert!(!super::parse_bool_env("false"));
        assert!(!super::parse_bool_env("off"));
        assert!(!super::parse_bool_env(""));
        assert_eq!(super::span_for_v2(false), 64 << 10);
        assert_eq!(super::span_for_v2(true), 4 << 10);
    }

    #[test]
    fn v2_four_kib_stripes_eliminate_false_contention() {
        let legacy = Marks::with_span(SPAN, SPAN);
        let v2 = Marks::with_span(SPAN, super::V2_SPAN);
        legacy.sent([(0, SPAN as u64)].into_iter(), 1);
        v2.sent([(0, SPAN as u64)].into_iter(), 1);
        // Write at offset 0..256 under cut 7 (seen by submission 8).
        legacy.wrote(0, 256, 7);
        v2.wrote(0, 256, 7);
        // While submission 8 is in flight (finished=7, cut=8), a bump-allocated
        // write at 4 KiB..4 KiB+256 false-shares the 64 KiB stripe in legacy
        // mode, but is completely independent in 4 KiB v2 mode.
        assert_eq!(legacy.check(4096, 4096 + 256, 7, 8), Verdict::InFlight);
        assert_eq!(v2.check(4096, 4096 + 256, 7, 8), Verdict::InPlace);
        // Same 4 KiB stripe still properly reports InFlight.
        assert_eq!(v2.check(512, 768, 7, 8), Verdict::InFlight);
        // Queuing a copy at 0..256 poisons only stripe 0 in v2, not stripe 1.
        v2.queued(0, 256);
        assert_eq!(v2.check(0, 256, 8, 8), Verdict::CopyPending);
        assert_eq!(v2.check(4096, 4096 + 256, 8, 8), Verdict::InPlace);
    }

    #[test]
    fn write_ticket_queue_preserves_strict_fifo_order() {
        use std::sync::{Arc, Mutex};
        let queue = Arc::new(super::WriteTicketQueue::new());
        let order = Arc::new(Mutex::new(Vec::<u64>::new()));
        // Reserve 4 tickets up front (simulating non-blocking acquisition under FEED lock).
        let t0 = queue.take();
        let t1 = queue.take();
        let t2 = queue.take();
        let t3 = queue.take();
        assert_eq!((t0, t1, t2, t3), (0, 1, 2, 3));
        std::thread::scope(|s| {
            // Spawn threads in reverse ticket order so later tickets arrive at `wait` first.
            for t in [t3, t2, t1, t0] {
                let q = Arc::clone(&queue);
                let out = Arc::clone(&order);
                s.spawn(move || {
                    if t == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(15));
                    }
                    q.wait(t);
                    out.lock().unwrap().push(t);
                    q.release(t);
                });
            }
        });
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn write_ticket_queue_wakes_convoy_without_serial_sleep_stall() {
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        const N: usize = 16;
        let queue = Arc::new(super::WriteTicketQueue::new());
        let order = Arc::new(Mutex::new(Vec::<u64>::with_capacity(N)));
        let tickets: Vec<u64> = (0..N).map(|_| queue.take()).collect();
        let released_t0 = Arc::new(Mutex::new(None::<Instant>));

        std::thread::scope(|s| {
            // Spawn waiters in reverse order so tickets 1..N all park on the
            // slow path while ticket 0 is held for 20ms.
            for &t in tickets.iter().rev() {
                let q = Arc::clone(&queue);
                let out = Arc::clone(&order);
                let rel = Arc::clone(&released_t0);
                s.spawn(move || {
                    if t == 0 {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    q.wait(t);
                    out.lock().unwrap().push(t);
                    if t == 0 {
                        *rel.lock().unwrap() = Some(Instant::now());
                    }
                    q.release(t);
                });
            }
        });

        let drain_time = released_t0.lock().unwrap().expect("ticket 0 ran").elapsed();
        assert_eq!(*order.lock().unwrap(), tickets);
        // With Condvar wakeup, 15 parked waiters drain in a few milliseconds
        // rather than 15 * 1..15.6ms serial sleeps.
        assert!(
            drain_time < Duration::from_millis(80),
            "convoy drain took {drain_time:?}, expected immediate wakeup"
        );
    }

    #[test]
    fn wait_written_wakes_immediately_on_last_writer() {
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        let epoch = super::writing(2);
        let released = Arc::new(Mutex::new(None::<Instant>));
        let rel = Arc::clone(&released);

        std::thread::scope(|s| {
            s.spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                super::written(epoch, 1);
                std::thread::sleep(Duration::from_millis(10));
                *rel.lock().unwrap() = Some(Instant::now());
                super::written(epoch, 1);
            });
            super::wait_written(epoch);
        });

        let wake_latency = released.lock().unwrap().expect("last writer ran").elapsed();
        assert!(
            wake_latency < Duration::from_millis(50),
            "wait_written took {wake_latency:?} after last writer, expected immediate condvar wakeup"
        );
    }
}
