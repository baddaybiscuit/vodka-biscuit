//! Opt-in `LARP_SUBMIT_AHEAD=1`: offloads the title's queue submissions and
//! subsequent queue `Signal`/`Wait` calls onto a dedicated layer thread
//! (`larp-submit-ahead`), preserving strict call order while letting the
//! title's `ExecuteCommandLists` return as soon as host-side command lists are
//! detached.
//!
//! Ported from LarpCity PR #5706 (`LARP_SUBMIT_AHEAD`, GPL-3.0-or-later) and
//! adapted to VODKA's queue (`VecDeque<Held>`, `WAITING_LEN` mirror,
//! `Releaser::Queue` pass accounting).
//!
//! What runs where:
//! - On the title's thread, at `ExecuteCommandLists`: what touches the title's
//!   lists (`crate::list::detach`, `detach_parts` from the first list cut at a
//!   memory-value wait, and frame-generation's note of an upscaler dispatch).
//!   The title may reset its lists immediately once the call returns: the
//!   detached host sides (`crate::list::Detached`: its `HostList`, upload
//!   memory and draw state) are owned by the queued call, exactly as with a
//!   submission a waiting queue holds (`Held::Run`, "the title may reset the
//!   list meanwhile").
//! - On `larp-submit-ahead`, in the order of the title's calls across all
//!   queues: submission preparation and host `ExecuteCommandLists`
//!   (`crate::queue::Ahead::run`), plus any queue `Signal` or `Wait` made while
//!   queued calls are still pending.
//!
//! Drain points ([`drain`]) where the title thread waits until every call
//! queued so far has executed: `PresentX`, final queue `Release`, blocking
//! `SetEventOnCompletion` with no event handle, and a null-queue
//! `ExecuteCommandLists`. (Upstream also drains on queue `Suspend`; this tree
//! has no queue suspend method, so there is no such drain point here.)
//! Fences still signal when their flights land after the worker submits them,
//! so title fence waits remain ordered.
//!
//! Lease lifetimes are thread-independent: [`keep_small`](crate::host)'s
//! `(lease, list)` holds and `Deferred::copies_held` travel with the
//! detached lists and are kept until the flight the worker's `execute_late`
//! starts lands, whichever thread started it. `cardzones::frame()` runs on
//! the title's present after the present drain, so no detached list can race
//! it.
//!
//! Disabled automatically when `LARP_GPU_TIMING` is enabled (no late flights).
//! Logs a periodic summary line alongside the frame line ([`line`]).

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Maximum queued calls before the title thread waits for room (counted).
const MOST_QUEUED: usize = 64;

/// Default lag cap (2 ms) on how late a queued call may start before the title thread waits.
const DEFAULT_MAX_LAG_US: u64 = 2_000;

/// Configured `LARP_SUBMIT_AHEAD` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    On,
    Auto,
}

/// Parses `LARP_SUBMIT_AHEAD` (`1`/`on`/`true` => `On`, `auto` => `Auto`, else `Off`).
fn parse_mode(v: &str) -> Mode {
    let v = v.trim();
    if v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") {
        Mode::On
    } else if v.eq_ignore_ascii_case("auto") {
        Mode::Auto
    } else {
        Mode::Off
    }
}

/// Parses lag cap in microseconds from `VODKA_SUBMIT_AHEAD_MAX_LAG_MS` (preferred)
/// or `VODKA_SUBMIT_AHEAD_MAX_LAG_US`, defaulting to [`DEFAULT_MAX_LAG_US`] (2 ms).
fn parse_max_lag_us(ms_env: Option<&str>, us_env: Option<&str>) -> u64 {
    if let Some(ms) = ms_env.and_then(|v| v.trim().parse::<u64>().ok()) {
        return ms.saturating_mul(1_000);
    }
    if let Some(us) = us_env.and_then(|v| v.trim().parse::<u64>().ok()) {
        return us;
    }
    DEFAULT_MAX_LAG_US
}

/// Effective lag cap in microseconds (0 disables the lag cap).
fn max_lag_us() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let ms = std::env::var("VODKA_SUBMIT_AHEAD_MAX_LAG_MS").ok();
        let us = std::env::var("VODKA_SUBMIT_AHEAD_MAX_LAG_US").ok();
        parse_max_lag_us(ms.as_deref(), us.as_deref())
    })
}

/// Configured mode after checking `LARP_SUBMIT_AHEAD` and `host::late()`.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let parsed = std::env::var("LARP_SUBMIT_AHEAD")
            .ok()
            .map_or(Mode::Off, |v| parse_mode(&v));
        if parsed == Mode::Off {
            return Mode::Off;
        }
        if !crate::host::late() {
            tracing::warn!("submit ahead (LARP_SUBMIT_AHEAD): requires late submission, and LARP_GPU_TIMING is set; off");
            return Mode::Off;
        }
        let cap_us = max_lag_us();
        match parsed {
            Mode::On => {
                tracing::info!(
                    max_lag_us = cap_us,
                    "submit ahead (LARP_SUBMIT_AHEAD=1): title queue calls run in order on larp-submit-ahead; \
                     ExecuteCommandLists returns once host lists are detached"
                );
            }
            Mode::Auto => {
                tracing::info!(
                    max_lag_us = cap_us,
                    "submit ahead (LARP_SUBMIT_AHEAD=auto): frame-adaptive submit-ahead switched at Present"
                );
            }
            Mode::Off => unreachable!(),
        }
        parsed
    })
}

/// Parses `VODKA_SUBMIT_PIPE` (`1`/`on`/`true`, case-insensitive, trimmed; anything else is off).
fn parse_pipe(v: Option<&str>) -> bool {
    v.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

/// `VODKA_SUBMIT_PIPE=1` (default off): every title submission is detached on the title
/// thread (a safe prefix at a time, in call order, while the later lists keep translating)
/// and prepared/sent on `larp-submit-ahead`. Unlike `LARP_SUBMIT_AHEAD` it keeps thin
/// streaming; the title thread still waits for translation of each piece, so lists are
/// never detached before they are translated. Needs late submission; has no effect when
/// `LARP_SUBMIT_AHEAD` is on (that mode already offloads whole calls).
pub(crate) fn pipe_on() -> bool {
    static PIPE: OnceLock<bool> = OnceLock::new();
    *PIPE.get_or_init(|| {
        if !parse_pipe(std::env::var("VODKA_SUBMIT_PIPE").ok().as_deref()) {
            return false;
        }
        if !crate::host::late() {
            tracing::warn!("submit pipe (VODKA_SUBMIT_PIPE): requires late submission, and LARP_GPU_TIMING is set; off");
            return false;
        }
        tracing::info!("submit pipe (VODKA_SUBMIT_PIPE=1): streamed pieces are sent in order on larp-submit-ahead");
        true
    })
}

/// Whether the worker is in use at all: `LARP_SUBMIT_AHEAD` in any mode or `VODKA_SUBMIT_PIPE`.
fn allowed() -> bool {
    mode() != Mode::Off || pipe_on()
}

/// Whether `LARP_SUBMIT_AHEAD=auto` is configured.
pub(crate) fn is_auto() -> bool {
    mode() == Mode::Auto
}

/// Whether `Auto` mode currently has submit-ahead active for this frame.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Set when the lag cap is hit or exceeded during the current frame.
static FRAME_LAG_EXCEEDED: AtomicBool = AtomicBool::new(false);

/// Whether submit-ahead is currently active for new submissions (opt-in, default off).
pub(crate) fn on() -> bool {
    match mode() {
        Mode::Off => false,
        Mode::On => true,
        Mode::Auto => ACTIVE.load(Relaxed),
    }
}

/// Consecutive qualifying frames required to switch `Auto` mode on or off.
const AUTO_STREAK_ON: u32 = 8;
const AUTO_STREAK_OFF: u32 = 8;
/// CPU-bound signal: `gpu_wait_ms < 0.2 ms` and `prep_ms > 4.0 ms`.
const CPU_BOUND_GPU_WAIT_MAX_US: u64 = 200;
const CPU_BOUND_PREP_MIN_US: u64 = 4_000;
/// GPU-bound signal: `gpu_wait_ms > 1.0 ms`.
const GPU_BOUND_GPU_WAIT_MIN_US: u64 = 1_000;

/// Per-frame hysteresis state machine for `LARP_SUBMIT_AHEAD=auto`.
#[derive(Default)]
struct AutoState {
    active: bool,
    cpu_streak: u32,
    gpu_streak: u32,
}

impl AutoState {
    const fn new() -> Self {
        Self { active: false, cpu_streak: 0, gpu_streak: 0 }
    }

    /// Updates adaptive state at Present (after the present drain) and returns the new `active` flag.
    fn on_frame(&mut self, prep_us: u64, gpu_wait_us: u64, lag_exceeded: bool) -> bool {
        if lag_exceeded {
            self.active = false;
            self.cpu_streak = 0;
            self.gpu_streak = 0;
            return false;
        }
        if gpu_wait_us > GPU_BOUND_GPU_WAIT_MIN_US {
            self.gpu_streak = self.gpu_streak.saturating_add(1);
            self.cpu_streak = 0;
            if self.active && self.gpu_streak >= AUTO_STREAK_OFF {
                self.active = false;
            }
        } else if gpu_wait_us < CPU_BOUND_GPU_WAIT_MAX_US && prep_us > CPU_BOUND_PREP_MIN_US {
            self.cpu_streak = self.cpu_streak.saturating_add(1);
            self.gpu_streak = 0;
            if !self.active && self.cpu_streak >= AUTO_STREAK_ON {
                self.active = true;
            }
        } else {
            self.cpu_streak = 0;
            self.gpu_streak = 0;
        }
        self.active
    }
}

static AUTO_STATE: Mutex<AutoState> = Mutex::new(AutoState::new());

/// Called at Present right after `drain(Drain::Present)` to update `LARP_SUBMIT_AHEAD=auto`.
pub(crate) fn present_frame() {
    if !is_auto() {
        return;
    }
    let (prep_us, gpu_wait_us) = crate::host::peek_hitch_prep_gpu_us();
    let lag_exceeded = FRAME_LAG_EXCEEDED.swap(false, Relaxed);
    let mut state = AUTO_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let prev = state.active;
    let next = state.on_frame(prep_us, gpu_wait_us, lag_exceeded);
    drop(state);
    ACTIVE.store(next, Relaxed);
    if next {
        add(AUTO_ON_FRAMES, 1);
    }
    if next != prev {
        add(AUTO_SWITCHES, 1);
        tracing::debug!(
            active = next,
            prep_us,
            gpu_wait_us,
            lag_exceeded,
            "submit ahead (LARP_SUBMIT_AHEAD=auto): switched state at Present"
        );
    }
}

/// A call queued for `larp-submit-ahead`.
enum Work {
    /// A detached title submission.
    Lists(crate::queue::Ahead),
    /// A queue `Signal` or `Wait`.
    Call(Box<dyn FnOnce() + Send>),
}

/// Pending calls in FIFO order, plus monotonic pushed/done counters.
struct Line {
    queue: VecDeque<(Work, Instant)>,
    pushed: u64,
    done: u64,
}

static LINE: Mutex<Line> = Mutex::new(Line { queue: VecDeque::new(), pushed: 0, done: 0 });
/// Signalled when work is pushed to [`LINE`].
static GIVEN: Condvar = Condvar::new();
/// Signalled when the worker completes work (wakes drains and full-queue waiters).
static RAN: Condvar = Condvar::new();
/// Lock-free mirror of [`Line::pushed`] and [`Line::done`] for [`busy`] (updated under [`LINE`]).
static PUSHED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True on the `larp-submit-ahead` worker thread.
    static WORKER: Cell<bool> = const { Cell::new(false) };
}

fn lock() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether any queued calls have not yet finished running. False when off.
pub(crate) fn busy() -> bool {
    allowed() && PUSHED.load(SeqCst) != DONE.load(SeqCst)
}

/// Reason the title thread drained the worker ([`drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    Present = 0,
    Fence = 1,
    Release = 2,
    Other = 3,
}

// Per-interval telemetry counters.
const CALLS: usize = 0;
const LISTS: usize = 1;
const OTHER: usize = 2;
const TAKE_US: usize = 3;
const RUN_US: usize = 4;
const DELAY_US: usize = 5;
const DELAY_MOST_US: usize = 6;
const QUEUED_MOST: usize = 7;
const FULL: usize = 8;
const FULL_US: usize = 9;
const RUNS: usize = 10;
/// Drains that waited, and their microseconds, by [`Drain`] (2 slots each).
const DRAINS: usize = 11;
/// Runs begun more than [`LATE_US`] after enqueue.
const LATE: usize = DRAINS + 8;
/// Waits in [`push`] due to the lag cap, and their microseconds.
const LAG_WAITS: usize = LATE + 1;
const LAG_WAIT_US: usize = LAG_WAITS + 1;
/// Frames with `Auto` active, and `Auto` state transitions.
const AUTO_ON_FRAMES: usize = LAG_WAIT_US + 1;
const AUTO_SWITCHES: usize = AUTO_ON_FRAMES + 1;
const N: usize = AUTO_SWITCHES + 1;

/// Threshold (8 ms, half a 60 FPS frame) past which a queued run is counted late ([`LATE`]).
const LATE_US: u64 = 8_000;

static STATS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// Spawns `larp-submit-ahead` once; returns false if spawning failed (calls run inline).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-submit-ahead".into()).spawn(worker) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!(error = %e, "submit ahead (LARP_SUBMIT_AHEAD): failed to spawn worker thread; running inline");
            false
        }
    })
}

/// Enqueues `work` in FIFO order behind previously queued calls.
fn push(work: Work) {
    push_with_lag_cap(work, max_lag_us());
}

/// Enqueues `work` in FIFO order, waiting if the queue is full or its oldest item exceeds `cap_us`.
fn push_with_lag_cap(work: Work, cap_us: u64) {
    if !started() {
        run(work);
        return;
    }
    let mut line = lock();
    let lag_exceeded = |line: &Line| -> bool {
        cap_us > 0
            && line
                .queue
                .front()
                .is_some_and(|(_, at)| at.elapsed().as_micros() as u64 >= cap_us)
    };
    if line.queue.len() >= MOST_QUEUED || lag_exceeded(&line) {
        let mut hit_full = false;
        let mut hit_lag = false;
        let began = Instant::now();
        while line.queue.len() >= MOST_QUEUED || lag_exceeded(&line) {
            if line.queue.len() >= MOST_QUEUED {
                hit_full = true;
            }
            if lag_exceeded(&line) {
                hit_lag = true;
            }
            line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        let waited_us = began.elapsed().as_micros() as u64;
        if hit_full {
            add(FULL, 1);
            add(FULL_US, waited_us);
        }
        if hit_lag {
            add(LAG_WAITS, 1);
            add(LAG_WAIT_US, waited_us);
            FRAME_LAG_EXCEEDED.store(true, Relaxed);
        }
    }
    line.queue.push_back((work, Instant::now()));
    line.pushed += 1;
    PUSHED.store(line.pushed, SeqCst);
    STATS[QUEUED_MOST].fetch_max(line.queue.len() as u64, Relaxed);
    drop(line);
    GIVEN.notify_one();
}

/// Enqueues a detached title submission (taken starting at `began`).
pub(crate) fn push_lists(ahead: crate::queue::Ahead, began: Instant) {
    add(CALLS, 1);
    add(LISTS, ahead.lists() as u64);
    push(Work::Lists(ahead));
    add(TAKE_US, began.elapsed().as_micros() as u64);
}

/// Enqueues a queue `Signal` or `Wait` behind pending calls ([`busy`]).
pub(crate) fn push_call(call: impl FnOnce() + Send + 'static) {
    add(OTHER, 1);
    push(Work::Call(Box::new(call)));
}

/// Waits until every call enqueued before this point has run.
/// No-op on the worker thread itself or when the switch is off.
pub(crate) fn drain(why: Drain) {
    if !busy() || WORKER.get() {
        return;
    }
    wait_all(why);
}

fn wait_all(why: Drain) {
    let began = Instant::now();
    let mut line = lock();
    let target = line.pushed;
    if line.done >= target {
        return;
    }
    while line.done < target {
        line = RAN.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    add(DRAINS + 2 * why as usize, 1);
    add(DRAINS + 2 * why as usize + 1, began.elapsed().as_micros() as u64);
}

fn run(work: Work) {
    match work {
        Work::Lists(ahead) => ahead.run(),
        Work::Call(call) => call(),
    }
}

/// Worker loop for `larp-submit-ahead`: executes queued calls in strict FIFO order.
fn worker() {
    WORKER.set(true);
    crate::host::frame_thread();
    // Match the title's submit thread priority so queued submissions are not delayed behind bulk workers.
    // SAFETY: GetCurrentThread returns a valid pseudo-handle for this thread.
    unsafe {
        use windows::Win32::System::Threading::*;
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    loop {
        let (work, at) = {
            let mut line = lock();
            while line.queue.is_empty() {
                line = GIVEN.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            let Some((work, at)) = line.queue.pop_front() else { continue };
            (work, at)
        };
        let delay = at.elapsed().as_micros() as u64;
        add(RUNS, 1);
        add(DELAY_US, delay);
        STATS[DELAY_MOST_US].fetch_max(delay, Relaxed);
        if delay > LATE_US {
            add(LATE, 1);
        }
        let cap_us = max_lag_us();
        if cap_us > 0 && delay > cap_us {
            FRAME_LAG_EXCEEDED.store(true, Relaxed);
        }
        let began = Instant::now();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(work))).is_err() {
            // Mirror the title-thread FFI boundary where unwinding is impossible.
            tracing::error!("submit ahead (LARP_SUBMIT_AHEAD): a queued title call panicked on larp-submit-ahead; aborting");
            std::process::abort();
        }
        add(RUN_US, began.elapsed().as_micros() as u64);
        {
            let mut line = lock();
            line.done += 1;
            DONE.store(line.done, SeqCst);
        }
        RAN.notify_all();
    }
}

/// Logs per-frame `LARP_SUBMIT_AHEAD` telemetry alongside the periodic frame line.
pub(crate) fn line(frames: f64) {
    if !allowed() || frames <= 0.0 {
        return;
    }
    let s: [u64; N] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let runs = s[RUNS].max(1);
    let drain = |d: Drain| (per(s[DRAINS + 2 * d as usize]), ms(s[DRAINS + 2 * d as usize + 1]));
    let (present, fence, release, other) =
        (drain(Drain::Present), drain(Drain::Fence), drain(Drain::Release), drain(Drain::Other));
    tracing::info!(
        "submit ahead (LARP_SUBMIT_AHEAD), a frame over {frames:.0} frames: {:.1} title submissions ({:.1} lists) \
         and {:.1} signals and waits behind them; on the title's threads {:.3} ms taking the lists, {:.3} ms waiting \
         at present ({:.1}), {:.3} at a fence ({:.1}), {:.3} at queue release ({:.1}), {:.3} elsewhere ({:.1}), \
         {:.3} for room in a full line ({:.1}), {:.3} for lag cap ({:.1}); on larp-submit-ahead {:.3} ms running them, \
         begun {:.3} ms after enqueue on average and {:.3} at most, {} runs over 8 ms late; at most {} calls waiting \
         (auto on {}/{frames:.0} frames, {} switches)",
        per(s[CALLS]),
        per(s[LISTS]),
        per(s[OTHER]),
        ms(s[TAKE_US]),
        present.1,
        present.0,
        fence.1,
        fence.0,
        release.1,
        release.0,
        other.1,
        other.0,
        ms(s[FULL_US]),
        per(s[FULL]),
        ms(s[LAG_WAIT_US]),
        per(s[LAG_WAITS]),
        ms(s[RUN_US]),
        s[DELAY_US] as f64 / 1e3 / runs as f64,
        s[DELAY_MOST_US] as f64 / 1e3,
        s[LATE],
        s[QUEUED_MOST],
        s[AUTO_ON_FRAMES],
        s[AUTO_SWITCHES],
    );
}

#[cfg(test)]
mod tests {
    use super::{
        AUTO_STREAK_OFF, AUTO_STREAK_ON, AutoState, CPU_BOUND_PREP_MIN_US, DEFAULT_MAX_LAG_US,
        Drain, GPU_BOUND_GPU_WAIT_MIN_US, LAG_WAITS, Mode, STATS, Work, parse_max_lag_us,
        parse_mode, push, push_with_lag_cap, wait_all,
    };
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[test]
    fn pipe_parsing_accepts_only_explicit_on() {
        use super::parse_pipe;
        assert!(parse_pipe(Some("1")));
        assert!(parse_pipe(Some(" 1 ")));
        assert!(parse_pipe(Some("on")));
        assert!(parse_pipe(Some("TRUE")));
        assert!(!parse_pipe(None));
        assert!(!parse_pipe(Some("")));
        assert!(!parse_pipe(Some("0")));
        assert!(!parse_pipe(Some("auto")));
        assert!(!parse_pipe(Some("2")));
    }

    #[test]
    fn pipe_pieces_run_in_fifo_order() {
        // Pieces queued back to back (as the pipe does for one call) run in push order,
        // and a drain returns only after the last of them ran.
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..8usize {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                std::thread::sleep(Duration::from_millis(2));
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn mode_parsing_accepts_expected_values() {
        assert_eq!(parse_mode("1"), Mode::On);
        assert_eq!(parse_mode(" 1 "), Mode::On);
        assert_eq!(parse_mode("on"), Mode::On);
        assert_eq!(parse_mode("ON"), Mode::On);
        assert_eq!(parse_mode("true"), Mode::On);
        assert_eq!(parse_mode("auto"), Mode::Auto);
        assert_eq!(parse_mode(" AUTO "), Mode::Auto);
        assert_eq!(parse_mode("0"), Mode::Off);
        assert_eq!(parse_mode("off"), Mode::Off);
        assert_eq!(parse_mode("false"), Mode::Off);
        assert_eq!(parse_mode(""), Mode::Off);
        assert_eq!(parse_mode("2"), Mode::Off);
    }

    #[test]
    fn max_lag_parsing_defaults_and_overrides() {
        assert_eq!(parse_max_lag_us(None, None), DEFAULT_MAX_LAG_US);
        assert_eq!(parse_max_lag_us(Some("2"), None), 2_000);
        assert_eq!(parse_max_lag_us(Some(" 5 "), Some("1234")), 5_000);
        assert_eq!(parse_max_lag_us(None, Some("1500")), 1_500);
        assert_eq!(parse_max_lag_us(Some("0"), None), 0);
        assert_eq!(parse_max_lag_us(Some("bad"), Some("3000")), 3_000);
        assert_eq!(parse_max_lag_us(Some("bad"), Some("bad")), DEFAULT_MAX_LAG_US);
    }

    #[test]
    fn auto_state_transitions_cpu_and_gpu_bound() {
        let mut state = AutoState::new();
        // Neutral frames keep it off.
        assert!(!state.on_frame(1_000, 500, false));
        // 7 CPU-bound frames are not enough; 8th enables it.
        for _ in 0..(AUTO_STREAK_ON - 1) {
            assert!(!state.on_frame(CPU_BOUND_PREP_MIN_US + 1, 100, false));
        }
        assert!(state.on_frame(CPU_BOUND_PREP_MIN_US + 1, 100, false));

        // A neutral frame resets streaks without disabling.
        assert!(state.on_frame(1_000, 500, false));

        // 7 GPU-bound frames are not enough; 8th disables it.
        for _ in 0..(AUTO_STREAK_OFF - 1) {
            assert!(state.on_frame(1_000, GPU_BOUND_GPU_WAIT_MIN_US + 1, false));
        }
        assert!(!state.on_frame(1_000, GPU_BOUND_GPU_WAIT_MIN_US + 1, false));
    }

    #[test]
    fn auto_state_lag_cap_backoff_disables_immediately() {
        let mut state = AutoState::new();
        for _ in 0..AUTO_STREAK_ON {
            state.on_frame(CPU_BOUND_PREP_MIN_US + 500, 50, false);
        }
        assert!(state.active);
        // Lag cap exceeded immediately disables and clears streaks.
        assert!(!state.on_frame(CPU_BOUND_PREP_MIN_US + 500, 50, true));
        assert_eq!(state.cpu_streak, 0);
        assert_eq!(state.gpu_streak, 0);
        // Requires a full CPU-bound streak again to re-enable.
        for _ in 0..(AUTO_STREAK_ON - 1) {
            assert!(!state.on_frame(CPU_BOUND_PREP_MIN_US + 500, 50, false));
        }
        assert!(state.on_frame(CPU_BOUND_PREP_MIN_US + 500, 50, false));
    }

    /// Calls run in strict FIFO order even past a full line, and `wait_all` waits for completion.
    #[test]
    fn calls_run_in_order_and_a_drain_waits_for_them() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        for i in 0..200u32 {
            let seen = Arc::clone(&seen);
            push(Work::Call(Box::new(move || {
                if i % 50 == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                seen.lock().unwrap().push(i);
            })));
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), (0..200).collect::<Vec<_>>());
    }

    /// Lag cap forces the caller to wait when the oldest queued item ages past `cap_us`,
    /// while preserving strict FIFO ordering.
    #[test]
    fn push_enforces_lag_cap_and_preserves_fifo_order() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let before = STATS[LAG_WAITS].load(Relaxed);
        // Item 0 blocks the worker for 15 ms; item 1 sits in the queue and ages past 2 ms;
        // item 2 must wait on the lag cap before being enqueued.
        for i in 0..4u32 {
            let seen = Arc::clone(&seen);
            if i == 2 {
                std::thread::sleep(Duration::from_millis(4));
            }
            push_with_lag_cap(
                Work::Call(Box::new(move || {
                    if i == 0 {
                        std::thread::sleep(Duration::from_millis(15));
                    }
                    seen.lock().unwrap().push(i);
                })),
                2_000,
            );
        }
        wait_all(Drain::Other);
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2, 3]);
        assert!(STATS[LAG_WAITS].load(Relaxed) > before);
    }
}
