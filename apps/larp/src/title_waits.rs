//! Opt-in `Sleep(1)` wait-elimination hooks for Series X 1.0.2.1 title poll loops.
//!
//! Each hook replaces only the interior `call +0x92eca0` (`Sleep(1)`) site inside
//! a verified polling loop, leaving semaphore ownership, progress callbacks, and
//! completion finalization in the title's own code:
//!
//! - `VODKA_HANDOFF_FAST_WAIT=1`: main-to-render handoff `#20` (`+0x23cf6a0`,
//!   `Sleep(1)` call site at `+0x23cf724`).
//! - `VODKA_DSTORAGE_FAST_WAIT=1`: DirectStorage poll-wait `#30` (`+0xe8960`,
//!   `Sleep(1)` call site at `+0xe898d`).

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const SLEEP_RVA: usize = 0x92_eca0;

const HANDOFF_SLEEP_SITE: usize = 0x23c_f724;
const HANDOFF_SLEEP_BYTES: [u8; 5] = [0xe8, 0x77, 0xf5, 0x55, 0xfe];

const DSTORAGE_SLEEP_SITE: usize = 0xe_898d;
const DSTORAGE_SLEEP_BYTES: [u8; 5] = [0xe8, 0x0e, 0x63, 0x84, 0x00];

/// Gap between consecutive poll misses that starts a fresh wait episode.
const EPISODE_RESET_GAP: Duration = Duration::from_millis(2);
/// Maximum number of `yield_now()` polls before falling back to `Sleep(ms)`.
const MAX_FAST_YIELDS: u32 = 8;
/// Maximum wall time spent yielding in a single episode before falling back to `Sleep(ms)`.
const MAX_FAST_WINDOW: Duration = Duration::from_micros(500);

static BASE: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitAction {
    Yield,
    Sleep,
}

#[derive(Clone, Copy, Debug, Default)]
struct FastWaitState {
    episode_start: Option<Instant>,
    last_call: Option<Instant>,
    yields: u32,
}

impl FastWaitState {
    fn decide(&mut self, now: Instant) -> WaitAction {
        let new_episode = self
            .last_call
            .is_none_or(|prev| now.saturating_duration_since(prev) >= EPISODE_RESET_GAP);
        if new_episode {
            self.episode_start = Some(now);
            self.yields = 0;
        }
        self.last_call = Some(now);

        let elapsed = self
            .episode_start
            .map_or(Duration::ZERO, |start| now.saturating_duration_since(start));
        if self.yields < MAX_FAST_YIELDS && elapsed < MAX_FAST_WINDOW {
            self.yields += 1;
            WaitAction::Yield
        } else {
            WaitAction::Sleep
        }
    }
}

thread_local! {
    static HANDOFF_STATE: Cell<FastWaitState> = const { Cell::new(FastWaitState {
        episode_start: None,
        last_call: None,
        yields: 0,
    }) };
    static DSTORAGE_STATE: Cell<FastWaitState> = const { Cell::new(FastWaitState {
        episode_start: None,
        last_call: None,
        yields: 0,
    }) };
}

fn call_original_sleep(ms: u32) {
    let target = BASE.load(Ordering::Relaxed) + SLEEP_RVA;
    // SAFETY: verified title `Sleep(u32)` wrapper at `+0x92eca0`.
    let original: extern "system" fn(u32) = unsafe { std::mem::transmute(target) };
    original(ms);
}

fn adaptive_wait(cell: &'static std::thread::LocalKey<Cell<FastWaitState>>, ms: u32) {
    let action = cell.with(|c| {
        let mut state = c.get();
        let action = state.decide(Instant::now());
        c.set(state);
        action
    });
    match action {
        WaitAction::Yield => std::thread::yield_now(),
        WaitAction::Sleep => call_original_sleep(ms),
    }
}

extern "system" fn handoff_fast_sleep(ms: u32) {
    adaptive_wait(&HANDOFF_STATE, ms);
}

extern "system" fn dstorage_fast_sleep(ms: u32) {
    adaptive_wait(&DSTORAGE_STATE, ms);
}

fn env_enabled(name: &str) -> bool {
    std::env::var_os(name).as_deref() == Some(OsStr::new("1"))
}

pub fn install(hash: &str, base: usize) -> anyhow::Result<()> {
    let handoff = env_enabled("VODKA_HANDOFF_FAST_WAIT");
    let dstorage = env_enabled("VODKA_DSTORAGE_FAST_WAIT");
    if !handoff && !dstorage {
        return Ok(());
    }
    anyhow::ensure!(
        hash == larp_game::KNOWN_BUILDS[0].blake3,
        "title fast-wait hooks require the Series X 1.0.2.1 title"
    );
    BASE.store(base, Ordering::Relaxed);

    // SAFETY: supported idle image; each 5-byte `call rel32` instruction is
    // verified by `larp_loader::call_site` before patching.
    unsafe {
        if handoff {
            larp_loader::call_site(
                base + HANDOFF_SLEEP_SITE,
                &HANDOFF_SLEEP_BYTES,
                handoff_fast_sleep as *const () as usize,
            )?;
            tracing::info!("enabled VODKA_HANDOFF_FAST_WAIT on +0x23cf724");
        }
        if dstorage {
            larp_loader::call_site(
                base + DSTORAGE_SLEEP_SITE,
                &DSTORAGE_SLEEP_BYTES,
                dstorage_fast_sleep as *const () as usize,
            )?;
            tracing::info!("enabled VODKA_DSTORAGE_FAST_WAIT on +0xe898d");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_wait_yields_up_to_cap_then_sleeps() {
        let t0 = Instant::now();
        let mut state = FastWaitState::default();
        for i in 0..MAX_FAST_YIELDS {
            let t = t0 + Duration::from_micros(u64::from(i) * 10);
            assert_eq!(state.decide(t), WaitAction::Yield);
        }
        let after_cap = t0 + Duration::from_micros(u64::from(MAX_FAST_YIELDS) * 10);
        assert_eq!(state.decide(after_cap), WaitAction::Sleep);
    }

    #[test]
    fn fast_wait_falls_back_to_sleep_after_window() {
        let t0 = Instant::now();
        let mut state = FastWaitState::default();
        assert_eq!(state.decide(t0), WaitAction::Yield);
        assert_eq!(state.decide(t0 + MAX_FAST_WINDOW), WaitAction::Sleep);
    }

    #[test]
    fn fast_wait_resets_after_episode_gap() {
        let t0 = Instant::now();
        let mut state = FastWaitState::default();
        for i in 0..=MAX_FAST_YIELDS {
            let _ = state.decide(t0 + Duration::from_micros(u64::from(i) * 10));
        }
        let next_episode = t0 + Duration::from_millis(5);
        assert_eq!(state.decide(next_episode), WaitAction::Yield);
    }
}
