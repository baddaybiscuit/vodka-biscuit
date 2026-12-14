//! Opt-in timing of original title paths. Totals include time blocked in
//! callees, so nested stages must be compared separately.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

static BASE: AtomicUsize = AtomicUsize::new(0);

fn record(stage: &'static str, started: Instant, detail: u64) {
    tracing::info!(
        stage,
        us = started.elapsed().as_micros() as u64,
        frame = larp_gpu::frame::current(),
        thread = ?std::thread::current().id(),
        detail,
        "title edge"
    );
}

macro_rules! trace_entry {
    ($hook:ident, $original:ident, ($($arg:ident: $ty:ty),*) -> $ret:ty, $detail:expr) => {
        static $original: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn $hook($($arg: $ty),*) -> $ret {
            type Original = extern "system" fn($($ty),*) -> $ret;
            // SAFETY: the verified entry detour published its trampoline.
            let original: Original = unsafe {
                std::mem::transmute($original.load(Ordering::Acquire))
            };
            let started = Instant::now();
            let result = original($($arg),*);
            record(stringify!($hook), started, $detail);
            result
        }
    };
}

trace_entry!(handoff, HANDOFF, (gameplay: u8) -> (), u64::from(gameplay));
trace_entry!(alternate_fence, FENCE, (queue: usize, token: u64, mode: u8) -> (), token);
trace_entry!(transient_allocate, ALLOCATE, (allocator: usize, size: u32, alignment: u32) -> usize, u64::from(size));
trace_entry!(transient_reserve, RESERVE, (allocator: usize, size: u32) -> usize, u64::from(size));
trace_entry!(storage_submit, SUBMIT, (owner: usize, request: usize) -> u64, request as u64);
trace_entry!(storage_wait, WAIT, (owner: usize, request: usize) -> u64, request as u64);
trace_entry!(storage_map, MAP, (batch: usize) -> (), batch as u64);

macro_rules! trace_call {
    ($hook:ident, $rva:expr, $ret:ty, $detail:expr) => {
        extern "system" fn $hook() -> $ret {
            let started = Instant::now();
            let target = BASE.load(Ordering::Relaxed) + $rva;
            // SAFETY: the checked call site calls this target with this ABI.
            let original: extern "system" fn() -> $ret = unsafe { std::mem::transmute(target) };
            let result = original();
            record(stringify!($hook), started, ($detail)(result));
            result
        }
    };
}

trace_call!(gameplay_trim, 0xb1_8ce0, (), |_| 0);
trace_call!(pressure_trim, 0xb1_8ce0, (), |_| 0);
trace_call!(handoff_poll, 0x23c_b280, u8, u64::from);
trace_call!(handoff_block, 0x23c_eeb0, (), |_| 0);

static TIMER: AtomicUsize = AtomicUsize::new(0);
extern "system" fn timer_update() {
    // SAFETY: TIMER is the checked timer-update entry's trampoline.
    let original: extern "system" fn() =
        unsafe { std::mem::transmute(TIMER.load(Ordering::Acquire)) };
    let base = BASE.load(Ordering::Relaxed);
    let started = Instant::now();
    original();
    // SAFETY: verified mapped timer fields, sampled synchronously on their
    // writer thread. Gameplay time advances only when the gameplay timer runs.
    let (wall_step, game_ms) = unsafe {
        (
            ((base + 0xa94_3794) as *const f32).read(),
            ((base + 0xabb_ef40) as *const u32).read(),
        )
    };
    tracing::info!(
        frame = larp_gpu::frame::current(),
        update_us = started.elapsed().as_micros() as u64,
        wall_step,
        game_ms,
        "title timer"
    );
}

pub fn install(hash: &str, base: usize) -> anyhow::Result<()> {
    if std::env::var_os("LARP_TITLE_EDGE_TRACE").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Ok(());
    }
    anyhow::ensure!(
        hash == larp_game::KNOWN_BUILDS[0].blake3,
        "title edge trace requires Series X 1.0.2.1"
    );
    BASE.store(base, Ordering::Relaxed);

    // SAFETY: supported idle image. Each prologue is verified by the loader.
    // The transient allocate thunk at +0x4d9f410 tail-jumps to +0x4d9f450.
    // Likewise +0x517a470 tail-jumps to +0x517a480.
    unsafe {
        larp_loader::detour(
            base + 0x23c_f6a0,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30],
            &[],
            handoff as *const () as usize,
            &HANDOFF,
        )?;
        larp_loader::detour(
            base + 0x4fb_0910,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
            &[],
            alternate_fence as *const () as usize,
            &FENCE,
        )?;
        larp_loader::detour(
            base + 0x4d9_f450,
            &[0x41, 0x57, 0x41, 0x56, 0x56],
            &[],
            transient_allocate as *const () as usize,
            &ALLOCATE,
        )?;
        larp_loader::detour(
            base + 0x517_a480,
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
            &[],
            transient_reserve as *const () as usize,
            &RESERVE,
        )?;
        larp_loader::detour(
            base + 0xe_88f0,
            &[0x41, 0x56, 0x56, 0x57, 0x53],
            &[],
            storage_submit as *const () as usize,
            &SUBMIT,
        )?;
        larp_loader::detour(
            base + 0xe_8960,
            &[0x41, 0x56, 0x56, 0x57, 0x53],
            &[],
            storage_wait as *const () as usize,
            &WAIT,
        )?;
        larp_loader::detour(
            base + 0xf2_c470,
            &[0x55, 0x41, 0x57, 0x41, 0x56],
            &[],
            storage_map as *const () as usize,
            &MAP,
        )?;
        larp_loader::call_site(
            base + 0x23c_f786,
            &[0xe8, 0x55, 0x95, 0x74, 0xfe],
            gameplay_trim as *const () as usize,
        )?;
        larp_loader::call_site(
            base + 0x4_c0b6,
            &[0xe8, 0x25, 0xcc, 0xac, 0x00],
            pressure_trim as *const () as usize,
        )?;
        larp_loader::call_site(
            base + 0x23c_f716,
            &[0xe8, 0x65, 0xbb, 0xff, 0xff],
            handoff_poll as *const () as usize,
        )?;
        larp_loader::call_site(
            base + 0x23c_f730,
            &[0xe8, 0x7b, 0xf7, 0xff, 0xff],
            handoff_block as *const () as usize,
        )?;
        larp_loader::detour(
            base + 0x222_64d0,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x70],
            &[],
            timer_update as *const () as usize,
            &TIMER,
        )?;
    }
    Ok(())
}
