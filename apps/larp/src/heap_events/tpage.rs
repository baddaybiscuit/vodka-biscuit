//! Transient pages' final cursors, where the title's page state forgets them.
//!
//! Ported from `iron-biscuit-bl-next` (`crates/biscuit-larp/src/hooks/heap_events/tpage.rs`,
//! commits `faef177a`, `f5b5321b`, `dfb691c3`, license GPL-3.0-or-later).
//!
//! A context's page state (`cmdbuf`: record at +0x88, top-down cursor at +0x90, bytes left at +0x98) loses its page's
//! cursor where the page leaves the context: at a refill, which takes a new page and writes it over the record, and at a
//! close without keep, which clears the state. The layer's marks only come from kicks ([`super::kept`]), so a page that
//! left its context between kicks is released with no mark and goes up whole ([`super::release_page`]), although only
//! `[cursor, end)` of it was handed out in this lifetime (the cursor starts at the page's end and moves down; the bytes
//! left are `cursor - page`). Descriptor fills can continue after a refill, but they write within their table's
//! prior reservation, above the captured cursor. The release stages those bytes at enqueue, after the fill.
//!
//! Four sites in the title see that cursor last (static RE, `static-re-ghidra/notes/title-region2-publication-census.md`
//! and `static-closers-20261206`; the bytes are compared before anything is written):
//!
//! | site | function | instruction displaced | `cmdbuf` |
//! |---|---|---|---|
//! | graphics aligned refill | `0x4d9f450` | `0x4d9f49c mov [r14+0x88], rax` (the new record) | r14 |
//! | graphics 16-byte refill | `0x517a480` | `0x517a4d3 mov [rbx+0x88], rax` | rbx |
//! | compute refill | `0x4e32460` | `0x4e324ba mov [r14+0x88], rax` | r14 |
//! | graphics close, no keep | `0x4daa110` | `0x4daa17e mov dword [rax+0x10], 0` (before the state's clear) | rsi |
//!
//! Each runs a routine of ours first that reads the outgoing page's state, and stores its cursor against the page under
//! the page's generation, which the two page takes (graphics `0x49b0`, compute `0x31b90`, detoured) count up per take. A
//! release then knows whether the cursor it holds is of the page's current lifetime.
//!
//! `VODKA_TPAGE_TRACE=1` (DIAGNOSTIC) counts what the releases and the retired pages' sends would save with that
//! cursor; nothing it does changes a copy. `VODKA_TPAGE_CURSOR=1` (default off) acts on it: a release whose page has
//! a proven cursor of this lifetime sends `[cursor, top)` instead of `[page, top)` (the top is the page's mark, or its
//! end without one; a mark is a cut only when the cursor lies at or below it, as a cursor that only moves down puts
//! it). Anything unmatched, of another generation or out of bounds keeps the whole range. Both off: no hook is placed
//! and each release pays one `OnceLock` read.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use super::{MARKS, Pool, TABLE, load, page_state};

fn env_flag_enabled(val: Option<&str>) -> bool {
    val == Some("1")
}

/// Whether the trace is asked for (`VODKA_TPAGE_TRACE=1`).
pub(super) fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag_enabled(std::env::var("VODKA_TPAGE_TRACE").ok().as_deref()))
}

/// Whether a release sends from a proven cursor (`VODKA_TPAGE_CURSOR=1`).
pub(super) fn cursor_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag_enabled(std::env::var("VODKA_TPAGE_CURSOR").ok().as_deref()))
}

/// Choose the release start address: `proven` when `cursor_enabled` is true, else `memory`.
pub(super) fn release_from(memory: usize, proven: Option<usize>, cursor_enabled: bool) -> usize {
    match proven {
        Some(cursor) if cursor_enabled => cursor,
        _ => memory,
    }
}

/// Whether either switch wants the hooks.
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| trace_on() || cursor_on())
}

/// Whether every hook went in: the captures below are only believed then.
static PLACED: AtomicBool = AtomicBool::new(false);
// Read by the assembly stub. Set before any site can run.
static SAVE_AVX: AtomicBool = AtomicBool::new(false);

/// Whether the releases consult the captures at all.
pub(super) fn on() -> bool {
    wanted() && PLACED.load(Ordering::Acquire)
}

/// The four sites, by the index the stub pushes.
const SITE_NAMES: [&str; 4] = ["graphics aligned refill", "graphics 16-byte refill", "compute refill", "graphics close"];

/// Where `cmdbuf` is in the saved registers at a site.
#[derive(Clone, Copy)]
enum Reg {
    R14,
    Rbx,
    Rsi,
}

/// A site: its rva, the seven bytes it displaces (one whole instruction, position independent, no branch enters
/// after its first byte), and the register holding the page state.
struct Site {
    rva: usize,
    old: [u8; 7],
    cmdbuf: Reg,
}

const SITES: [Site; 4] = [
    Site { rva: 0x4D9_F49C, old: [0x49, 0x89, 0x86, 0x88, 0x00, 0x00, 0x00], cmdbuf: Reg::R14 },
    Site { rva: 0x517_A4D3, old: [0x48, 0x89, 0x83, 0x88, 0x00, 0x00, 0x00], cmdbuf: Reg::Rbx },
    Site { rva: 0x4E3_24BA, old: [0x49, 0x89, 0x86, 0x88, 0x00, 0x00, 0x00], cmdbuf: Reg::R14 },
    Site { rva: 0x4DA_A17E, old: [0xC7, 0x40, 0x10, 0x00, 0x00, 0x00, 0x00], cmdbuf: Reg::Rsi },
];

/// The page takes: graphics `transient_page_take` and its compute twin, `(ctx, &memory, &size) -> record`; both
/// start `push r15; push r14; push rsi; push rdi`.
const TAKE_GRAPHICS: usize = 0x49B0;
const TAKE_COMPUTE: usize = 0x3_1B90;
const TAKE_ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
static TAKE_GRAPHICS_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TAKE_COMPUTE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// The general registers as [`vodka_tpage_site`] saved them, lowest address first (all laid out, three read).
#[repr(C)]
#[allow(dead_code)]
struct Gprs {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rdi: u64,
    rsi: u64,
    rbp: u64,
    rbx: u64,
    rdx: u64,
    rcx: u64,
    rax: u64,
}

/// A page's cursor as a site saw it last.
#[derive(Clone, Copy)]
struct Capture {
    generation: u64,
    site: u8,
    cmdbuf: usize,
    cursor: usize,
    left: usize,
}

/// Per page of the pool: its takes so far, and the capture of its last departure from a context.
#[derive(Clone, Copy, Default)]
struct Slot {
    generation: u64,
    capture: Option<Capture>,
}

static SLOTS: OnceLock<Box<[Mutex<Slot>]>> = OnceLock::new();

/// The page's slot, if `memory` is a page of the pool.
fn slot(pool: &Pool, memory: usize) -> Option<&'static Mutex<Slot>> {
    let offset = memory.wrapping_sub(pool.base);
    if offset % pool.page != 0 {
        return None;
    }
    let slots = SLOTS.get_or_init(|| (0..pool.marks.len()).map(|_| Mutex::new(Slot::default())).collect());
    slots.get(offset / pool.page)
}

/// Counters since the last line, by the indices below.
static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];
const TAKES_GRAPHICS: usize = 0;
const TAKES_COMPUTE: usize = 1;
const TAKES_OUTSIDE: usize = 2;
/// Site hits, 3..7; a site that found no page, or a page outside the pool.
const HITS: usize = 3;
const HIT_NO_PAGE: usize = 7;
const HIT_OUTSIDE: usize = 8;
/// Releases with no mark: count and full bytes; of them matched, no capture, of another generation, out of bounds.
const MISSING: usize = 9;
const MISSING_BYTES: usize = 10;
const MATCHED: usize = 11;
const MATCHED_BYTES: usize = 12;
const MATCHED_SAVED: usize = 13;
const NO_CAPTURE: usize = 14;
const NO_CAPTURE_BYTES: usize = 15;
const STALE: usize = 16;
const STALE_BYTES: usize = 17;
const INVALID: usize = 18;
const INVALID_BYTES: usize = 19;
/// Matched missing-mark releases by site: bytes saved, 20..24.
const MATCHED_SITE_SAVED: usize = 20;
/// Releases below a known mark: count, bytes sent, of them matched with the cursor at or below the mark and the bytes
/// below the cursor; matched with the cursor above the mark (ordering not proven).
const KNOWN: usize = 24;
const KNOWN_BYTES: usize = 25;
const KNOWN_MATCHED: usize = 26;
const KNOWN_SAVED: usize = 27;
const KNOWN_ABOVE: usize = 28;
/// Retired pages sent whole at an enqueue: count, bytes, bytes below a matched cursor.
const RETIRED: usize = 29;
const RETIRED_BYTES: usize = 30;
const RETIRED_SAVED: usize = 31;

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

/// Called by [`vodka_tpage_site`] at site `site` with the title's registers.
extern "C" fn site_hit(site: usize, regs: *const Gprs) {
    let Some(s) = SITES.get(site) else { return };
    count(HITS + site, 1);
    let Some((t, image)) = TABLE.get() else { return };
    // SAFETY: the routine's saved registers, alive for this call.
    let regs = unsafe { &*regs };
    let cmdbuf = match s.cmdbuf {
        Reg::R14 => regs.r14,
        Reg::Rbx => regs.rbx,
        Reg::Rsi => regs.rsi,
    } as usize;
    // SAFETY: at each site the register holds the context's page state, which the instructions after it rewrite.
    let state = unsafe { page_state(t, cmdbuf) };
    if state.record == 0 {
        count(HIT_NO_PAGE, 1);
        return;
    }
    let Some(slot) = MARKS.pool(t, *image).and_then(|pool| slot(pool, state.memory)) else {
        count(HIT_OUTSIDE, 1);
        return;
    };
    let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
    slot.capture =
        Some(Capture { generation: slot.generation, site: site as u8, cmdbuf, cursor: state.cursor, left: state.left });
}

/// A take returned `record`: its page's generation moves on and any capture of it is of an earlier lifetime.
fn taken(record: usize, which: usize) {
    count(which, 1);
    let Some((t, image)) = TABLE.get() else { return };
    if record == 0 {
        return;
    }
    // SAFETY: the record the title's take just returned, alive and laid out as the table says.
    let memory: usize = unsafe { load(record + t.transient.page_memory_at) };
    match MARKS.pool(t, *image).and_then(|pool| slot(pool, memory)) {
        Some(slot) => {
            let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
            slot.generation = slot.generation.wrapping_add(1);
            if slot.generation == 0 {
                slot.capture = None;
            }
        }
        None => count(TAKES_OUTSIDE, 1),
    }
}

/// In place of the graphics page take.
extern "system" fn taking_graphics(ctx: usize, memory: usize, size: usize) -> usize {
    // SAFETY: the function as it was, stored before the hook could be reached.
    let original: extern "system" fn(usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(TAKE_GRAPHICS_ORIGINAL.load(Ordering::Acquire)) };
    let record = original(ctx, memory, size);
    taken(record, TAKES_GRAPHICS);
    record
}

/// In place of the compute page take.
extern "system" fn taking_compute(ctx: usize, memory: usize, size: usize) -> usize {
    // SAFETY: as above.
    let original: extern "system" fn(usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(TAKE_COMPUTE_ORIGINAL.load(Ordering::Acquire)) };
    let record = original(ctx, memory, size);
    taken(record, TAKES_COMPUTE);
    record
}

/// What a page's capture says at a release or a send.
enum Found {
    /// A capture of this lifetime, inside the page and consistent with its bytes left: the cursor, and the site.
    Proven(usize, usize),
    NoCapture,
    Stale,
    Invalid,
}

/// The page's capture judged against `[memory, end)`; taken when `consume` (a release ends the lifetime).
/// The enqueue/discard hooks run before the title puts their freed chain back in the pool. Thus a take cannot
/// stamp the same record for its next owner until after the release has consumed the capture and staged the bytes.
fn judge(pool: Option<&Pool>, memory: usize, end: usize, consume: bool) -> Found {
    let Some(slot) = pool.and_then(|pool| slot(pool, memory)) else { return Found::NoCapture };
    let mut slot = slot.lock().unwrap_or_else(PoisonError::into_inner);
    let capture = if consume { slot.capture.take() } else { slot.capture };
    let Some(c) = capture else { return Found::NoCapture };
    if c.generation == 0 {
        return Found::NoCapture;
    }
    if c.generation != slot.generation {
        return Found::Stale;
    }
    if !(memory..=end).contains(&c.cursor) || c.cursor - memory != c.left {
        static TOLD: AtomicU64 = AtomicU64::new(0);
        if TOLD.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::info!(
                "tpage trace: invalid capture at the {}: context {:#x}, page {memory:#x}..{end:#x}, cursor {:#x}, \
                 bytes left {:#x} (DIAGNOSTIC)",
                SITE_NAMES[usize::from(c.site) % 4],
                c.cmdbuf,
                c.cursor,
                c.left
            );
        }
        return Found::Invalid;
    }
    Found::Proven(c.cursor, usize::from(c.site))
}

/// A release of the page `[memory, end)` whose mark was `mark` (0: none): tallied. Returns the proven cursor when it
/// lies at or below the release's top (the mark, or the end without one).
pub(super) fn released(pool: Option<&Pool>, memory: usize, end: usize, mark: usize) -> Option<usize> {
    let found = judge(pool, memory, end, true);
    let page = (end - memory) as u64;
    if mark == 0 {
        count(MISSING, 1);
        count(MISSING_BYTES, page);
        return match found {
            Found::Proven(cursor, site) => {
                count(MATCHED, 1);
                count(MATCHED_BYTES, page);
                count(MATCHED_SAVED, (cursor - memory) as u64);
                count(MATCHED_SITE_SAVED + site, (cursor - memory) as u64);
                Some(cursor)
            }
            Found::NoCapture => {
                count(NO_CAPTURE, 1);
                count(NO_CAPTURE_BYTES, page);
                None
            }
            Found::Stale => {
                count(STALE, 1);
                count(STALE_BYTES, page);
                None
            }
            Found::Invalid => {
                count(INVALID, 1);
                count(INVALID_BYTES, page);
                None
            }
        };
    }
    if !(memory..=end).contains(&mark) {
        return None;
    }
    count(KNOWN, 1);
    count(KNOWN_BYTES, (mark - memory) as u64);
    match found {
        Found::Proven(cursor, _) if cursor <= mark => {
            count(KNOWN_MATCHED, 1);
            count(KNOWN_SAVED, (cursor - memory) as u64);
            Some(cursor)
        }
        Found::Proven(..) => {
            count(KNOWN_ABOVE, 1);
            None
        }
        _ => None,
    }
}

/// A retired page `[memory, end)` sent whole at an enqueue (its release comes later): tallied; the proven cursor.
pub(super) fn retired(pool: Option<&Pool>, memory: usize, end: usize) -> Option<usize> {
    count(RETIRED, 1);
    count(RETIRED_BYTES, (end - memory) as u64);
    match judge(pool, memory, end, false) {
        Found::Proven(cursor, _) => {
            count(RETIRED_SAVED, (cursor - memory) as u64);
            Some(cursor)
        }
        _ => None,
    }
}

/// A page released unexecuted (a discard): its capture is forgotten with its lifetime.
pub(super) fn discarded(pool: Option<&Pool>, memory: usize) {
    if let Some(slot) = pool.and_then(|pool| slot(pool, memory)) {
        slot.lock().unwrap_or_else(PoisonError::into_inner).capture = None;
    }
}

/// The flips since the last line.
static FRAMES: AtomicU64 = AtomicU64::new(0);
const FRAMES_PER_LINE: u64 = 150;

/// At each flip: every [`FRAMES_PER_LINE`] the line of the counts, per frame.
pub(super) fn flipped() {
    if !on() || !trace_on() {
        return;
    }
    let frames = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if frames % FRAMES_PER_LINE != 0 {
        return;
    }
    let c: [u64; 32] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let f = FRAMES_PER_LINE as f64;
    let n = |i: usize| c[i] as f64 / f;
    let mb = |i: usize| c[i] as f64 / 1e6 / f;
    let pct = |a: usize, b: usize| if c[b] == 0 { 0.0 } else { 100.0 * c[a] as f64 / c[b] as f64 };
    let would = c[MATCHED_BYTES].saturating_sub(c[MATCHED_SAVED]) as f64 / 1e6 / f;
    tracing::info!(
        "tpage trace (VODKA_TPAGE_TRACE, DIAGNOSTIC) per frame over {FRAMES_PER_LINE} frames: takes graphics {:.1} \
         compute {:.1} (outside the pool {:.1}); captures {} {:.1}, {} {:.1}, {} {:.1}, {} {:.1} (no page {:.1}, outside \
         the pool {:.1}); missing-mark releases {:.1} = {:.3} MB: matched {:.1} ({:.1}% of the bytes) = {:.3} MB, would \
         copy {:.3} MB, saving {:.3} MB (by site {:.3} / {:.3} / {:.3} / {:.3}); no capture {:.1} = {:.3} MB; other \
         generation {:.1} = {:.3} MB; invalid bounds {:.1} = {:.3} MB; known-mark releases {:.1} = {:.3} MB: matched at \
         or below the mark {:.1}, saving {:.3} MB, cursor above the mark {:.1}; retired pages sent whole {:.1} = {:.3} \
         MB, saving {:.3} MB with a matched cursor",
        n(TAKES_GRAPHICS),
        n(TAKES_COMPUTE),
        n(TAKES_OUTSIDE),
        SITE_NAMES[0],
        n(HITS),
        SITE_NAMES[1],
        n(HITS + 1),
        SITE_NAMES[2],
        n(HITS + 2),
        SITE_NAMES[3],
        n(HITS + 3),
        n(HIT_NO_PAGE),
        n(HIT_OUTSIDE),
        n(MISSING),
        mb(MISSING_BYTES),
        n(MATCHED),
        pct(MATCHED_BYTES, MISSING_BYTES),
        mb(MATCHED_BYTES),
        would,
        mb(MATCHED_SAVED),
        mb(MATCHED_SITE_SAVED),
        mb(MATCHED_SITE_SAVED + 1),
        mb(MATCHED_SITE_SAVED + 2),
        mb(MATCHED_SITE_SAVED + 3),
        n(NO_CAPTURE),
        mb(NO_CAPTURE_BYTES),
        n(STALE),
        mb(STALE_BYTES),
        n(INVALID),
        mb(INVALID_BYTES),
        n(KNOWN),
        mb(KNOWN_BYTES),
        n(KNOWN_MATCHED),
        mb(KNOWN_SAVED),
        n(KNOWN_ABOVE),
        n(RETIRED),
        mb(RETIRED_BYTES),
        mb(RETIRED_SAVED),
    );
}

unsafe extern "C" {
    fn vodka_tpage_site();
}

// Entered by a call from a site's stub, which pushed the site's index first. Saved GPRs start at rbx, followed by
// flags at +0x78, the stub's return at +0x80 and the index at +0x88. Keep 32 bytes of Windows home space and a
// 64-byte-aligned standard XSAVE area (832 bytes for x87/SSE/AVX). A host callback can clear upper YMM state
// even for XMM6-15, so preserving only the ABI-volatile XMM registers would lose live state at an inline site.
std::arch::global_asm!(
    "
    .globl vodka_tpage_site
vodka_tpage_site:
    pushfq
    push rax
    push rcx
    push rdx
    push rbx
    push rbp
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    mov rbx, rsp
    lea rsp, [rsp - 0x380]
    and rsp, -64
    cld
    movzx r12d, byte ptr [rip + {save_avx}]
    test r12d, r12d
    jz 2f
    // XSAVE leaves reserved header bytes untouched. XRSTOR requires them to be zero.
    lea rdi, [rsp + 0x240]
    xor eax, eax
    mov ecx, 8
    rep stosq
    mov eax, 7
    xor edx, edx
    xsave64 [rsp + 0x40]
    jmp 3f
2:
    fxsave64 [rsp + 0x40]
3:
    mov rcx, [rbx + 0x88]
    mov rdx, rbx
    call {hit}
    test r12d, r12d
    jz 4f
    mov eax, 7
    xor edx, edx
    xrstor64 [rsp + 0x40]
    jmp 5f
4:
    fxrstor64 [rsp + 0x40]
5:
    mov rsp, rbx
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    pop rdx
    pop rcx
    pop rax
    popfq
    ret
    ",
    hit = sym site_hit,
    save_avx = sym SAVE_AVX,
);

/// A site's stub, called in place of its instruction: `push index; call [routine]; lea rsp, [rsp + 8]` (the flags
/// kept), the instruction, `ret`, then the routine's address.
fn stub(index: u8, old: &[u8; 7]) -> Vec<u8> {
    let mut code = vec![0x68, index, 0, 0, 0]; // push imm32
    code.extend([0xFF, 0x15, 13, 0, 0, 0]); // call [rip + 13]: the address after the ret
    code.extend([0x48, 0x8D, 0x64, 0x24, 0x08]); // lea rsp, [rsp + 8]
    code.extend(old);
    code.push(0xC3);
    code.extend((vodka_tpage_site as *const () as usize as u64).to_le_bytes());
    code
}

/// Places the takes' detours and the sites' stubs when either switch asks, in the image at `base` (the caller checked
/// the build's hash). All or nothing: without one of them no capture is believed and every release sends whole.
pub(super) fn install(base: usize) {
    if !wanted() {
        return;
    }
    let takes: [(&str, usize, usize, &AtomicUsize); 2] = [
        ("graphics page take", TAKE_GRAPHICS, taking_graphics as *const () as usize, &TAKE_GRAPHICS_ORIGINAL),
        ("compute page take", TAKE_COMPUTE, taking_compute as *const () as usize, &TAKE_COMPUTE_ORIGINAL),
    ];
    for (name, rva, hook, original) in takes {
        // SAFETY: this exact image (its hash), mapped at `base`; the entry's bytes are compared first; no title code
        // runs yet.
        if let Err(e) = unsafe { larp_loader::detour(base + rva, TAKE_ENTRY, &[], hook, original) } {
            tracing::warn!("tpage: the {name} at title+{rva:#x} not placed: {e}; trace and cursor cut are off");
            return;
        }
    }
    SAVE_AVX.store(std::arch::is_x86_feature_detected!("avx"), Ordering::Relaxed);
    for (index, site) in SITES.iter().enumerate() {
        // SAFETY: as above; the seven bytes are one whole position-independent instruction no branch enters but at
        // its first byte (static RE), compared before the write; the stub runs it after the routine.
        if let Err(e) = unsafe { larp_loader::call_stub(base + site.rva, &site.old, &stub(index as u8, &site.old)) } {
            tracing::warn!(
                "tpage: the {} at title+{:#x} not placed: {e}; the takes stay hooked, trace and cursor cut are off",
                SITE_NAMES[index],
                site.rva
            );
            return;
        }
    }
    PLACED.store(true, Ordering::Release);
    if cursor_on() {
        tracing::info!(
            "VODKA_TPAGE_CURSOR=1: a transient page released with a proven final cursor sends [cursor, top) instead \
             of [page, top); unproven pages go whole (VODKA_TPAGE_CURSOR=0 or unset: the old path)"
        );
    }
    if !trace_on() {
        return;
    }
    tracing::info!(
        "DIAGNOSTIC VODKA_TPAGE_TRACE=1: transient pages' final cursors captured at 4 sites (title+{:#x}, +{:#x}, \
         +{:#x}, +{:#x}) under the takes' generations; a line every {FRAMES_PER_LINE} frames; copies unchanged",
        SITES[0].rva,
        SITES[1].rva,
        SITES[2].rva,
        SITES[3].rva,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_off_and_release_from_respects_cursor_switch() {
        assert!(!env_flag_enabled(None));
        assert!(!env_flag_enabled(Some("0")));
        assert!(!env_flag_enabled(Some("true")));
        assert!(env_flag_enabled(Some("1")));

        let memory = 0x10_1000;
        let proven = Some(memory + 0x300);
        // Default off: sends whole [memory, top) even when a proven cursor exists.
        assert_eq!(release_from(memory, proven, false), memory);
        // Enabled with proven cursor: cuts at [cursor, top).
        assert_eq!(release_from(memory, proven, true), memory + 0x300);
        // Enabled without proven cursor: falls back to [memory, top).
        assert_eq!(release_from(memory, None, true), memory);
    }

    /// The stub's layout: the index pushed, the call's displacement reaching the routine's address, the instruction.
    #[test]
    fn stub_layout() {
        let old = [0x48, 0xC7, 0xC0, 0x34, 0x12, 0x00, 0x00];
        let code = stub(2, &old);
        assert!(code.len() == 32 && code[..5] == [0x68, 2, 0, 0, 0]);
        let disp = i32::from_le_bytes([code[7], code[8], code[9], code[10]]) as usize;
        assert!(11 + disp == 24);
        assert!(code[24..] == (vodka_tpage_site as *const () as usize as u64).to_le_bytes());
        assert!(code[16..23] == old && code[23] == 0xC3);
    }

    /// A capture is believed only in its own lifetime, inside its page and consistent with its bytes left.
    #[test]
    fn judged_by_generation_and_bounds() {
        let pool = Pool { base: 0x10_0000, page: 0x1000, marks: (0..4).map(|_| AtomicUsize::new(0)).collect() };
        let memory = 0x10_1000;
        let end = memory + 0x1000;
        let cell = slot(&pool, memory).expect("slot");
        let set = |generation: u64, taken: u64, cursor: usize, left: usize| {
            let mut s = cell.lock().unwrap_or_else(PoisonError::into_inner);
            s.generation = taken;
            s.capture = Some(Capture { generation, site: 1, cmdbuf: 0, cursor, left });
        };
        set(0, 0, memory + 0x300, 0x300);
        assert!(released(Some(&pool), memory, end, 0).is_none());
        set(3, 3, memory + 0x300, 0x300);
        assert!(matches!(judge(Some(&pool), memory, end, false), Found::Proven(c, 1) if c == memory + 0x300));
        assert!(released(Some(&pool), memory, end, 0) == Some(memory + 0x300));
        assert!(matches!(judge(Some(&pool), memory, end, true), Found::NoCapture));
        set(3, 4, memory + 0x300, 0x300);
        assert!(matches!(judge(Some(&pool), memory, end, true), Found::Stale));
        set(4, 4, memory + 0x300, 0x200);
        assert!(matches!(judge(Some(&pool), memory, end, true), Found::Invalid));
        set(4, 4, end + 0x10, 0x1010);
        assert!(matches!(judge(Some(&pool), memory, end, true), Found::Invalid));
        // Below a known mark only when the cursor is at or below it.
        set(4, 4, memory + 0x300, 0x300);
        assert!(released(Some(&pool), memory, end, memory + 0x200).is_none());
        set(4, 4, memory + 0x300, 0x300);
        assert!(released(Some(&pool), memory, end, memory + 0x800) == Some(memory + 0x300));
    }
}
