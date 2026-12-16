//! `VODKA_DIRECT_ALLOC=1` enables direct GPU buffer allocation for
//! write-combined heap buffer objects. The optional UAV extension is disabled
//! pending staging upload ordering with GPU submissions.
//!
//! Ported from biscuit (`iron-biscuit-bl-rebar`, commits `0f902905` and
//! `3cea2d00`, licence GPL-3.0-or-later), extended with Phase 3 pure-GPU UAV
//! allocation (`VODKA_DIRECT_ALLOC_UAV=1`).
//!
//! **The address.** D3D12 maps a `GPU_UPLOAD` buffer at a driver-chosen
//! address above the title's 40-bit VA space, and a `DEFAULT` UAV buffer has
//! no CPU mapping at all, so the GPU address the title holds (`+0x38`) cannot
//! be a driver mapping. A direct-alloc piece is a piece (`super`): its GPU
//! address lies in slots of the pieces' range reserved for it ([`opened`],
//! beside the streamed slots), a number under 40 bits that every path finds
//! with `super::holds` and answers with the buffer's owned host copy.
//! - For CPU-written `GPU_UPLOAD` ReBAR pieces (`VODKA_DIRECT_ALLOC=1`):
//!   `+0x18` is the buffer's CPU mapping at the same offset. Title memory and
//!   card memory are one: eligible buffers need no staging upload, compare, or
//!   writeback.
//! - For pure GPU-only `DEFAULT` UAV pieces (`VODKA_DIRECT_ALLOC_UAV=1`):
//!   backed by `D3D12_HEAP_TYPE_DEFAULT` with `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`
//!   (avoiding `GPU_UPLOAD` UAV restrictions). Both `+0x18` and `+0x38` hold
//!   the piece's reserved VA (`< 40` bits, unmapped). Admitted strictly to
//!   non-ring, non-initial-data WC-heap UAV buffers (`bind & 0x80 != 0`,
//!   not texture, not readback, not cached, not caller-memory). Ring members
//!   (including taken rings like RT instance rings and `rw_uav3` rings that
//!   the CPU writes under `gbuf_ring_lock_write`) and buffers with initial CPU
//!   data are excluded and fall back to the title's WC-heap cleanly. If the
//!   title ever unexpectedly CPU-locks a `DEFAULT` UAV piece via `tex_lock`,
//!   [`lock_uav_default`] / [`unlock_uav_default`] provide a transient CPU
//!   staging buffer uploaded via the copy queue so it never page-faults.
//!
//! **Which creations.** `gbuf_create_resource` (replaced by `apps/larp`)
//! asks [`make`] before calling the title's `xmem_alloc_gpu_memory`; the
//! candidate under way is `crate::wcheap::rebar_candidate`.
//!
//! `VODKA_DIRECT_ALLOC_CLASSES` (bit 1 = uploaded, bit 2 = rec64 with
//! `VODKA_DIRECT_ALLOC_WIDE=1`; default 1), `VODKA_DIRECT_ALLOC_MAX_MB`
//! (default 1024), `VODKA_DIRECT_ALLOC_UAV_MAX_MB` (default 512), and
//! `VODKA_DIRECT_ALLOC_SLOTS` (default 16, max 64) bound backing allocations
//! and reserved piece VA slots.
//!
//! **Lifetime.** The title frees the memory through its heap's free entry
//! (`xmem_extheap_free_vfn`, detoured by `apps/larp`), which asks [`freed`]
//! first: memory of a direct-alloc buffer (either a ReBAR CPU mapping or a
//! `DEFAULT` UAV piece VA) is released here and never reaches the title's
//! allocator. A piece's units rest until the host submissions started before
//! the free have finished (`super::State::release`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};

use super::{Buffer, BufferKind, LARGE, Piece, PieceKind, SHADOWS, State, UNIT, slot_address, slot_of, state, take_units};
use crate::shadow::Shadow;
use crate::wcheap::RebarCandidate;

/// Default slots of the pieces' range for direct-alloc buffers (16 * 256 MiB = 4 GiB VA).
const DEFAULT_SLOTS: u32 = 16;
/// Maximum configurable slots via `VODKA_DIRECT_ALLOC_SLOTS` (64 * 256 MiB = 16 GiB VA).
const MAX_SLOTS: u32 = 64;
/// Default backing budget in MiB for `VODKA_DIRECT_ALLOC_UAV=1` (`D3D12_HEAP_TYPE_DEFAULT`).
const DEFAULT_UAV_MAX_MB: u64 = 512;
/// A shared direct-alloc buffer's bytes (both ReBAR and DEFAULT UAV slabs).
const SHARED: u64 = 32 << 20;
/// A piece over this many bytes gets a buffer of its own.
const OWN_OVER: u64 = 8 << 20;
/// Bytes at a buffer's end no piece takes (a read rounded past a piece
/// stays inside the buffer).
const TAIL: u64 = 64 << 10;

/// Class bits of `VODKA_DIRECT_ALLOC_CLASSES`.
pub(crate) const UPLOADED: u32 = 1;
pub(crate) const REC64: u32 = 2;
pub(crate) const TAKEN: u32 = 4;

struct Config {
    classes: u32,
    most: u64,
    uav: bool,
    uav_most: u64,
    slots: u32,
    wide: bool,
    stats: bool,
}

fn parse_slots(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .map(|n| n.clamp(1, MAX_SLOTS))
        .unwrap_or(DEFAULT_SLOTS)
}

fn parse_uav_max_mb(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_UAV_MAX_MB)
        .saturating_mul(1 << 20)
}

// A queued consumer may not have a fence yet. Keep UAVs on the normal
// allocation path until staging uploads participate in submission ordering.
fn uav_staging_enabled(requested: bool) -> bool {
    if requested {
        tracing::warn!("ignoring VODKA_DIRECT_ALLOC_UAV: staging uploads lack queue ordering");
    }
    false
}

#[test]
fn requested_uav_staging_stays_disabled() {
    let candidate = RebarCandidate { class: TAKEN, uav_default: true };
    assert!(uav_default_eligible(candidate, 0x80, true));
    assert!(!uav_default_eligible(candidate, 0x80, uav_staging_enabled(true)));
}

pub(crate) fn full_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| full_requested(std::env::var("VODKA_DIRECT_ALLOC_FULL").ok().as_deref()))
}

fn full_requested(value: Option<&str>) -> bool {
    value == Some("1")
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let rebar_on = full_enabled() || std::env::var("VODKA_DIRECT_ALLOC").as_deref() == Ok("1");
            let uav = uav_staging_enabled(std::env::var("VODKA_DIRECT_ALLOC_UAV").as_deref() == Ok("1"));
            if !rebar_on && !uav {
                return None;
            }
            let wide = full_enabled() || std::env::var("VODKA_DIRECT_ALLOC_WIDE").as_deref() == Ok("1");
            let classes = if rebar_on {
                let allowed = if wide { UPLOADED | REC64 } else { UPLOADED };
                std::env::var("VODKA_DIRECT_ALLOC_CLASSES")
                    .ok()
                    .and_then(|v| v.trim().parse::<u32>().ok())
                    .unwrap_or(allowed)
                    & allowed
            } else {
                0
            };
            let most = std::env::var("VODKA_DIRECT_ALLOC_MAX_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(if full_enabled() { 512 } else { 1024 })
                .saturating_mul(1 << 20);
            let uav_most = parse_uav_max_mb(std::env::var("VODKA_DIRECT_ALLOC_UAV_MAX_MB").ok().as_deref());
            let slots = parse_slots(std::env::var("VODKA_DIRECT_ALLOC_SLOTS").ok().as_deref());
            let stats = std::env::var("VODKA_DIRECT_ALLOC_STATS").as_deref() == Ok("1");
            tracing::info!(
                rebar_on,
                classes,
                wide,
                uav,
                slots,
                most_mb = most >> 20,
                uav_most_mb = uav_most >> 20,
                stats,
                "direct-alloc: active (VODKA_DIRECT_ALLOC={rebar_on}, VODKA_DIRECT_ALLOC_UAV={uav}; \
                 bit 1 uploaded, bit 2 rec64 with VODKA_DIRECT_ALLOC_WIDE=1, GPU-only UAV in DEFAULT VRAM)"
            );
            Some(Config { classes, most, uav, uav_most, slots, wide, stats })
        })
        .as_ref()
}

/// Whether the switch is on (read once).
pub fn on() -> bool {
    config().is_some()
}

/// Bytes of addresses the front end reserves past the pieces' range for
/// direct-alloc pieces: 0 with the switch off.
pub fn span() -> usize {
    config().map_or(0, |c| (u64::from(c.slots) * LARGE) as usize)
}

/// The first slot of the pieces' range that is direct-alloc's; `u32::MAX`
/// while none is (every slot the streamed pieces').
static FIRST: AtomicU32 = AtomicU32::new(u32::MAX);

/// The pieces' range was opened with [`span`] bytes past its first
/// `streamed` bytes: the slots from there on are direct-alloc's.
pub fn opened(streamed: usize) {
    if on() {
        FIRST.store((streamed as u64 / LARGE) as u32, Relaxed);
    }
}

/// The first direct-alloc slot (`u32::MAX` while there is none).
pub(super) fn first_slot() -> u32 {
    FIRST.load(Relaxed)
}

fn active() -> Option<&'static Config> {
    let c = config()?;
    (FIRST.load(Relaxed) != u32::MAX).then_some(c)
}

/// The mappings of live direct-alloc buffers: (start, bytes).
static MAP_BOUNDS: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];

fn in_map_bounds(at: usize, start: usize, end: usize) -> bool {
    start <= at && at < end
}

fn publish_map_bounds(maps: &[(usize, usize)]) {
    let start = maps.iter().map(|&(start, _)| start).min().unwrap_or(usize::MAX);
    let end = maps.iter().map(|&(start, size)| start.saturating_add(size)).max().unwrap_or(0);
    MAP_BOUNDS[0].store(start, Relaxed);
    MAP_BOUNDS[1].store(end, Relaxed);
}

static MAPS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Whether `at` lies in a live direct-alloc ReBAR buffer's CPU mapping.
pub fn is_system(at: usize) -> bool {
    if FIRST.load(Relaxed) == u32::MAX {
        return false;
    }
    if full_enabled() && !in_map_bounds(at, MAP_BOUNDS[0].load(Relaxed), MAP_BOUNDS[1].load(Relaxed)) {
        return false;
    }
    MAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(s, n)| at.wrapping_sub(s) < n)
}

/// Whether `at` lies in the reserved VA slots owned by direct-alloc pieces
/// (`slot >= FIRST`). Used to recognize `DEFAULT` UAV piece addresses without
/// touching the pieces mutex on the common path.
#[inline]
fn is_direct_va(at: u64) -> bool {
    let first = FIRST.load(Relaxed);
    first != u32::MAX && super::holds(at, 1) && slot_of(at) >= first
}

/// Counts, per frame since the last [`report`] unless said.
mod n {
    pub(super) const MADE: usize = 0; // by class, 3
    pub(super) const MADE_BYTES: usize = 3; // by class, 3
    pub(super) const FREED: usize = 6;
    pub(super) const FREED_BYTES: usize = 7;
    pub(super) const OFF_CLASS: usize = 8; // a class switched off or excluded
    pub(super) const OVER_BUDGET: usize = 9;
    pub(super) const NO_ROOM: usize = 10;
    pub(super) const READS: usize = 11; // by reader, 6
    pub(super) const READ_BYTES: usize = 17;
    pub(super) const WRITES_TAKEN: usize = 18; // the layer's writes sent to the mapping
    pub(super) const READ_LOCKS: usize = 19;
    pub(super) const WRITE_LOCKS: usize = 20;
    pub(super) const GPU_WRITTEN: usize = 21;
    // Direct-alloc miss breakdown and system-RAM fallback bytes (`VODKA_DIRECT_ALLOC_STATS=1`).
    pub(super) const MISS_UAV: usize = 22;
    pub(super) const MISS_READBACK: usize = 23;
    pub(super) const MISS_CACHED: usize = 24;
    pub(super) const MISS_TEXTURE: usize = 25;
    pub(super) const MISS_SLOT_FULL: usize = 26;
    pub(super) const MISS_BUDGET_FULL: usize = 27;
    pub(super) const MISS_OTHER: usize = 28;
    pub(super) const SYS_RAM_BYTES: usize = 29;
    // Phase 3: pure GPU-only DEFAULT-VRAM UAV direct-alloc (`VODKA_DIRECT_ALLOC_UAV=1`).
    pub(super) const MADE_UAV: usize = 30;
    pub(super) const MADE_UAV_BYTES: usize = 31;
    pub(super) const FREED_UAV: usize = 32;
    pub(super) const FREED_UAV_BYTES: usize = 33;
    pub(super) const UAV_WRITE_LOCKS: usize = 34;
    pub(super) const UAV_READ_LOCKS: usize = 35;
    pub(super) const COUNTS: usize = 36;
}

static FRAME: [AtomicU64; n::COUNTS] = [const { AtomicU64::new(0) }; n::COUNTS];
/// Cumulative totals across the run for `VODKA_DIRECT_ALLOC_STATS=1`.
static TOTAL: [AtomicU64; n::COUNTS] = [const { AtomicU64::new(0) }; n::COUNTS];
/// Live ReBAR pieces, their bytes, and mapped buffers (now, not per frame).
static LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Live DEFAULT UAV pieces, their bytes, and DEFAULT buffers (now, not per frame).
static LIVE_UAV: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Monotonic epoch bumped whenever a `BufferKind::UavDefault` backing buffer
/// is created or dropped, so `crate::memory` can pre-map live `UavDefault`
/// sections in the BDA directory before shaders dereference pointers to them.
static UAV_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Current `UavDefault` buffer topology epoch (0 when no `UavDefault` buffer
/// has ever been created).
#[inline]
pub(crate) fn uav_epoch() -> u64 {
    UAV_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// Section-start addresses (`LARGE`-stepped) for an iterator of `(slot, slots, kind)`.
fn uav_section_starts_for(base: u64, entries: impl IntoIterator<Item = (u32, u32, BufferKind)>) -> Vec<u64> {
    let mut out = Vec::new();
    for (slot, slots, kind) in entries {
        if kind != BufferKind::UavDefault {
            continue;
        }
        let start = base + u64::from(slot) * LARGE;
        for k in 0..slots {
            out.push(start + u64::from(k) * LARGE);
        }
    }
    out
}

/// Section-start addresses (`LARGE`-stepped) of all currently live
/// `BufferKind::UavDefault` buffers, for `crate::memory` pre-mapping.
pub(crate) fn uav_section_starts() -> Vec<u64> {
    let g = state();
    let Some(s) = g.as_ref() else {
        return Vec::new();
    };
    let base = super::RANGE[0].load(Relaxed);
    uav_section_starts_for(base, s.buffers.iter().map(|(&slot, b)| (slot, b.slots, b.kind)))
}
static BACKING: AtomicU64 = AtomicU64::new(0);
static UAV_BACKING: AtomicU64 = AtomicU64::new(0);

/// Transient CPU staging lock over a `DEFAULT` UAV piece (fallback if the title
/// unexpectedly calls `tex_lock` on one).
struct UavLock {
    _buf: Box<[u8]>,
    address: u64,
    id: u64,
    offset: u64,
    len: usize,
}

static UAV_LOCKS: Mutex<Option<HashMap<usize, UavLock>>> = Mutex::new(None);
static UAV_LOCKS_OPEN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn reserve_backing(bytes: u64, limit: u64) -> Option<windows::core::IUnknown> {
    let reservation = crate::hostmem::reserve(&BACKING, bytes, limit);
    if reservation.is_none() {
        add(n::OVER_BUDGET, 1);
    }
    reservation
}

pub(crate) fn reserve_uav_backing(bytes: u64, limit: u64) -> Option<windows::core::IUnknown> {
    let reservation = crate::hostmem::reserve(&UAV_BACKING, bytes, limit);
    if reservation.is_none() {
        add(n::OVER_BUDGET, 1);
    }
    reservation
}

fn allocation_eligible(class: u32, bind: u16, wide: bool) -> bool {
    (class == UPLOADED && bind & 0x180 == 0) || (wide && class == REC64 && bind & 0x80 == 0)
}

fn uav_default_eligible(candidate: RebarCandidate, bind: u16, uav_enabled: bool) -> bool {
    uav_enabled && candidate.uav_default && bind & 0x80 != 0
}

fn add(i: usize, v: u64) {
    FRAME[i].fetch_add(v, Relaxed);
    TOTAL[i].fetch_add(v, Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoomErr {
    SlotFull,
    BudgetFull,
    Other,
}

fn record_classify_miss(miss: crate::wcheap::RebarMiss, len: usize) {
    use crate::wcheap::RebarMiss;
    let bucket = match miss {
        RebarMiss::Uav => n::MISS_UAV,
        RebarMiss::Readback => n::MISS_READBACK,
        RebarMiss::Cached => n::MISS_CACHED,
        RebarMiss::Texture => n::MISS_TEXTURE,
        RebarMiss::NoCreation | RebarMiss::CallerMemory => n::MISS_OTHER,
    };
    add(bucket, 1);
    add(n::SYS_RAM_BYTES, len as u64);
}

/// The creation under way on this thread allocates `len` bytes for buffer
/// object `object` (its vtable, bind):
/// - If `VODKA_DIRECT_ALLOC_UAV=1` and the creation is a pure GPU-only UAV
///   buffer (`uav_default_eligible`), allocates in `D3D12_HEAP_TYPE_DEFAULT`
///   (`ALLOW_UNORDERED_ACCESS`) and returns `(address as usize, address)`.
/// - Else if `VODKA_DIRECT_ALLOC=1` and the creation is an eligible CPU-written
///   buffer (`allocation_eligible`), allocates in `D3D12_HEAP_TYPE_GPU_UPLOAD`
///   and returns `(cpu_mapping, address)`.
/// - Otherwise returns `None` to fall back to the title's allocator.
pub fn make(object: usize, vtable: usize, len: usize, bind: u16) -> Option<(usize, u64)> {
    let config = active()?;
    let candidate = match crate::wcheap::rebar_candidate() {
        Ok(c) => c,
        Err(miss) => {
            record_classify_miss(miss, len);
            return None;
        }
    };
    let is_uav = uav_default_eligible(candidate, bind, config.uav);
    let is_rebar = !is_uav && config.classes & candidate.class != 0 && allocation_eligible(candidate.class, bind, config.wide);
    if !is_uav && !is_rebar {
        add(n::OFF_CLASS, 1);
        if candidate.class == TAKEN || bind & 0x180 != 0 {
            add(n::MISS_UAV, 1);
        } else {
            add(n::MISS_OTHER, 1);
        }
        add(n::SYS_RAM_BYTES, len as u64);
        return None;
    }
    let Some(plen) = (len as u64).max(1).checked_next_multiple_of(UNIT) else {
        add(n::MISS_OTHER, 1);
        add(n::SYS_RAM_BYTES, len as u64);
        return None;
    };
    if is_uav {
        let made = {
            let mut g = state();
            let s = g.get_or_insert_with(State::default);
            s.settle();
            match room_uav_default(s, plen, config.uav_most) {
                Ok((slot, offset)) => {
                    let address = slot_address(slot) + offset;
                    let system = address as usize;
                    s.next_id += 1;
                    let id = s.next_id;
                    s.pieces.insert(
                        address,
                        Piece {
                            id,
                            slot,
                            offset,
                            len: plen,
                            system,
                            used: len,
                            object,
                            bind,
                            kind: super::kind_of(vtable),
                            written: false,
                            span: None,
                            direct: PieceKind::UavDefault,
                            #[cfg(feature = "diagnostics")]
                            bound: false,
                        },
                    );
                    // A remade object's old direct-alloc piece stays until its memory is freed.
                    s.by_object.insert(object, address);
                    LIVE_UAV[0].fetch_add(1, Relaxed);
                    LIVE_UAV[1].fetch_add(plen, Relaxed);
                    Ok((system, address))
                }
                Err(err) => Err(err),
            }
        };
        return match made {
            Ok(m) => {
                add(n::MADE_UAV, 1);
                add(n::MADE_UAV_BYTES, plen);
                Some(m)
            }
            Err(err) => {
                add(n::NO_ROOM, 1);
                match err {
                    RoomErr::SlotFull => add(n::MISS_SLOT_FULL, 1),
                    RoomErr::BudgetFull => add(n::MISS_BUDGET_FULL, 1),
                    RoomErr::Other => add(n::MISS_OTHER, 1),
                }
                add(n::SYS_RAM_BYTES, len as u64);
                None
            }
        };
    }
    let ci = candidate.class.trailing_zeros() as usize;
    let made = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.settle();
        match room(s, plen, config.most, false) {
            Ok((slot, offset, map)) => {
                let address = slot_address(slot) + offset;
                let system = map + offset as usize;
                s.next_id += 1;
                let id = s.next_id;
                s.pieces.insert(
                    address,
                    Piece {
                        id,
                        slot,
                        offset,
                        len: plen,
                        system,
                        used: len,
                        object,
                        bind,
                        kind: super::kind_of(vtable),
                        written: false,
                        span: None,
                        direct: PieceKind::Rebar,
                        #[cfg(feature = "diagnostics")]
                        bound: false,
                    },
                );
                for part in system / super::REACH..=(system + len.max(1) - 1) / super::REACH {
                    s.by_system.entry(part).or_default().push(address);
                }
                // A remade object's old ReBAR piece stays until its memory is freed.
                s.by_object.insert(object, address);
                LIVE[0].fetch_add(1, Relaxed);
                LIVE[1].fetch_add(plen, Relaxed);
                Ok((system, address))
            }
            Err(err) => Err(err),
        }
    };
    match made {
        Ok(m) => {
            add(n::MADE + ci, 1);
            add(n::MADE_BYTES + ci, plen);
            Some(m)
        }
        Err(err) => {
            add(n::NO_ROOM, 1);
            match err {
                RoomErr::SlotFull => add(n::MISS_SLOT_FULL, 1),
                RoomErr::BudgetFull => add(n::MISS_BUDGET_FULL, 1),
                RoomErr::Other => add(n::MISS_OTHER, 1),
            }
            add(n::SYS_RAM_BYTES, len as u64);
            None
        }
    }
}

/// Reserve `slots` consecutive free slots in the direct-alloc range `[FIRST, total)`.
fn alloc_slots(s: &mut State, slots: u32) -> Result<u32, RoomErr> {
    let total = (super::RANGE[1].load(Relaxed) / LARGE) as usize;
    if s.taken.len() < total {
        s.taken.resize(total, false);
    }
    let first = FIRST.load(Relaxed) as usize;
    let mut run = 0;
    for i in first..total {
        run = if s.taken[i] { 0 } else { run + 1 };
        if run == slots as usize {
            return Ok((i + 1 - slots as usize) as u32);
        }
    }
    Err(RoomErr::SlotFull)
}

/// Room for a direct-alloc ReBAR piece of `len` bytes: its slot, offset, and its
/// buffer's mapping.
fn room(s: &mut State, len: u64, limit: u64, vertex: bool) -> Result<(u32, u64, usize), RoomErr> {
    if len > OWN_OVER {
        let size = len
            .checked_add(TAIL)
            .and_then(|v| v.checked_next_multiple_of(1 << 16))
            .ok_or(RoomErr::Other)?;
        let slots = u32::try_from(size.div_ceil(LARGE)).map_err(|_| RoomErr::SlotFull)?;
        let slot = new_buffer(s, slots, size, false, limit, vertex)?;
        let map = match s.buffers.get(&slot).map(|b| b.kind) {
            Some(BufferKind::Rebar(map)) => map,
            _ => return Err(RoomErr::Other),
        };
        return Ok((slot, 0, map));
    }
    let n = (len / UNIT) as u32;
    let mut found = None;
    for (&slot, b) in &mut s.buffers {
        let (Some(map), Some(free)) = (rebar_map(b.kind, vertex), b.free.as_mut()) else { continue };
        if let Some(first) = take_units(free, n) {
            found = Some((slot, first, map));
            break;
        }
    }
    let (slot, first, map) = match found {
        Some(f) => f,
        None => {
            let slot = new_buffer(s, 1, SHARED, true, limit, vertex)?;
            let b = s.buffers.get_mut(&slot).ok_or(RoomErr::Other)?;
            let map = rebar_map(b.kind, vertex).ok_or(RoomErr::Other)?;
            let free = b.free.as_mut().ok_or(RoomErr::Other)?;
            (slot, take_units(free, n).ok_or(RoomErr::Other)?, map)
        }
    };
    Ok((slot, u64::from(first) * UNIT, map))
}

/// Room for a direct-alloc `DEFAULT` UAV piece of `len` bytes: its slot and offset.
fn room_uav_default(s: &mut State, len: u64, limit: u64) -> Result<(u32, u64), RoomErr> {
    if len > OWN_OVER {
        let size = len
            .checked_add(TAIL)
            .and_then(|v| v.checked_next_multiple_of(1 << 16))
            .ok_or(RoomErr::Other)?;
        let slots = u32::try_from(size.div_ceil(LARGE)).map_err(|_| RoomErr::SlotFull)?;
        let slot = new_uav_buffer(s, slots, size, false, limit)?;
        return Ok((slot, 0));
    }
    let n = (len / UNIT) as u32;
    let mut found = None;
    for (&slot, b) in &mut s.buffers {
        if b.kind != BufferKind::UavDefault {
            continue;
        }
        let Some(free) = b.free.as_mut() else { continue };
        if let Some(first) = take_units(free, n) {
            found = Some((slot, first));
            break;
        }
    }
    let (slot, first) = match found {
        Some(f) => f,
        None => {
            let slot = new_uav_buffer(s, 1, SHARED, true, limit)?;
            let b = s.buffers.get_mut(&slot).ok_or(RoomErr::Other)?;
            let free = b.free.as_mut().ok_or(RoomErr::Other)?;
            (slot, take_units(free, n).ok_or(RoomErr::Other)?)
        }
    };
    Ok((slot, u64::from(first) * UNIT))
}

/// A direct-alloc buffer of `slots` slots and `size` bytes in CPU-mapped
/// card memory (`D3D12_HEAP_TYPE_GPU_UPLOAD`), its host copy object over its
/// slots' addresses; `shared` with all its units free.
fn rebar_map(kind: BufferKind, vertex: bool) -> Option<usize> {
    match kind {
        BufferKind::Rebar(map) if !vertex => Some(map),
        BufferKind::VertexRebar(map) if vertex => Some(map),
        _ => None,
    }
}

pub(super) fn vertex_room(s: &mut State, len: u64, bind: u16) -> Option<(u32, u64, Option<crate::sparse::Span>)> {
    if !full_enabled() || len > 4 << 20 || bind & 0x180 != 0 {
        return None;
    }
    active()?;
    static LIMIT: OnceLock<u64> = OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VODKA_DIRECT_VCOPY_MAX_MB").ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
    });
    let (slot, offset, _) = room(s, len, limit, true).ok()?;
    Some((slot, offset, None))
}

static VERTEX_BACKING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn reserve_vertex_backing(bytes: u64, limit: u64) -> Option<windows::core::IUnknown> {
    crate::hostmem::reserve(&VERTEX_BACKING, bytes, limit)
}

fn new_buffer(s: &mut State, slots: u32, size: u64, shared: bool, limit: u64, vertex: bool) -> Result<u32, RoomErr> {
    let slot = alloc_slots(s, slots)?;
    let host = crate::host::host().ok_or(RoomErr::Other)?;
    let over_before = FRAME[n::OVER_BUDGET].load(Relaxed);
    let Some((resource, data)) =
        host.card_mapped_buffer_budgeted(
            if vertex { crate::hostmem::Pool::Geometry } else { crate::hostmem::Pool::Copies },
            size, vertex, Some(limit), vertex,
        )
    else {
        let over_after = FRAME[n::OVER_BUDGET].load(Relaxed);
        return Err(if over_after > over_before || BACKING.load(Relaxed).saturating_add(size) > limit {
            RoomErr::BudgetFull
        } else {
            RoomErr::Other
        });
    };
    let start = slot_address(slot);
    crate::host::name(&resource, || format!("direct-alloc pieces {start:#x}+{size:#x}"));
    let shadow = std::sync::Arc::new(Shadow::pieces(resource.clone(), start, size));
    {
        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
        for i in slot..slot + slots {
            s.taken[i as usize] = true;
            if let Some(e) = shadows.get_mut(i as usize) {
                *e = Some(shadow.clone());
            }
        }
        crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
    }
    if !vertex {
        let mut maps = MAPS.write().unwrap_or_else(|e| e.into_inner());
        maps.push((data as usize, size as usize));
        if full_enabled() {
            publish_map_bounds(&maps);
        }
    }
    let free = shared.then(|| std::collections::BTreeMap::from([(0u32, ((size - TAIL) / UNIT) as u32)]));
    let kind = if vertex { BufferKind::VertexRebar(data as usize) } else { BufferKind::Rebar(data as usize) };
    s.buffers.insert(slot, Buffer { resource, slots, free, sparse: None, kind });
    if !vertex {
        LIVE[2].fetch_add(1, Relaxed);
    }
    Ok(slot)
}

/// A direct-alloc UAV buffer of `slots` slots and `size` bytes in device-local
/// card memory (`D3D12_HEAP_TYPE_DEFAULT` + `ALLOW_UNORDERED_ACCESS`), its host
/// copy object over its slots' addresses; `shared` with all its units free.
fn new_uav_buffer(s: &mut State, slots: u32, size: u64, shared: bool, limit: u64) -> Result<u32, RoomErr> {
    if full_enabled() && !crate::cardmem::may_place(size) {
        return Err(RoomErr::BudgetFull);
    }
    let slot = alloc_slots(s, slots)?;
    let host = crate::host::host().ok_or(RoomErr::Other)?;
    let over_before = FRAME[n::OVER_BUDGET].load(Relaxed);
    let Some(resource) = host.uav_buffer_budgeted(crate::hostmem::Pool::Copies, size, Some(limit)) else {
        let over_after = FRAME[n::OVER_BUDGET].load(Relaxed);
        return Err(if over_after > over_before || UAV_BACKING.load(Relaxed).saturating_add(size) > limit {
            RoomErr::BudgetFull
        } else {
            RoomErr::Other
        });
    };
    let start = slot_address(slot);
    crate::host::name(&resource, || format!("direct-alloc uav pieces {start:#x}+{size:#x}"));
    let shadow = std::sync::Arc::new(Shadow::pieces(resource.clone(), start, size));
    {
        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
        for i in slot..slot + slots {
            s.taken[i as usize] = true;
            if let Some(e) = shadows.get_mut(i as usize) {
                *e = Some(shadow.clone());
            }
        }
        crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
    }
    let free = shared.then(|| std::collections::BTreeMap::from([(0u32, ((size - TAIL) / UNIT) as u32)]));
    s.buffers.insert(slot, Buffer { resource, slots, free, sparse: None, kind: BufferKind::UavDefault });
    LIVE_UAV[2].fetch_add(1, Relaxed);
    UAV_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    Ok(slot)
}

/// A direct-alloc buffer of its own is dropped (`super::State::settle`): its
/// mapping (if ReBAR) is no memory of ours any more.
pub(super) fn dropped(b: &Buffer) {
    match b.kind {
        BufferKind::Rebar(map) => {
            let mut maps = MAPS.write().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = maps.iter().position(|&(s, _)| s == map) {
                maps.swap_remove(i);
                if full_enabled() {
                    publish_map_bounds(&maps);
                }
                LIVE[2].fetch_sub(1, Relaxed);
            }
        }
        BufferKind::UavDefault => {
            LIVE_UAV[2].fetch_sub(1, Relaxed);
            UAV_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        BufferKind::Streamed | BufferKind::VertexRebar(_) => {}
    }
}

/// The title frees memory at `at` through its heap's free entry: true if
/// it is a direct-alloc buffer's (ReBAR CPU mapping or DEFAULT UAV piece VA;
/// its piece is released here and the title's allocator must not hear of it).
pub fn freed(at: usize) -> bool {
    if is_system(at) {
        let mut g = state();
        if let Some(s) = g.as_mut() {
            let found = s
                .meeting(at, at + 1)
                .into_iter()
                .find(|a| s.pieces.get(a).is_some_and(|p| p.is_rebar() && p.system == at));
            if let Some(address) = found
                && let Some(p) = s.pieces.get(&address)
            {
                let len = p.len;
                s.release(address);
                add(n::FREED, 1);
                add(n::FREED_BYTES, len);
                LIVE[0].fetch_sub(1, Relaxed);
                LIVE[1].fetch_sub(len, Relaxed);
            }
        }
        return true;
    }
    let va = at as u64;
    if is_direct_va(va) {
        let mut g = state();
        if let Some(s) = g.as_mut()
            && let Some(p) = s.pieces.get(&va)
            && p.is_uav_default()
        {
            let len = p.len;
            s.release(va);
            add(n::FREED_UAV, 1);
            add(n::FREED_UAV_BYTES, len);
            add(n::FREED, 1);
            add(n::FREED_BYTES, len);
            LIVE_UAV[0].fetch_sub(1, Relaxed);
            LIVE_UAV[1].fetch_sub(len, Relaxed);
        }
        return true;
    }
    false
}

/// Fallback for `tex_lock`: if `ptr` points into a `DEFAULT` UAV piece (whose
/// `+0x18` is an unmapped reserved piece VA), allocate a transient CPU staging
/// buffer so the title never page-faults, and upload it on [`unlock_uav_default`].
pub fn lock_uav_default(ptr: u64, len: usize, read: bool) -> Option<usize> {
    if len == 0 || !is_direct_va(ptr) {
        return None;
    }
    let (address, id, offset, upload_len) = {
        let g = state();
        let (a, p) = g.as_ref()?.at(ptr)?;
        if !p.is_uav_default() {
            return None;
        }
        let offset = ptr - *a;
        let upload_len = (len as u64).min(p.len.saturating_sub(offset)) as usize;
        (*a, p.id, offset, upload_len)
    };
    let mut buf = vec![0u8; len.max(1)].into_boxed_slice();
    let raw = buf.as_mut_ptr() as usize;
    let entry = UavLock { _buf: buf, address, id, offset, len: upload_len };
    UAV_LOCKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(raw, entry);
    UAV_LOCKS_OPEN.fetch_add(1, Relaxed);
    if read {
        add(n::UAV_READ_LOCKS, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                "direct-alloc uav: unexpected CPU read lock on a DEFAULT UAV piece; returning zeroed staging buffer (said once)"
            );
        });
    } else {
        add(n::UAV_WRITE_LOCKS, 1);
    }
    Some(raw)
}

/// Close a transient CPU staging lock opened by [`lock_uav_default`]. If
/// `write` is true, uploads the staged bytes to the `DEFAULT` UAV piece via
/// the copy queue before dropping the staging buffer.
pub(crate) fn unlock_uav_default(ptr: usize, write: bool) -> bool {
    if UAV_LOCKS_OPEN.load(Relaxed) == 0 {
        return false;
    }
    let entry = {
        let mut g = UAV_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|m| m.remove(&ptr))
    };
    let Some(entry) = entry else {
        return false;
    };
    UAV_LOCKS_OPEN.fetch_sub(1, Relaxed);
    if write && entry.len > 0 {
        // `go_up` uploads on the copy queue, which only waits on tile mappings
        // (`copies_behind_tiles`), not on prior graphics/compute submissions.
        // Wait for prior GPU work to finish so this fallback upload cannot race
        // earlier shader writes to the same `DEFAULT` UAV piece.
        crate::host::wait_gpu_idle();
        super::go_up(entry.address, entry.id, ptr, entry.len, entry.offset);
    }
    drop(entry);
    true
}

/// The layer read `len` bytes of a direct-alloc piece through its mapping
/// (`super::readable`).
pub(super) fn read(reader: super::Reader, len: u64) {
    add(n::READS + reader as usize, 1);
    add(n::READ_BYTES, len);
}

/// Shaders were declared to write a direct-alloc ReBAR piece.
pub(super) fn gpu_written() {
    add(n::GPU_WRITTEN, 1);
}

/// Where the layer's own write or copy at `at` goes, for a CPU-mapped
/// direct-alloc ReBAR piece's address: its mapping (counted); `None` for
/// `DEFAULT` UAV pieces (no CPU mapping) and any other address.
pub(crate) fn system_of(at: u64) -> Option<u64> {
    if FIRST.load(Relaxed) == u32::MAX || !super::holds(at, 1) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(at)?;
    if !p.is_rebar() {
        return None;
    }
    add(n::WRITES_TAKEN, 1);
    Some(p.system as u64 + (at - a))
}

/// A lock of the title's opened on direct-alloc ReBAR memory (`crate::wcheap::locked`):
/// counted, a read lock apart.
pub(crate) fn locked(read: bool) {
    add(if read { n::READ_LOCKS } else { n::WRITE_LOCKS }, 1);
}

/// Snapshot of cumulative direct-alloc counters (`VODKA_DIRECT_ALLOC_STATS=1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    pub hits_uploaded: u64,
    pub hits_rec64: u64,
    pub hits_taken: u64,
    pub hits_uav_default: u64,
    pub rebar_bytes: u64,
    pub uav_default_bytes: u64,
    pub sys_ram_bytes: u64,
    pub miss_uav: u64,
    pub miss_readback: u64,
    pub miss_cached: u64,
    pub miss_texture: u64,
    pub miss_slot_full: u64,
    pub miss_budget_full: u64,
    pub miss_other: u64,
    pub uav_write_locks: u64,
    pub uav_read_locks: u64,
}

pub(crate) fn stats_snapshot() -> StatsSnapshot {
    let t = |i: usize| TOTAL[i].load(Relaxed);
    StatsSnapshot {
        hits_uploaded: t(n::MADE),
        hits_rec64: t(n::MADE + 1),
        hits_taken: t(n::MADE + 2),
        hits_uav_default: t(n::MADE_UAV),
        rebar_bytes: t(n::MADE_BYTES) + t(n::MADE_BYTES + 1) + t(n::MADE_BYTES + 2),
        uav_default_bytes: t(n::MADE_UAV_BYTES),
        sys_ram_bytes: t(n::SYS_RAM_BYTES),
        miss_uav: t(n::MISS_UAV),
        miss_readback: t(n::MISS_READBACK),
        miss_cached: t(n::MISS_CACHED),
        miss_texture: t(n::MISS_TEXTURE),
        miss_slot_full: t(n::MISS_SLOT_FULL),
        miss_budget_full: t(n::MISS_BUDGET_FULL),
        miss_other: t(n::MISS_OTHER),
        uav_write_locks: t(n::UAV_WRITE_LOCKS),
        uav_read_locks: t(n::UAV_READ_LOCKS),
    }
}

/// The second's line (`crate::host`), when direct-alloc is active and
/// `VODKA_DIRECT_ALLOC_STATS=1` (or diagnostics builds).
pub(crate) fn report(frames: f64) {
    let Some(cfg) = config() else {
        return;
    };
    if !cfg.stats && !cfg!(feature = "diagnostics") {
        return;
    }
    let c: [u64; n::COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let f = |v: u64| v as f64 / frames.max(1.0);
    let mb = |v: u64| v as f64 / 1e6 / frames.max(1.0);
    let live = LIVE.each_ref().map(|v| v.load(Relaxed));
    let live_uav = LIVE_UAV.each_ref().map(|v| v.load(Relaxed));
    let tot = stats_snapshot();
    let tot_hits = tot.hits_uploaded + tot.hits_rec64 + tot.hits_taken + tot.hits_uav_default;
    let tot_misses = tot.miss_uav
        + tot.miss_readback
        + tot.miss_cached
        + tot.miss_texture
        + tot.miss_slot_full
        + tot.miss_budget_full
        + tot.miss_other;
    tracing::info!(
        "direct-alloc stats: total hits {} (uploaded {}, rec64 {}, taken {}, uav_default {}) \
         {:.1} MB ReBAR + {:.1} MB DEFAULT vs {:.1} MB sysRAM; \
         misses {} (uav {}, readback {}, cached {}, texture {}, slot_full {}, budget_full {}, other {}); \
         per frame: made {:.1} uploaded ({:.3} MB), {:.1} rec64 ({:.3} MB), {:.1} uav_default ({:.3} MB), \
         freed {:.1} ({:.3} MB, uav {:.1} / {:.3} MB); \
         reads {:.1} ({:.3} MB), writes {:.1}, locks {:.1}W/{:.1}R (uav {}W/{}R), shader_writes {:.1}; \
         live {} rebar ({:.1} MB in {} slabs) + {} uav ({:.1} MB in {} slabs, slots={}), \
         {:.1} MB ReBAR + {:.1} MB UAV backing",
        tot_hits,
        tot.hits_uploaded,
        tot.hits_rec64,
        tot.hits_taken,
        tot.hits_uav_default,
        tot.rebar_bytes as f64 / 1e6,
        tot.uav_default_bytes as f64 / 1e6,
        tot.sys_ram_bytes as f64 / 1e6,
        tot_misses,
        tot.miss_uav,
        tot.miss_readback,
        tot.miss_cached,
        tot.miss_texture,
        tot.miss_slot_full,
        tot.miss_budget_full,
        tot.miss_other,
        f(c[n::MADE]),
        mb(c[n::MADE_BYTES]),
        f(c[n::MADE + 1]),
        mb(c[n::MADE_BYTES + 1]),
        f(c[n::MADE_UAV]),
        mb(c[n::MADE_UAV_BYTES]),
        f(c[n::FREED]),
        mb(c[n::FREED_BYTES]),
        f(c[n::FREED_UAV]),
        mb(c[n::FREED_UAV_BYTES]),
        f((0..6).map(|i| c[n::READS + i]).sum()),
        mb(c[n::READ_BYTES]),
        f(c[n::WRITES_TAKEN]),
        f(c[n::WRITE_LOCKS]),
        f(c[n::READ_LOCKS]),
        tot.uav_write_locks,
        tot.uav_read_locks,
        f(c[n::GPU_WRITTEN]),
        live[0],
        live[1] as f64 / 1e6,
        live[2],
        live_uav[0],
        live_uav[1] as f64 / 1e6,
        live_uav[2],
        cfg.slots,
        BACKING.load(Relaxed) as f64 / 1e6,
        UAV_BACKING.load(Relaxed) as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_SLOTS, DEFAULT_UAV_MAX_MB, MAX_SLOTS, REC64, TAKEN, UPLOADED, parse_slots, parse_uav_max_mb,
        uav_default_eligible,
    };
    use crate::wcheap::{
        RebarCandidate, RebarMiss, create_ended, creating, object_rings_making, rebar_candidate, rebar_class,
        rebar_classify, ring_filling, taken_rings_making,
    };

    fn class(bind: u16, mem_flags: u16, allocates: bool) -> Option<u32> {
        creating(bind, mem_flags, allocates, false);
        let c = rebar_class();
        create_ended(false);
        c
    }

    fn classify(bind: u16, mem_flags: u16, allocates: bool) -> Result<u32, RebarMiss> {
        creating(bind, mem_flags, allocates, false);
        let c = rebar_classify();
        create_ended(false);
        c
    }

    fn candidate(bind: u16, mem_flags: u16, allocates: bool, initial_data: bool) -> Result<RebarCandidate, RebarMiss> {
        creating(bind, mem_flags, allocates, initial_data);
        let c = rebar_candidate();
        create_ended(false);
        c
    }

    #[test]
    fn direct_alloc_classifies_cpu_gpu_and_rebar_buffers() {
        // CPU-written WC-heap vertex/constant buffers -> UPLOADED (ReBAR eligible).
        assert_eq!(class(0x1, 0x0, true), Some(UPLOADED));
        assert_eq!(class(0x4, 0x1, true), Some(UPLOADED));
        // GPU-write bind outside rings -> TAKEN.
        assert_eq!(class(0x80, 0x0, true), Some(TAKEN));
        assert_eq!(class(0x104, 0x0, true), Some(TAKEN));
        // Caller-provided memory, non-WC heap (CPU cached), texture, readback mark -> specific RebarMiss.
        assert_eq!(classify(0x1, 0x0, false), Err(RebarMiss::CallerMemory));
        assert_eq!(classify(0x1, 0x2, true), Err(RebarMiss::Cached));
        assert_eq!(classify(0x1, 0x980, true), Err(RebarMiss::Texture));
        assert_eq!(classify(0x1, 0x10, true), Err(RebarMiss::Readback));
        // Mirrored ring member with GPU-write bind -> Uav miss; regular uploaded ring member -> UPLOADED.
        ring_filling(true);
        assert_eq!(classify(0x80, 0x0, true), Err(RebarMiss::Uav));
        assert_eq!(class(0x1, 0x0, true), Some(UPLOADED));
        // rec64 ring -> REC64.
        object_rings_making(true);
        assert_eq!(class(0x108, 0x0, true), Some(REC64));
        object_rings_making(false);
        // Taken ring GPU-write members -> TAKEN.
        taken_rings_making(true);
        assert_eq!(class(0x80, 0x0, true), Some(TAKEN));
        taken_rings_making(false);
        ring_filling(false);
        // No creation under way -> NoCreation.
        assert_eq!(rebar_classify(), Err(RebarMiss::NoCreation));
        assert_eq!(rebar_class(), None);
    }

    #[test]
    fn allocation_excludes_gpu_write_candidates() {
        // Default mode (wide = false): only UPLOADED without UAV/copy-dest.
        assert!(super::allocation_eligible(UPLOADED, 0x4, false));
        assert!(!super::allocation_eligible(UPLOADED, 0x102, false));
        assert!(!super::allocation_eligible(UPLOADED, 0x80, false));
        assert!(!super::allocation_eligible(REC64, 0x108, false));
        assert!(!super::allocation_eligible(TAKEN, 0x104, false));
        // Wide mode (VODKA_DIRECT_ALLOC_WIDE=1): admits REC64 (copy-dest 0x100 unused by GPU),
        // still excludes UAV (0x80) and TAKEN.
        assert!(super::allocation_eligible(REC64, 0x108, true));
        assert!(!super::allocation_eligible(REC64, 0x188, true));
        assert!(!super::allocation_eligible(TAKEN, 0x104, true));
    }

    #[test]
    fn slots_parser_clamps_and_defaults() {
        assert_eq!(parse_slots(None), DEFAULT_SLOTS);
        assert_eq!(parse_slots(Some("")), DEFAULT_SLOTS);
        assert_eq!(parse_slots(Some("bad")), DEFAULT_SLOTS);
        assert_eq!(parse_slots(Some("0")), 1);
        assert_eq!(parse_slots(Some("32")), 32);
        assert_eq!(parse_slots(Some("64")), 64);
        assert_eq!(parse_slots(Some("999")), MAX_SLOTS);
    }

    #[test]
    fn stats_record_classify_misses_and_bytes() {
        let before = super::stats_snapshot();
        super::record_classify_miss(RebarMiss::Uav, 4096);
        super::record_classify_miss(RebarMiss::Readback, 2048);
        super::record_classify_miss(RebarMiss::Cached, 1024);
        super::record_classify_miss(RebarMiss::Texture, 8192);
        super::record_classify_miss(RebarMiss::CallerMemory, 512);
        let after = super::stats_snapshot();
        assert_eq!(after.miss_uav - before.miss_uav, 1);
        assert_eq!(after.miss_readback - before.miss_readback, 1);
        assert_eq!(after.miss_cached - before.miss_cached, 1);
        assert_eq!(after.miss_texture - before.miss_texture, 1);
        assert_eq!(after.miss_other - before.miss_other, 1);
        assert_eq!(after.sys_ram_bytes - before.sys_ram_bytes, 4096 + 2048 + 1024 + 8192 + 512);
    }

    #[test]
    fn backing_reservation_survives_other_references() -> Result<(), &'static str> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        static USED: AtomicU64 = AtomicU64::new(0);
        let slab = super::SHARED;
        assert!(crate::hostmem::reserve(&USED, slab, slab - 1).is_none());
        let tag = crate::hostmem::reserve(&USED, slab, slab).ok_or("exact fit rejected")?;
        let retained = tag.clone();
        drop(tag);
        assert_eq!(USED.load(Relaxed), slab);
        assert!(crate::hostmem::reserve(&USED, 1, slab).is_none());
        drop(retained);
        assert_eq!(USED.load(Relaxed), 0);
        assert!(crate::hostmem::reserve(&USED, slab, slab).is_some());
        Ok(())
    }

    #[test]
    fn concurrent_backing_reservations_share_the_cap() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        static USED: AtomicU64 = AtomicU64::new(0);
        let start = Barrier::new(2);
        let finish = Barrier::new(2);
        let winners = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    start.wait();
                    let reservation = crate::hostmem::reserve(&USED, super::SHARED, super::SHARED);
                    if reservation.is_some() {
                        winners.fetch_add(1, Relaxed);
                    }
                    finish.wait();
                    drop(reservation);
                });
            }
        });
        assert_eq!(winners.load(Relaxed), 1);
        assert_eq!(USED.load(Relaxed), 0);
    }

    #[test]
    fn uav_default_classifies_only_pure_gpu_non_ring_uavs() {
        // Non-ring, no initial CPU data, WC-heap UAV bind -> uav_default eligible.
        assert_eq!(
            candidate(0x80, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: true })
        );
        assert_eq!(
            candidate(0x88, 0x1, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: true })
        );
        assert_eq!(
            candidate(0x188, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: true })
        );
        assert_eq!(
            candidate(0x84, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: true })
        );

        // Initial CPU data -> excluded from unmapped DEFAULT UAV direct-alloc.
        assert_eq!(
            candidate(0x80, 0x0, true, true),
            Ok(RebarCandidate { class: TAKEN, uav_default: false })
        );

        // Copy-destination without UAV bit -> not a UAV buffer.
        assert_eq!(
            candidate(0x104, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: false })
        );
        assert_eq!(
            candidate(0x108, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: false })
        );

        // Taken ring UAV (e.g. RT instance ring / rw_uav3 ring) -> CPU-written under ring lock, excluded.
        ring_filling(true);
        taken_rings_making(true);
        assert_eq!(
            candidate(0x80, 0x0, true, false),
            Ok(RebarCandidate { class: TAKEN, uav_default: false })
        );
        taken_rings_making(false);
        // Non-taken ring UAV -> Uav miss.
        assert_eq!(candidate(0x80, 0x0, true, false), Err(RebarMiss::Uav));
        ring_filling(false);

        // Non-WC, readback, texture, caller-memory UAV -> rejected.
        assert_eq!(candidate(0x80, 0x2, true, false), Err(RebarMiss::Cached));
        assert_eq!(candidate(0x80, 0x10, true, false), Err(RebarMiss::Readback));
        assert_eq!(candidate(0x80, 0x980, true, false), Err(RebarMiss::Texture));
        assert_eq!(candidate(0x80, 0x0, false, false), Err(RebarMiss::CallerMemory));
    }

    #[test]
    fn uav_default_eligibility_is_default_off_and_strict() {
        let uav = RebarCandidate { class: TAKEN, uav_default: true };
        let non_uav_taken = RebarCandidate { class: TAKEN, uav_default: false };
        let uploaded = RebarCandidate { class: UPLOADED, uav_default: false };

        assert!(!uav_default_eligible(uav, 0x80, false));
        assert!(uav_default_eligible(uav, 0x80, true));
        assert!(uav_default_eligible(uav, 0x188, true));
        assert!(!uav_default_eligible(uav, 0x104, true));
        assert!(!uav_default_eligible(non_uav_taken, 0x80, true));
        assert!(!uav_default_eligible(uploaded, 0x4, true));
    }

    #[test]
    fn uav_max_mb_parser_defaults_and_parses() {
        assert_eq!(parse_uav_max_mb(None), DEFAULT_UAV_MAX_MB << 20);
        assert_eq!(parse_uav_max_mb(Some("")), DEFAULT_UAV_MAX_MB << 20);
        assert_eq!(parse_uav_max_mb(Some("bad")), DEFAULT_UAV_MAX_MB << 20);
        assert_eq!(parse_uav_max_mb(Some("256")), 256 << 20);
        assert_eq!(parse_uav_max_mb(Some(" 1024 ")), 1024 << 20);
    }

    #[test]
    fn uav_backing_reservation_is_independent_and_enforces_cap() -> Result<(), &'static str> {
        let limit = super::SHARED;
        assert!(super::reserve_uav_backing(limit + 1, limit).is_none());
        let tag = super::reserve_uav_backing(limit, limit).ok_or("exact UAV budget fit rejected")?;
        assert!(super::reserve_uav_backing(1, limit).is_none());
        drop(tag);
        assert!(super::reserve_uav_backing(limit, limit).is_some());
        Ok(())
    }

    #[test]
    fn rebar_full_switch_and_mapping_bounds() {
        assert!(!super::full_requested(None));
        assert!(!super::full_requested(Some("0")));
        assert!(!super::full_requested(Some("true")));
        assert!(super::full_requested(Some("1")));
        assert!(!super::in_map_bounds(0, usize::MAX, 0));
        assert!(!super::in_map_bounds(99, 100, 200));
        assert!(super::in_map_bounds(100, 100, 200));
        assert!(super::in_map_bounds(199, 100, 200));
        assert!(!super::in_map_bounds(200, 100, 200));
    }

    #[test]
    fn rebar_vertex_backing_respects_its_own_budget() -> Result<(), &'static str> {
        let slab = super::SHARED;
        let tag = super::reserve_vertex_backing(slab, slab).ok_or("exact vertex slab fit rejected")?;
        assert!(super::reserve_vertex_backing(1, slab).is_none());
        drop(tag);
        assert!(super::reserve_vertex_backing(slab, slab).is_some());
        Ok(())
    }

    #[test]
    fn direct_alloc_off_by_default() {
        assert!(!super::on());
        assert_eq!(super::span(), 0);
        assert!(!super::is_system(0x1000));
        assert_eq!(super::system_of(0x1000), None);
        assert!(!super::freed(0x1000));
        assert_eq!(super::lock_uav_default(0x1000, 256, false), None);
        assert!(!super::unlock_uav_default(0x1000, true));
        assert_eq!(super::uav_epoch(), 0);
        assert!(super::uav_section_starts().is_empty());
    }

    #[test]
    fn uav_section_starts_covers_only_uav_default_and_multi_slot_sections() {
        let base = 0x10_0000_0000u64;
        let starts = super::uav_section_starts_for(
            base,
            [
                (0, 1, super::BufferKind::Streamed),
                (1, 1, super::BufferKind::Rebar(0x2000)),
                (2, 1, super::BufferKind::UavDefault),
                (4, 2, super::BufferKind::UavDefault),
            ],
        );
        assert_eq!(
            starts,
            vec![
                base + 2 * super::LARGE,
                base + 4 * super::LARGE,
                base + 5 * super::LARGE,
            ]
        );
        // Safe no-op when BDA memory directory is not yet initialized.
        crate::memory::forget_range(base + 2 * super::LARGE, base + 3 * super::LARGE);
    }
}
