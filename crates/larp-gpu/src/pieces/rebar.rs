//! `VODKA_DIRECT_ALLOC=1` (default off): direct CPU/GPU buffer allocation
//! via ReBAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`) for CPU-written write-combined
//! heap buffer objects.
//!
//! Ported from biscuit (`iron-biscuit-bl-rebar`, commits `0f902905` and
//! `3cea2d00`, licence GPL-3.0-or-later).
//!
//! **The address.** D3D12 maps a `GPU_UPLOAD` buffer at a driver-chosen
//! address above the title's 40-bit VA space, so the GPU address the title
//! holds (`+0x38`) cannot be the mapping itself. A direct-alloc piece is a
//! piece (`super`): its GPU address lies in slots of the pieces' range
//! reserved for it ([`opened`], beside the streamed slots), a number under
//! 40 bits that every path finds with `super::holds` and answers with the
//! buffer's owned host copy; its system copy (`+0x18`, where the title's CPU
//! writes) is the buffer's CPU mapping at the same offset. Title memory and
//! card memory are one: eligible buffers need no staging upload, compare, or
//! writeback.
//!
//! **Which creations.** `gbuf_create_resource` (replaced by `apps/larp`)
//! asks [`make`] before calling the title's `xmem_alloc_gpu_memory`; the
//! class of the creation under way is `crate::wcheap::rebar_class`: memory
//! the creation allocates from the write-combined heap (`cpu_kind` 0 or 1),
//! not a texture, no readback mark. Only uploaded buffers with neither UAV
//! nor copy-destination binds are admitted to `GPU_UPLOAD` by default;
//! CPU-only, readback, and GPU-write candidates fall back to the title's
//! allocator cleanly.
//!
//! `VODKA_DIRECT_ALLOC_CLASSES` (bit 1 = uploaded; default 1) and
//! `VODKA_DIRECT_ALLOC_MAX_MB` (default 1024) bound backing allocations,
//! including shared slabs and retired buffers until destroyed.
//!
//! **Lifetime.** The title frees the memory through its heap's free entry
//! (`xmem_extheap_free_vfn`, detoured by `apps/larp`), which asks [`freed`]
//! first: memory of a direct-alloc buffer is released here and never reaches
//! the title's allocator. A piece's units rest until the host submissions
//! started before the free have finished (`super::State::release`).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

use super::{Buffer, LARGE, Piece, SHADOWS, State, UNIT, slot_address, state, take_units};
use crate::shadow::Shadow;

/// Default slots of the pieces' range for direct-alloc ReBAR buffers (16 * 256 MiB = 4 GiB VA).
const DEFAULT_SLOTS: u32 = 16;
/// Maximum configurable slots via `VODKA_DIRECT_ALLOC_SLOTS` (64 * 256 MiB = 16 GiB VA).
const MAX_SLOTS: u32 = 64;
/// A shared direct-alloc ReBAR buffer's bytes.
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
    slots: u32,
    wide: bool,
    stats: bool,
}

fn parse_slots(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .map(|n| n.clamp(1, MAX_SLOTS))
        .unwrap_or(DEFAULT_SLOTS)
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            if std::env::var("VODKA_DIRECT_ALLOC").as_deref() != Ok("1") {
                return None;
            }
            let wide = std::env::var("VODKA_DIRECT_ALLOC_WIDE").as_deref() == Ok("1");
            let allowed = if wide { UPLOADED | REC64 } else { UPLOADED };
            let classes = std::env::var("VODKA_DIRECT_ALLOC_CLASSES")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(allowed)
                & allowed;
            let most = std::env::var("VODKA_DIRECT_ALLOC_MAX_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(1024)
                .saturating_mul(1 << 20);
            let slots = parse_slots(std::env::var("VODKA_DIRECT_ALLOC_SLOTS").ok().as_deref());
            let stats = std::env::var("VODKA_DIRECT_ALLOC_STATS").as_deref() == Ok("1");
            tracing::info!(
                classes,
                wide,
                slots,
                most_mb = most >> 20,
                stats,
                "direct-alloc: CPU-written buffer objects get GPU_UPLOAD ReBAR memory \
                 (VODKA_DIRECT_ALLOC=1; bit 1 uploaded, bit 2 rec64 with VODKA_DIRECT_ALLOC_WIDE=1)"
            );
            Some(Config { classes, most, slots, wide, stats })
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
static MAPS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Whether `at` lies in a live direct-alloc buffer's mapping.
pub fn is_system(at: usize) -> bool {
    if FIRST.load(Relaxed) == u32::MAX {
        return false;
    }
    MAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(s, n)| at.wrapping_sub(s) < n)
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
    pub(super) const COUNTS: usize = 30;
}

static FRAME: [AtomicU64; n::COUNTS] = [const { AtomicU64::new(0) }; n::COUNTS];
/// Cumulative totals across the run for `VODKA_DIRECT_ALLOC_STATS=1`.
static TOTAL: [AtomicU64; n::COUNTS] = [const { AtomicU64::new(0) }; n::COUNTS];
/// Live pieces, their bytes, and mapped buffers (now, not per frame).
static LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BACKING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn reserve_backing(bytes: u64, limit: u64) -> Option<windows::core::IUnknown> {
    let reservation = crate::hostmem::reserve(&BACKING, bytes, limit);
    if reservation.is_none() {
        add(n::OVER_BUDGET, 1);
    }
    reservation
}

fn allocation_eligible(class: u32, bind: u16, wide: bool) -> bool {
    (class == UPLOADED && bind & 0x180 == 0) || (wide && class == REC64 && bind & 0x80 == 0)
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
/// object `object` (its vtable, bind): a direct-alloc ReBAR piece for it, if
/// its class is eligible ([`crate::wcheap::rebar_classify`]) and the card has
/// room. Returns the system copy (the object's `+0x18`, the CPU mapping) and
/// the piece's address (its `+0x38`). `None`: fall back to the title's
/// allocator.
pub fn make(object: usize, vtable: usize, len: usize, bind: u16) -> Option<(usize, u64)> {
    let config = active()?;
    let class = match crate::wcheap::rebar_classify() {
        Ok(c) => c,
        Err(miss) => {
            record_classify_miss(miss, len);
            return None;
        }
    };
    if config.classes & class == 0 || !allocation_eligible(class, bind, config.wide) {
        add(n::OFF_CLASS, 1);
        if class == TAKEN || bind & 0x180 != 0 {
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
    let ci = class.trailing_zeros() as usize;
    let made = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.settle();
        match room(s, plen, config.most) {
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
                        rebar: true,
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

/// Room for a direct-alloc piece of `len` bytes: its slot, offset, and its
/// buffer's mapping.
fn room(s: &mut State, len: u64, limit: u64) -> Result<(u32, u64, usize), RoomErr> {
    if len > OWN_OVER {
        let size = len
            .checked_add(TAIL)
            .and_then(|v| v.checked_next_multiple_of(1 << 16))
            .ok_or(RoomErr::Other)?;
        let slots = u32::try_from(size.div_ceil(LARGE)).map_err(|_| RoomErr::SlotFull)?;
        let slot = new_buffer(s, slots, size, false, limit)?;
        let map = s.buffers.get(&slot).and_then(|b| b.rebar).ok_or(RoomErr::Other)?;
        return Ok((slot, 0, map));
    }
    let n = (len / UNIT) as u32;
    let mut found = None;
    for (&slot, b) in &mut s.buffers {
        let (Some(map), Some(free)) = (b.rebar, b.free.as_mut()) else { continue };
        if let Some(first) = take_units(free, n) {
            found = Some((slot, first, map));
            break;
        }
    }
    let (slot, first, map) = match found {
        Some(f) => f,
        None => {
            let slot = new_buffer(s, 1, SHARED, true, limit)?;
            let b = s.buffers.get_mut(&slot).ok_or(RoomErr::Other)?;
            let map = b.rebar.ok_or(RoomErr::Other)?;
            let free = b.free.as_mut().ok_or(RoomErr::Other)?;
            (slot, take_units(free, n).ok_or(RoomErr::Other)?, map)
        }
    };
    Ok((slot, u64::from(first) * UNIT, map))
}

/// A direct-alloc buffer of `slots` slots and `size` bytes in CPU-mapped
/// card memory (`D3D12_HEAP_TYPE_GPU_UPLOAD`), its host copy object over its
/// slots' addresses; `shared` with all its units free.
fn new_buffer(s: &mut State, slots: u32, size: u64, shared: bool, limit: u64) -> Result<u32, RoomErr> {
    let total = (super::RANGE[1].load(Relaxed) / LARGE) as usize;
    if s.taken.len() < total {
        s.taken.resize(total, false);
    }
    let first = FIRST.load(Relaxed) as usize;
    let mut run = 0;
    let mut at = None;
    for i in first..total {
        run = if s.taken[i] { 0 } else { run + 1 };
        if run == slots as usize {
            at = Some((i + 1 - slots as usize) as u32);
            break;
        }
    }
    let slot = at.ok_or(RoomErr::SlotFull)?;
    let host = crate::host::host().ok_or(RoomErr::Other)?;
    let over_before = FRAME[n::OVER_BUDGET].load(Relaxed);
    let Some((resource, data)) =
        host.card_mapped_buffer_budgeted(crate::hostmem::Pool::Copies, size, false, Some(limit))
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
    MAPS.write().unwrap_or_else(|e| e.into_inner()).push((data as usize, size as usize));
    let free = shared.then(|| std::collections::BTreeMap::from([(0u32, ((size - TAIL) / UNIT) as u32)]));
    s.buffers.insert(slot, Buffer { resource, slots, free, sparse: None, rebar: Some(data as usize) });
    LIVE[2].fetch_add(1, Relaxed);
    Ok(slot)
}

/// A direct-alloc buffer of its own is dropped (`super::State::settle`): its
/// mapping is no memory of ours any more.
pub(super) fn dropped(b: &Buffer) {
    if let Some(map) = b.rebar {
        let mut maps = MAPS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = maps.iter().position(|&(s, _)| s == map) {
            maps.swap_remove(i);
            LIVE[2].fetch_sub(1, Relaxed);
        }
    }
}

/// The title frees memory at `at` through its heap's free entry: true if
/// it is a direct-alloc buffer's (its piece released here; the title's
/// allocator must not hear of it).
pub fn freed(at: usize) -> bool {
    if !is_system(at) {
        return false;
    }
    let mut g = state();
    if let Some(s) = g.as_mut() {
        let found = s.meeting(at, at + 1).into_iter().find(|a| s.pieces.get(a).is_some_and(|p| p.rebar && p.system == at));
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
    true
}

/// The layer read `len` bytes of a direct-alloc piece through its mapping
/// (`super::readable`).
pub(super) fn read(reader: super::Reader, len: u64) {
    add(n::READS + reader as usize, 1);
    add(n::READ_BYTES, len);
}

/// Shaders were declared to write a direct-alloc piece.
pub(super) fn gpu_written() {
    add(n::GPU_WRITTEN, 1);
}

/// Where the layer's own write or copy at `at` goes, for a direct-alloc
/// piece's address: its mapping (counted); `None` for any other address.
pub(crate) fn system_of(at: u64) -> Option<u64> {
    if FIRST.load(Relaxed) == u32::MAX || !super::holds(at, 1) {
        return None;
    }
    let g = state();
    let (a, p) = g.as_ref()?.at(at)?;
    if !p.rebar {
        return None;
    }
    add(n::WRITES_TAKEN, 1);
    Some(p.system as u64 + (at - a))
}

/// A lock of the title's opened on direct-alloc memory (`crate::wcheap::locked`):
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
    pub rebar_bytes: u64,
    pub sys_ram_bytes: u64,
    pub miss_uav: u64,
    pub miss_readback: u64,
    pub miss_cached: u64,
    pub miss_texture: u64,
    pub miss_slot_full: u64,
    pub miss_budget_full: u64,
    pub miss_other: u64,
}

pub(crate) fn stats_snapshot() -> StatsSnapshot {
    let t = |i: usize| TOTAL[i].load(Relaxed);
    StatsSnapshot {
        hits_uploaded: t(n::MADE),
        hits_rec64: t(n::MADE + 1),
        hits_taken: t(n::MADE + 2),
        rebar_bytes: t(n::MADE_BYTES) + t(n::MADE_BYTES + 1) + t(n::MADE_BYTES + 2),
        sys_ram_bytes: t(n::SYS_RAM_BYTES),
        miss_uav: t(n::MISS_UAV),
        miss_readback: t(n::MISS_READBACK),
        miss_cached: t(n::MISS_CACHED),
        miss_texture: t(n::MISS_TEXTURE),
        miss_slot_full: t(n::MISS_SLOT_FULL),
        miss_budget_full: t(n::MISS_BUDGET_FULL),
        miss_other: t(n::MISS_OTHER),
    }
}

/// The second's line (`crate::host`), when `VODKA_DIRECT_ALLOC=1` and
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
    let tot = stats_snapshot();
    let tot_hits = tot.hits_uploaded + tot.hits_rec64 + tot.hits_taken;
    let tot_misses = tot.miss_uav
        + tot.miss_readback
        + tot.miss_cached
        + tot.miss_texture
        + tot.miss_slot_full
        + tot.miss_budget_full
        + tot.miss_other;
    tracing::info!(
        "direct-alloc stats: total hits {} (uploaded {}, rec64 {}, taken {}) {:.1} MB ReBAR vs {:.1} MB sysRAM; \
         misses {} (uav {}, readback {}, cached {}, texture {}, slot_full {}, budget_full {}, other {}); \
         per frame: made {:.1} uploaded ({:.3} MB), {:.1} rec64 ({:.3} MB), freed {:.1} ({:.3} MB); \
         reads {:.1} ({:.3} MB), writes {:.1}, locks {:.1}W/{:.1}R, shader_writes {:.1}; \
         live {} pieces ({:.1} MB in {} slabs, slots={}), {:.1} MB backing",
        tot_hits,
        tot.hits_uploaded,
        tot.hits_rec64,
        tot.hits_taken,
        tot.rebar_bytes as f64 / 1e6,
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
        f(c[n::FREED]),
        mb(c[n::FREED_BYTES]),
        f((0..6).map(|i| c[n::READS + i]).sum()),
        mb(c[n::READ_BYTES]),
        f(c[n::WRITES_TAKEN]),
        f(c[n::WRITE_LOCKS]),
        f(c[n::READ_LOCKS]),
        f(c[n::GPU_WRITTEN]),
        live[0],
        live[1] as f64 / 1e6,
        live[2],
        cfg.slots,
        BACKING.load(Relaxed) as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_SLOTS, MAX_SLOTS, REC64, TAKEN, UPLOADED, parse_slots};
    use crate::wcheap::{
        RebarMiss, create_ended, creating, object_rings_making, rebar_class, rebar_classify, ring_filling,
        taken_rings_making,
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
    fn direct_alloc_off_by_default() {
        assert!(!super::on());
        assert_eq!(super::span(), 0);
        assert!(!super::is_system(0x1000));
        assert_eq!(super::system_of(0x1000), None);
        assert!(!super::freed(0x1000));
    }
}
