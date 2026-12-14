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

/// Slots of the pieces' range for direct-alloc ReBAR buffers (4 GiB of addresses).
const SLOTS: u32 = 16;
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
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            if std::env::var("VODKA_DIRECT_ALLOC").as_deref() != Ok("1") {
                return None;
            }
            let classes = std::env::var("VODKA_DIRECT_ALLOC_CLASSES")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(UPLOADED)
                & UPLOADED;
            let most = std::env::var("VODKA_DIRECT_ALLOC_MAX_MB")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(1024)
                .saturating_mul(1 << 20);
            tracing::info!(
                classes,
                most_mb = most >> 20,
                "direct-alloc: CPU-written buffer objects get GPU_UPLOAD ReBAR memory \
                 (VODKA_DIRECT_ALLOC=1; bit 1 uploaded)"
            );
            Some(Config { classes, most })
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
    if on() { (u64::from(SLOTS) * LARGE) as usize } else { 0 }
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
    pub(super) const COUNTS: usize = 22;
}

static FRAME: [AtomicU64; n::COUNTS] = [const { AtomicU64::new(0) }; n::COUNTS];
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

fn allocation_eligible(class: u32, bind: u16) -> bool {
    class == UPLOADED && bind & 0x180 == 0
}

fn add(i: usize, v: u64) {
    FRAME[i].fetch_add(v, Relaxed);
}

/// The creation under way on this thread allocates `len` bytes for buffer
/// object `object` (its vtable, bind): a direct-alloc ReBAR piece for it, if
/// its class is eligible ([`crate::wcheap::rebar_class`]) and the card has
/// room. Returns the system copy (the object's `+0x18`, the CPU mapping) and
/// the piece's address (its `+0x38`). `None`: fall back to the title's
/// allocator.
pub fn make(object: usize, vtable: usize, len: usize, bind: u16) -> Option<(usize, u64)> {
    let config = active()?;
    let class = crate::wcheap::rebar_class()?;
    if config.classes & class == 0 || !allocation_eligible(class, bind) {
        add(n::OFF_CLASS, 1);
        return None;
    }
    let plen = (len as u64).max(1).checked_next_multiple_of(UNIT)?;
    let ci = class.trailing_zeros() as usize;
    let made = {
        let mut g = state();
        let s = g.get_or_insert_with(State::default);
        s.settle();
        match room(s, plen, config.most) {
            Some((slot, offset, map)) => {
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
                Some((system, address))
            }
            None => None,
        }
    };
    match made {
        Some(m) => {
            add(n::MADE + ci, 1);
            add(n::MADE_BYTES + ci, plen);
            Some(m)
        }
        None => {
            add(n::NO_ROOM, 1);
            None
        }
    }
}

/// Room for a direct-alloc piece of `len` bytes: its slot, offset, and its
/// buffer's mapping.
fn room(s: &mut State, len: u64, limit: u64) -> Option<(u32, u64, usize)> {
    if len > OWN_OVER {
        let size = len.checked_add(TAIL)?.checked_next_multiple_of(1 << 16)?;
        let slots = u32::try_from(size.div_ceil(LARGE)).ok()?;
        let slot = new_buffer(s, slots, size, false, limit)?;
        let map = s.buffers.get(&slot)?.rebar?;
        return Some((slot, 0, map));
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
            let b = s.buffers.get_mut(&slot)?;
            let map = b.rebar?;
            (slot, take_units(b.free.as_mut()?, n)?, map)
        }
    };
    Some((slot, u64::from(first) * UNIT, map))
}

/// A direct-alloc buffer of `slots` slots and `size` bytes in CPU-mapped
/// card memory (`D3D12_HEAP_TYPE_GPU_UPLOAD`), its host copy object over its
/// slots' addresses; `shared` with all its units free.
fn new_buffer(s: &mut State, slots: u32, size: u64, shared: bool, limit: u64) -> Option<u32> {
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
    let slot = at?;
    let host = crate::host::host()?;
    let (resource, data) =
        host.card_mapped_buffer_budgeted(crate::hostmem::Pool::Copies, size, false, Some(limit))?;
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
    Some(slot)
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

/// The second's line (`crate::host`), with the switch on.
#[allow(dead_code)]
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    let c: [u64; n::COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let f = |v: u64| v as f64 / frames.max(1.0);
    let mb = |v: u64| v as f64 / 1e6 / frames.max(1.0);
    let live = LIVE.each_ref().map(|v| v.load(Relaxed));
    tracing::info!(
        "direct-alloc per frame: made {:.1} uploaded ({:.3} MB), {:.1} rec64 ({:.3} MB), {:.1} taken ({:.3} MB); freed {:.1} \
         ({:.3} MB); refused: {:.1} class unavailable, {:.1} over budget out of {:.1} allocation failures; layer reads through the mapping {:.1} \
         ({:.3} MB: fills {:.1}, constant views {:.1}, rects {:.1}, headers {:.1}, packed indices {:.1}, maps {:.1}); \
         layer writes sent to the mapping {:.1}; title locks {:.1} write, {:.1} read; shader writes declared {:.1}; \
         live {} pieces, {:.1} MB in {} mapped buffers; {:.1} MB backing including retired buffers",
        f(c[n::MADE]),
        mb(c[n::MADE_BYTES]),
        f(c[n::MADE + 1]),
        mb(c[n::MADE_BYTES + 1]),
        f(c[n::MADE + 2]),
        mb(c[n::MADE_BYTES + 2]),
        f(c[n::FREED]),
        mb(c[n::FREED_BYTES]),
        f(c[n::OFF_CLASS]),
        f(c[n::OVER_BUDGET]),
        f(c[n::NO_ROOM]),
        f((0..6).map(|i| c[n::READS + i]).sum()),
        mb(c[n::READ_BYTES]),
        f(c[n::READS]),
        f(c[n::READS + 1]),
        f(c[n::READS + 2]),
        f(c[n::READS + 3]),
        f(c[n::READS + 4]),
        f(c[n::READS + 5]),
        f(c[n::WRITES_TAKEN]),
        f(c[n::WRITE_LOCKS]),
        f(c[n::READ_LOCKS]),
        f(c[n::GPU_WRITTEN]),
        live[0],
        live[1] as f64 / 1e6,
        live[2],
        BACKING.load(Relaxed) as f64 / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{REC64, TAKEN, UPLOADED};
    use crate::wcheap::{create_ended, creating, object_rings_making, rebar_class, ring_filling, taken_rings_making};

    fn class(bind: u16, mem_flags: u16, allocates: bool) -> Option<u32> {
        creating(bind, mem_flags, allocates, false);
        let c = rebar_class();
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
        // Caller-provided memory, non-WC heap (CPU cached), texture, readback mark -> None (fallback).
        assert_eq!(class(0x1, 0x0, false), None);
        assert_eq!(class(0x1, 0x2, true), None);
        assert_eq!(class(0x1, 0x980, true), None);
        assert_eq!(class(0x1, 0x10, true), None);
        // Mirrored ring member with GPU-write bind -> None; regular uploaded ring member -> UPLOADED.
        ring_filling(true);
        assert_eq!(class(0x80, 0x0, true), None);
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
        // No creation under way -> None.
        assert_eq!(rebar_class(), None);
    }

    #[test]
    fn allocation_excludes_gpu_write_candidates() {
        assert!(super::allocation_eligible(UPLOADED, 0x4));
        assert!(!super::allocation_eligible(UPLOADED, 0x102));
        assert!(!super::allocation_eligible(UPLOADED, 0x80));
        assert!(!super::allocation_eligible(REC64, 0x108));
        assert!(!super::allocation_eligible(TAKEN, 0x104));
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
