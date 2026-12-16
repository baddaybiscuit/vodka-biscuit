//! Split a large immediate title submission at dependency-closed list
//! boundaries so the GPU can run one group while the CPU prepares the next.
//! Each group uses the normal late flight path. The title queue and host
//! submission locks keep the groups ordered across concurrent calls.
//!
//! A cut must keep unknown title writes and setup syncs in the first group.
//! Later preparations must neither change what an earlier preparation
//! reads nor consume writes produced by an earlier group's flight. Duplicate
//! title lists use the original batch so they share their detached recording.
//!
//! `LARP_SEND_AS_PREPARED` defaults to live. Set it to `0` or `off` to disable
//! splitting, or `report` to time proposed cuts in a single submission.
//! `LARP_SEND_AS_PREPARED_PARTS` allows two or three groups. The default three
//! target a quarter, a quarter and a half of the batch's preparation weight.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::object::This;

const OFF: u8 = 0;
const REPORT: u8 = 1;
const LIVE: u8 = 2;

fn parse_env_bool(val: Option<&str>) -> bool {
    val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Only shorten the execution loop. The GPU clamp still owns all six scratch records.
pub(crate) fn split_fit(groups: impl FnOnce() -> Option<u64>) -> u32 {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| parse_env_bool(std::env::var("VODKA_SPLIT_FIT").ok().as_deref())) {
        fitted_parts(groups())
    } else {
        crate::indirect::SPLIT
    }
}

fn fitted_parts(groups: Option<u64>) -> u32 {
    use crate::indirect::{PART, SPLIT};
    match groups {
        Some(n) if n > 0 => n.div_ceil(u64::from(PART)).min(u64::from(SPLIT)) as u32,
        _ => SPLIT,
    }
}

#[test]
fn split_fit_runtime_guards() {
    assert!(!parse_env_bool(None));
    assert!(!parse_env_bool(Some("0")));
    assert!(parse_env_bool(Some("1")));
    assert_eq!(fitted_parts(None), 6);
    assert_eq!(fitted_parts(Some(0)), 6);
    assert_eq!(fitted_parts(Some(65535)), 1);
    assert_eq!(fitted_parts(Some(65536)), 2);
    assert_eq!(fitted_parts(Some(115200)), 2);
    assert_eq!(fitted_parts(Some(u64::MAX)), 6);
}

/// Default-off opt-in (`VODKA_SENDPREP_SPLIT_LOW=1`) for low-threshold early
/// multi-list splitting: lowers the default `min_weight` to 16 (when
/// `LARP_SEND_AS_PREPARED_MIN_WEIGHT` is unset) and targets ~25% of batch
/// weight for the first cut so the GPU starts sooner while the CPU prepares
/// the remaining lists.
fn split_low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_env_bool(std::env::var("VODKA_SENDPREP_SPLIT_LOW").ok().as_deref()))
}

/// Default-off opt-in (`VODKA_SENDPREP_SPLIT_READBACK=1`) for splitting
/// prefix lists that occur strictly before a texture readback, while keeping
/// the readback list and its dependent suffix intact in the final group so
/// readback ordering and visibility are preserved. Composes with
/// `VODKA_SENDPREP_SPLIT_LOW=1`.
fn split_readback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_env_bool(std::env::var("VODKA_SENDPREP_SPLIT_READBACK").ok().as_deref()))
}

/// Default-off opt-in (`VODKA_SENDPREP_STARVED_SPLIT=1`) that gates sendprep
/// splitting on the host queue having low in-flight depth (`<= starved_depth`),
/// skipping unnecessary splits when the GPU already has plenty of queued work.
/// Composes with `VODKA_SENDPREP_SPLIT_LOW=1`.
fn starved_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_env_bool(std::env::var("VODKA_SENDPREP_STARVED_SPLIT").ok().as_deref()))
}

fn parse_starved_depth(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&d| (1..=4).contains(&d))
        .unwrap_or(2)
}

/// Maximum in-flight queue depth at which `VODKA_SENDPREP_STARVED_SPLIT=1`
/// still splits a submission (`VODKA_SENDPREP_STARVED_DEPTH`, 1..=4, default 2).
fn starved_depth() -> u64 {
    static DEPTH: OnceLock<u64> = OnceLock::new();
    *DEPTH.get_or_init(|| parse_starved_depth(std::env::var("VODKA_SENDPREP_STARVED_DEPTH").ok().as_deref()))
}

/// Returns `true` when `VODKA_SENDPREP_STARVED_SPLIT=1` should skip splitting
/// because the queue already has more than `max_depth` uncompleted submissions.
fn should_skip_split_for_depth(enabled: bool, depth: u64, max_depth: u64) -> bool {
    enabled && depth > max_depth
}

fn resolve_min_weight(env_val: Option<&str>, logical_threads: usize, low: bool) -> u64 {
    env_val
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| {
            if low {
                16
            } else if logical_threads <= 12 {
                512
            } else {
                256
            }
        })
}

/// A call below this weight (steps and 64 KiB units of bytes) is not split.
/// Defaults to 512 on <=12T CPUs to avoid over-splitting into 6-8 submits/frame
/// while CPU-bound, and 256 on larger CPUs (`LARP_SEND_AS_PREPARED_MIN_WEIGHT`),
/// or 16 when `VODKA_SENDPREP_SPLIT_LOW=1` is set.
fn min_weight() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        resolve_min_weight(
            std::env::var("LARP_SEND_AS_PREPARED_MIN_WEIGHT").ok().as_deref(),
            crate::host::effective_frame_threads(),
            split_low(),
        )
    })
}

/// Boundaries looked at and found not closed, at most, in one call.
const MAX_TRIES: usize = 4;

/// The switch's value, read once.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("LARP_SEND_AS_PREPARED").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "0" | "off" => OFF,
            "report" => REPORT,
            _ => LIVE,
        };
        if m != OFF {
            FIRST_FRAME.store(crate::frame::current(), Relaxed);
            tracing::info!(
                mode = name(m),
                parts = parts(),
                min_weight = min_weight(),
                split_low = split_low(),
                split_readback = split_readback(),
                starved_split = starved_split(),
                starved_depth = starved_depth(),
                "send as prepared: {}",
                if m == REPORT {
                    "groups planned and timed, behaviour unchanged"
                } else {
                    "each group of a submission goes to the queue once prepared"
                }
            );
        }
        m
    })
}

fn name(m: u8) -> &'static str {
    match m {
        REPORT => "report",
        LIVE => "1",
        _ => "off",
    }
}

/// `LARP_SEND_AS_PREPARED_PARTS`: the most groups a call is split into.
/// Defaults to 2 on <=12T CPUs (cuts extra ExecuteCommandLists overhead while
/// still overlapping GPU work) and 3 on >12T CPUs.
fn parts() -> usize {
    static PARTS: OnceLock<usize> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let default = if crate::host::effective_frame_threads() <= 12 {
            2usize
        } else {
            3usize
        };
        std::env::var("LARP_SEND_AS_PREPARED_PARTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
            .clamp(2, 3)
    })
}

// The counters, since the start.
const CALLS: usize = 0;
const SMALL: usize = 1;
const SPLIT: usize = 2;
const GROUPS: usize = 3;
const EARLY: usize = 4;
const ADVANCE_US: usize = 5;
const SUBMITS: usize = 6;
const OUTSIDE_US: usize = 7;
const PLAN_US: usize = 8;
// Cut-offs: a boundary where a cut was due and could not be made, by the
// first reason found (in this order).
const CUT_TWICE: usize = 9;
const CUT_RUN: usize = 10;
const CUT_TITLE_WRITE: usize = 11;
const CUT_READ_REFRESH: usize = 12;
const CUT_READ_FILL: usize = 13;
const CUT_READ_HOST: usize = 14;
const CUT_READ_COPY: usize = 15;
const MISSED: usize = 16;
const LATER_BLOCKED: usize = 17;
const UNMATCHED: usize = 18;
const ORDER_BAD: usize = 19;
const DEP_UNSENT: usize = 20;
/// Otherwise splittable calls kept whole for a texture readback.
const CUT_READBACK: usize = 21;
const N: usize = 22;

static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static FIRST_FRAME: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    TOTAL[i].fetch_add(n, Relaxed);
}

/// Says a must-be-zero event, the first few times.
fn said(counter: &str, what: std::fmt::Arguments) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 40 {
        tracing::warn!("send as prepared (LARP_SEND_AS_PREPARED={}): {counter}: {what}", name(mode()));
    }
}

fn reason_name(r: usize) -> &'static str {
    match r {
        CUT_TWICE => "a list named twice",
        CUT_RUN => "a later list may write unknown title memory or order the submission across queues",
        CUT_TITLE_WRITE => "a later preparation writes what an earlier list reads",
        CUT_READ_REFRESH => "a later refresh of another copy over what an earlier list's shaders write",
        CUT_READ_FILL => "a later fill reads what an earlier list writes",
        CUT_READ_HOST => "a later read on the CPU of what an earlier list writes",
        CUT_READ_COPY => "a later title buffer copy touches what an earlier list writes",
        _ => "?",
    }
}

// Read kinds of a list's steps.
const K_REFRESH: u8 = 0;
const K_FILL: u8 = 1;
const K_HOST: u8 = 2;
const K_COPY: u8 = 3;

/// What a title list's host lists do at submission, as the checks need it.
#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere.
    run: bool,
    /// What its steps read: (copy for a refresh, else 0; from; to; kind).
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: shaders' declared
    /// writes, read-backs, card copies (owner, from, to; owner 0 matches
    /// every copy).
    writes: Vec<(usize, usize, usize)>,
    /// Title memory its buffer copies write (from, to).
    title_writes: Vec<(usize, usize)>,
}

/// Resource keys only, collected across all title lists in the call.
type TextureWrites = smallvec::SmallVec<[usize; 32]>;

/// The summary of `hosts` (one title list's host lists). With `line` (the
/// flights' writes in the air, joined, and by copy), what planning may take
/// to the card is counted among the writes: copies that meet the flights'
/// writes, and the bytes other copies' flights write under a refresh (a
/// refresh followed by card copies closes them as that copy's writes).
fn summary(
    hosts: &[&super::HostList],
    line: Option<Snapshot<'_>>,
    textures: &mut TextureWrites,
) -> Summary {
    let mut s = Summary::default();
    for h in hosts {
        let d = h.deferred();
        if let Some(p) = d.prepared() {
            s.take_prepared(p, line);
            textures.extend_from_slice(&p.textures);
        } else {
            add_host(&mut s, &d, line, textures);
        }
    }
    s
}

/// `VODKA_PREP_AT_CLOSE` (default off; `1`/`on`/`true`/`yes`): the facts of a
/// title list that cannot change after it closes are gathered by the thread
/// that closes it, and submission planning merges them.
fn parse_switch(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes"))
}

pub(super) fn prep_at_close() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_switch(std::env::var("VODKA_PREP_AT_CLOSE").ok().as_deref()))
}

/// One host list's line-independent summary, made at its close. `key` is the
/// extent of the recording it was made from: a recording only appends
/// (`Deferred::clear` drops this), so a list that grew since is stale and is
/// summarized again at submission.
pub(super) struct Prepared {
    key: (usize, usize, usize, usize),
    summary: Summary,
    textures: TextureWrites,
    pub(super) touch: super::DeferredTouch,
    /// Its refreshes (copy, from, to): the only steps that read the line.
    refreshes: Vec<(usize, usize, usize)>,
}

fn extent(d: &super::Deferred) -> (usize, usize, usize, usize) {
    (d.copies.len(), d.writes.len(), d.backs.len(), d.wrote.len())
}

impl Prepared {
    pub(super) fn valid_for(&self, d: &super::Deferred) -> bool {
        self.key == extent(d)
    }
}

/// Gathers what planning will need of `d` ([`summary`] with no line).
pub(super) fn prepare(d: &super::Deferred) -> Prepared {
    use super::Step;
    let mut textures = TextureWrites::new();
    let mut summary = Summary::default();
    add_host(&mut summary, d, None, &mut textures);
    let refreshes = d
        .copies
        .iter()
        .filter_map(|step| match step {
            Step::Refresh(copy, address, len, _) => {
                Some((std::sync::Arc::as_ptr(copy) as usize, *address, *address + *len))
            }
            _ => None,
        })
        .collect();
    let touch = summary.deferred_touch();
    Prepared { key: extent(d), summary, textures, refreshes, touch }
}

fn indexed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_switch(std::env::var("VODKA_SENDPREP_INDEX").ok().as_deref()))
}

type Range = (usize, usize, usize);
type Snapshot<'a> = (&'a [(usize, usize)], &'a Owners<'a>);

/// Borrow only the current immutable snapshot. Each entry stores the original
/// position and the greatest end through that position in start order.
pub(super) struct Owners<'a> {
    ranges: &'a [Range],
    sorted: Vec<(usize, usize)>,
}

impl<'a> Owners<'a> {
    pub(super) fn new(ranges: &'a [Range]) -> Self {
        Self::build(ranges, indexed())
    }

    fn build(ranges: &'a [Range], enabled: bool) -> Self {
        let mut sorted = Vec::new();
        if enabled && ranges.len() >= 64 {
            sorted.extend((0..ranges.len()).map(|i| (i, 0)));
            sorted.sort_unstable_by_key(|&(i, _)| ranges[i].1);
            let mut end = 0;
            for (i, max_end) in &mut sorted {
                end = end.max(ranges[*i].2);
                *max_end = end;
            }
        }
        Self { ranges, sorted }
    }

    fn hits(&self, from: usize, to: usize) -> impl Iterator<Item = usize> + '_ {
        let hi = self.sorted.partition_point(|&(i, _)| self.ranges[i].1 < to);
        let lo = self.sorted[..hi].partition_point(|&(_, end)| end <= from);
        (lo..hi).map(|j| self.sorted[j].0).filter(move |&i| self.ranges[i].2 > from)
    }

    pub(super) fn overlaps(&self, from: usize, to: usize) -> impl Iterator<Item = Range> + '_ {
        let linear = if self.sorted.is_empty() { self.ranges } else { &[] };
        let mut ids: smallvec::SmallVec<[usize; 8]> = self.hits(from, to).collect();
        ids.sort_unstable();
        linear.iter().copied().filter(move |&(_, a, b)| a < to && from < b)
            .chain(ids.into_iter().map(|i| self.ranges[i]))
    }

    // Unanimity is independent of traversal order. Avoid sorting or buffering hits.
    pub(super) fn one_owner(&self, from: usize, to: usize) -> Option<usize> {
        fn unique(mut owners: impl Iterator<Item = usize>) -> Option<usize> {
            let first = owners.next()?;
            owners.all(|o| o == first).then_some(first)
        }
        if self.sorted.is_empty() {
            return unique(self.ranges.iter().filter(|&&(_, a, b)| a < to && from < b).map(|r| r.0));
        }
        unique(self.hits(from, to).map(|i| self.ranges[i].0))
    }

    pub(super) fn other(&self, mine: usize, from: usize, to: usize) -> bool {
        if self.sorted.is_empty() {
            return self.ranges.iter().any(|&(o, a, b)| o != mine && a < to && from < b);
        }
        self.hits(from, to).any(|i| self.ranges[i].0 != mine)
    }
}

impl Summary {
    fn deferred_touch(&self) -> super::DeferredTouch {
        super::DeferredTouch {
            reads: self
                .reads
                .iter()
                .filter_map(|&(copy, from, to, kind)| (kind == K_REFRESH).then_some((copy, from, to)))
                .collect(),
            // The summary uses owner zero for everything except GpuWrite.
            writes: self.writes.iter().copied().filter(|&(copy, _, _)| copy != 0).collect(),
        }
    }

    fn take_prepared(&mut self, p: &Prepared, line: Option<Snapshot<'_>>) {
        self.weight += p.summary.weight;
        self.run |= p.summary.run;
        self.reads.extend_from_slice(&p.summary.reads);
        self.writes.extend_from_slice(&p.summary.writes);
        self.title_writes.extend_from_slice(&p.summary.title_writes);
        if let Some(line) = line {
            for &(mine, from, to) in &p.refreshes {
                self.line_refresh(mine, from, to, line);
            }
        }
    }

    fn line_refresh(
        &mut self,
        mine: usize,
        from: usize,
        to: usize,
        (w, by): Snapshot<'_>,
    ) {
        if super::touches(w, from, to) && by.other(mine, from, to) {
            // This may update a GPU-visible copy during
            // preparation, ahead of every list in the group.
            self.title_writes.push((from, to));
            for (o, a, b) in by.overlaps(from, to).filter(|&(o, _, _)| o != mine) {
                self.writes.push((o, a.max(from), b.min(to)));
            }
        }
    }
}

fn add_host(
    s: &mut Summary,
    d: &super::Deferred,
    line: Option<Snapshot<'_>>,
    textures: &mut TextureWrites,
) {
    use super::Step;
    // HostList::wrote would lock again and clone every host texture.
    textures.extend(d.wrote.keys().copied());
    s.weight += 1;
    for step in &d.copies {
        s.weight += 1;
        match step {
            &Step::Copy(dst, src, len, _) => {
                s.weight += (len >> 16) as u64;
                s.reads.push((0, src, src + len, K_COPY));
                s.reads.push((0, dst, dst + len, K_COPY));
                s.title_writes.push((dst, dst + len));
                // A copy may move to the card when it meets a flight.
                s.writes.push((0, dst, dst + len));
            }
            &Step::Fill(_, src, len, _) => {
                s.weight += (len >> 16) as u64;
                s.reads.push((0, src, src + len, K_FILL));
            }
            &Step::HostRead(src, len, _) => s.reads.push((0, src, src + len, K_HOST)),
            Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                let (from, to) = (*address, *address + *len);
                let mine = std::sync::Arc::as_ptr(copy) as usize;
                s.reads.push((mine, from, to, K_REFRESH));
                if matches!(step, Step::Refresh(..)) && let Some(line) = line {
                    s.line_refresh(mine, from, to, line);
                }
            }
            Step::GpuWrite(copy, address, len) => {
                s.writes.push((std::sync::Arc::as_ptr(copy) as usize, *address, *address + *len));
            }
            Step::Run(_) => s.run = true,
            Step::Host(_) => {}
        }
    }
    s.writes.extend(d.writes.iter().map(|&(at, _, len)| (0, at, at.saturating_add(len))));
    for &(_, at, [row, rows, pitch]) in d.backs.iter() {
        if row > 0 && rows > 0 {
            let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
            s.writes.push((0, at, at.saturating_add(span)));
        }
    }
}

/// The prefix's writes and reads, joined, for the checks of what follows.
#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
}

impl Prefix {
    fn take(&mut self, summaries: &[Summary]) {
        let writes = || summaries.iter().flat_map(|s| s.writes.iter().copied());
        super::join_ranges(&mut self.written, writes().map(|(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, writes());
        super::join_ranges(
            &mut self.read,
            summaries.iter().flat_map(|s| s.reads.iter().map(|&(_, a, b, _)| (a, b))),
        );
    }
}

/// Whether `copy`'s refresh of `[from, to)` meets a write of another copy
/// (owner 0, a read-back or a card copy of unknown copy, is another to every
/// copy: a copy is never at address 0).
fn meets_other<'a>(p: &'a Prefix, owners: &std::cell::OnceCell<Owners<'a>>, copy: usize, from: usize, to: usize) -> bool {
    super::touches(&p.written, from, to)
        && owners.get_or_init(|| Owners::new(&p.by_copy)).other(copy, from, to)
}

/// Why `rest` is not closed against the prefix `p`, if it is not.
fn rest_reason(p: &Prefix, rest: &[Summary]) -> Option<usize> {
    if rest.iter().any(|s| s.run) {
        return Some(CUT_RUN);
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return Some(CUT_TITLE_WRITE);
    }
    if p.written.is_empty() {
        return None;
    }
    let owners = std::cell::OnceCell::new();
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            let hit = match kind {
                K_REFRESH => meets_other(p, &owners, copy, a, b),
                _ => super::touches(&p.written, a, b),
            };
            if hit {
                return Some(match kind {
                    K_REFRESH => CUT_READ_REFRESH,
                    K_FILL => CUT_READ_FILL,
                    K_HOST => CUT_READ_HOST,
                    _ => CUT_READ_COPY,
                });
            }
        }
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
enum Cuts {
    /// No usable cut. Leave the original submission path alone.
    Fallback,
    /// A readback vetoed a usable cut. Submit once under the planning lock.
    Whole,
    /// Title-list boundaries [0, .., n].
    Split(Vec<usize>),
}

struct Plan {
    cuts: Cuts,
    hosts: Vec<usize>,
    summaries: Vec<Summary>,
}

/// Fast zero-allocation lower-bound weight estimate for `lists` so small
/// submissions (~85%+ of calls) skip `FastSet`, `line()` locking/cloning,
/// and per-list `Summary` heap allocations completely.
fn quick_weight(lists: &[This], threshold: u64) -> u64 {
    use super::Step;
    let mut total = 0u64;
    for &l in lists {
        for h in crate::list::host_lists_of(l) {
            let d = h.deferred();
            if let Some(prepared) = d.prepared() {
                total += prepared.summary.weight;
                if total >= threshold {
                    return total;
                }
                continue;
            }
            total += 1 + d.copies.len() as u64;
            if total >= threshold {
                return total;
            }
            for step in &d.copies {
                match step {
                    &Step::Copy(_, _, len, _) | &Step::Fill(_, _, len, _) => {
                        total += (len >> 16) as u64;
                        if total >= threshold {
                            return total;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    total
}

// An untranslated draw may refresh a different shadow of any prefix write.
// Without tail ranges we must assume overlap, including implicit refreshes.
fn stream_independent(s: &Summary) -> bool {
    !s.run && s.writes.is_empty() && s.title_writes.is_empty() && s.reads.is_empty()
}

#[test]
fn sendprep_unknown_draw_tail_may_refresh_an_alias() {
    let mut prefix = Summary::default();
    assert!(stream_independent(&prefix));
    prefix.writes.push((1, 100, 200));
    let mut ranges = Prefix::default();
    ranges.take(std::slice::from_ref(&prefix));
    let mut tail = Summary::default();
    tail.reads.push((2, 150, 250, K_REFRESH));
    assert_eq!(rest_reason(&ranges, &[tail]), Some(CUT_READ_REFRESH));
    assert!(!stream_independent(&prefix));
}

/// Checks whether an already-translated prefix is safe to stream immediately
/// under `VODKA_THIN_STREAM_SUBMIT=1`:
/// - no memory-value wait (`cut_list`)
/// - no setup sync (`has_setup_sync`) or deferred title-memory access
/// - no readback-buffered texture write and no owed first-copy (`first_copy_list`)
pub(crate) fn prefix_safe_for_stream(prefix: &[This]) -> bool {
    if prefix.is_empty() {
        return false;
    }
    let mut textures = TextureWrites::new();
    let mut tex_ends = smallvec::SmallVec::<[usize; 32]>::with_capacity(prefix.len());
    for &list in prefix {
        if crate::list::cut_list(list) || crate::list::has_setup_sync(list) {
            return false;
        }
        for h in crate::list::host_lists_of(list) {
            let d = h.deferred();
            if let Some(prepared) = d.prepared() {
                if !stream_independent(&prepared.summary) {
                    return false;
                }
                textures.extend_from_slice(&prepared.textures);
                continue;
            }
            let mut summary = Summary::default();
            add_host(&mut summary, &d, None, &mut textures);
            if !stream_independent(&summary) {
                return false;
            }
        }
        tex_ends.push(textures.len());
    }
    crate::copyback::buffers::first_copy_list(&textures, &tex_ends).is_none()
}

/// Plans the cuts of `lists` (the call's lists that run at once).
#[cfg(test)]
fn plan(lists: &[This]) -> Plan {
    plan_with(lists, min_weight())
}

fn plan_with(lists: &[This], threshold: u64) -> Plan {
    let mut seen = super::FastSet::<This>::default();
    if lists.iter().copied().filter(|list| !list.is_null()).any(|list| !seen.insert(list)) {
        add(CUT_TWICE, 1);
        return Plan { cuts: Cuts::Fallback, hosts: Vec::new(), summaries: Vec::new() };
    }
    // Return only cleared storage to TLS, never a list reference or a live snapshot.
    #[derive(Default)]
    struct Scratch {
        hosts: Vec<&'static super::HostList>,
        written: Vec<(usize, usize)>,
        by_copy: Vec<Range>,
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = Default::default();
    }
    let reuse = indexed();
    let mut scratch = if reuse { SCRATCH.take() } else { Scratch::default() };
    let nested: Vec<_> = if reuse {
        Vec::new()
    } else {
        lists.iter().map(|&l| crate::list::host_lists_of(l)).collect()
    };
    let counts: Vec<_> = if reuse {
        lists.iter().map(|&list| {
            let start = scratch.hosts.len();
            crate::list::append_hosts(list, &mut scratch.hosts);
            scratch.hosts.len() - start
        }).collect()
    } else {
        nested.iter().map(Vec::len).collect()
    };
    {
        let line = super::line();
        scratch.written.clone_from(&line.written);
        scratch.by_copy.clone_from(&line.by_copy);
    }
    let owners = Owners::new(&scratch.by_copy);
    let mut offset = 0;
    let mut textures = TextureWrites::new();
    let mut tex_ends = smallvec::SmallVec::<[usize; 32]>::with_capacity(lists.len());
    let sums: Vec<Summary> = lists.iter().zip(&counts).enumerate().map(|(i, (&list, &count))| {
        let hosts = if reuse { &scratch.hosts[offset..offset + count] } else { &nested[i][..] };
        offset += count;
        let mut summary = summary(hosts, Some((&scratch.written, &owners)), &mut textures);
        tex_ends.push(textures.len());
        // Keep setup syncs in the first group because they order the whole
        // submission behind earlier work on the other queue.
        summary.run |= crate::list::has_setup_sync(list);
        summary
    }).collect();
    drop(owners);
    if reuse && scratch.hosts.capacity() <= 4096 && scratch.written.capacity() <= 8192
        && scratch.by_copy.capacity() <= 8192
    {
        scratch.hosts.clear();
        scratch.written.clear();
        scratch.by_copy.clear();
        SCRATCH.set(scratch);
    }
    // Check at the last planning step under host.submitted, after releasing
    // line and every deferred lock. Never hold the registry across submit.
    let cuts = cut_bounds_with_options(
        &sums,
        parts(),
        threshold,
        split_low(),
        split_readback(),
        || crate::copyback::buffers::first_copy_list(&textures, &tex_ends),
    );
    Plan { cuts, hosts: counts, summaries: sums }
}

#[cfg(test)]
fn cut_bounds(sums: &[Summary], groups: usize) -> Vec<usize> {
    match cut_bounds_with(sums, groups, 256, || false) {
        Cuts::Split(bounds) => bounds,
        Cuts::Fallback => vec![0, sums.len()],
        Cuts::Whole => unreachable!(),
    }
}

#[cfg(test)]
fn cut_bounds_with(
    sums: &[Summary],
    groups: usize,
    threshold: u64,
    will_copy: impl FnOnce() -> bool,
) -> Cuts {
    cut_bounds_with_mode(sums, groups, threshold, false, will_copy)
}

#[cfg(test)]
fn cut_bounds_with_mode(
    sums: &[Summary],
    groups: usize,
    threshold: u64,
    low: bool,
    will_copy: impl FnOnce() -> bool,
) -> Cuts {
    cut_bounds_with_options(sums, groups, threshold, low, false, || {
        will_copy().then_some(0)
    })
}

fn cut_target(total: u64, remaining: usize, first_cut: bool, low: bool) -> u64 {
    if low && first_cut {
        (total >> 2).max(1)
    } else {
        total >> remaining
    }
}

fn cut_bounds_with_options(
    sums: &[Summary],
    groups: usize,
    threshold: u64,
    low: bool,
    allow_readback_prefix: bool,
    first_readback: impl FnOnce() -> Option<usize>,
) -> Cuts {
    let n = sums.len();
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < threshold {
        add(SMALL, 1);
        return Cuts::Fallback;
    }
    // The remaining cut count is also the shift for the next target:
    // one quarter then one half for three groups, just half for two
    // (or one quarter first when `VODKA_SENDPREP_SPLIT_LOW=1`).
    let mut remaining = groups - 1;
    let mut bounds = Vec::with_capacity(groups + 1);
    bounds.push(0);
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut covered = 0;
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        if remaining == 0 {
            break;
        }
        let first_cut = bounds.len() == 1;
        if weight < cut_target(total, remaining, first_cut, low) {
            continue;
        }
        prefix.take(&sums[covered..j]);
        covered = j;
        match rest_reason(&prefix, &sums[j..]) {
            None => {
                bounds.push(j);
                if low && first_cut {
                    remaining -= 1;
                }
                while remaining != 0 && weight >= total >> remaining {
                    remaining -= 1;
                }
            }
            Some(why) => {
                add(why, 1);
                // Each look scans what follows: a few, then the rest goes
                // as one group.
                tries += 1;
                if tries >= MAX_TRIES {
                    break;
                }
            }
        }
    }
    add(MISSED, remaining as u64);
    // CUWF #1048: the title reads exposure targets without waiting. Keep
    // their copies behind the whole call, as with send-as-prepared off.
    if bounds.len() == 1 {
        return Cuts::Fallback;
    }
    if let Some(readback_idx) = first_readback() {
        if !allow_readback_prefix || readback_idx == 0 {
            add(CUT_READBACK, 1);
            return Cuts::Whole;
        }
        // `VODKA_SENDPREP_SPLIT_READBACK=1`: allow splitting prefix lists
        // strictly before `readback_idx` (they have no readback themselves),
        // while keeping `readback_idx` and its entire suffix intact in the
        // final group so copyback runs behind the whole call.
        bounds.retain(|&b| b <= readback_idx);
        if bounds.len() == 1 {
            // Planned cuts all landed after `readback_idx`; check whether
            // cutting right before `readback_idx` is dependency-closed.
            let prefix_weight: u64 = sums[..readback_idx].iter().map(|s| s.weight).sum();
            if prefix_weight > 0 {
                let mut p = Prefix::default();
                p.take(&sums[..readback_idx]);
                if rest_reason(&p, &sums[readback_idx..]).is_none() {
                    bounds.push(readback_idx);
                }
            }
        }
        if bounds.len() == 1 {
            add(CUT_READBACK, 1);
            return Cuts::Whole;
        }
    }
    bounds.push(n);
    Cuts::Split(bounds)
}

/// The call this thread is sending, for the hooks in `Host::submit`.
struct Call {
    mode: u8,
    bounds: Vec<usize>,
    summaries: Vec<Summary>,
    /// Report: where each group's runs end in the one submission.
    run_ends: Vec<usize>,
    /// Live: the group being submitted.
    group: usize,
    /// The last group sent, and the fence value behind it.
    last_sent: Option<(usize, u64)>,
    /// Live: when each group was sent.
    sends: Vec<Instant>,
    /// The submission under way: its start, and each run's preparation's end.
    begun: Option<Instant>,
    prepared: Vec<Instant>,
}

thread_local! {
    static CALL: RefCell<Option<Call>> = const { RefCell::new(None) };
}

/// Clears this thread's call when the send is over, however it ends.
struct Clear;
impl Drop for Clear {
    fn drop(&mut self) {
        CALL.with(|c| *c.borrow_mut() = None);
    }
}

/// From `crate::queue`'s `submit_cut`, for the lists of a call that run at
/// once, sent ahead ([`super::late`]): `false` with the switch off (the
/// caller sends them as before), else they are sent here.
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize) -> bool {
    let m = mode();
    if m == OFF {
        return false;
    }
    line_due();
    add(CALLS, 1);
    if lists.len() < 2 {
        add(SMALL, 1);
        return false;
    }
    if starved_split() && should_skip_split_for_depth(true, host.queue_depth(queue), starved_depth())
    {
        return false;
    }
    let threshold = min_weight();
    if quick_weight(lists, threshold) < threshold {
        add(SMALL, 1);
        return false;
    }
    let planning = Instant::now();
    let mut submitted = Some(host.submitted.lock().unwrap_or_else(|e| e.into_inner()));
    let plan = plan_with(lists, threshold);
    add(PLAN_US, planning.elapsed().as_micros() as u64);
    let bounds = match plan.cuts {
        Cuts::Fallback => return false,
        Cuts::Whole => {
            // Returning false here would release both ordering locks. A
            // signal could pass us or another call could take the owed copy.
            let (taken, order) = crate::list::detach(lists);
            drop(host.execute_late_group(taken, order, queue, [0; 2], submitted));
            return true;
        }
        Cuts::Split(bounds) => bounds,
    };
    let groups = bounds.len() - 1;
    let _clear = Clear;
    if m == REPORT {
        let (taken, order) = crate::list::detach(lists);
        let mut run_ends = Vec::with_capacity(groups);
        let mut at = 0;
        for g in 0..groups {
            at += plan.hosts[bounds[g]..bounds[g + 1]].iter().sum::<usize>();
            run_ends.push(at);
        }
        if at == order.len() && order.iter().enumerate().all(|(i, &o)| i == o) {
            CALL.with(|c| {
                *c.borrow_mut() = Some(Call {
                    mode: m,
                    bounds,
                    summaries: Vec::new(),
                    run_ends,
                    group: 0,
                    last_sent: None,
                    sends: Vec::new(),
                    begun: None,
                    prepared: Vec::new(),
                })
            });
        } else {
            add(UNMATCHED, 1);
        }
        drop(host.execute_late_group(taken, order, queue, [0; 2], submitted));
        return true;
    }
    CALL.with(|c| {
        *c.borrow_mut() = Some(Call {
            mode: m,
            bounds: bounds.clone(),
            summaries: plan.summaries,
            run_ends: Vec::new(),
            group: 0,
            last_sent: None,
            sends: Vec::new(),
            begun: None,
            prepared: Vec::new(),
        })
    });
    for g in 0..groups {
        CALL.with(|c| {
            if let Some(call) = c.borrow_mut().as_mut() {
                call.group = g;
            }
        });
        let (taken, order) = crate::list::detach(&lists[bounds[g]..bounds[g + 1]]);
        submitted = host.execute_late_group(taken, order, queue, [0; 2], submitted);
    }
    drop(submitted);
    let sends = CALL.with(|c| c.borrow_mut().as_mut().map(|call| std::mem::take(&mut call.sends))).unwrap_or_default();
    add(GROUPS, sends.len() as u64);
    if sends.len() > 1 {
        add(SPLIT, 1);
        add(EARLY, (sends.len() - 1) as u64);
        let last = sends[sends.len() - 1];
        let advance: u64 = sends[..sends.len() - 1].iter().map(|&t| last.duration_since(t).as_micros() as u64).sum();
        add(ADVANCE_US, advance);
    }
    true
}

/// `Host::submit`, on entry.
pub(super) fn begin() {
    if mode() == OFF {
        return;
    }
    CALL.with(|c| {
        if let Some(call) = c.borrow_mut().as_mut() {
            call.begun = Some(Instant::now());
            call.prepared.clear();
        }
    });
}

/// `Host::submit`: a run's steps have run.
pub(super) fn prepared() {
    if mode() == OFF {
        return;
    }
    CALL.with(|c| {
        if let Some(call) = c.borrow_mut().as_mut() {
            call.prepared.push(Instant::now());
        }
    });
}

/// `Host::submit`: the submission's preparing waits for flights or settles
/// them (a read of what they write, a step that may write title memory, a
/// stale refresh under their writes, a fill's wait, the card's compare
/// results low). Counted for the later groups of a split call: the cost the
/// checks did not foresee.
pub(super) fn blocked() {
    if mode() != LIVE {
        return;
    }
    CALL.with(|c| {
        if let Some(call) = c.borrow().as_ref()
            && call.group > 0
        {
            add(LATER_BLOCKED, 1);
        }
    });
}

/// `Host::submit`: the group was sent with its fence signalled behind it.
pub(super) fn sent(sent: &super::Sent, runs: usize) {
    if mode() == OFF {
        return;
    }
    let super::Sent { queue, fence, back, backs, closed, .. } = sent;
    CALL.with(|c| {
        let mut c = c.borrow_mut();
        let Some(call) = c.as_mut() else { return };
        let now = Instant::now();
        if let Some(begun) = call.begun.take() {
            let outside = match (call.prepared.first(), call.prepared.last()) {
                (Some(&first), Some(&last)) => first.duration_since(begun) + now.duration_since(last),
                _ => now.duration_since(begun),
            };
            add(SUBMITS, 1);
            add(OUTSIDE_US, outside.as_micros() as u64);
        }
        if call.mode == REPORT {
            let groups = call.run_ends.len();
            add(GROUPS, groups as u64);
            if groups > 1 {
                add(SPLIT, 1);
                add(EARLY, (groups - 1) as u64);
            }
            if call.prepared.len() != runs || call.run_ends.last() != Some(&runs) {
                add(UNMATCHED, 1);
                return;
            }
            let advance: u64 = call.run_ends[..groups - 1]
                .iter()
                .filter(|&&end| end > 0)
                .map(|&end| now.duration_since(call.prepared[end - 1]).as_micros() as u64)
                .sum();
            add(ADVANCE_US, advance);
            return;
        }
        // Live: in order, above the group before.
        let g = call.group;
        if let Some((before, value)) = call.last_sent
            && (g <= before || *fence <= value)
        {
            add(ORDER_BAD, 1);
            said(
                "order_violations",
                format_args!("group {g} sent after group {before} (fence {fence} after {value}) on host queue {queue}"),
            );
        }
        call.last_sent = Some((g, *fence));
        call.sends.push(now);
        let end = call.bounds[g + 1];
        let rest = &call.summaries[end..];
        if rest.is_empty() {
            return;
        }
        // Check against this group's actual write ranges, including
        // the card copies that preparation added.
        let mut p = Prefix::default();
        p.take(&call.summaries[call.bounds[g]..end]);
        let more: Vec<(usize, usize, usize)> = back
            .iter()
            .flat_map(|(s, r)| {
                let o = std::sync::Arc::as_ptr(s) as usize;
                r.iter().map(move |&(a, b)| (o, a, b))
            })
            .chain(backs.iter().map(|&(a, b)| (0, a, b)))
            .chain(super::closed_in_line(closed))
            .collect();
        super::join_ranges(&mut p.written, more.iter().map(|&(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut p.by_copy, more);
        if let Some(why) = rest_reason(&p, rest) {
            add(DEP_UNSENT, 1);
            said("sent_with_unsent_dependency", format_args!("group {g} of {}: {}", call.bounds.len() - 1, reason_name(why)));
        }
        add(PLAN_US, now.elapsed().as_micros() as u64);
    });
}

/// The interval's line every 5 s; called at each call with the switch on.
fn line_due() {
    static LINE_MS: AtomicU64 = AtomicU64::new(0);
    static SHOWN: Mutex<([u64; N], u64, u64)> = Mutex::new(([0; N], 0, 0));
    let now = super::now_ms();
    let last = LINE_MS.load(Relaxed);
    if now < last + 5_000 || LINE_MS.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let total: [u64; N] = std::array::from_fn(|i| TOTAL[i].load(Relaxed));
    let frame = crate::frame::current();
    let (d, frames, secs) = {
        let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        let d: [u64; N] = std::array::from_fn(|i| total[i].saturating_sub(shown.0[i]));
        let since = if shown.2 == 0 { FIRST_FRAME.load(Relaxed) } else { shown.1 };
        let secs = (if shown.2 == 0 { 0 } else { now.saturating_sub(shown.2) }) as f64 / 1e3;
        *shown = (total, frame, now.max(1));
        (d, frame.saturating_sub(since).max(1) as f64, secs)
    };
    say(&d, frames, &format!("last {secs:.0} s"));
}

fn say(d: &[u64; N], frames: f64, when: &str) {
    let per = |n: u64| n as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let outside = if d[SUBMITS] == 0 { 0.0 } else { d[OUTSIDE_US] as f64 / 1e3 / d[SUBMITS] as f64 };
    tracing::info!(
        "send as prepared (LARP_SEND_AS_PREPARED={}) {when}: frames={frames:.0} calls={} split_calls={} small_calls={} \
         groups_per_frame={:.2} sent_early_per_frame={:.2} ms_gained_per_frame={:.2} ({}) \
         outside_steps_ms_per_submission={outside:.3} submissions={} plan_check_ms_per_frame={:.3} \
         later_groups_waited_for_flights={} unmatched={}; cut-offs: named_twice={} run={} title_write={} read_refresh={} \
         read_fill={} read_host={} read_copy={} targets_missed={} readback={}; must be zero: order_violations={} \
         sent_with_unsent_dependency={}",
        name(mode()),
        d[CALLS],
        d[SPLIT],
        d[SMALL],
        per(d[GROUPS]),
        per(d[EARLY]),
        ms(d[ADVANCE_US]),
        if mode() == REPORT {
            "upper bound: planned groups' last list prepared to the send"
        } else {
            "early groups on the queue ahead of their call's last"
        },
        d[SUBMITS],
        ms(d[PLAN_US]),
        d[LATER_BLOCKED],
        d[UNMATCHED],
        d[CUT_TWICE],
        d[CUT_RUN],
        d[CUT_TITLE_WRITE],
        d[CUT_READ_REFRESH],
        d[CUT_READ_FILL],
        d[CUT_READ_HOST],
        d[CUT_READ_COPY],
        d[MISSED],
        d[CUT_READBACK],
        d[ORDER_BAD],
        d[DEP_UNSENT],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sendprep_index_switch() {
        for raw in [None, Some("0"), Some("off"), Some(""), Some("2")] {
            assert!(!parse_switch(raw));
        }
        assert!(parse_switch(Some("1")));
        assert!(parse_switch(Some(" TRUE ")));
    }

    #[test]
    fn indexed_owners_match_linear_across_snapshots() {
        let mut by = vec![(2, 10, 20), (1, 20, 30), (0, 0, 500), (2, 10, 20)];
        for n in [4, 63, 64, 1024] {
            by.extend((by.len()..n).map(|i| {
                let start = (i * 71) % 400;
                (i % 7, start, start + 1 + i % 17)
            }));
            let slow = Owners::build(&by, false);
            let fast = Owners::build(&by, true);
            assert_eq!(fast.sorted.is_empty(), n < 64);
            for from in 0..502 {
                let to = from + 10;
                let expected: Vec<_> = slow.overlaps(from, to).collect();
                assert_eq!(fast.overlaps(from, to).collect::<Vec<_>>(), expected);
                assert_eq!(fast.one_owner(from, to), slow.one_owner(from, to));
                for mine in [0, 1, 2, 7] {
                    assert_eq!(fast.other(mine, from, to), slow.other(mine, from, to));
                }
            }
        }
        // Re-plan the same prepared refresh after a landing changes ownership.
        let mut prepared = prepare(&super::super::Deferred::default());
        prepared.refreshes.push((2, 10, 20));
        for owner in [1, 2, 0] {
            let ranges = vec![(owner, 10, 20); 80];
            let mut sums = [Summary::default(), Summary::default()];
            for (sum, enabled) in sums.iter_mut().zip([false, true]) {
                let owners = Owners::build(&ranges, enabled);
                sum.take_prepared(&prepared, Some((&[(10, 20)], &owners)));
            }
            assert_eq!(sums[0].writes, sums[1].writes);
            assert_eq!(sums[0].title_writes, sums[1].title_writes);
            assert_eq!(sums[1].writes.is_empty(), owner == 2);
        }
    }

    #[test]
    fn only_heavy_batches_are_split_at_title_list_boundaries() {
        let mut lists = [63, 64, 128].map(|weight| Summary { weight, ..Summary::default() });
        assert_eq!(cut_bounds(&lists, 3), [0, 3]);
        lists[0].weight += 1;
        assert_eq!(cut_bounds(&lists, 3), [0, 1, 2, 3]);
        assert_eq!(cut_bounds(&lists, 2), [0, 2, 3]);
    }

    #[test]
    fn readback_cancels_every_cut_but_only_checks_splittable_calls() {
        let lists = [64, 64, 128].map(|weight| Summary { weight, ..Summary::default() });
        for groups in [2, 3] {
            assert_eq!(cut_bounds_with(&lists, groups, 256, || true), Cuts::Whole);
            assert_eq!(cut_bounds_with(&lists, groups, 512, || unreachable!()), Cuts::Fallback);
        }
        let blocked = [128, 128].map(|weight| Summary { weight, run: true, ..Summary::default() });
        assert_eq!(cut_bounds_with(&blocked, 2, 256, || unreachable!()), Cuts::Fallback);
    }

    #[test]
    fn readback_veto_retains_the_submission_instead_of_returning_it_to_the_caller() {
        let lists = [128, 128].map(|weight| Summary { weight, ..Summary::default() });
        assert_eq!(cut_bounds_with(&lists, 2, 256, || false), Cuts::Split(vec![0, 1, 2]));
        assert_eq!(cut_bounds_with(&lists, 2, 256, || true), Cuts::Whole);
        assert_eq!(cut_bounds_with(&lists, 2, 257, || unreachable!()), Cuts::Fallback);
    }

    #[test]
    fn delayed_cut_consumes_all_targets_already_reached() {
        let mut lists = [65, 64, 64, 66].map(|weight| Summary {
            weight,
            ..Summary::default()
        });
        // The first boundary reaches the quarter but a setup sync blocks it.
        // The next reaches half (rounded down), satisfying both targets.
        lists[1].run = true;
        assert_eq!(cut_bounds(&lists, 3), [0, 2, 4]);
        assert_eq!(cut_bounds(&lists, 2), [0, 2, 4]);
        lists[1].run = false;
        assert_eq!(cut_bounds(&lists, 3), [0, 1, 2, 4]);
    }

    #[test]
    fn duplicate_title_lists_keep_their_single_submission() {
        // The duplicate guard returns before the title lists are inspected.
        let list: This = std::ptr::dangling();
        assert_eq!(plan(&[list, list]).cuts, Cuts::Fallback);
    }

    #[test]
    fn rejects_a_cut_with_a_dependency_in_either_direction() {
        let mut prefix = Prefix::default();
        prefix.take(&[Summary {
            reads: vec![(1, 10, 20, K_REFRESH)],
            writes: vec![(1, 30, 40)],
            ..Summary::default()
        }]);
        assert_eq!(rest_reason(&prefix, &[Summary { run: true, ..Summary::default() }]), Some(CUT_RUN));
        let write = Summary { title_writes: vec![(19, 22)], ..Summary::default() };
        assert_eq!(rest_reason(&prefix, &[write]), Some(CUT_TITLE_WRITE));
        for (kind, reason) in [(K_REFRESH, CUT_READ_REFRESH), (K_FILL, CUT_READ_FILL), (K_HOST, CUT_READ_HOST), (K_COPY, CUT_READ_COPY)] {
            let read = Summary { reads: vec![(2, 35, 45, kind)], ..Summary::default() };
            assert_eq!(rest_reason(&prefix, &[read]), Some(reason));
        }
        let read = Summary { reads: vec![(1, 35, 45, K_REFRESH), (0, 40, 50, K_HOST)], ..Summary::default() };
        assert_eq!(rest_reason(&prefix, &[read]), None);
    }

    #[test]
    fn split_low_env_parsing_and_min_weight_resolution() {
        assert!(!parse_env_bool(None));
        assert!(!parse_env_bool(Some("0")));
        assert!(!parse_env_bool(Some("false")));
        assert!(parse_env_bool(Some("1")));
        assert!(parse_env_bool(Some("true")));
        assert!(parse_env_bool(Some("YES")));

        // Default off: 512 on <=12T, 256 on >12T.
        assert_eq!(resolve_min_weight(None, 12, false), 512);
        assert_eq!(resolve_min_weight(None, 16, false), 256);
        // Opt-in VODKA_SENDPREP_SPLIT_LOW=1 lowers default min_weight to 16.
        assert_eq!(resolve_min_weight(None, 12, true), 16);
        assert_eq!(resolve_min_weight(None, 16, true), 16);
        // Explicit LARP_SEND_AS_PREPARED_MIN_WEIGHT always wins.
        assert_eq!(resolve_min_weight(Some("64"), 12, true), 64);
        assert_eq!(resolve_min_weight(Some("128"), 16, false), 128);
    }

    #[test]
    fn split_low_cuts_early_at_quarter_weight_with_two_parts() {
        let lists = [4, 4, 4, 4].map(|weight| Summary { weight, ..Summary::default() });
        // Normal mode with 2 parts cuts at 50% (index 2).
        assert_eq!(cut_bounds_with_mode(&lists, 2, 16, false, || false), Cuts::Split(vec![0, 2, 4]));
        // Low-threshold mode with 2 parts cuts early at 25% (index 1).
        assert_eq!(cut_bounds_with_mode(&lists, 2, 16, true, || false), Cuts::Split(vec![0, 1, 4]));
        // With 3 parts, low-threshold mode still cuts at 25% then 50%.
        assert_eq!(cut_bounds_with_mode(&lists, 3, 16, true, || false), Cuts::Split(vec![0, 1, 2, 4]));
        // Below min_weight=16 still falls back without splitting.
        let small = [3, 4, 4, 4].map(|weight| Summary { weight, ..Summary::default() });
        assert_eq!(cut_bounds_with_mode(&small, 2, 16, true, || unreachable!()), Cuts::Fallback);
    }

    #[test]
    fn split_low_preserves_dependency_and_readback_safety() {
        let mut lists = [4, 4, 4, 4].map(|weight| Summary { weight, ..Summary::default() });
        // Readback veto still retains whole submission.
        assert_eq!(cut_bounds_with_mode(&lists, 2, 16, true, || true), Cuts::Whole);
        // Setup sync / run in the second list blocks the 25% cut and defers to 50%.
        lists[1].run = true;
        assert_eq!(cut_bounds_with_mode(&lists, 2, 16, true, || false), Cuts::Split(vec![0, 2, 4]));
        // Setup sync / run in the last list blocks all cuts.
        lists[3].run = true;
        assert_eq!(cut_bounds_with_mode(&lists, 2, 16, true, || unreachable!()), Cuts::Fallback);
    }

    #[test]
    fn split_readback_splits_prefix_strictly_before_readback_and_keeps_suffix_intact() {
        let lists = [64, 64, 64, 64].map(|weight| Summary { weight, ..Summary::default() });
        // Default off: any readback vetoes the whole call.
        assert_eq!(cut_bounds_with_options(&lists, 2, 256, false, false, || Some(2)), Cuts::Whole);
        // Opt-in on: readback at index 2 allows splitting [0..2] ahead of [2..4].
        assert_eq!(
            cut_bounds_with_options(&lists, 2, 256, false, true, || Some(2)),
            Cuts::Split(vec![0, 2, 4])
        );
        // With 3 parts and readback at index 2, planned cuts [0, 1, 2] all precede 2.
        assert_eq!(
            cut_bounds_with_options(&lists, 3, 256, false, true, || Some(2)),
            Cuts::Split(vec![0, 1, 2, 4])
        );
        // With 3 parts and readback at index 1, cut at 2 is dropped so list 1 and its
        // suffix [1..4] stay together in the final group.
        assert_eq!(
            cut_bounds_with_options(&lists, 3, 256, false, true, || Some(1)),
            Cuts::Split(vec![0, 1, 4])
        );
        // Even with 2 parts (normal target at index 2) and readback at index 1,
        // fallback prefix cut at index 1 splits [0..1] ahead of [1..4].
        assert_eq!(
            cut_bounds_with_options(&lists, 2, 256, false, true, || Some(1)),
            Cuts::Split(vec![0, 1, 4])
        );
        // Composes with VODKA_SENDPREP_SPLIT_LOW=1 (threshold 16, quarter first cut).
        let low_lists = [4, 4, 4, 4].map(|weight| Summary { weight, ..Summary::default() });
        assert_eq!(
            cut_bounds_with_options(&low_lists, 2, 16, true, true, || Some(3)),
            Cuts::Split(vec![0, 1, 4])
        );
        assert_eq!(
            cut_bounds_with_options(&low_lists, 3, 16, true, true, || Some(1)),
            Cuts::Split(vec![0, 1, 4])
        );
    }

    #[test]
    fn split_readback_never_splits_readback_list_zero_or_dependent_prefix() {
        let lists = [64, 64, 64, 64].map(|weight| Summary { weight, ..Summary::default() });
        // Readback in list 0 (or owed first-copy): no prefix before it -> Whole.
        assert_eq!(cut_bounds_with_options(&lists, 2, 256, false, true, || Some(0)), Cuts::Whole);
        assert_eq!(cut_bounds_with_options(&lists, 2, 16, true, true, || Some(0)), Cuts::Whole);

        // Dependency between prefix [0..1] and readback list 1 blocks fallback cut at 1.
        let mut dep_lists = [64, 64, 64, 64].map(|weight| Summary { weight, ..Summary::default() });
        dep_lists[0].writes.push((1, 100, 200));
        dep_lists[1].reads.push((2, 150, 180, K_HOST));
        // Normal 2-part cut at index 2 is valid against [2..4], so planned bounds = [0, 2].
        // Retaining <= 1 leaves [0], and fallback cut at 1 is rejected by rest_reason -> Whole.
        assert_eq!(cut_bounds_with_options(&dep_lists, 2, 256, false, true, || Some(1)), Cuts::Whole);

        // Setup sync / run in the readback list blocks any cut before it.
        let mut run_lists = [64, 64, 64, 64].map(|weight| Summary { weight, ..Summary::default() });
        run_lists[1].run = true;
        // Planned cut is at index 2; retaining <= 1 leaves [0]; fallback cut at 1 sees run -> Whole.
        assert_eq!(cut_bounds_with_options(&run_lists, 2, 256, false, true, || Some(1)), Cuts::Whole);
    }

    #[test]
    fn starved_split_switch_depth_parsing_and_gating() {
        // VODKA_SENDPREP_STARVED_SPLIT defaults off (uses parse_env_bool).
        assert!(!parse_env_bool(None));
        assert!(!parse_env_bool(Some("0")));
        assert!(parse_env_bool(Some("1")));

        // VODKA_SENDPREP_STARVED_DEPTH defaults to 2, accepts 1..=4, rejects 0 / >4 / invalid.
        assert_eq!(parse_starved_depth(None), 2);
        assert_eq!(parse_starved_depth(Some("")), 2);
        assert_eq!(parse_starved_depth(Some("0")), 2);
        assert_eq!(parse_starved_depth(Some("5")), 2);
        assert_eq!(parse_starved_depth(Some("abc")), 2);
        assert_eq!(parse_starved_depth(Some("1")), 1);
        assert_eq!(parse_starved_depth(Some("2")), 2);
        assert_eq!(parse_starved_depth(Some("3")), 3);
        assert_eq!(parse_starved_depth(Some("4")), 4);

        // When disabled, never skips splitting regardless of queue depth.
        assert!(!should_skip_split_for_depth(false, 0, 2));
        assert!(!should_skip_split_for_depth(false, 2, 2));
        assert!(!should_skip_split_for_depth(false, 10, 2));

        // When enabled, splits when depth <= max_depth (queue close to dry),
        // and skips splitting when depth > max_depth (GPU already has queued work).
        assert!(!should_skip_split_for_depth(true, 0, 2));
        assert!(!should_skip_split_for_depth(true, 1, 2));
        assert!(!should_skip_split_for_depth(true, 2, 2));
        assert!(should_skip_split_for_depth(true, 3, 2));
        assert!(should_skip_split_for_depth(true, 8, 2));

        // Respects custom max_depth.
        assert!(!should_skip_split_for_depth(true, 1, 1));
        assert!(should_skip_split_for_depth(true, 2, 1));
        assert!(!should_skip_split_for_depth(true, 4, 4));
        assert!(should_skip_split_for_depth(true, 5, 4));
    }
    #[test]
    fn prep_at_close_env_parsing() {
        for on in ["1", " ON ", "True", "yes"] {
            assert!(parse_switch(Some(on)), "{on}");
        }
        for off in ["", "0", "off", "false", "2"] {
            assert!(!parse_switch(Some(off)), "{off}");
        }
        assert!(!parse_switch(None));
    }

    #[test]
    fn prepared_summary_matches_direct_and_invalidates_on_append() {
        use super::super::{Deferred, Step, StepFrom};
        let mut d = Deferred::default();
        d.copies.push(Step::Copy(100, 200, 65536, StepFrom::CopyRegion));
        d.copies.push(Step::Fill(300, 400, 128, StepFrom::FillTable));
        d.copies.push(Step::Run(Box::new(|| {})));
        d.prepared = Some(Box::new(prepare(&d)));
        let cached = d.prepared().unwrap();
        let mut direct = Summary::default();
        let mut early = Summary::default();
        let mut textures = TextureWrites::new();
        add_host(&mut direct, &d, None, &mut textures);
        early.take_prepared(cached, None);
        assert_eq!(direct.weight, early.weight);
        assert_eq!(direct.run, early.run);
        assert_eq!(direct.writes, early.writes);
        assert_eq!(direct.reads, early.reads);
        assert_eq!(direct.title_writes, early.title_writes);
        assert_eq!(textures, cached.textures);
        d.copies.push(Step::Host(Box::new(|| {})));
        assert!(d.prepared().is_none());
        d.clear();
        assert!(d.prepared.is_none());
    }

    #[test]
    fn prepared_touch_merges_only_host_copy_ranges() {
        let mut d = super::super::Deferred::default();
        let mut prepared = prepare(&d);
        prepared.summary.reads = vec![(1, 12, 20, K_REFRESH), (1, 10, 15, K_REFRESH), (0, 90, 100, K_FILL)];
        prepared.summary.writes = vec![(2, 20, 30), (0, 50, 60)];
        prepared.refreshes.push((1, 12, 20));
        prepared.touch = prepared.summary.deferred_touch();

        let owners = Owners::new(&[(2, 15, 25)]);
        let line = (&[(15, 25)][..], &owners);
        let mut merged = Summary::default();
        merged.take_prepared(&prepared, Some(line));
        assert_eq!(merged.title_writes, [(12, 20)]);
        assert_eq!(merged.writes.last(), Some(&(2, 15, 20)));

        d.prepared = Some(Box::new(prepared));
        let mut touch = super::super::Touch::default();
        touch.add_deferred(&d);
        assert_eq!(&*touch.reads[&1], &[(10, 20)]);
        assert_eq!(&*touch.writes[&2], &[(20, 30)]);
        assert_eq!(touch.reads.len(), 1);
        assert_eq!(touch.writes.len(), 1);
    }
}
