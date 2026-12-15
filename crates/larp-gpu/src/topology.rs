//! Soft scheduling hints for six physical cores with two hardware threads each.
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};
use windows_sys::Win32::System::{
    SystemInformation::{
        GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    },
    Threading::{GetCurrentThread, SetThreadIdealProcessor},
};

type Cores = [[u32; 2]; 6];

fn pairs(masks: impl Iterator<Item = usize>) -> Option<Cores> {
    let mut cores = [[0; 2]; 6];
    let mut used = 0;
    let mut masks = masks;
    for core in &mut cores {
        let mask = masks.next()?;
        if mask.count_ones() != 2 || mask & used != 0 {
            return None;
        }
        used |= mask;
        *core = [
            mask.trailing_zeros(),
            usize::BITS - 1 - mask.leading_zeros(),
        ];
    }
    masks.next().is_none().then_some(cores)
}

fn detect() -> Option<Cores> {
    let mut bytes = 0;
    // SAFETY: null buffer requests the required byte count.
    unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
    let size = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    if bytes == 0 || bytes as usize % size != 0 {
        return None;
    }
    let mut records = vec![SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default(); bytes as usize / size];
    // SAFETY: the aligned buffer spans the reported number of bytes.
    if unsafe { GetLogicalProcessorInformation(records.as_mut_ptr(), &mut bytes) } == 0 {
        return None;
    }
    pairs(
        records
            .iter()
            .filter(|r| r.Relationship == RelationProcessorCore)
            .map(|r| r.ProcessorMask),
    )
}

fn cores() -> Option<&'static Cores> {
    static CORES: OnceLock<Option<Cores>> = OnceLock::new();
    CORES
        .get_or_init(|| {
            crate::perf_flags::opt_in(std::env::var("VODKA_SMT_TOPOLOGY").ok().as_deref())
                .then(detect)
                .flatten()
        })
        .as_ref()
}

pub fn enabled() -> bool {
    cores().is_some()
}

fn hint(cpu: u32) {
    // SAFETY: current thread pseudo-handle. Failure leaves scheduling to Windows.
    unsafe { SetThreadIdealProcessor(GetCurrentThread(), cpu) };
}

pub(crate) fn translator(i: usize) {
    if let Some(c) = cores() {
        hint(c[i % 6][1]);
    }
}

thread_local! {
    static ASSIGNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn assign(index: impl FnOnce() -> usize) {
    if !ASSIGNED.replace(true)
        && let Some(c) = cores()
    {
        hint(c[index()][0]);
    }
}

pub fn render() {
    assign(|| 0);
}

pub(crate) fn submit() {
    assign(|| 1);
}

pub fn recorder() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    assign(|| (NEXT.fetch_add(1, Ordering::Relaxed) + 2) % 6);
}

#[test]
fn topology_requires_opt_in_and_six_sibling_pairs() {
    use crate::perf_flags::opt_in;
    assert!(!opt_in(None));
    assert!(!opt_in(Some("0")));
    assert!(opt_in(Some("1")));
    assert_eq!(pairs((0..6).map(|i| 65 << i)).unwrap()[4], [4, 10]);
    assert!(pairs((0..5).map(|i| 3 << (2 * i))).is_none());
    assert!(pairs((0..6).map(|i| 1 << i)).is_none());
    assert!(pairs([3; 6].into_iter()).is_none());
}
