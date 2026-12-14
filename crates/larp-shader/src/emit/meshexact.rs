//! `LARP_MESH_EXACT`: mesh programs tell the host their own vertex and
//! primitive counts instead of the declared maxima.
//!
//! The console program sends its counts from thread 0 in one allocation
//! request (`s_sendmsg` 9, `m0 = vertices | primitives << 12`), inside a
//! branch only thread 0 takes; DXIL wants one `setMeshOutputCounts` that
//! dominates every output write, with the same values in every thread. The
//! two count values are made in the block before that branch, which every
//! lane runs ([`plan`]): the call goes at that block's exit.
//!
//! Modes (unset, `1`, `on`: live exact counts by default; `0`, `off`: off):
//! - `report`: the maxima stay live; thread 0 of each group adds its counts
//!   to the host's report buffer (`shader::mesh_report_slot`), the host
//!   prints them (`larp-gpu`'s `meshreport`); programs are tallied by class
//!   at translation ([`summary`]).
//! - `verify`: `report` plus must-be-zero counters (`cut_*`, `over_max`,
//!   `unequal`), still with the maxima live, and at translation the exact
//!   form is lowered as well and compared with the live one
//!   (`shape_mismatch`).
//! - `1` (default): live exact counts, no report buffer. A program without a
//!   plan keeps the maxima, counted by reason.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::container::SigElement;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, M0, Program, Reg, Value};

/// The mode of [`mesh_exact`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshExact {
    Off,
    Report,
    Verify,
    Live,
}

impl MeshExact {
    /// The switch's value for this mode.
    pub fn name(self) -> &'static str {
        match self {
            MeshExact::Off => "0",
            MeshExact::Report => "report",
            MeshExact::Verify => "verify",
            MeshExact::Live => "1",
        }
    }

    /// Whether translations add to the report buffer.
    pub fn counts(self) -> bool {
        matches!(self, MeshExact::Report | MeshExact::Verify)
    }
}

/// The mode of a switch value (`None`: unset -> ON by default); the second is
/// the value when it is none of the known ones (then off).
fn parse(v: Option<&str>) -> (MeshExact, Option<String>) {
    let Some(v) = v else {
        return (MeshExact::Live, None);
    };
    let v = v.trim().to_ascii_lowercase();
    match v.as_str() {
        "0" | "off" => (MeshExact::Off, None),
        "report" => (MeshExact::Report, None),
        "verify" => (MeshExact::Verify, None),
        "" | "1" | "on" => (MeshExact::Live, None),
        _ => (MeshExact::Off, Some(v)),
    }
}

/// The switch as set (ON by default unless `=0`/`=off`), and the value it was
/// set to when that is none of the known ones (then off).
pub fn mesh_exact_setting() -> (MeshExact, Option<&'static str>) {
    static SET: std::sync::OnceLock<(MeshExact, Option<&'static str>)> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var_os("LARP_MESH_EXACT");
        let (mode, unknown) = parse(v.as_ref().map(|v| v.to_string_lossy()).as_deref());
        (mode, unknown.map(|u| &*Box::leak(u.into_boxed_str())))
    })
}

thread_local! {
    /// The mode a lowering on this thread runs in, over the switch ([`with_mode`]).
    static FORCE: Cell<Option<MeshExact>> = const { Cell::new(None) };
    /// Thread-local override for `VODKA_MESH_OPT` ([`with_mesh_opt`]).
    static FORCE_OPT: Cell<Option<bool>> = const { Cell::new(None) };
}

fn parse_mesh_opt(v: Option<&str>) -> bool {
    let Some(v) = v else { return false };
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true")
}

/// Whether `VODKA_MESH_OPT=1` is active (default OFF; part of `crate::SWITCHES`).
/// Enables provably safe `mesh_pre_cull` elision and widened `m0` count matching.
pub fn mesh_opt() -> bool {
    if let Some(forced) = FORCE_OPT.get() {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var_os("VODKA_MESH_OPT");
        parse_mesh_opt(v.as_ref().map(|v| v.to_string_lossy()).as_deref())
    })
}

/// Runs `f` with `VODKA_MESH_OPT` overridden on this thread.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn with_mesh_opt<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE_OPT, Some(on), f)
}

/// A mesh output count extracted from `m0`: either a dynamic IR value or a
/// compile-time constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Count {
    Value(Value),
    Const(u32),
}

/// The mode translations run in: `LARP_MESH_EXACT` (part of the shader
/// cache's key, `crate::SWITCHES`), or the one [`with_mode`] sets.
pub fn mesh_exact() -> MeshExact {
    FORCE.get().unwrap_or_else(|| mesh_exact_setting().0)
}

/// Whether a lowering on this thread runs under [`with_mode`].
pub(super) fn forced() -> bool {
    FORCE.get().is_some()
}

/// Runs `f` with lowerings on this thread in mode `m` (verify's second,
/// exact lowering).
pub(super) fn with_mode<R>(m: MeshExact, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE, Some(m), f)
}

/// Where the counts are and where the call goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Plan {
    /// IR block D: the request block's immediate dominator; the call goes at its exit.
    pub block: usize,
    pub vertices: Count,
    pub primitives: Count,
}

const SHAPE: &str = "m0 shape";

fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) if (128..=192).contains(&c) => Some((c - 128) as u32),
        Operand::Literal(k) => Some(k),
        _ => None,
    }
}

/// The count plan of mesh program `p` whose exports lie in `export_blocks`,
/// or why there is none.
pub(super) fn plan(p: &Program, export_blocks: &HashSet<usize>, alloc_req: u16) -> Result<Plan, &'static str> {
    let opt = mesh_opt();
    let requests: Vec<(usize, usize)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, blk)| blk.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| {
            inst.name() == "s_sendmsg" && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == alloc_req)
        })
        .map(|(b, i, _)| (b, i))
        .collect();
    let &[(a, ri)] = &requests[..] else {
        return Err("requests");
    };
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def.insert(w, (b, i));
            }
        }
    }
    let inst_at = |(b, i): (usize, usize)| &p.blocks[b].insts[i];
    let scalar_src = |inst: &crate::ir::Inst, k: usize| -> Option<Value> {
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        match src.get(k)? {
            &Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
            _ => None,
        }
    };
    let const_src = |inst: &crate::ir::Inst, k: usize| -> Option<u32> {
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        const_u32(src.get(k)?)
    };
    // a value through its plain copies
    let moves = |mut v: Value| -> Value {
        for _ in 0..64 {
            match def.get(&v).map(|&s| inst_at(s)) {
                Some(inst) if inst.name() == "s_mov_b32" => match scalar_src(inst, 0) {
                    Some(w) => v = w,
                    None => break,
                },
                _ => break,
            }
        }
        v
    };
    let m0 = inst_at((a, ri)).read(Reg::S(M0)).ok_or(SHAPE)?;
    let root = def.get(&moves(m0)).map(|&s| inst_at(s)).ok_or(SHAPE)?;
    let shifted = |v: Value| -> Option<Value> {
        let inst = def.get(&v).map(|&s| inst_at(s))?;
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let by_12 = matches!(src.get(1), Some(Operand::Const(140)) | Some(Operand::Literal(12)));
        if inst.name() == "s_lshl_b32" && by_12 {
            return scalar_src(inst, 0).map(&moves);
        }
        if opt && inst.name() == "s_mul_i32" {
            if matches!(src.get(1), Some(Operand::Literal(4096))) {
                return scalar_src(inst, 0).map(&moves);
            }
            if matches!(src.get(0), Some(Operand::Literal(4096))) {
                return scalar_src(inst, 1).map(&moves);
            }
        }
        None
    };
    let (vertices, primitives) = if opt && root.name() == "s_mov_b32" {
        let k = const_src(root, 0).ok_or(SHAPE)?;
        (Count::Const(k & 0xFFF), Count::Const((k >> 12) & 0xFFF))
    } else {
        let valid_comb = root.name() == "s_or_b32"
            || (opt && matches!(root.name(), "s_add_u32" | "s_add_i32"));
        if !valid_comb {
            return Err(SHAPE);
        }
        let s0 = scalar_src(root, 0).map(&moves);
        let s1 = scalar_src(root, 1).map(&moves);
        match (s0, s1) {
            (Some(v0), Some(v1)) => match (shifted(v0), shifted(v1)) {
                (None, Some(pr)) => (Count::Value(v0), Count::Value(pr)),
                (Some(pr), None) => (Count::Value(v1), Count::Value(pr)),
                _ => return Err(SHAPE),
            },
            (Some(v), None) if opt => {
                let k = const_src(root, 1).ok_or(SHAPE)?;
                if let Some(pr) = shifted(v) {
                    if k > 0xFFF {
                        return Err(SHAPE);
                    }
                    (Count::Const(k), Count::Value(pr))
                } else if k != 0 && k & 0xFFF == 0 {
                    (Count::Value(v), Count::Const((k >> 12) & 0xFFF))
                } else {
                    return Err(SHAPE);
                }
            }
            (None, Some(v)) if opt => {
                let k = const_src(root, 0).ok_or(SHAPE)?;
                if let Some(pr) = shifted(v) {
                    if k > 0xFFF {
                        return Err(SHAPE);
                    }
                    (Count::Const(k), Count::Value(pr))
                } else if k != 0 && k & 0xFFF == 0 {
                    (Count::Value(v), Count::Const((k >> 12) & 0xFFF))
                } else {
                    return Err(SHAPE);
                }
            }
            _ => return Err(SHAPE),
        }
    };
    // V and P: made outside the request block (not by its instructions, not by its joins)
    let phis_a: HashSet<Value> = p.blocks[a].phis.iter().map(|phi| phi.value).collect();
    for c in [vertices, primitives] {
        if let Count::Value(v) = c {
            if def.get(&v).is_some_and(|d| d.0 == a) || phis_a.contains(&v) {
                return Err(SHAPE);
            }
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let d = idom[a];
    if d == usize::MAX || d == a {
        return Err("request in the entry");
    }
    // every block reached from the entry without passing D
    let without_d = reached(p, 0, d);
    if export_blocks.contains(&d) || export_blocks.iter().any(|&e| without_d[e]) {
        return Err("export not behind");
    }
    let ends = |b: usize| matches!(p.blocks[b].exit, Exit::End | Exit::Indirect);
    if d != 0 && (0..p.blocks.len()).any(|b| without_d[b] && ends(b)) {
        return Err("not every lane");
    }
    // D again from its own successors: a loop
    let mut again = vec![false; p.blocks.len()];
    let mut stack: Vec<usize> = p.blocks[d].exit.successors().to_vec();
    while let Some(b) = stack.pop() {
        if b == d {
            return Err("in a loop");
        }
        if !std::mem::replace(&mut again[b], true) {
            stack.extend(p.blocks[b].exit.successors());
        }
    }
    Ok(Plan { block: d, vertices, primitives })
}

/// The blocks reached from `from` without entering `avoid` (`from` itself
/// counts unless it is `avoid`).
fn reached(p: &Program, from: usize, avoid: usize) -> Vec<bool> {
    let mut seen = vec![false; p.blocks.len()];
    if from == avoid {
        return seen;
    }
    let mut stack = vec![from];
    seen[from] = true;
    while let Some(b) = stack.pop() {
        for s in p.blocks[b].exit.successors() {
            if s != avoid && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    seen
}

/// Whether host block `dom` dominates every block of `blocks` in the graph
/// `succ` from `entry`.
pub(super) fn dominates_all(succ: &[Vec<usize>], entry: usize, dom: usize, blocks: &[usize]) -> bool {
    if dom == entry {
        return true;
    }
    let mut seen = vec![false; succ.len()];
    let mut stack = vec![entry];
    seen[entry] = true;
    while let Some(b) = stack.pop() {
        for &s in &succ[b] {
            if s != dom && !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    blocks.iter().all(|&b| b == dom || !seen.get(b).copied().unwrap_or(false))
}

/// Whether `prim_export_blocks` post-dominates `start_block` in `p`: every path
/// from `start_block` to any `Exit::End` or `Exit::Indirect` must pass through
/// at least one block in `prim_export_blocks`.
///
/// When `prim_export_blocks` contains only blocks where every lane of the group
/// unconditionally executes a `Target::Primitive` export (`emitIndices`), and
/// `max_primitives <= threads`, every lane `flat < p` is guaranteed to write
/// its own primitive index before exiting, so `mesh_pre_cull` is redundant.
pub(super) fn can_skip_pre_cull(
    p: &Program,
    start_block: usize,
    prim_export_blocks: &HashSet<usize>,
) -> bool {
    if prim_export_blocks.is_empty() || start_block >= p.blocks.len() {
        return false;
    }
    let mut seen = vec![false; p.blocks.len()];
    let mut stack = vec![start_block];
    seen[start_block] = true;
    while let Some(b) = stack.pop() {
        if prim_export_blocks.contains(&b) {
            continue;
        }
        if matches!(p.blocks[b].exit, Exit::End | Exit::Indirect) {
            return false;
        }
        for s in p.blocks[b].exit.successors() {
            if !seen[s] {
                seen[s] = true;
                stack.push(s);
            }
        }
    }
    true
}

/// What verify compares between the live (maxima) lowering and the exact
/// one of a program: the outputs' signatures and declared maxima, the
/// count calls and output writes, the wave size; and, of the exact one,
/// whether its count call dominates every output write in the host's own
/// block graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Shape {
    pub count_calls: u32,
    pub vertex_stores: u32,
    pub primitive_stores: u32,
    pub index_writes: u32,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    pub max: (u32, u32),
    pub wave: Option<u32>,
    /// Exact form: the call dominates every write (`true` for the maxima form, whose call is
    /// in the entry block).
    pub dominated: bool,
}

/// Mesh programs lowered, by class: `exact` or the reason the plan failed.
static CLASSES: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
/// Verify: programs whose two forms were compared, and those that differed.
static SHAPES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Verify: the first programs that differed (hashes), for the summary.
static MISMATCHED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Counts one lowered mesh program in `class`.
pub(super) fn tally(class: &'static str) {
    *CLASSES.lock().unwrap_or_else(|e| e.into_inner()).entry(class).or_insert(0) += 1;
}

/// Counts one comparison of verify's two forms.
pub(super) fn tally_shape(same: bool, hash: u64) {
    SHAPES[0].fetch_add(1, Relaxed);
    if !same {
        SHAPES[1].fetch_add(1, Relaxed);
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if m.len() < 8 {
            m.push(hash);
        }
    }
}

/// The translation-time tally as one line (`None` with the switch off):
/// mesh programs lowered this run (a translation served from the shader
/// cache is not lowered and not counted) by class, and in verify the
/// comparisons of the two forms.
pub fn summary() -> Option<String> {
    let mode = mesh_exact_setting().0;
    if mode == MeshExact::Off {
        return None;
    }
    let classes = CLASSES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let total: u64 = classes.values().sum();
    let exact = classes.get("exact").copied().unwrap_or(0);
    let pct = if total == 0 { 0.0 } else { 100.0 * exact as f64 / total as f64 };
    let fallback: Vec<String> =
        classes.iter().filter(|(k, _)| **k != "exact").map(|(k, n)| format!("{k}={n}")).collect();
    let mut line = format!(
        "mesh exact (LARP_MESH_EXACT={}): mesh programs lowered this run {total}: exact {exact} ({pct:.1} %), \
         fallback {} [{}]",
        mode.name(),
        total - exact,
        fallback.join(", ")
    );
    if mode == MeshExact::Verify {
        let mismatched = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let list: Vec<String> = mismatched.iter().map(|h| format!("{h:016x}")).collect();
        line.push_str(&format!(
            "; forms compared {}, shape_mismatch {} (must be 0){}",
            SHAPES[0].load(Relaxed),
            SHAPES[1].load(Relaxed),
            if list.is_empty() { String::new() } else { format!(" e.g. {}", list.join(" ")) }
        ));
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::{Count, MeshExact, can_skip_pre_cull, parse, parse_mesh_opt, plan, with_mesh_opt};
    use crate::gfx10::{Encoding, Fields, Instruction, Operand};
    use crate::ir::{Block, Exit, Inst, M0, Program, Reg, Value};
    use std::collections::HashSet;

    fn make_inst(
        encoding: Encoding,
        opcode: u16,
        fields: Fields,
        reads: Vec<(Reg, Value)>,
        writes: Vec<(Reg, Value)>,
    ) -> Inst {
        Inst {
            machine: Instruction { offset: 0, words: Default::default(), encoding, opcode },
            fields,
            reads,
            writes,
        }
    }

    fn sop2(opcode: u16, s0: Operand, s1: Operand, reads: Vec<(Reg, Value)>, w: (Reg, Value)) -> Inst {
        make_inst(
            Encoding::Sop2,
            opcode,
            Fields::Sop { dst: None, src: vec![s0, s1], imm: None },
            reads,
            vec![w],
        )
    }

    fn sop1(opcode: u16, s0: Operand, reads: Vec<(Reg, Value)>, w: (Reg, Value)) -> Inst {
        make_inst(
            Encoding::Sop1,
            opcode,
            Fields::Sop { dst: None, src: vec![s0], imm: None },
            reads,
            vec![w],
        )
    }

    fn sendmsg_alloc(m0_val: Value) -> Inst {
        // SOPP opcode 16 = s_sendmsg; imm 9 = GS_ALLOC_REQ
        make_inst(
            Encoding::Sopp,
            16,
            Fields::Sopp { imm: 9 },
            vec![(Reg::S(M0), m0_val)],
            vec![],
        )
    }

    fn mesh_program(entry_insts: Vec<Inst>, req_insts: Vec<Inst>) -> Program {
        Program {
            wave64: true,
            vgprs: 16,
            inputs: vec![(Reg::S(0), Value(1)), (Reg::S(1), Value(2))],
            blocks: vec![
                // Block 0 (D): computes counts, branches to request block 1 or merge block 2
                Block {
                    offset: 0,
                    preds: vec![],
                    phis: vec![],
                    insts: entry_insts,
                    exit: Exit::Branch { taken: 1, not_taken: 2 },
                },
                // Block 1 (A): s_sendmsg(9)
                Block {
                    offset: 16,
                    preds: vec![0],
                    phis: vec![],
                    insts: req_insts,
                    exit: Exit::Jump(2),
                },
                // Block 2: exports + end
                Block {
                    offset: 32,
                    preds: vec![0, 1],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::End,
                },
            ],
        }
    }

    #[test]
    fn the_switch_parses_with_live_default() {
        assert_eq!(parse(None).0, MeshExact::Live);
        assert_eq!(parse(Some("0")).0, MeshExact::Off);
        assert_eq!(parse(Some("off")).0, MeshExact::Off);
        assert_eq!(parse(Some(" Report ")).0, MeshExact::Report);
        assert_eq!(parse(Some("verify")).0, MeshExact::Verify);
        assert_eq!(parse(Some("1")).0, MeshExact::Live);
        let (mode, unknown) = parse(Some("yes"));
        assert_eq!(mode, MeshExact::Off);
        assert_eq!(unknown.as_deref(), Some("yes"));
    }

    #[test]
    fn mesh_opt_defaults_off_and_parses_truthy_values() {
        assert!(!parse_mesh_opt(None));
        assert!(!parse_mesh_opt(Some("")));
        assert!(!parse_mesh_opt(Some("0")));
        assert!(!parse_mesh_opt(Some("off")));
        assert!(parse_mesh_opt(Some("1")));
        assert!(parse_mesh_opt(Some(" ON ")));
        assert!(parse_mesh_opt(Some("true")));
    }

    #[test]
    fn can_skip_pre_cull_requires_post_dominance() {
        let p = mesh_program(vec![], vec![]);
        // Empty set -> never skip
        assert!(!can_skip_pre_cull(&p, 0, &HashSet::new()));
        // Block 2 is the unique exit -> post-dominates 0 and 1
        let mut s = HashSet::new();
        s.insert(2);
        assert!(can_skip_pre_cull(&p, 0, &s));
        assert!(can_skip_pre_cull(&p, 1, &s));
        // Block 1 only is on one side of the branch -> does NOT post-dominate 0
        let mut s_only_1 = HashSet::new();
        s_only_1.insert(1);
        assert!(!can_skip_pre_cull(&p, 0, &s_only_1));
    }

    #[test]
    fn widened_m0_patterns_gated_by_mesh_opt() {
        let exports = HashSet::from([2]);
        // SOP2 opcodes (GFX10): 0 = s_add_u32, 30 = s_lshl_b32, 46 = s_mul_i32, 16 = s_or_b32
        // SOP1 opcode (GFX10): 3 = s_mov_b32
        let s0 = Operand::Scalar { code: 0, dwords: 1 };
        let s1 = Operand::Scalar { code: 1, dwords: 1 };
        let s2 = Operand::Scalar { code: 2, dwords: 1 };

        // 1. s_add_u32(v, s_lshl_b32(p, 12))
        let p_add = mesh_program(
            vec![
                sop2(30, s1, Operand::Const(140), vec![(Reg::S(1), Value(2))], (Reg::S(2), Value(3))),
                sop2(0, s0, s2, vec![(Reg::S(0), Value(1)), (Reg::S(2), Value(3))], (Reg::S(M0), Value(4))),
            ],
            vec![sendmsg_alloc(Value(4))],
        );
        assert_eq!(with_mesh_opt(false, || plan(&p_add, &exports, 9)), Err("m0 shape"));
        let pl = with_mesh_opt(true, || plan(&p_add, &exports, 9)).expect("s_add_u32 plan");
        assert_eq!(pl.block, 0);
        assert_eq!(pl.vertices, Count::Value(Value(1)));
        assert_eq!(pl.primitives, Count::Value(Value(2)));

        // 2. s_or_b32(v, s_mul_i32(p, 4096))
        let p_mul = mesh_program(
            vec![
                sop2(0x26, s1, Operand::Literal(4096), vec![(Reg::S(1), Value(2))], (Reg::S(2), Value(3))),
                sop2(16, s0, s2, vec![(Reg::S(0), Value(1)), (Reg::S(2), Value(3))], (Reg::S(M0), Value(4))),
            ],
            vec![sendmsg_alloc(Value(4))],
        );
        assert_eq!(with_mesh_opt(false, || plan(&p_mul, &exports, 9)), Err("m0 shape"));
        let pl = with_mesh_opt(true, || plan(&p_mul, &exports, 9)).expect("s_mul_i32 plan");
        assert_eq!(pl.vertices, Count::Value(Value(1)));
        assert_eq!(pl.primitives, Count::Value(Value(2)));

        // 3. s_or_b32(Const(64), s_lshl_b32(p, 12))
        let p_const_v = mesh_program(
            vec![
                sop2(30, s1, Operand::Const(140), vec![(Reg::S(1), Value(2))], (Reg::S(2), Value(3))),
                sop2(16, Operand::Const(192), s2, vec![(Reg::S(2), Value(3))], (Reg::S(M0), Value(4))),
            ],
            vec![sendmsg_alloc(Value(4))],
        );
        assert_eq!(with_mesh_opt(false, || plan(&p_const_v, &exports, 9)), Err("m0 shape"));
        let pl = with_mesh_opt(true, || plan(&p_const_v, &exports, 9)).expect("const-v plan");
        assert_eq!(pl.vertices, Count::Const(64));
        assert_eq!(pl.primitives, Count::Value(Value(2)));

        // 4. s_mov_b32 m0, Literal(48 | (32 << 12))
        let p_const_both = mesh_program(
            vec![sop1(3, Operand::Literal(48 | (32 << 12)), vec![], (Reg::S(M0), Value(4)))],
            vec![sendmsg_alloc(Value(4))],
        );
        assert_eq!(with_mesh_opt(false, || plan(&p_const_both, &exports, 9)), Err("m0 shape"));
        let pl = with_mesh_opt(true, || plan(&p_const_both, &exports, 9)).expect("const-both plan");
        assert_eq!(pl.vertices, Count::Const(48));
        assert_eq!(pl.primitives, Count::Const(32));
    }
}
