//! Loops that count to a literal: a loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

/// Maximum provable upper bound for `VODKA_SMART_LOOP_BOUNDS=1` masked/clamped
/// scalar loops (matches the compute-stage safety ceiling of 4,096).
const SMART_MAX_BOUND: u32 = 4096;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let k = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => {
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            }
        }
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?,
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    made: HashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut made = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    /// The passes the loop at `header` makes each time it is entered, if it
    /// counts to a literal (the module's comment). `back` tells the
    /// header's predecessors that are back edges.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        let on = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The back edge is taken while the compare gives this.
        let stays = on == (taken == header);
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        if let Some(n) = self.literal_passes(header, at, stays, scc) {
            return Some(n);
        }
        if super::smart_loop_bounds() {
            if let Some(n) = self.bit_clearing_passes(header, at, stays, scc) {
                return Some(n);
            }
            if let Some(n) = self.bounded_scalar_passes(header, at, stays, scc) {
                return Some(n);
            }
        }
        None
    }

    fn literal_passes(&self, header: usize, at: usize, stays: bool, scc: Value) -> Option<u32> {
        let h = &self.p.blocks[header];
        let (rel, signed, k, tested) = compare(self.inst(scc)?)?;
        // The join the test reads, and what the back edge gives it.
        let (join, ahead) = self.plus(tested);
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        let mut c = start?;
        for n in 1..=FOLLOWED {
            if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                return Some(n);
            }
            c = c.wrapping_add(step);
        }
        None
    }

    /// Provably bounded bit-clearing / right-shift loops (`VODKA_SMART_LOOP_BOUNDS=1`):
    /// back edge taken iff `tested != 0`, and the header PHI is updated on the
    /// back edge by `m & (m - 1)`, `m >> k` (`k > 0`), or `m ^ (1 << ff1(m))` /
    /// `m & ~(1 << ff1(m))` / `s_bitset0_b32(ff1(m), m)`. Guaranteed to terminate
    /// in at most 32 (or 64) iterations for every possible input.
    fn bit_clearing_passes(&self, header: usize, at: usize, stays: bool, scc: Value) -> Option<u32> {
        let h = &self.p.blocks[header];
        let scc_inst = self.inst(scc)?;
        let tested = if let Some((rel, _, 0, v)) = compare(scc_inst) {
            let nonzero_stays = matches!((rel, stays), (Rel::Ne, true) | (Rel::Eq, false));
            if !nonzero_stays {
                return None;
            }
            self.source(v)
        } else if stays
            && matches!(
                scc_inst.name(),
                "s_and_b32" | "s_xor_b32" | "s_lshr_b32" | "s_andn2_b32"
            )
        {
            // These SOP2 instructions set SCC = (dst != 0) directly.
            let dst = scc_inst
                .writes
                .iter()
                .find_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))?;
            self.source(dst)
        } else {
            return None;
        };

        for join in &h.phis {
            if join.args.len() != h.preds.len() {
                continue;
            }
            let back_arg = self.source(join.args[at]);
            if tested != join.value && tested != back_arg {
                continue;
            }
            if let Some(max_iters) = self.bit_clearing_step(back_arg, join.value) {
                return Some(max_iters);
            }
        }
        None
    }

    /// Returns `Some(max_iters)` if `next` strictly clears at least one set bit
    /// of `join` (or shifts `join` right by a non-zero constant) whenever
    /// `join != 0`.
    fn bit_clearing_step(&self, next: Value, join: Value) -> Option<u32> {
        let inst = self.inst(self.source(next))?;
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        match inst.name() {
            // m & (m - 1)
            "s_and_b32" => {
                let [(Reg::S(_), a), (Reg::S(_), b)] = inst.reads.as_slice() else {
                    return None;
                };
                let (a, b) = (self.source(*a), self.source(*b));
                let is_m_minus_1 = |x: Value| {
                    let (base, step) = self.plus(x);
                    base == join && step == u32::MAX
                };
                if (a == join && is_m_minus_1(b)) || (b == join && is_m_minus_1(a)) {
                    return Some(32);
                }
                None
            }
            // m >> k (k in 1..=31)
            "s_lshr_b32" => {
                let [Operand::Scalar { dwords: 1, .. }, k_op] = src.as_slice() else {
                    return None;
                };
                let [(Reg::S(_), a)] = inst.reads.as_slice() else {
                    return None;
                };
                let k = immediate(*k_op)?;
                if self.source(*a) == join && (1..32).contains(&k) {
                    return Some(32u32.div_ceil(k));
                }
                None
            }
            // m ^ (1 << ff1(m)) or m & ~(1 << ff1(m))
            "s_xor_b32" | "s_andn2_b32" => {
                let [(Reg::S(_), a), (Reg::S(_), b)] = inst.reads.as_slice() else {
                    return None;
                };
                let (a, b) = (self.source(*a), self.source(*b));
                if a == join && self.is_one_shl_ff1(b, join) {
                    return Some(32);
                }
                if inst.name() == "s_xor_b32" && b == join && self.is_one_shl_ff1(a, join) {
                    return Some(32);
                }
                None
            }
            // s_bitset0_b32(ff1(m), m)
            "s_bitset0_b32" => {
                let [(Reg::S(_), bit), (Reg::S(_), target)] = inst.reads.as_slice() else {
                    return None;
                };
                if self.source(*target) == join && self.is_ff1(*bit, join) {
                    return Some(32);
                }
                None
            }
            _ => None,
        }
    }

    fn is_ff1(&self, v: Value, join: Value) -> bool {
        let Some(inst) = self.inst(self.source(v)) else {
            return false;
        };
        if inst.name() != "s_ff1_i32_b32" {
            return false;
        }
        matches!(inst.reads.as_slice(), [(Reg::S(_), x)] if self.source(*x) == join)
    }

    fn is_one_shl_ff1(&self, v: Value, join: Value) -> bool {
        let Some(inst) = self.inst(self.source(v)) else {
            return false;
        };
        if inst.name() != "s_lshl_b32" {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let [one_op, Operand::Scalar { dwords: 1, .. }] = src.as_slice() else {
            return false;
        };
        if immediate(*one_op) != Some(1) {
            return false;
        }
        matches!(inst.reads.as_slice(), [(Reg::S(_), shift)] if self.is_ff1(*shift, join))
    }

    /// Provable unsigned upper bound `<= SMART_MAX_BOUND` for a scalar value
    /// (masked with `s_and_b32`, clamped with `s_min_u32`, shifted right by
    /// `>= 20`, or extracted with `s_bfe_u32` of width `<= 12`).
    fn unsigned_max(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k).filter(|&k| k <= SMART_MAX_BOUND),
            ("s_movk_i32", [], Some(k)) => {
                let k = *k as i16 as i32 as u32;
                (k <= SMART_MAX_BOUND).then_some(k)
            }
            ("s_and_b32" | "s_min_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
            | ("s_and_b32" | "s_min_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => {
                immediate(*k).filter(|&k| k <= SMART_MAX_BOUND)
            }
            ("s_lshr_b32", [Operand::Scalar { dwords: 1, .. }, k], _) => {
                let shift = immediate(*k)?;
                if (20..32).contains(&shift) {
                    let max = u32::MAX >> shift;
                    (max <= SMART_MAX_BOUND).then_some(max)
                } else {
                    None
                }
            }
            ("s_bfe_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => {
                let bits = immediate(*k)?;
                let width = (bits >> 16) & 0x7f;
                if (1..=12).contains(&width) {
                    let max = (1u32 << width) - 1;
                    (max <= SMART_MAX_BOUND).then_some(max)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Provably bounded monotonic unsigned scalar loop against a masked/clamped
    /// bound (`VODKA_SMART_LOOP_BOUNDS=1`). Excludes `Eq`/`Ne` compares.
    fn bounded_scalar_passes(&self, header: usize, at: usize, stays: bool, scc: Value) -> Option<u32> {
        let h = &self.p.blocks[header];
        let scc_inst = self.inst(scc)?;
        let rel = match scc_inst.name() {
            "s_cmp_lt_u32" => Rel::Lt,
            "s_cmp_le_u32" => Rel::Le,
            "s_cmp_gt_u32" => Rel::Gt,
            "s_cmp_ge_u32" => Rel::Ge,
            _ => return None,
        };
        let [(Reg::S(_), lhs), (Reg::S(_), rhs)] = scc_inst.reads.as_slice() else {
            return None;
        };
        // Try both orientations: `counter < bound` and `bound > counter`.
        let flip = |r: Rel| match r {
            Rel::Lt => Rel::Gt,
            Rel::Le => Rel::Ge,
            Rel::Gt => Rel::Lt,
            Rel::Ge => Rel::Le,
            other => other,
        };
        for (rel, tested, bound) in [(rel, *lhs, *rhs), (flip(rel), *rhs, *lhs)] {
            // Back edge must continue only while counter is below/at bound.
            let upper_bounded = matches!(
                (rel, stays),
                (Rel::Lt, true) | (Rel::Le, true) | (Rel::Ge, false) | (Rel::Gt, false)
            );
            if !upper_bounded {
                continue;
            }
            let Some(max_bound) = self.unsigned_max(bound) else {
                continue;
            };
            let (join_val, ahead) = self.plus(tested);
            let Some(join) = h.phis.iter().find(|f| f.value == join_val) else {
                continue;
            };
            if join.args.len() != h.preds.len() {
                continue;
            }
            let (mut start, mut step) = (None, 0u32);
            let mut ok = true;
            for (i, &arg) in join.args.iter().enumerate() {
                if i == at {
                    let (from, by) = self.plus(arg);
                    if from != join.value || by == 0 || by > SMART_MAX_BOUND {
                        ok = false;
                        break;
                    }
                    step = by;
                } else {
                    let Some(c) = self.constant(arg) else {
                        ok = false;
                        break;
                    };
                    if start.is_some_and(|s| s != c) {
                        ok = false;
                        break;
                    }
                    start = Some(c);
                }
            }
            if !ok || ahead > SMART_MAX_BOUND {
                continue;
            }
            let Some(mut c) = start else { continue };
            if c > SMART_MAX_BOUND {
                continue;
            }
            for n in 1..=(SMART_MAX_BOUND + 1) {
                if holds(rel, false, c.wrapping_add(ahead), max_bound) != stays {
                    return Some(n);
                }
                c = c.wrapping_add(step);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{Encoding, Instruction as MachineInst};
    use crate::ir::{Block, Phi};

    fn machine_for(name: &'static str) -> MachineInst {
        for encoding in [Encoding::Sop2, Encoding::Sop1, Encoding::Sopc, Encoding::Sopp, Encoding::Sopk] {
            for opcode in 0u16..256 {
                let m = MachineInst {
                    offset: 0,
                    encoding,
                    opcode,
                    words: vec![0],
                };
                if m.name() == Some(name) {
                    return m;
                }
            }
        }
        panic!("unknown SOP instruction {name}");
    }

    fn sop(
        name: &'static str,
        src: Vec<Operand>,
        imm: Option<u16>,
        reads: Vec<(Reg, Value)>,
        writes: Vec<(Reg, Value)>,
    ) -> Inst {
        Inst {
            machine: machine_for(name),
            fields: Fields::Sop {
                dst: None,
                src,
                imm,
            },
            reads,
            writes,
        }
    }

    fn s_reg(n: u8) -> Operand {
        Operand::Scalar { code: n, dwords: 1 }
    }

    fn lit(n: u32) -> Operand {
        Operand::Literal(n)
    }

    #[test]
    fn switch_defaults_off_and_is_in_cache_key_switches() {
        assert!(
            crate::SWITCHES.contains(&"VODKA_SMART_LOOP_BOUNDS"),
            "VODKA_SMART_LOOP_BOUNDS must be in SWITCHES for shader cache isolation"
        );
        assert!(
            !super::super::smart_loop_bounds(),
            "VODKA_SMART_LOOP_BOUNDS must default off"
        );
    }

    #[test]
    fn bit_clearing_m_and_m_minus_1_recognized_under_switch() {
        // Block 0 (entry) -> Block 1 (header/latch) -> Block 1 or Block 2 (exit)
        // v1 = phi(v0, v3)
        // v2 = s_add_i32(v1, -1)
        // v3 = s_and_b32(v1, v2)   (sets SCC = v3 != 0, v4 = scc)
        // s_cbranch_scc1 -> header (block 1)
        let p = Program {
            blocks: vec![
                Block {
                    offset: 0,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 4,
                    insts: vec![
                        sop(
                            "s_add_i32",
                            vec![s_reg(0), lit(u32::MAX)],
                            None,
                            vec![(Reg::S(0), Value(1))],
                            vec![(Reg::S(1), Value(2))],
                        ),
                        sop(
                            "s_and_b32",
                            vec![s_reg(0), s_reg(1)],
                            None,
                            vec![(Reg::S(0), Value(1)), (Reg::S(1), Value(2))],
                            vec![(Reg::S(0), Value(3)), (Reg::Scc, Value(4))],
                        ),
                        sop(
                            "s_cbranch_scc1",
                            vec![],
                            None,
                            vec![(Reg::Scc, Value(4))],
                            vec![],
                        ),
                    ],
                    phis: vec![Phi {
                        reg: Reg::S(0),
                        value: Value(1),
                        args: vec![Value(0), Value(3)],
                    }],
                    preds: vec![0, 1],
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                Block {
                    offset: 16,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![1],
                    exit: Exit::End,
                },
            ],
            wave64: false,
            vgprs: 0,
            inputs: vec![],
        };
        let counted = Counted::new(&p);
        super::super::with_smart_loop_bounds(false, || {
            assert_eq!(counted.passes(1, |q| q == 1), None);
        });
        super::super::with_smart_loop_bounds(true, || {
            assert_eq!(counted.passes(1, |q| q == 1), Some(32));
        });
    }

    #[test]
    fn bit_scan_ff1_xor_recognized_under_switch() {
        // v1 = phi(v0, v4)
        // v2 = s_ff1_i32_b32(v1)
        // v3 = s_lshl_b32(1, v2)
        // v4 = s_xor_b32(v1, v3)  (sets SCC = v4 != 0, v5 = scc)
        // s_cbranch_scc1 -> header
        let p = Program {
            blocks: vec![
                Block {
                    offset: 0,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 4,
                    insts: vec![
                        sop(
                            "s_ff1_i32_b32",
                            vec![s_reg(0)],
                            None,
                            vec![(Reg::S(0), Value(1))],
                            vec![(Reg::S(1), Value(2))],
                        ),
                        sop(
                            "s_lshl_b32",
                            vec![lit(1), s_reg(1)],
                            None,
                            vec![(Reg::S(1), Value(2))],
                            vec![(Reg::S(2), Value(3))],
                        ),
                        sop(
                            "s_xor_b32",
                            vec![s_reg(0), s_reg(2)],
                            None,
                            vec![(Reg::S(0), Value(1)), (Reg::S(2), Value(3))],
                            vec![(Reg::S(0), Value(4)), (Reg::Scc, Value(5))],
                        ),
                        sop(
                            "s_cbranch_scc1",
                            vec![],
                            None,
                            vec![(Reg::Scc, Value(5))],
                            vec![],
                        ),
                    ],
                    phis: vec![Phi {
                        reg: Reg::S(0),
                        value: Value(1),
                        args: vec![Value(0), Value(4)],
                    }],
                    preds: vec![0, 1],
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                Block {
                    offset: 20,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![1],
                    exit: Exit::End,
                },
            ],
            wave64: false,
            vgprs: 0,
            inputs: vec![],
        };
        let counted = Counted::new(&p);
        super::super::with_smart_loop_bounds(false, || {
            assert_eq!(counted.passes(1, |q| q == 1), None);
        });
        super::super::with_smart_loop_bounds(true, || {
            assert_eq!(counted.passes(1, |q| q == 1), Some(32));
        });
    }

    #[test]
    fn masked_and_clamped_uniform_bounds_recognized_under_switch() {
        // Block 0: v1 = s_mov_b32(0); v2 = s_and_b32(v0, 0x1f)
        // Block 1: v3 = phi(v1, v4); v4 = s_add_u32(v3, 1); v5 = s_cmp_lt_u32(v4, v2); s_cbranch_scc1 -> 1
        let p = Program {
            blocks: vec![
                Block {
                    offset: 0,
                    insts: vec![
                        sop(
                            "s_mov_b32",
                            vec![lit(0)],
                            None,
                            vec![],
                            vec![(Reg::S(0), Value(1))],
                        ),
                        sop(
                            "s_and_b32",
                            vec![s_reg(2), lit(0x1f)],
                            None,
                            vec![(Reg::S(2), Value(0))],
                            vec![(Reg::S(3), Value(2))],
                        ),
                    ],
                    phis: vec![],
                    preds: vec![],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 8,
                    insts: vec![
                        sop(
                            "s_add_u32",
                            vec![s_reg(0), lit(1)],
                            None,
                            vec![(Reg::S(0), Value(3))],
                            vec![(Reg::S(0), Value(4))],
                        ),
                        sop(
                            "s_cmp_lt_u32",
                            vec![s_reg(0), s_reg(3)],
                            None,
                            vec![(Reg::S(0), Value(4)), (Reg::S(3), Value(2))],
                            vec![(Reg::Scc, Value(5))],
                        ),
                        sop(
                            "s_cbranch_scc1",
                            vec![],
                            None,
                            vec![(Reg::Scc, Value(5))],
                            vec![],
                        ),
                    ],
                    phis: vec![Phi {
                        reg: Reg::S(0),
                        value: Value(3),
                        args: vec![Value(1), Value(4)],
                    }],
                    preds: vec![0, 1],
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                Block {
                    offset: 20,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![1],
                    exit: Exit::End,
                },
            ],
            wave64: false,
            vgprs: 0,
            inputs: vec![],
        };
        let counted = Counted::new(&p);
        super::super::with_smart_loop_bounds(false, || {
            assert_eq!(counted.passes(1, |q| q == 1), None);
        });
        super::super::with_smart_loop_bounds(true, || {
            assert_eq!(counted.passes(1, |q| q == 1), Some(31));
        });
    }

    #[test]
    fn unbounded_or_ne_compare_rejected_even_under_switch() {
        // v2 = s_and_b32(v0, 0x1f), but compare is s_cmp_lg_u32 (not allowed for bounded_scalar_passes)
        let p = Program {
            blocks: vec![
                Block {
                    offset: 0,
                    insts: vec![
                        sop(
                            "s_mov_b32",
                            vec![lit(0)],
                            None,
                            vec![],
                            vec![(Reg::S(0), Value(1))],
                        ),
                        sop(
                            "s_and_b32",
                            vec![s_reg(2), lit(0x1f)],
                            None,
                            vec![(Reg::S(2), Value(0))],
                            vec![(Reg::S(3), Value(2))],
                        ),
                    ],
                    phis: vec![],
                    preds: vec![],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 8,
                    insts: vec![
                        sop(
                            "s_add_u32",
                            vec![s_reg(0), lit(2)],
                            None,
                            vec![(Reg::S(0), Value(3))],
                            vec![(Reg::S(0), Value(4))],
                        ),
                        sop(
                            "s_cmp_lg_u32",
                            vec![s_reg(0), s_reg(3)],
                            None,
                            vec![(Reg::S(0), Value(4)), (Reg::S(3), Value(2))],
                            vec![(Reg::Scc, Value(5))],
                        ),
                        sop(
                            "s_cbranch_scc1",
                            vec![],
                            None,
                            vec![(Reg::Scc, Value(5))],
                            vec![],
                        ),
                    ],
                    phis: vec![Phi {
                        reg: Reg::S(0),
                        value: Value(3),
                        args: vec![Value(1), Value(4)],
                    }],
                    preds: vec![0, 1],
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                Block {
                    offset: 20,
                    insts: vec![],
                    phis: vec![],
                    preds: vec![1],
                    exit: Exit::End,
                },
            ],
            wave64: false,
            vgprs: 0,
            inputs: vec![],
        };
        let counted = Counted::new(&p);
        super::super::with_smart_loop_bounds(true, || {
            assert_eq!(counted.passes(1, |q| q == 1), None);
        });
    }
}
