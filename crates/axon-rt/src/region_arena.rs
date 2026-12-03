//! Region-arena allocation + promotion/gate machinery.
//!
//! Fail-safe polarity throughout: a mask bit of `1` means "proven
//! non-escaping"; `0` means "escapes / unproven". The default value is
//! all-zero, i.e. everything escapes.

/// Why a promotion request was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromotionReject {
    OutOfBounds,
    EscapingOrUnproven,
    AliasingOverflow,
    AliasedParam,
    IndirectCallAbi,
    AffineDropWithoutPlan,
    ImpureEffect,
}

/// Per-parameter escape/alias bits for a region summary.
///
/// `non_escaping_mask`: bit i = param i proven non-escaping (0 = escapes).
/// `aliasing_mask`: bit i = param i known aliased.
/// `effect_mask`: bit i = param i carries an impure effect.
/// `overflow`: set when the masks cannot represent all params (>=64) or a
/// mark was requested for an out-of-range index — fail safe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegionSummaryBits {
    pub non_escaping_mask: u64,
    pub param_count: u16,
    pub overflow: bool,
    pub aliasing_mask: u64,
    pub effect_mask: u32,
    pub format_version: u16,
}

impl RegionSummaryBits {
    pub fn new(param_count: u16) -> Self {
        let mut s = Self {
            non_escaping_mask: 0,
            param_count,
            overflow: false,
            aliasing_mask: 0,
            effect_mask: 0,
            format_version: 1,
        };
        if param_count > 64 {
            s.overflow = true;
        }
        s
    }

    pub fn mark_non_escaping(&mut self, idx: u16) {
        if idx >= self.param_count || idx >= 64 {
            self.overflow = true;
            return;
        }
        self.non_escaping_mask |= 1u64 << idx;
    }

    pub fn mark_aliased(&mut self, idx: u16) {
        if idx >= self.param_count || idx >= 64 {
            self.overflow = true;
            return;
        }
        self.aliasing_mask |= 1u64 << idx;
    }

    pub fn can_promote(
        &self,
        idx: u16,
        is_indirect_call: bool,
        has_affine_drop: bool,
        has_drop_plan: bool,
    ) -> Result<(), PromotionReject> {
        if idx >= self.param_count || idx >= 64 {
            return Err(PromotionReject::OutOfBounds);
        }
        if self.overflow {
            return Err(PromotionReject::AliasingOverflow);
        }
        if self.non_escaping_mask & (1u64 << idx) == 0 {
            return Err(PromotionReject::EscapingOrUnproven);
        }
        if self.aliasing_mask & (1u64 << idx) != 0 {
            return Err(PromotionReject::AliasedParam);
        }
        if idx < 32 && self.effect_mask & (1u32 << idx) != 0 {
            return Err(PromotionReject::ImpureEffect);
        }
        if is_indirect_call {
            return Err(PromotionReject::IndirectCallAbi);
        }
        if has_affine_drop && !has_drop_plan {
            return Err(PromotionReject::AffineDropWithoutPlan);
        }
        Ok(())
    }
}

/// Errors from arena allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    InvalidAlignment,
    CapacityExceeded,
}

/// Bump-allocator arena with LIFO drop registration.
pub struct BumpRegionArena {
    slab: Vec<u8>,
    cursor: usize,
    max_bytes: usize,
    provenance_id: u64,
    drops: Vec<Box<dyn FnOnce()>>,
}

impl BumpRegionArena {
    pub fn new(max_bytes: usize, provenance_id: u64) -> Self {
        Self {
            slab: Vec::with_capacity(max_bytes),
            cursor: 0,
            max_bytes,
            provenance_id,
            drops: Vec::new(),
        }
    }

    pub fn provenance_id(&self) -> u64 {
        self.provenance_id
    }

    pub fn bytes_used(&self) -> usize {
        self.cursor
    }

    pub fn alloc_bytes(&mut self, size: usize, align: usize) -> Result<usize, ArenaError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(ArenaError::InvalidAlignment);
        }
        let aligned = self.cursor.checked_add(align - 1).map(|c| c & !(align - 1)).unwrap_or(usize::MAX);
        // After the align-up the head of the next region is `aligned`.
        let end = aligned.saturating_add(size);
        if end > self.max_bytes {
            return Err(ArenaError::CapacityExceeded);
        }
        // Pad the slab with zeros up to `aligned`, then the new region.
        if aligned > self.slab.len() {
            self.slab.resize(aligned, 0);
        }
        self.slab.resize(end, 0);
        self.cursor = end;
        Ok(aligned)
    }

    pub fn register_drop<F: FnOnce() + 'static>(&mut self, f: F) {
        self.drops.push(Box::new(f));
    }

    pub fn reset_and_drop(&mut self) {
        let mut pending = std::mem::take(&mut self.drops);
        while let Some(f) = pending.pop() {
            f();
        }
        self.slab.clear();
        self.cursor = 0;
        self.provenance_id = self.provenance_id.wrapping_add(1);
    }
}

impl Drop for BumpRegionArena {
    fn drop(&mut self) {
        let mut pending = std::mem::take(&mut self.drops);
        while let Some(f) = pending.pop() {
            f();
        }
    }
}

/// Errors from the escape-DAG gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateError {
    InvalidNode,
    FuelExhausted,
    CycleDetected,
    SelfModifyingGateBlocked,
}

/// Iterative Kahn-topo-sort escape gate. No recursion.
pub struct AxmFuelGate;

impl AxmFuelGate {
    /// Verify an escape DAG. Consumes 1 fuel per node popped and 1 fuel per
    /// edge relaxed. Returns the fuel used on success.
    pub fn verify_escape_dag(
        num_nodes: usize,
        edges: &[(usize, usize)],
        max_fuel: u64,
    ) -> Result<u64, GateError> {
        Self::verify_dag_internal(num_nodes, edges, max_fuel, false)
    }

    /// Certificate gate: any self-modifying patch is blocked outright.
    pub fn verify_certificate_gate(
        num_nodes: usize,
        edges: &[(usize, usize)],
        max_fuel: u64,
        self_modifying_patch: bool,
    ) -> Result<u64, GateError> {
        if self_modifying_patch {
            return Err(GateError::SelfModifyingGateBlocked);
        }
        Self::verify_dag_internal(num_nodes, edges, max_fuel, false)
    }

    fn verify_dag_internal(
        num_nodes: usize,
        edges: &[(usize, usize)],
        max_fuel: u64,
        _strict: bool,
    ) -> Result<u64, GateError> {
        let mut fuel: u64 = 0;
        let charge = |fuel: &mut u64| -> Result<(), GateError> {
            *fuel = fuel.checked_add(1).ok_or(GateError::FuelExhausted)?;
            if *fuel > max_fuel {
                return Err(GateError::FuelExhausted);
            }
            Ok(())
        };

        for &(from, to) in edges {
            if from >= num_nodes || to >= num_nodes {
                return Err(GateError::InvalidNode);
            }
        }

        let mut in_degree = vec![0usize; num_nodes];
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        for &(from, to) in edges {
            adjacency[from].push(to);
            in_degree[to] += 1;
        }

        let mut queue: Vec<usize> = Vec::new();
        for (i, &d) in in_degree.iter().enumerate() {
            if d == 0 {
                queue.push(i);
            }
        }

        let mut processed = 0usize;
        let mut head = 0usize;
        while head < queue.len() {
            let node = queue[head];
            head += 1;
            charge(&mut fuel)?;
            processed += 1;
            for &next in &adjacency[node] {
                charge(&mut fuel)?;
                in_degree[next] -= 1;
                if in_degree[next] == 0 {
                    queue.push(next);
                }
            }
        }

        if processed != num_nodes {
            return Err(GateError::CycleDetected);
        }
        Ok(fuel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn default_summary_is_all_escaping() {
        let s = RegionSummaryBits::default();
        assert_eq!(s.non_escaping_mask, 0);
        assert_eq!(s.can_promote(0, false, false, false), Err(PromotionReject::OutOfBounds));
    }

    #[test]
    fn new_sets_param_count_and_version() {
        let s = RegionSummaryBits::new(4);
        assert_eq!(s.param_count, 4);
        assert_eq!(s.format_version, 1);
        assert!(!s.overflow);
    }

    #[test]
    fn new_overflow_above_64_params() {
        let s = RegionSummaryBits::new(65);
        assert!(s.overflow);
    }

    #[test]
    fn mark_non_escaping_then_promote() {
        let mut s = RegionSummaryBits::new(3);
        s.mark_non_escaping(1);
        assert_eq!(s.can_promote(1, false, false, false), Ok(()));
        assert_eq!(s.can_promote(0, false, false, false), Err(PromotionReject::EscapingOrUnproven));
    }

    #[test]
    fn mark_out_of_range_sets_overflow() {
        let mut s = RegionSummaryBits::new(2);
        s.mark_non_escaping(5);
        assert!(s.overflow);
        s.mark_aliased(9);
        assert!(s.overflow);
    }

    #[test]
    fn overflow_blocks_promotion_even_when_marked() {
        let mut s = RegionSummaryBits::new(4);
        s.mark_non_escaping(0);
        s.overflow = true;
        assert_eq!(s.can_promote(0, false, false, false), Err(PromotionReject::AliasingOverflow));
    }

    #[test]
    fn out_of_bounds_index_rejected() {
        let mut s = RegionSummaryBits::new(2);
        s.mark_non_escaping(0);
        assert_eq!(s.can_promote(2, false, false, false), Err(PromotionReject::OutOfBounds));
        assert_eq!(s.can_promote(64, false, false, false), Err(PromotionReject::OutOfBounds));
    }

    #[test]
    fn aliased_param_rejected() {
        let mut s = RegionSummaryBits::new(2);
        s.mark_non_escaping(0);
        s.mark_aliased(0);
        assert_eq!(s.can_promote(0, false, false, false), Err(PromotionReject::AliasedParam));
    }

    #[test]
    fn indirect_call_rejected() {
        let mut s = RegionSummaryBits::new(1);
        s.mark_non_escaping(0);
        assert_eq!(s.can_promote(0, true, false, false), Err(PromotionReject::IndirectCallAbi));
    }

    #[test]
    fn affine_drop_without_plan_rejected() {
        let mut s = RegionSummaryBits::new(1);
        s.mark_non_escaping(0);
        assert_eq!(
            s.can_promote(0, false, true, false),
            Err(PromotionReject::AffineDropWithoutPlan)
        );
        assert_eq!(s.can_promote(0, false, true, true), Ok(()));
    }

    #[test]
    fn impure_effect_rejected() {
        let mut s = RegionSummaryBits::new(4);
        s.mark_non_escaping(2);
        s.effect_mask |= 1 << 2;
        assert_eq!(s.can_promote(2, false, false, false), Err(PromotionReject::ImpureEffect));
    }

    #[test]
    fn arena_alloc_alignment_and_capacity() {
        let mut a = BumpRegionArena::new(16, 7);
        assert_eq!(a.provenance_id(), 7);
        assert_eq!(a.alloc_bytes(4, 0), Err(ArenaError::InvalidAlignment));
        assert_eq!(a.alloc_bytes(4, 3), Err(ArenaError::InvalidAlignment));
        let p0 = a.alloc_bytes(3, 1).unwrap();
        assert_eq!(p0, 0);
        let p1 = a.alloc_bytes(2, 8).unwrap();
        assert_eq!(p1, 8);
        assert_eq!(a.bytes_used(), 10);
        assert_eq!(a.alloc_bytes(8, 1), Err(ArenaError::CapacityExceeded));
        assert_eq!(a.bytes_used(), 10);
    }

    #[test]
    fn arena_zero_size_alloc_ok() {
        let mut a = BumpRegionArena::new(8, 0);
        assert_eq!(a.alloc_bytes(0, 4), Ok(0));
        assert_eq!(a.bytes_used(), 0);
    }

    #[test]
    fn arena_huge_size_rejected_not_panic() {
        let mut a = BumpRegionArena::new(16, 0);
        assert_eq!(a.alloc_bytes(usize::MAX, 1), Err(ArenaError::CapacityExceeded));
    }

    #[test]
    fn reset_and_drop_is_lifo_and_bumps_provenance() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let mut a = BumpRegionArena::new(32, 10);
        a.alloc_bytes(8, 1).unwrap();
        for i in 0..3 {
            let log = Rc::clone(&log);
            a.register_drop(move || log.borrow_mut().push(i));
        }
        a.reset_and_drop();
        assert_eq!(*log.borrow(), vec![2, 1, 0]);
        assert_eq!(a.bytes_used(), 0);
        assert_eq!(a.provenance_id(), 11);
    }

    #[test]
    fn drop_on_normal_exit_runs_lifo() {
        let log = Rc::new(RefCell::new(Vec::new()));
        {
            let mut a = BumpRegionArena::new(8, 0);
            let l = Rc::clone(&log);
            a.register_drop(move || l.borrow_mut().push('a'));
            let l = Rc::clone(&log);
            a.register_drop(move || l.borrow_mut().push('b'));
        }
        assert_eq!(*log.borrow(), vec!['b', 'a']);
    }

    #[test]
    fn drop_runs_during_unwind() {
        let log = Rc::new(RefCell::new(Vec::new()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut a = BumpRegionArena::new(8, 0);
            let l = Rc::clone(&log);
            a.register_drop(move || l.borrow_mut().push(1));
            panic!("boom");
        }));
        assert!(result.is_err());
        assert_eq!(*log.borrow(), vec![1]);
    }

    #[test]
    fn gate_valid_dag_consumes_fuel() {
        // 0 -> 1 -> 2, plus 0 -> 2.
        let edges = [(0usize, 1usize), (1, 2), (0, 2)];
        let used = AxmFuelGate::verify_escape_dag(3, &edges, 100).unwrap();
        assert_eq!(used, 3 + 3);
    }

    #[test]
    fn gate_invalid_node_rejected() {
        assert_eq!(
            AxmFuelGate::verify_escape_dag(2, &[(0, 5)], 100),
            Err(GateError::InvalidNode)
        );
    }

    #[test]
    fn gate_cycle_detected() {
        assert_eq!(
            AxmFuelGate::verify_escape_dag(2, &[(0, 1), (1, 0)], 100),
            Err(GateError::CycleDetected)
        );
    }

    #[test]
    fn gate_fuel_exhausted() {
        let edges = [(0usize, 1usize), (1, 2)];
        assert_eq!(
            AxmFuelGate::verify_escape_dag(3, &edges, 4),
            Err(GateError::FuelExhausted)
        );
    }

    #[test]
    fn gate_zero_fuel_with_nodes_exhausts() {
        assert_eq!(
            AxmFuelGate::verify_escape_dag(1, &[], 0),
            Err(GateError::FuelExhausted)
        );
    }

    #[test]
    fn certificate_gate_blocks_self_modifying_patch() {
        assert_eq!(
            AxmFuelGate::verify_certificate_gate(1, &[], 100, true),
            Err(GateError::SelfModifyingGateBlocked)
        );
        assert_eq!(AxmFuelGate::verify_certificate_gate(1, &[], 100, false), Ok(1));
    }

    #[test]
    fn gate_empty_graph_uses_no_fuel() {
        assert_eq!(AxmFuelGate::verify_escape_dag(0, &[], 0), Ok(0));
    }
}
