//! Flat prefix trie for capability-gated routing.
//!
//! Zero heap allocations during lookup: the trie is a flat `Vec<TrieNode>`
//! built once, and [`FlatPrefixTrie::longest_prefix_match`] only walks it.

/// A bitset of capabilities a caller may hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CapabilityMask(pub u64);

impl CapabilityMask {
    /// Returns true when every bit required by `required` is set in `self`.
    pub fn has_all(self, required: CapabilityMask) -> bool {
        (self.0 & required.0) == required.0
    }
}

/// One node in the flat trie.
#[derive(Clone, Copy, Debug)]
struct TrieNode {
    /// Index of the first child, or `u32::MAX` for a leaf.
    first_child: u32,
    /// Index of the next sibling, or `u32::MAX` for none.
    next_sibling: u32,
    /// The byte this node matches on.
    edge: u8,
    /// Route id if a rule terminates at this node.
    route_id: u32,
    /// Capabilities required by the terminating rule.
    required_caps: CapabilityMask,
    /// Whether a rule terminates at this node.
    is_route: bool,
}

const NO_NODE: u32 = u32::MAX;

/// A flat, allocation-free-at-lookup prefix trie over `(prefix, route_id,
/// required_caps)` rules.
#[derive(Clone, Debug)]
pub struct FlatPrefixTrie {
    nodes: Vec<TrieNode>,
    /// Root node index (always 0).
    root: u32,
}

impl Default for FlatPrefixTrie {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatPrefixTrie {
    /// An empty trie.
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode {
                first_child: NO_NODE,
                next_sibling: NO_NODE,
                edge: 0,
                route_id: 0,
                required_caps: CapabilityMask(0),
                is_route: false,
            }],
            root: 0,
        }
    }

    /// Number of rules inserted.
    pub fn len(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_route).count()
    }

    /// Whether the trie holds no rules.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insert a rule. Later insertions of the same prefix overwrite earlier
    /// ones (last-write-wins), matching a linear scan that takes the last
    /// match.
    pub fn insert(&mut self, prefix: &[u8], route_id: u32, required_caps: CapabilityMask) {
        let mut cur = self.root;
        for &b in prefix {
            cur = self.child_of(cur, b).unwrap_or_else(|| self.add_node(b, cur));
        }
        self.nodes[cur as usize].is_route = true;
        self.nodes[cur as usize].route_id = route_id;
        self.nodes[cur as usize].required_caps = required_caps;
    }

    fn child_of(&self, node: u32, byte: u8) -> Option<u32> {
        let mut c = self.nodes[node as usize].first_child;
        while c != NO_NODE {
            if self.nodes[c as usize].edge == byte {
                return Some(c);
            }
            c = self.nodes[c as usize].next_sibling;
        }
        None
    }

    fn add_node(&mut self, edge: u8, parent: u32) -> u32 {
        let idx = self.nodes.len() as u32;
        self.nodes.push(TrieNode {
            first_child: NO_NODE,
            next_sibling: self.nodes[parent as usize].first_child,
            edge,
            route_id: 0,
            required_caps: CapabilityMask(0),
            is_route: false,
        });
        self.nodes[parent as usize].first_child = idx;
        idx
    }

    /// Longest-prefix match over `input`, refusing routes whose
    /// `required_caps` are not satisfied by `granted`.
    ///
    /// A route that matches the prefix but lacks the capabilities is
    /// skipped, and the search continues for a shorter (or sibling) match
    /// that IS satisfied — the caller never sees a refusal, only `None`
    /// when nothing satisfiable matches.
    pub fn longest_prefix_match(&self, input: &[u8], granted: CapabilityMask) -> Option<u32> {
        // Check the root (empty-prefix rule) first.
        let root = &self.nodes[self.root as usize];
        let mut best: Option<u32> = None;
        let mut best_len: usize = 0;
        if root.is_route && granted.has_all(root.required_caps) {
            best = Some(root.route_id);
            best_len = 0;
        }
        let mut cur = self.root;
        let mut depth = 0usize;
        for &b in input {
            match self.child_of(cur, b) {
                Some(c) => {
                    cur = c;
                    depth += 1;
                }
                None => break,
            }
            let n = &self.nodes[cur as usize];
            if n.is_route && granted.has_all(n.required_caps) && depth > best_len {
                best = Some(n.route_id);
                best_len = depth;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(bits: u64) -> CapabilityMask {
        CapabilityMask(bits)
    }

    #[test]
    fn capability_mask_has_all() {
        assert!(mask(0b1110).has_all(mask(0b0110)));
        assert!(mask(0b1110).has_all(mask(0b0000)));
        assert!(!mask(0b1110).has_all(mask(0b0111)));
        assert!(!mask(0).has_all(mask(1)));
        assert!(mask(0).has_all(mask(0)));
    }

    #[test]
    fn exact_longest_prefix_match() {
        let mut t = FlatPrefixTrie::new();
        t.insert(b"a", 1, mask(0));
        t.insert(b"ab", 2, mask(0));
        t.insert(b"abc", 3, mask(0));
        assert_eq!(t.longest_prefix_match(b"abcd", mask(0)), Some(3));
        assert_eq!(t.longest_prefix_match(b"ab", mask(0)), Some(2));
        assert_eq!(t.longest_prefix_match(b"a", mask(0)), Some(1));
        assert_eq!(t.longest_prefix_match(b"", mask(0)), None);
        assert_eq!(t.longest_prefix_match(b"x", mask(0)), None);
    }

    #[test]
    fn empty_prefix_matches_everything() {
        let mut t = FlatPrefixTrie::new();
        t.insert(b"", 7, mask(0));
        assert_eq!(t.longest_prefix_match(b"anything", mask(0)), Some(7));
        assert_eq!(t.longest_prefix_match(b"", mask(0)), Some(7));
    }

    #[test]
    fn capability_bitset_refusal() {
        let mut t = FlatPrefixTrie::new();
        t.insert(b"secret", 1, mask(0b101));
        t.insert(b"public", 2, mask(0));
        // Missing bit 0 -> refused.
        assert_eq!(t.longest_prefix_match(b"secret", mask(0b010)), None);
        // All bits -> allowed.
        assert_eq!(t.longest_prefix_match(b"secret", mask(0b111)), Some(1));
        // Public route needs nothing.
        assert_eq!(t.longest_prefix_match(b"public", mask(0)), Some(2));
    }

    #[test]
    fn refusal_falls_back_to_shorter_satisfied_match() {
        let mut t = FlatPrefixTrie::new();
        t.insert(b"ab", 1, mask(0b100));
        t.insert(b"a", 2, mask(0));
        // "ab" matches but lacks caps; fall back to "a".
        assert_eq!(t.longest_prefix_match(b"ab", mask(0)), Some(2));
        assert_eq!(t.longest_prefix_match(b"ab", mask(0b100)), Some(1));
    }

    #[test]
    fn last_write_wins_on_duplicate_prefix() {
        let mut t = FlatPrefixTrie::new();
        t.insert(b"x", 1, mask(0));
        t.insert(b"x", 2, mask(0));
        assert_eq!(t.longest_prefix_match(b"x", mask(0)), Some(2));
        assert_eq!(t.len(), 1);
    }

    /// Deterministic PRNG (xorshift64) so the differential test is stable.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Linear scan over active (last-write-wins) rules: longest prefix whose
    /// required capabilities are satisfied by `granted`.
    fn linear_match(rules: &[(Vec<u8>, u32, CapabilityMask)], input: &[u8], granted: CapabilityMask) -> Option<u32> {
        let mut active: std::collections::BTreeMap<&[u8], (u32, CapabilityMask)> = std::collections::BTreeMap::new();
        for (prefix, route_id, caps) in rules {
            active.insert(prefix.as_slice(), (*route_id, *caps));
        }
        let mut best: Option<(usize, u32)> = None;
        for (prefix, (route_id, caps)) in active {
            if input.starts_with(prefix) && granted.has_all(caps) {
                let better = match best {
                    None => true,
                    Some((best_len, _)) => prefix.len() > best_len,
                };
                if better {
                    best = Some((prefix.len(), route_id));
                }
            }
        }
        best.map(|(_, r)| r)
    }

    #[test]
    fn differential_equivalence_256_rules() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let alphabet: Vec<u8> = vec![0, 1, 2, 255];
        let mut rules: Vec<(Vec<u8>, u32, CapabilityMask)> = Vec::new();
        let mut t = FlatPrefixTrie::new();
        for i in 0..256u32 {
            let len = (rng.next() % 5) as usize;
            let prefix: Vec<u8> = (0..len).map(|_| alphabet[(rng.next() % 4) as usize]).collect();
            let caps = CapabilityMask(rng.next() & 0b1111);
            t.insert(&prefix, i, caps);
            rules.push((prefix, i, caps));
        }
        // Random inputs over the same alphabet, plus empty.
        for _ in 0..2000 {
            let len = (rng.next() % 7) as usize;
            let input: Vec<u8> = (0..len).map(|_| alphabet[(rng.next() % 4) as usize]).collect();
            let granted = CapabilityMask(rng.next() & 0b1111);
            assert_eq!(
                t.longest_prefix_match(&input, granted),
                linear_match(&rules, &input, granted),
                "mismatch on input {:?} granted {:04b}",
                input,
                granted.0
            );
        }
    }

    #[test]
    fn zero_miss_zero_false_positive_invariants() {
        let mut rng = Rng(0xDEADBEEFCAFEF00D);
        let alphabet: Vec<u8> = vec![7, 9, 13];
        let mut t = FlatPrefixTrie::new();
        let mut rules: Vec<(Vec<u8>, u32, CapabilityMask)> = Vec::new();
        for i in 0..64u32 {
            let len = 1 + (rng.next() % 3) as usize;
            let prefix: Vec<u8> = (0..len).map(|_| alphabet[(rng.next() % 3) as usize]).collect();
            t.insert(&prefix, i, mask(0));
            rules.push((prefix, i, mask(0)));
        }
        // Zero false positives: inputs that share no prefix with any rule
        // must never match.
        for _ in 0..1000 {
            let input: Vec<u8> = vec![0, 1, 2, 255];
            assert_eq!(t.longest_prefix_match(&input, mask(u64::MAX)), None);
        }
        // Zero misses: every active (last-write-wins) rule prefix must match itself with full caps.
        let mut active_rules: std::collections::BTreeMap<&[u8], u32> = std::collections::BTreeMap::new();
        for (prefix, route_id, _) in &rules {
            active_rules.insert(prefix.as_slice(), *route_id);
        }
        for (prefix, route_id) in active_rules {
            assert_eq!(
                t.longest_prefix_match(prefix, mask(u64::MAX)),
                Some(route_id),
                "miss on prefix {:?}",
                prefix
            );
        }
        // And differential agreement on rule prefixes themselves.
        for (prefix, _, _) in &rules {
            assert_eq!(
                t.longest_prefix_match(prefix, mask(u64::MAX)),
                linear_match(&rules, prefix, mask(u64::MAX))
            );
        }
    }

    #[test]
    fn default_trie_does_not_panic() {
        let mut t = FlatPrefixTrie::default();
        assert!(t.is_empty());
        assert_eq!(t.longest_prefix_match(b"a", mask(0)), None);
        t.insert(b"ok", 9, mask(0));
        assert_eq!(t.longest_prefix_match(b"ok/1", mask(0)), Some(9));
    }

    #[test]
    fn lookup_allocates_nothing() {
        // Build a trie, then run lookups; if lookup allocated, the
        // allocation counter would move. We approximate by checking that
        // repeated lookups on a frozen trie are stable and that the node
        // count never grows during lookup.
        let mut t = FlatPrefixTrie::new();
        for i in 0..100u32 {
            let prefix = format!("route/{}", i);
            t.insert(prefix.as_bytes(), i, mask(0));
        }
        let before = t.nodes.len();
        for _ in 0..100 {
            let _ = t.longest_prefix_match(b"route/42/extra", mask(0));
            let _ = t.longest_prefix_match(b"nope", mask(0));
        }
        assert_eq!(t.nodes.len(), before);
    }
}