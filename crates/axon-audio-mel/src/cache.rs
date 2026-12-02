//! SHA-256 Content-Addressed O(1) LRU Cache for Mel Spectrograms.

use crate::mel::MelSpectrogram;
use crate::sha256::Sha256;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug)]
struct LruNode {
    key: [u8; 32],
    value: Arc<MelSpectrogram>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// O(1) arena-backed doubly-linked LRU cache keyed by SHA-256 audio digest.
#[derive(Debug)]
pub struct MelLruCache {
    capacity: usize,
    map: HashMap<[u8; 32], usize>,
    nodes: Vec<Option<LruNode>>,
    free_slots: Vec<usize>,
    head: Option<usize>, // Most recently used
    tail: Option<usize>, // Least recently used
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl MelLruCache {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "LRU cache capacity must be > 0");
        Self {
            capacity,
            map: HashMap::with_capacity(capacity),
            nodes: Vec::with_capacity(capacity),
            free_slots: Vec::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Compute canonical SHA-256 cache key for PCM audio + stream parameters.
    pub fn audio_key(sample_rate: u32, channels: u16, pcm: &[f32]) -> [u8; 32] {
        let mut h = Sha256::new();
        // Hash PCM first at block_len == 0 so update_f32_slice takes the fast
        // block-aligned word-compression path, then append stream metadata.
        h.update_f32_slice(pcm);
        h.update(&sample_rate.to_le_bytes());
        h.update(&channels.to_le_bytes());
        h.update(&(pcm.len() as u64).to_le_bytes());
        h.finalize()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let node = self.nodes[idx].as_ref().unwrap();
            (node.prev, node.next)
        };
        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            self.nodes[n].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
        let node = self.nodes[idx].as_mut().unwrap();
        node.prev = None;
        node.next = None;
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        {
            let node = self.nodes[idx].as_mut().unwrap();
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().unwrap().prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    /// Lookup a cached spectrogram by SHA-256 digest in O(1), promoting to MRU.
    pub fn get(&mut self, key: &[u8; 32]) -> Option<Arc<MelSpectrogram>> {
        if let Some(&idx) = self.map.get(key) {
            self.hits += 1;
            if self.head != Some(idx) {
                self.detach(idx);
                self.push_front(idx);
            }
            return self.nodes[idx].as_ref().map(|n| Arc::clone(&n.value));
        }
        self.misses += 1;
        None
    }

    /// Insert or refresh a spectrogram entry in O(1), evicting LRU if at capacity.
    pub fn put(&mut self, key: [u8; 32], value: Arc<MelSpectrogram>) {
        if let Some(&idx) = self.map.get(&key) {
            self.nodes[idx].as_mut().unwrap().value = value;
            if self.head != Some(idx) {
                self.detach(idx);
                self.push_front(idx);
            }
            return;
        }

        if self.map.len() >= self.capacity {
            if let Some(lru_idx) = self.tail {
                self.detach(lru_idx);
                if let Some(old_node) = self.nodes[lru_idx].take() {
                    self.map.remove(&old_node.key);
                }
                self.free_slots.push(lru_idx);
                self.evictions += 1;
            }
        }

        let node = LruNode {
            key,
            value,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };
        self.map.insert(key, idx);
        self.push_front(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_mel(val: f32) -> Arc<MelSpectrogram> {
        Arc::new(MelSpectrogram {
            n_mels: 128,
            n_frames: 1,
            data: vec![val; 128],
        })
    }

    #[test]
    fn lru_eviction_and_promotion() {
        let mut cache = MelLruCache::new(2);
        let k1 = Sha256::digest(b"clip1");
        let k2 = Sha256::digest(b"clip2");
        let k3 = Sha256::digest(b"clip3");

        cache.put(k1, dummy_mel(1.0));
        cache.put(k2, dummy_mel(2.0));
        assert_eq!(cache.len(), 2);

        // Touch k1 -> k2 becomes LRU
        assert_eq!(cache.get(&k1).unwrap().data[0], 1.0);

        // Insert k3 -> evicts k2, keeps k1 and k3
        cache.put(k3, dummy_mel(3.0));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evictions, 1);
        assert!(cache.get(&k2).is_none());
        assert_eq!(cache.get(&k1).unwrap().data[0], 1.0);
        assert_eq!(cache.get(&k3).unwrap().data[0], 3.0);
        assert_eq!(cache.hits, 3);
        assert_eq!(cache.misses, 1);
    }
}
