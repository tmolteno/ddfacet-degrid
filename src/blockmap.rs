//! Typed decoder for the BDA block list ("SmearMapping").
//!
//! Encoding (see gridder.h and the harness README):
//! ```text
//! [NTotBlocks_lo, NTotBlocks_hi,          NTotBlocks = lo | (hi<<32)
//!  NRowBlocks[0..NTotBlocks],             entry i = NRowThisBlock_i + 2
//!  block 0: chStart, chEnd, Row[0..n-1],
//!  block 1: chStart, chEnd, Row[...],
//!  ...]
//! ```
//! Blocks advance through the section area by `NRowBlocks[i]` int32 words.
//! The C++ walks this with raw pointers and reads out of bounds if the
//! buffer is malformed; this decoder validates as it goes and errors out.

pub struct BlockMap<'a> {
    n_blocks: usize,
    nrow_blocks: &'a [i32],
    sections: &'a [i32],
}

pub struct Block<'a> {
    /// first visibility channel of the block
    pub ch_start: usize,
    /// one past the last visibility channel
    pub ch_end: usize,
    pub rows: &'a [i32],
}

impl std::fmt::Debug for BlockMap<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockMap").field("n_blocks", &self.n_blocks).finish()
    }
}

impl<'a> BlockMap<'a> {
    pub fn parse(buf: &'a [i32]) -> Result<BlockMap<'a>, String> {
        if buf.len() < 2 {
            return Err("SmearMapping too short".to_string());
        }
        let lo = buf[0] as u32 as u64;
        let hi = buf[1] as u32 as u64;
        let n_blocks = (lo | (hi << 32)) as usize;
        let header = 2 + n_blocks;
        if buf.len() < header {
            return Err(format!(
                "SmearMapping truncated: {} blocks claimed, buffer holds {} words",
                n_blocks,
                buf.len()
            ));
        }
        Ok(BlockMap {
            n_blocks,
            nrow_blocks: &buf[2..header],
            sections: &buf[header..],
        })
    }

    pub fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Whether every (row, channel) slot the degridder would write belongs to at most one
    /// block (DDFacet#37).
    ///
    /// The degrid batch partitions *blocks* across threads.  That gives each slot one
    /// writer, and hence a fixed accumulation order, only if no slot is in two blocks.
    /// Such maps are legal: the C++ accepts them, and the golden harness has them.  The
    /// row locks keep them race-free, so the batch runs a map that is not disjoint as one
    /// range rather than refusing it.  A row listed twice within **one** block is fine,
    /// because one thread writes it twice in a fixed order.  The skipping rules are the
    /// kernel's: a block whose channel range it would skip is skipped, and so is a row
    /// outside `[0, n_rows)`.  A malformed map is `Err` (the kernel reports it the same way).
    pub fn is_disjoint(&self, n_rows: usize, n_chan: usize) -> Result<bool, String> {
        let mut seen = vec![0u64; (n_rows * n_chan).div_ceil(64)];
        let mut mine: Vec<usize> = Vec::new();
        for block in self.blocks() {
            let b = block?;
            if b.ch_start >= n_chan || b.ch_end > n_chan || b.ch_start >= b.ch_end {
                continue;
            }
            mine.clear();
            for &row in b.rows {
                if row < 0 || row as usize >= n_rows {
                    continue;
                }
                for ch in b.ch_start..b.ch_end {
                    let k = row as usize * n_chan + ch;
                    let (w, bit) = (k / 64, 1u64 << (k % 64));
                    if seen[w] & bit != 0 {
                        if !mine.contains(&k) {
                            return Ok(false); // set by an earlier block
                        }
                    } else {
                        seen[w] |= bit;
                        mine.push(k);
                    }
                }
            }
        }
        Ok(true)
    }

    pub fn blocks(&self) -> impl Iterator<Item = Result<Block<'_>, String>> + '_ {
        self.blocks_from(0, 0)
    }

    /// The blocks `first..n_blocks`, starting at section word offset `pos` (the offset at
    /// which block `first` begins, as `weights` reports it), so that a caller that owns the
    /// blocks `[lo, hi)` need not walk the `lo` headers before them.  `blocks_from(0, 0)` is
    /// `blocks()`.  A `pos` that is not a block's start decodes garbage or errors; it is the
    /// caller's to get from `weights`.
    pub fn blocks_from(
        &self,
        first: usize,
        pos: usize,
    ) -> impl Iterator<Item = Result<Block<'_>, String>> + '_ {
        let mut pos = pos;
        (first..self.n_blocks).map(move |i| {
            let nrow_words = *self.nrow_blocks.get(i).ok_or("block header missing")? as i64;
            if nrow_words < 2 {
                return Err(format!("block {} has invalid row count {}", i, nrow_words - 2));
            }
            let nrow_words = nrow_words as usize;
            let end = pos.checked_add(nrow_words).ok_or("block section overflow")?;
            if end > self.sections.len() {
                return Err(format!(
                    "SmearMapping truncated in block {} (need {} words at {}, have {})",
                    i,
                    nrow_words,
                    pos,
                    self.sections.len()
                ));
            }
            let section = &self.sections[pos..end];
            pos = end;
            Ok(Block {
                ch_start: section[0] as usize,
                ch_end: section[1] as usize,
                rows: &section[2..],
            })
        })
    }

    /// One pass over the map for the degrid batch's range partition (DDFacet#154): each
    /// block's work in units of one visibility, and the section offset at which each block
    /// starts (to hand to `blocks_from`).
    ///
    /// A block's weight is `valid rows x channels + setup`: the per-visibility loop, plus
    /// the grid x CF correlation done once per block (`setup`, the caller's estimate).  A
    /// block the kernel would skip (channels out of range, or no valid row) weighs 0.  Rows
    /// and channels are clamped as the kernel does.  A malformed block ends the pass: it and
    /// every later block weigh 0 and have no start (`starts` is shorter than `n_blocks`),
    /// and the kernel reports the error when it reaches that block, as it always has.
    pub fn weights(&self, n_rows: usize, n_chan: usize, setup: u64) -> (Vec<u64>, Vec<usize>) {
        let mut weights = vec![0u64; self.n_blocks];
        let mut starts = Vec::with_capacity(self.n_blocks);
        let mut pos = 0usize;
        for (i, block) in self.blocks().enumerate() {
            let Ok(b) = block else { break };
            starts.push(pos);
            pos += b.rows.len() + 2;
            if b.ch_start >= n_chan || b.ch_end > n_chan || b.ch_start >= b.ch_end {
                continue;
            }
            let rows = b.rows.iter().filter(|&&r| r >= 0 && (r as usize) < n_rows).count() as u64;
            if rows > 0 {
                weights[i] = rows * (b.ch_end - b.ch_start) as u64 + setup;
            }
        }
        (weights, starts)
    }
}

/// The same block map with every block's row list restricted to `[lo, hi)`, re-encoded in
/// the same format.
///
/// This is what lets one task's rows be split across threads: the degrid batch gives each
/// thread a disjoint row range (strategy C in `degrid_scaling.rs`), so that every row has
/// exactly one writer and the per-row accumulation order is the task order rather than the
/// lock-acquisition order.  Blocks whose rows all fall outside the range are **dropped**,
/// which is safe because such a block's channel loop would iterate an empty row list --
/// dropping it skips exactly the work it would have done.
#[cfg(any(test, feature = "testutil"))]
pub fn filter_rows(mapping: &[i32], lo: usize, hi: usize) -> Result<Vec<i32>, String> {
    let map = BlockMap::parse(mapping)?;
    let mut blocks: Vec<(usize, usize, Vec<i32>)> = Vec::new();
    for b in map.blocks() {
        let b = b?;
        let rows: Vec<i32> = b
            .rows
            .iter()
            .copied()
            .filter(|r| *r >= lo as i32 && *r < hi as i32)
            .collect();
        if !rows.is_empty() {
            blocks.push((b.ch_start, b.ch_end, rows));
        }
    }
    let mut buf: Vec<i32> = vec![blocks.len() as i32, 0];
    for (_, _, rows) in &blocks {
        buf.push(rows.len() as i32 + 2);
    }
    for (ch_start, ch_end, rows) in &blocks {
        buf.push(*ch_start as i32);
        buf.push(*ch_end as i32);
        buf.extend_from_slice(rows);
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    #[test]
    fn is_disjoint_finds_a_slot_in_two_blocks() {
        // two blocks, one row each, channels [0,2) and [1,3): channel 1 of row 0 is in both
        let bad = [2, 0, 3, 3, 0, 2, 0, 1, 3, 0];
        assert!(!BlockMap::parse(&bad).unwrap().is_disjoint(1, 3).unwrap());
        let good = [2, 0, 3, 3, 0, 1, 0, 1, 3, 0];
        assert!(BlockMap::parse(&good).unwrap().is_disjoint(1, 3).unwrap());
        // a row listed twice in one block is one writer, in a fixed order
        let dup = [1, 0, 4, 0, 1, 0, 0];
        assert!(BlockMap::parse(&dup).unwrap().is_disjoint(1, 1).unwrap());
    }

    use super::*;

    fn sample() -> Vec<i32> {
        // 2 blocks: [ch 0..8, rows 0,1,2] and [ch 8..16, rows 3, 99999]
        vec![
            2, 0, // NTotBlocks
            5, 4, // NRowBlocks: 3+2, 2+2
            0, 8, 0, 1, 2, // block 0
            8, 16, 3, 99999, // block 1
        ]
    }

    #[test]
    fn weights_and_starts_let_a_range_begin_at_its_first_block() {
        // 3 blocks: rows 0,1,2 over ch 0..8; rows 3, 99999 over ch 8..16 (one valid row);
        // a block whose channels are out of range
        let buf = vec![3, 0, 5, 4, 3, 0, 8, 0, 1, 2, 8, 16, 3, 99999, 20, 24, 0];
        let map = BlockMap::parse(&buf).unwrap();
        let (w, starts) = map.weights(10, 16, 100);
        assert_eq!(w, vec![3 * 8 + 100, 8 + 100, 0]);
        assert_eq!(starts, vec![0, 5, 9]);
        for (first, &start) in starts.iter().enumerate() {
            let all: Vec<_> = map.blocks().skip(first).map(|b| b.unwrap().rows.to_vec()).collect();
            let from: Vec<_> =
                map.blocks_from(first, start).map(|b| b.unwrap().rows.to_vec()).collect();
            assert_eq!(all, from);
        }
    }

    #[test]
    fn weights_stop_at_a_malformed_block() {
        // block 1 claims 9 words, the buffer has fewer
        let buf = vec![3, 0, 3, 9, 3, 0, 4, 0, 8, 1, 2];
        let map = BlockMap::parse(&buf).unwrap();
        let (w, starts) = map.weights(10, 16, 5);
        assert_eq!(w, vec![4 + 5, 0, 0]);
        assert_eq!(starts, vec![0]);
    }

    #[test]
    fn decodes_layout() {
        let buf = sample();
        let map = BlockMap::parse(&buf).unwrap();
        assert_eq!(map.n_blocks(), 2);
        let blocks: Vec<_> = map.blocks().map(|b| b.unwrap()).collect();
        assert_eq!(blocks[0].ch_start, 0);
        assert_eq!(blocks[0].ch_end, 8);
        assert_eq!(blocks[0].rows, &[0, 1, 2]);
        assert_eq!(blocks[1].ch_start, 8);
        assert_eq!(blocks[1].rows, &[3, 99999]);
    }

    #[test]
    fn rejects_truncated_buffer() {
        let mut buf = sample();
        buf.pop(); // drop the last row word
        assert!(BlockMap::parse(&buf).unwrap().blocks().any(|b| b.is_err()));

        assert!(BlockMap::parse(&[1]).is_err());
        assert!(BlockMap::parse(&[5, 0, 1, 2]).is_err()); // header claims 5 blocks
    }

    #[test]
    fn rejects_absurd_block_counts() {
        // NTotBlocks composed via the high word: lo | (hi<<32) = 2^32 -- far
        // more than the buffer can describe, so parse must refuse it rather
        // than let the iterator walk wild
        let buf = vec![0, 1, 3, 0, 1, 7];
        let e = BlockMap::parse(&buf).unwrap_err();
        assert!(e.contains("truncated"), "unexpected error: {}", e);
    }
}
