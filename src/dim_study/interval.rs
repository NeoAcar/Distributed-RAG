//! Integer-only certificates. Exact scores stay at the workers until refinement.
use crate::index::K;

const TILE: usize = 1024;

struct Packet {
    min: i64,
    width: i64,
    codes: Vec<u8>,
}

impl Packet {
    fn encode(scores: &[i64], bits: usize) -> Self {
        let min = *scores.iter().min().unwrap();
        let max = *scores.iter().max().unwrap();
        // Inclusive range. Each bucket [lo, lo + width - 1] encloses the
        // original integer even for negative minima and incomplete tails.
        let width = 1 + ((max - min) >> bits);
        let mut codes = vec![0; (scores.len() * bits).div_ceil(8)];
        for (i, &x) in scores.iter().enumerate() {
            codes[i * bits / 8] |= (((x - min) / width) as u8) << (i * bits % 8);
        }
        Self { min, width, codes }
    }

    fn add(&self, bounds: &mut [(i64, i64)], bits: usize) {
        let mask = (1i64 << bits) - 1;
        for (i, (l, u)) in bounds.iter_mut().enumerate() {
            let code = i64::from(self.codes[i * bits / 8] >> (i * bits % 8)) & mask;
            let lo = self.min + code * self.width;
            *l += lo;
            *u += lo + self.width - 1;
        }
    }
}

pub(super) fn compressed(base: &[i64], parts: &[Vec<i64>], bits: usize) -> (Vec<usize>, usize) {
    let mut bounds: Vec<_> = base.iter().map(|&x| (x, x)).collect();
    let mut bytes = 0;
    for worker in parts {
        for (tile, out) in worker.chunks(TILE).zip(bounds.chunks_mut(TILE)) {
            let packet = Packet::encode(tile, bits);
            bytes += 16 + packet.codes.len();
            packet.add(out, bits);
        }
    }
    (survivors(&bounds), bytes)
}

pub(super) fn survivors(bounds: &[(i64, i64)]) -> Vec<usize> {
    if bounds.len() <= K {
        return (0..bounds.len()).collect();
    }
    let mut lower: Vec<_> = bounds.iter().map(|&(l, _)| l).collect();
    let tau = *lower.select_nth_unstable(bounds.len() - K).1;
    bounds
        .iter()
        .enumerate()
        .filter_map(|(i, &(_, u))| (u >= tau).then_some(i))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_buckets_include_endpoints_and_ties() {
        for bits in [2, 4, 8] {
            for scores in [
                vec![-8; 17],
                (-501..=501).collect(),
                vec![-9_000_000_000, 0, 8_000_000_000],
            ] {
                let packet = Packet::encode(&scores, bits);
                let mut bounds = vec![(0, 0); scores.len()];
                packet.add(&mut bounds, bits);
                for (x, (l, u)) in scores.iter().zip(bounds) {
                    assert!(l <= *x && *x <= u);
                }
            }
        }
        let mut bounds = vec![(1, 1); K];
        bounds.extend([(0, 1), (-1, 0)]);
        assert_eq!(survivors(&bounds), (0..=K).collect::<Vec<_>>());
    }
}

#[test]
fn winner_absent_from_every_local_top_ten_survives_packed_tiles() {
    let mut parts = vec![vec![-100; TILE + 3]; 2];
    parts[0][..K].fill(20);
    parts[1][K..2 * K].fill(20);
    let winner = TILE + 2;
    for worker in &mut parts {
        worker[winner] = 10;
    }
    for bits in [2, 4, 8] {
        let (keep, bytes) = compressed(&vec![0; TILE + 3], &parts, bits);
        assert!(keep.contains(&winner));
        assert!(keep.len() < TILE);
        assert_eq!(bytes, 2 * (32 + TILE * bits / 8 + (3 * bits).div_ceil(8)));
    }
}
