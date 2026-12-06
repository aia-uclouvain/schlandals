//! The pseudo-random 64-bit values that identify variables and clauses in the hash of a
//! component (see `crate::components`). They are drawn from a fixed, seeded generator so that two
//! builds of the same problem with the same seed give the same cache keys, whatever the version of
//! any crate.

/// splitmix64 (Steele, Lea and Flood, "Fast splittable pseudorandom number generators", OOPSLA
/// 2014): small, and its output does not depend on any crate version.
pub(crate) struct HashGenerator(u64);

impl HashGenerator {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_gives_its_reference_values() {
        // First outputs for seed 1234567, checked against an independent implementation.
        let mut g = HashGenerator::new(1234567);
        assert_eq!(6457827717110365317, g.next());
        assert_eq!(3203168211198807973, g.next());
    }
}
