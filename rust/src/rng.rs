//! xoshiro256++ seeded with SplitMix64. The C++ version draws the same numbers.
#![allow(dead_code)]

pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(mut seed: u64) -> Self {
        Self(std::array::from_fn(|_| {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }))
    }
    pub fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
    pub fn uniform(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn normal(&mut self) -> f64 {
        let a = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        a * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
    pub fn below(&mut self, n: u64) -> u64 { self.next() % n }
}
