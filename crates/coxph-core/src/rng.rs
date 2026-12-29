//! Deterministic zero-dependency pseudo-random number generator (Xoshiro256** + SplitMix64).
//!
//! Provides exact reproducible Normal, Exponential, Weibull, Gamma (Marsaglia-Tsang),
//! Beta, Dirichlet, Chi-square, Student-t, and Bernoulli samplers, plus bootstrap
//! resampling and Fisher-Yates shuffling without external crates.

use crate::error::{CoxphError, Result};

/// Deterministic PRNG using the Xoshiro256** algorithm (Blackman & Vigna, 2018).
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    cached_normal: Option<f64>,
}

impl Rng {
    /// Seeds a new Xoshiro256** generator from a 64-bit seed via SplitMix64 expansion.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0u64; 4];
        for slot in &mut state {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self {
            state,
            cached_normal: None,
        }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f64` in $[0, 1)$ using the top 53 bits of entropy.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Generates a uniform `f64` strictly in $(0, 1)$ safe for logarithms.
    #[inline]
    pub fn next_open01(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        (((self.next_u64() >> 11) as f64) + 0.5) * SCALE
    }

    /// Generates a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let factor = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(v * factor);
                return u * factor;
            }
        }
    }

    /// Generates a normal $\mathcal{N}(\mu, \sigma^2)$ variate.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(CoxphError::InvalidParameter {
                name: "normal".to_string(),
                reason: "mean must be finite and std_dev >= 0".to_string(),
            });
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Generates an $\operatorname{Exp}(\text{rate})$ variate with density $\lambda e^{-\lambda t}$.
    pub fn next_exp(&mut self, rate: f64) -> f64 {
        -self.next_open01().ln() / rate
    }

    /// Generates a Weibull variate with shape $k > 0$ and scale $\lambda > 0$:
    /// $S(t) = \exp(-(t / \lambda)^k)$.
    pub fn next_weibull(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return Err(CoxphError::InvalidParameter {
                name: "weibull".to_string(),
                reason: "shape and scale must be finite and > 0".to_string(),
            });
        }
        let u = self.next_open01();
        Ok(scale * (-u.ln()).powf(1.0 / shape))
    }

    /// Generates a Gamma variate with shape $\alpha > 0$ and scale $\theta > 0$
    /// using the Marsaglia & Tsang (2000) rejection method.
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return Err(CoxphError::InvalidParameter {
                name: "gamma".to_string(),
                reason: "shape and scale must be finite and > 0".to_string(),
            });
        }
        if shape < 1.0 {
            let g = self.sample_gamma_ge1(shape + 1.0);
            let u = self.next_open01();
            Ok(scale * g * u.powf(1.0 / shape))
        } else {
            Ok(scale * self.sample_gamma_ge1(shape))
        }
    }

    fn sample_gamma_ge1(&mut self, shape: f64) -> f64 {
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_open01();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Generates a $\operatorname{Beta}(\alpha, \beta)$ variate in $(0, 1)$.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let x = self.next_gamma(alpha, 1.0)?;
        let y = self.next_gamma(beta, 1.0)?;
        let sum = x + y;
        if sum <= 0.0 {
            Ok(0.5)
        } else {
            Ok(x / sum)
        }
    }

    /// Generates a $\operatorname{Dirichlet}(\alpha_1, \dots, \alpha_K)$ probability vector.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(CoxphError::EmptyData);
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            draws.fill(uniform);
        } else {
            for v in &mut draws {
                *v /= total;
            }
        }
        Ok(draws)
    }

    /// Generates a $\chi^2_{\text{df}}$ variate.
    pub fn next_chi2(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(CoxphError::InvalidParameter {
                name: "df".to_string(),
                reason: "chi-square df must be finite and > 0".to_string(),
            });
        }
        self.next_gamma(0.5 * df, 2.0)
    }

    /// Generates a Student's $t_{\text{df}}$ variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        let z = self.next_standard_normal();
        let w = self.next_chi2(df)?;
        Ok(z / (w / df).sqrt())
    }

    /// Generates a $\operatorname{Bernoulli}(p)$ draw.
    pub fn next_bernoulli(&mut self, p: f64) -> Result<bool> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(CoxphError::InvalidParameter {
                name: "p".to_string(),
                reason: "Bernoulli probability must lie in [0, 1]".to_string(),
            });
        }
        Ok(self.next_f64() < p)
    }

    /// Generates a uniform integer in `0..upper` (unbiased Lemire/rejection sampling).
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let bound = upper as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound) as usize;
            }
        }
    }

    /// Draws `sample_size` indices in `0..population_size` uniformly with replacement (bootstrap).
    pub fn sample_indices_with_replacement(
        &mut self,
        population_size: usize,
        sample_size: usize,
    ) -> Result<Vec<usize>> {
        if population_size == 0 {
            return Err(CoxphError::EmptyData);
        }
        let mut out = Vec::with_capacity(sample_size);
        for _ in 0..sample_size {
            out.push(self.next_usize(population_size));
        }
        Ok(out)
    }

    /// Shuffles `slice` uniformly in place using Fisher-Yates.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}
