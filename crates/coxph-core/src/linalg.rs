//! Dense numerical linear algebra in pure base Rust (`f64`).
//!
//! Includes row-major matrix storage, Cholesky factorization and solve,
//! partial- and complete-pivoted LU/Gaussian elimination, Householder QR,
//! cyclic Jacobi symmetric eigensolver, symmetric matrix inversion,
//! quadratic forms, compensated dot products, and covariate standardization.

use crate::error::{CoxphError, Result};
use crate::stats::NeumaierSum;

/// Row-major dense matrix of `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a matrix initialized to all zeros.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates a $p \times p$ identity matrix.
    #[must_use]
    pub fn identity(p: usize) -> Self {
        let mut m = Self::zeros(p, p);
        for i in 0..p {
            m.data[i * p + i] = 1.0;
        }
        m
    }

    /// Constructs a matrix from a flat row-major vector, verifying dimensions and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| CoxphError::InvalidParameter {
                name: "matrix_dims".to_string(),
                reason: "rows * cols overflowed usize".to_string(),
            })?;
        if data.len() != expected {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::from_row_major".to_string(),
                expected,
                actual: data.len(),
            });
        }
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(CoxphError::NonFiniteValue {
                    field: "matrix".to_string(),
                    index: idx,
                });
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// Builds a $p \times p$ symmetric matrix from packed upper-triangular row-major entries
    /// `(0,0), (0,1), ..., (0,p-1), (1,1), ..., (p-1,p-1)`.
    pub fn from_symmetric_upper(p: usize, upper: &[f64]) -> Result<Self> {
        let expected = p * (p + 1) / 2;
        if upper.len() != expected {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::from_symmetric_upper".to_string(),
                expected,
                actual: upper.len(),
            });
        }
        let mut m = Self::zeros(p, p);
        let mut idx = 0;
        for i in 0..p {
            for j in i..p {
                let v = upper[idx];
                if !v.is_finite() {
                    return Err(CoxphError::NonFiniteValue {
                        field: "symmetric_upper".to_string(),
                        index: idx,
                    });
                }
                m.data[i * p + j] = v;
                m.data[j * p + i] = v;
                idx += 1;
            }
        }
        Ok(m)
    }

    /// Number of rows.
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.cols
    }

    /// Immutable slice of underlying row-major storage.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable slice of underlying row-major storage.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns slice of row `r`, or `None` if out of bounds.
    #[must_use]
    pub fn row(&self, r: usize) -> Option<&[f64]> {
        if r >= self.rows {
            return None;
        }
        let start = r * self.cols;
        self.data.get(start..start + self.cols)
    }

    /// Returns entry `(r, c)`, or `None` if out of bounds.
    #[must_use]
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Option<f64> {
        if r < self.rows && c < self.cols {
            self.data.get(r * self.cols + c).copied()
        } else {
            None
        }
    }

    /// Sets entry `(r, c)` if in bounds; returns an error otherwise.
    pub fn set(&mut self, r: usize, c: usize, val: f64) -> Result<()> {
        if r >= self.rows || c >= self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: format!("Matrix::set({r}, {c})"),
                expected: self.rows * self.cols,
                actual: r * self.cols + c,
            });
        }
        self.data[r * self.cols + c] = val;
        Ok(())
    }

    /// Returns the transpose $A^\top$.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    /// Symmetrizes a square matrix in place via $A \leftarrow \frac{1}{2}(A + A^\top)$.
    pub fn symmetrize(&mut self) -> Result<()> {
        if self.rows != self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::symmetrize (expected square)".to_string(),
                expected: self.rows,
                actual: self.cols,
            });
        }
        let n = self.rows;
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                self.data[i * n + j] = avg;
                self.data[j * n + i] = avg;
            }
        }
        Ok(())
    }

    /// Computes matrix-vector product $y = A x$ into a preallocated output slice `out`.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::matvec_into (x)".to_string(),
                expected: self.cols,
                actual: x.len(),
            });
        }
        if out.len() != self.rows {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::matvec_into (out)".to_string(),
                expected: self.rows,
                actual: out.len(),
            });
        }
        if self.cols <= 64 {
            for (r, y_r) in out.iter_mut().enumerate() {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                *y_r = dot_unrolled4(row, x);
            }
        } else {
            for (r, y_r) in out.iter_mut().enumerate() {
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                let mut acc = NeumaierSum::new();
                for (&a, &xv) in row.iter().zip(x.iter()) {
                    acc.add(a * xv);
                }
                *y_r = acc.total();
            }
        }
        Ok(())
    }

    /// Computes matrix-vector product $y = A x$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::matvec".to_string(),
                expected: self.cols,
                actual: x.len(),
            });
        }
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes matrix-matrix product $C = A B$ using L1-cache blocking for larger dimensions.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::matmul".to_string(),
                expected: self.cols,
                actual: rhs.rows,
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        if m >= 32 || k_dim >= 32 || n >= 32 {
            const TILE: usize = 32;
            let mut ii = 0;
            while ii < m {
                let i_end = (ii + TILE).min(m);
                let mut kk = 0;
                while kk < k_dim {
                    let k_end = (kk + TILE).min(k_dim);
                    let mut jj = 0;
                    while jj < n {
                        let j_end = (jj + TILE).min(n);
                        for i in ii..i_end {
                            let c_slice = &mut out.data[i * n + jj..i * n + j_end];
                            for k in kk..k_end {
                                let a_ik = self.data[i * k_dim + k];
                                if a_ik == 0.0 {
                                    continue;
                                }
                                let b_slice = &rhs.data[k * n + jj..k * n + j_end];
                                axpy_unrolled4(c_slice, a_ik, b_slice);
                            }
                        }
                        jj = j_end;
                    }
                    kk = k_end;
                }
                ii = i_end;
            }
        } else {
            for i in 0..m {
                let a_row = &self.data[i * k_dim..(i + 1) * k_dim];
                let c_row = &mut out.data[i * n..(i + 1) * n];
                for (k, &a_ik) in a_row.iter().enumerate() {
                    if a_ik == 0.0 {
                        continue;
                    }
                    let b_row = &rhs.data[k * n..(k + 1) * n];
                    axpy_unrolled4(c_row, a_ik, b_row);
                }
            }
        }
        Ok(out)
    }

    /// Computes the diagonal elements of a square matrix.
    pub fn diag(&self) -> Result<Vec<f64>> {
        if self.rows != self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::diag (expected square)".to_string(),
                expected: self.rows,
                actual: self.cols,
            });
        }
        Ok((0..self.rows)
            .map(|i| self.data[i * self.cols + i])
            .collect())
    }

    /// Computes the trace $\operatorname{tr}(A)$ of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        if self.rows != self.cols {
            return Err(CoxphError::DimensionMismatch {
                context: "Matrix::trace (expected square)".to_string(),
                expected: self.rows,
                actual: self.cols,
            });
        }
        let mut acc = NeumaierSum::new();
        for i in 0..self.rows {
            acc.add(self.data[i * self.cols + i]);
        }
        Ok(acc.total())
    }

    /// Computes the Frobenius norm $\|A\|_F$.
    #[must_use]
    pub fn frobenius_norm(&self) -> f64 {
        let mut acc = NeumaierSum::new();
        for &v in &self.data {
            acc.add(v * v);
        }
        acc.total().sqrt()
    }
}

/// Computes a 4x-unrolled inner product $\sum_i a_i b_i$ using four independent accumulators
/// for LLVM SIMD auto-vectorization on Apple Silicon NEON and x86_64 AVX2.
#[inline]
#[must_use]
pub fn dot_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a_chunks, a_rem) = a[..n].as_chunks::<4>();
    let (b_chunks, b_rem) = b[..n].as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut tail = 0.0;
    for (&av, &bv) in a_rem.iter().zip(b_rem.iter()) {
        tail += av * bv;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Computes a 4x-unrolled scaled vector update `dst[i] += scale * src[i]` for SIMD auto-vectorization.
#[inline]
pub fn axpy_unrolled4(dst: &mut [f64], scale: f64, src: &[f64]) {
    let n = dst.len().min(src.len());
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] += scale * sc[0];
        dc[1] += scale * sc[1];
        dc[2] += scale * sc[2];
        dc[3] += scale * sc[3];
    }
    for (dv, &sv) in d_rem.iter_mut().zip(s_rem.iter()) {
        *dv += scale * sv;
    }
}

/// Performs a symmetric upper-triangular rank-1 update `dst_upper += weight * x * x^T`
/// into packed row-major upper-triangular storage of length `p * (p + 1) / 2`.
#[inline]
pub fn add_outer_upper_unrolled4(dst_upper: &mut [f64], weight: f64, x: &[f64]) {
    let p = x.len();
    let mut t_idx = 0usize;
    for j in 0..p {
        let len = p - j;
        axpy_unrolled4(&mut dst_upper[t_idx..t_idx + len], weight * x[j], &x[j..p]);
        t_idx += len;
    }
}

/// 4-row register-tiled symmetric rank-k update accumulating
/// `s0 += sum_i w_i`, `s1 += sum_i w_i x_i`, and `s2_upper += sum_i w_i x_i x_i^T`
/// over contiguous row-major `x_rows` (`weights.len() * p`) with zero heap allocations.
///
/// Reduces writes to `s2_upper` by 4x and breaks loop-carried dependency chains
/// across consecutive rows for high IPC and SIMD auto-vectorization.
#[inline]
pub fn accum_batch_s0_s1_s2_upper(
    x_rows: &[f64],
    weights: &[f64],
    p: usize,
    s0_out: &mut f64,
    s1_out: &mut [f64],
    s2_upper_out: &mut [f64],
) {
    let nrows = weights.len();
    if nrows == 0 || p == 0 {
        return;
    }
    let mut acc0 = *s0_out;
    let mut i = 0usize;
    let full4 = nrows & !3;

    while i < full4 {
        let w0 = weights[i];
        let w1 = weights[i + 1];
        let w2 = weights[i + 2];
        let w3 = weights[i + 3];
        acc0 += (w0 + w1) + (w2 + w3);

        let r0 = &x_rows[i * p..(i + 1) * p];
        let r1 = &x_rows[(i + 1) * p..(i + 2) * p];
        let r2 = &x_rows[(i + 2) * p..(i + 3) * p];
        let r3 = &x_rows[(i + 3) * p..(i + 4) * p];

        let mut t_idx = 0usize;
        for j in 0..p {
            let rx0 = w0 * r0[j];
            let rx1 = w1 * r1[j];
            let rx2 = w2 * r2[j];
            let rx3 = w3 * r3[j];
            s1_out[j] += (rx0 + rx1) + (rx2 + rx3);
            let len = p - j;
            let dst = &mut s2_upper_out[t_idx..t_idx + len];
            let k0 = &r0[j..p];
            let k1 = &r1[j..p];
            let k2 = &r2[j..p];
            let k3 = &r3[j..p];
            let (d_ch, d_rem) = dst.as_chunks_mut::<4>();
            let (c0, rem0) = k0.as_chunks::<4>();
            let (c1, rem1) = k1.as_chunks::<4>();
            let (c2, rem2) = k2.as_chunks::<4>();
            let (c3, rem3) = k3.as_chunks::<4>();
            for ((((dc, a0), a1), a2), a3) in d_ch
                .iter_mut()
                .zip(c0.iter())
                .zip(c1.iter())
                .zip(c2.iter())
                .zip(c3.iter())
            {
                dc[0] += (rx0 * a0[0] + rx1 * a1[0]) + (rx2 * a2[0] + rx3 * a3[0]);
                dc[1] += (rx0 * a0[1] + rx1 * a1[1]) + (rx2 * a2[1] + rx3 * a3[1]);
                dc[2] += (rx0 * a0[2] + rx1 * a1[2]) + (rx2 * a2[2] + rx3 * a3[2]);
                dc[3] += (rx0 * a0[3] + rx1 * a1[3]) + (rx2 * a2[3] + rx3 * a3[3]);
            }
            for ((((dv, &a0), &a1), &a2), &a3) in d_rem
                .iter_mut()
                .zip(rem0.iter())
                .zip(rem1.iter())
                .zip(rem2.iter())
                .zip(rem3.iter())
            {
                *dv += (rx0 * a0 + rx1 * a1) + (rx2 * a2 + rx3 * a3);
            }
            t_idx += len;
        }
        i += 4;
    }

    while i < nrows {
        let w = weights[i];
        let row = &x_rows[i * p..(i + 1) * p];
        acc0 += w;
        axpy_unrolled4(s1_out, w, row);
        add_outer_upper_unrolled4(s2_upper_out, w, row);
        i += 1;
    }
    *s0_out = acc0;
}

/// 4-row register-tiled symmetric rank-k update accumulating
/// `s1 += sum_i w_i x_i` and `s2_upper += sum_i w_i x_i x_i^T`
/// (omitting `s0`) over contiguous row-major `x_rows` (`weights.len() * p`).
#[inline]
pub fn accum_batch_s1_s2_upper(
    x_rows: &[f64],
    weights: &[f64],
    p: usize,
    s1_out: &mut [f64],
    s2_upper_out: &mut [f64],
) {
    let mut dummy_s0 = 0.0;
    accum_batch_s0_s1_s2_upper(x_rows, weights, p, &mut dummy_s0, s1_out, s2_upper_out);
}

/// 4-row register-tiled symmetric rank-k update accumulating ONLY
/// `s2_upper += sum_i w_i x_i x_i^T` over contiguous row-major `x_rows` (`weights.len() * p`).
///
/// Optimized for pure Gram / PSD outer-product accumulations (zero `s0`/`s1` traffic).
#[inline]
pub fn accum_batch_s2_upper(x_rows: &[f64], weights: &[f64], p: usize, s2_upper_out: &mut [f64]) {
    let nrows = weights.len();
    if nrows == 0 || p == 0 {
        return;
    }
    let mut i = 0usize;
    let full4 = nrows & !3;

    while i < full4 {
        let w0 = weights[i];
        let w1 = weights[i + 1];
        let w2 = weights[i + 2];
        let w3 = weights[i + 3];

        let r0 = &x_rows[i * p..(i + 1) * p];
        let r1 = &x_rows[(i + 1) * p..(i + 2) * p];
        let r2 = &x_rows[(i + 2) * p..(i + 3) * p];
        let r3 = &x_rows[(i + 3) * p..(i + 4) * p];

        let mut t_idx = 0usize;
        for j in 0..p {
            let rx0 = w0 * r0[j];
            let rx1 = w1 * r1[j];
            let rx2 = w2 * r2[j];
            let rx3 = w3 * r3[j];
            let len = p - j;
            let dst = &mut s2_upper_out[t_idx..t_idx + len];
            let k0 = &r0[j..p];
            let k1 = &r1[j..p];
            let k2 = &r2[j..p];
            let k3 = &r3[j..p];
            let (d_ch, d_rem) = dst.as_chunks_mut::<4>();
            let (c0, rem0) = k0.as_chunks::<4>();
            let (c1, rem1) = k1.as_chunks::<4>();
            let (c2, rem2) = k2.as_chunks::<4>();
            let (c3, rem3) = k3.as_chunks::<4>();
            for ((((dc, a0), a1), a2), a3) in d_ch
                .iter_mut()
                .zip(c0.iter())
                .zip(c1.iter())
                .zip(c2.iter())
                .zip(c3.iter())
            {
                dc[0] += (rx0 * a0[0] + rx1 * a1[0]) + (rx2 * a2[0] + rx3 * a3[0]);
                dc[1] += (rx0 * a0[1] + rx1 * a1[1]) + (rx2 * a2[1] + rx3 * a3[1]);
                dc[2] += (rx0 * a0[2] + rx1 * a1[2]) + (rx2 * a2[2] + rx3 * a3[2]);
                dc[3] += (rx0 * a0[3] + rx1 * a1[3]) + (rx2 * a2[3] + rx3 * a3[3]);
            }
            for ((((dv, &a0), &a1), &a2), &a3) in d_rem
                .iter_mut()
                .zip(rem0.iter())
                .zip(rem1.iter())
                .zip(rem2.iter())
                .zip(rem3.iter())
            {
                *dv += (rx0 * a0 + rx1 * a1) + (rx2 * a2 + rx3 * a3);
            }
            t_idx += len;
        }
        i += 4;
    }

    while i < nrows {
        add_outer_upper_unrolled4(s2_upper_out, weights[i], &x_rows[i * p..(i + 1) * p]);
        i += 1;
    }
}

/// Cache-friendly 4-row-unrolled symmetric Gram accumulation `s2_upper += sum_i w_i x_i x_i^T`
/// using an internal rectangular tile for `p <= 32` aligned to 4-column SIMD lanes
/// (eliminating scalar tail loops on every odd `j` row of the upper triangle).
///
/// Falls back directly to [`accum_batch_s2_upper`] for `p > 32` or `p % 4 != 0`.
#[inline]
pub fn accum_batch_s1_s2_upper_tiled(
    x_rows: &[f64],
    weights: &[f64],
    p: usize,
    s1_out: &mut [f64],
    s2_upper_out: &mut [f64],
) {
    let nrows = weights.len();
    if nrows == 0 || p == 0 {
        return;
    }
    if p > 32 || nrows < 4 {
        accum_batch_s1_s2_upper(x_rows, weights, p, s1_out, s2_upper_out);
        return;
    }

    // Pad stride up to multiple of 4 so every column row aligns cleanly to 4-wide SIMD lanes
    // with ZERO scalar remainder loop iterations. Use a compact 2 KiB stack tile when `p <= 16`.
    let p_pad = (p + 3) & !3;
    let mut rect_small = [0.0_f64; 16 * 16];
    let mut rect_large = if p > 16 {
        vec![0.0_f64; p * p_pad]
    } else {
        Vec::new()
    };
    let rect_slice = if p <= 16 {
        &mut rect_small[..p * p_pad]
    } else {
        rect_large.as_mut_slice()
    };

    let mut i = 0usize;
    let full4 = nrows & !3;
    while i < full4 {
        let w0 = weights[i];
        let w1 = weights[i + 1];
        let w2 = weights[i + 2];
        let w3 = weights[i + 3];

        let r0 = &x_rows[i * p..(i + 1) * p];
        let r1 = &x_rows[(i + 1) * p..(i + 2) * p];
        let r2 = &x_rows[(i + 2) * p..(i + 3) * p];
        let r3 = &x_rows[(i + 3) * p..(i + 4) * p];

        for j in 0..p {
            let rx0 = w0 * r0[j];
            let rx1 = w1 * r1[j];
            let rx2 = w2 * r2[j];
            let rx3 = w3 * r3[j];
            s1_out[j] += (rx0 + rx1) + (rx2 + rx3);

            // Start at the 4-element-aligned tile containing column j.
            let k_start = j & !3;
            let dst = &mut rect_slice[j * p_pad + k_start..j * p_pad + p];
            let k0 = &r0[k_start..p];
            let k1 = &r1[k_start..p];
            let k2 = &r2[k_start..p];
            let k3 = &r3[k_start..p];
            let (d_ch, d_rem) = dst.as_chunks_mut::<4>();
            let (c0, rem0) = k0.as_chunks::<4>();
            let (c1, rem1) = k1.as_chunks::<4>();
            let (c2, rem2) = k2.as_chunks::<4>();
            let (c3, rem3) = k3.as_chunks::<4>();
            for ((((dc, a0), a1), a2), a3) in d_ch
                .iter_mut()
                .zip(c0.iter())
                .zip(c1.iter())
                .zip(c2.iter())
                .zip(c3.iter())
            {
                dc[0] += (rx0 * a0[0] + rx1 * a1[0]) + (rx2 * a2[0] + rx3 * a3[0]);
                dc[1] += (rx0 * a0[1] + rx1 * a1[1]) + (rx2 * a2[1] + rx3 * a3[1]);
                dc[2] += (rx0 * a0[2] + rx1 * a1[2]) + (rx2 * a2[2] + rx3 * a3[2]);
                dc[3] += (rx0 * a0[3] + rx1 * a1[3]) + (rx2 * a2[3] + rx3 * a3[3]);
            }
            for ((((dv, &a0), &a1), &a2), &a3) in d_rem
                .iter_mut()
                .zip(rem0.iter())
                .zip(rem1.iter())
                .zip(rem2.iter())
                .zip(rem3.iter())
            {
                *dv += (rx0 * a0 + rx1 * a1) + (rx2 * a2 + rx3 * a3);
            }
        }
        i += 4;
    }

    // Flush the aligned rectangular upper triangle into packed `s2_upper_out` once per batch.
    let mut t_idx = 0usize;
    for j in 0..p {
        let len = p - j;
        let src = &rect_slice[j * p_pad + j..j * p_pad + p];
        let dst = &mut s2_upper_out[t_idx..t_idx + len];
        for (dv, &sv) in dst.iter_mut().zip(src.iter()) {
            *dv += sv;
        }
        t_idx += len;
    }

    while i < nrows {
        let w = weights[i];
        let row = &x_rows[i * p..(i + 1) * p];
        axpy_unrolled4(s1_out, w, row);
        add_outer_upper_unrolled4(s2_upper_out, w, row);
        i += 1;
    }
}

/// 4-row register-tiled update accumulating `s0 += sum_i w_i` and `s1 += sum_i w_i x_i`.
#[inline]
pub fn accum_batch_s0_s1(
    x_rows: &[f64],
    weights: &[f64],
    p: usize,
    s0_out: &mut f64,
    s1_out: &mut [f64],
) {
    let nrows = weights.len();
    if nrows == 0 || p == 0 {
        return;
    }
    let mut acc0 = *s0_out;
    let mut i = 0usize;
    let full4 = nrows & !3;
    while i < full4 {
        let w0 = weights[i];
        let w1 = weights[i + 1];
        let w2 = weights[i + 2];
        let w3 = weights[i + 3];
        acc0 += (w0 + w1) + (w2 + w3);
        let r0 = &x_rows[i * p..(i + 1) * p];
        let r1 = &x_rows[(i + 1) * p..(i + 2) * p];
        let r2 = &x_rows[(i + 2) * p..(i + 3) * p];
        let r3 = &x_rows[(i + 3) * p..(i + 4) * p];
        let (s_ch, s_rem) = s1_out[..p].as_chunks_mut::<4>();
        let (c0, rem0) = r0.as_chunks::<4>();
        let (c1, rem1) = r1.as_chunks::<4>();
        let (c2, rem2) = r2.as_chunks::<4>();
        let (c3, rem3) = r3.as_chunks::<4>();
        for ((((sc, a0), a1), a2), a3) in s_ch
            .iter_mut()
            .zip(c0.iter())
            .zip(c1.iter())
            .zip(c2.iter())
            .zip(c3.iter())
        {
            sc[0] += (w0 * a0[0] + w1 * a1[0]) + (w2 * a2[0] + w3 * a3[0]);
            sc[1] += (w0 * a0[1] + w1 * a1[1]) + (w2 * a2[1] + w3 * a3[1]);
            sc[2] += (w0 * a0[2] + w1 * a1[2]) + (w2 * a2[2] + w3 * a3[2]);
            sc[3] += (w0 * a0[3] + w1 * a1[3]) + (w2 * a2[3] + w3 * a3[3]);
        }
        for ((((sv, &a0), &a1), &a2), &a3) in s_rem
            .iter_mut()
            .zip(rem0.iter())
            .zip(rem1.iter())
            .zip(rem2.iter())
            .zip(rem3.iter())
        {
            *sv += (w0 * a0 + w1 * a1) + (w2 * a2 + w3 * a3);
        }
        i += 4;
    }
    while i < nrows {
        let w = weights[i];
        acc0 += w;
        axpy_unrolled4(s1_out, w, &x_rows[i * p..(i + 1) * p]);
        i += 1;
    }
    *s0_out = acc0;
}

/// Computes `(means, scales)` strictly in parallel without allocating a full standardized matrix,
/// enabling callers to fuse `(x - mean) * inv_scale` directly into cache-sorted buffers.
pub(crate) fn column_stats_strict_parallel(
    x: &Matrix,
    names: &[String],
    n_threads: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    if n == 0 {
        return Err(CoxphError::EmptyData);
    }
    let (means, vars) = column_means_and_variances(x, n_threads);
    let mut scales = Vec::with_capacity(x.ncols());
    for (j, &var) in vars.iter().enumerate() {
        if !var.is_finite() || var <= 0.0 {
            let col_name = names.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
            return Err(CoxphError::SingularMatrix {
                context: format!("constant covariate column '{col_name}'"),
                min_pivot: var,
            });
        }
        scales.push(var.sqrt());
    }
    Ok((means, scales))
}

/// Resolves an optional thread count (`0` = `std::thread::available_parallelism`, clamped to >= 1).
#[inline]
#[must_use]
pub fn resolve_thread_count(n_threads: usize) -> usize {
    if n_threads > 0 {
        n_threads
    } else {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    }
}

/// Computes the compensated inner product $\sum_i a_i b_i$.
pub fn dot_compensated(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(CoxphError::DimensionMismatch {
            context: "dot_compensated".to_string(),
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut acc = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc.add(x * y);
    }
    Ok(acc.total())
}

/// Column standardization metadata computed via two-pass compensated mean and variance.
#[derive(Debug, Clone)]
pub struct StandardizedMatrix {
    /// Standardized matrix $\tilde{X}_{ij} = (X_{ij} - \mu_j) / \sigma_j$.
    pub matrix: Matrix,
    /// Per-column means $\mu_j$.
    pub means: Vec<f64>,
    /// Per-column standard deviations $\sigma_j$ (1.0 for zero-variance columns).
    pub scales: Vec<f64>,
}

fn column_means_chunk_into(data: &[f64], nrows: usize, p: usize, out: &mut [f64]) {
    let mut mean_accs = vec![NeumaierSum::new(); p];
    let mut batch_sum = vec![0.0; p];
    let mut row_idx = 0;
    while row_idx < nrows {
        let end = (row_idx + 128).min(nrows);
        batch_sum.fill(0.0);
        for i in row_idx..end {
            let row = &data[i * p..(i + 1) * p];
            axpy_unrolled4(&mut batch_sum, 1.0, row);
        }
        for j in 0..p {
            mean_accs[j].add(batch_sum[j]);
        }
        row_idx = end;
    }
    for (slot, acc) in out.iter_mut().zip(mean_accs) {
        *slot = acc.total();
    }
}

fn column_ssq_chunk_into(data: &[f64], nrows: usize, p: usize, means: &[f64], out: &mut [f64]) {
    let mut var_accs = vec![NeumaierSum::new(); p];
    let mut batch_sq = vec![0.0; p];
    let mut row_idx = 0;
    while row_idx < nrows {
        let end = (row_idx + 128).min(nrows);
        batch_sq.fill(0.0);
        for i in row_idx..end {
            let row = &data[i * p..(i + 1) * p];
            let (r_chunks, r_rem) = row.as_chunks::<4>();
            let (m_chunks, m_rem) = means.as_chunks::<4>();
            let (b_chunks, b_rem) = batch_sq.as_chunks_mut::<4>();
            for ((rc, mc), bc) in r_chunks
                .iter()
                .zip(m_chunks.iter())
                .zip(b_chunks.iter_mut())
            {
                let d0 = rc[0] - mc[0];
                let d1 = rc[1] - mc[1];
                let d2 = rc[2] - mc[2];
                let d3 = rc[3] - mc[3];
                bc[0] += d0 * d0;
                bc[1] += d1 * d1;
                bc[2] += d2 * d2;
                bc[3] += d3 * d3;
            }
            for ((&rv, &mv), bv) in r_rem.iter().zip(m_rem.iter()).zip(b_rem.iter_mut()) {
                let d = rv - mv;
                *bv += d * d;
            }
        }
        for j in 0..p {
            var_accs[j].add(batch_sq[j]);
        }
        row_idx = end;
    }
    for (slot, acc) in out.iter_mut().zip(var_accs) {
        *slot = acc.total();
    }
}

fn column_means_and_variances(x: &Matrix, n_threads: usize) -> (Vec<f64>, Vec<f64>) {
    let n = x.nrows();
    let p = x.ncols();
    let inv_n = 1.0 / (n as f64);
    let workers = resolve_thread_count(n_threads);

    if workers <= 1 || n < 16_384 || p == 0 {
        let mut sums = vec![0.0; p];
        column_means_chunk_into(&x.data, n, p, &mut sums);
        let means: Vec<f64> = sums.into_iter().map(|s| s * inv_n).collect();
        let mut ssqs = vec![0.0; p];
        column_ssq_chunk_into(&x.data, n, p, &means, &mut ssqs);
        let vars: Vec<f64> = ssqs.into_iter().map(|s| s * inv_n).collect();
        return (means, vars);
    }

    let chunk_rows = n.div_ceil(workers);
    let chunk_elems = chunk_rows * p;
    let n_chunks = x.data.len().div_ceil(chunk_elems);
    let mut partial_buf = vec![0.0; n_chunks * p];

    std::thread::scope(|scope| {
        for (chunk, out_chunk) in x.data.chunks(chunk_elems).zip(partial_buf.chunks_mut(p)) {
            let nrows = chunk.len() / p;
            scope.spawn(move || column_means_chunk_into(chunk, nrows, p, out_chunk));
        }
    });

    let mut mean_accs = vec![NeumaierSum::new(); p];
    for part in partial_buf.chunks_exact(p) {
        for j in 0..p {
            mean_accs[j].add(part[j]);
        }
    }
    let means: Vec<f64> = mean_accs.into_iter().map(|a| a.total() * inv_n).collect();

    let means_ref = &means;
    std::thread::scope(|scope| {
        for (chunk, out_chunk) in x.data.chunks(chunk_elems).zip(partial_buf.chunks_mut(p)) {
            let nrows = chunk.len() / p;
            scope.spawn(move || column_ssq_chunk_into(chunk, nrows, p, means_ref, out_chunk));
        }
    });

    let mut var_accs = vec![NeumaierSum::new(); p];
    for part in partial_buf.chunks_exact(p) {
        for j in 0..p {
            var_accs[j].add(part[j]);
        }
    }
    let vars: Vec<f64> = var_accs.into_iter().map(|a| a.total() * inv_n).collect();
    (means, vars)
}

fn fill_standardized_chunk(
    src_slice: &[f64],
    dst_slice: &mut [f64],
    nrows: usize,
    p: usize,
    means: &[f64],
    inv_scales: &[f64],
) {
    for i in 0..nrows {
        let src = &src_slice[i * p..(i + 1) * p];
        let dst = &mut dst_slice[i * p..(i + 1) * p];
        let (s_chunks, s_rem) = src.as_chunks::<4>();
        let (m_chunks, m_rem) = means.as_chunks::<4>();
        let (is_chunks, is_rem) = inv_scales.as_chunks::<4>();
        let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();
        for (((sc, mc), ic), dc) in s_chunks
            .iter()
            .zip(m_chunks.iter())
            .zip(is_chunks.iter())
            .zip(d_chunks.iter_mut())
        {
            dc[0] = (sc[0] - mc[0]) * ic[0];
            dc[1] = (sc[1] - mc[1]) * ic[1];
            dc[2] = (sc[2] - mc[2]) * ic[2];
            dc[3] = (sc[3] - mc[3]) * ic[3];
        }
        for (((&sv, &mv), &iv), dv) in s_rem
            .iter()
            .zip(m_rem.iter())
            .zip(is_rem.iter())
            .zip(d_rem.iter_mut())
        {
            *dv = (sv - mv) * iv;
        }
    }
}

fn fill_standardized_data(
    x_data: &[f64],
    n: usize,
    p: usize,
    means: &[f64],
    scales: &[f64],
    n_threads: usize,
) -> Vec<f64> {
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();
    let mut out = vec![0.0; n * p];
    let workers = resolve_thread_count(n_threads);
    if workers <= 1 || n < 16_384 || p == 0 {
        fill_standardized_chunk(x_data, &mut out, n, p, means, &inv_scales);
        return out;
    }

    let chunk_rows = n.div_ceil(workers);
    let chunk_elems = chunk_rows * p;
    let inv_ref = &inv_scales;
    std::thread::scope(|scope| {
        for (src_c, dst_c) in x_data.chunks(chunk_elems).zip(out.chunks_mut(chunk_elems)) {
            let nrows = src_c.len() / p;
            scope.spawn(move || {
                fill_standardized_chunk(src_c, dst_c, nrows, p, means, inv_ref);
            });
        }
    });
    out
}

/// Standardizes each column of `x` to zero mean and unit population standard deviation.
pub fn standardize_columns(x: &Matrix) -> Result<StandardizedMatrix> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return Err(CoxphError::EmptyData);
    }
    let (means, vars) = column_means_and_variances(x, 1);
    let scales: Vec<f64> = vars
        .iter()
        .map(|&v| {
            let sd = v.max(0.0).sqrt();
            if sd > 0.0 {
                sd
            } else {
                1.0
            }
        })
        .collect();
    let out = fill_standardized_data(&x.data, n, p, &means, &scales, 1);
    Ok(StandardizedMatrix {
        matrix: Matrix {
            rows: n,
            cols: p,
            data: out,
        },
        means,
        scales,
    })
}

/// Standardizes columns of `x`, rejecting any constant (zero-variance) column as rank-deficient.
pub fn standardize_columns_strict(x: &Matrix, names: &[String]) -> Result<StandardizedMatrix> {
    standardize_columns_strict_parallel(x, names, 1)
}

/// Standardizes columns of `x` in parallel using `n_threads` (`0` = auto), rejecting constant columns.
pub fn standardize_columns_strict_parallel(
    x: &Matrix,
    names: &[String],
    n_threads: usize,
) -> Result<StandardizedMatrix> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return Err(CoxphError::EmptyData);
    }
    let (means, vars) = column_means_and_variances(x, n_threads);
    let mut scales = Vec::with_capacity(p);
    for (j, &var) in vars.iter().enumerate() {
        if !var.is_finite() || var <= 0.0 {
            let col_name = names.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
            return Err(CoxphError::SingularMatrix {
                context: format!("constant covariate column '{col_name}'"),
                min_pivot: var,
            });
        }
        scales.push(var.sqrt());
    }
    let out = fill_standardized_data(&x.data, n, p, &means, &scales, n_threads);
    Ok(StandardizedMatrix {
        matrix: Matrix {
            rows: n,
            cols: p,
            data: out,
        },
        means,
        scales,
    })
}

/// Computes the Cholesky lower-triangular factor $L$ such that $A = L L^\top$.
///
/// Returns [`CoxphError::SingularMatrix`] if any pivot falls below `tol`.
pub fn cholesky_decompose(a: &Matrix, tol: f64) -> Result<Matrix> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be finite and >= 0".to_string(),
        });
    }
    if a.rows != a.cols {
        return Err(CoxphError::DimensionMismatch {
            context: "cholesky_decompose (expected square)".to_string(),
            expected: a.rows,
            actual: a.cols,
        });
    }
    let n = a.rows;
    let mut l = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a.data[i * n + j];
            for k in 0..j {
                sum -= l.data[i * n + k] * l.data[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 || sum <= tol {
                    return Err(CoxphError::SingularMatrix {
                        context: "cholesky_decompose".to_string(),
                        min_pivot: sum,
                    });
                }
                l.data[i * n + j] = sum.sqrt();
            } else {
                l.data[i * n + j] = sum / l.data[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solves $L L^\top x = b$ given a lower-triangular Cholesky factor `l`.
pub fn cholesky_solve_with_factor(l: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.rows;
    if l.cols != n || b.len() != n {
        return Err(CoxphError::DimensionMismatch {
            context: "cholesky_solve_with_factor".to_string(),
            expected: n,
            actual: b.len(),
        });
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l.data[i * n + k] * y[k];
        }
        y[i] = sum / l.data[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l.data[k * n + i] * x[k];
        }
        x[i] = sum / l.data[i * n + i];
    }
    Ok(x)
}

/// Partial-pivoted LU factorization $P A = L U$.
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    /// Combined unit-lower `L` and upper `U` factors in row-major order.
    pub lu: Matrix,
    /// Row permutation vector `piv`.
    pub piv: Vec<usize>,
    /// Sign of the row permutation (`+1.0` or `-1.0`).
    pub sign: f64,
}

/// Computes the partial-pivoted LU decomposition of a square matrix `a`.
pub fn lu_decompose(a: &Matrix, tol: f64) -> Result<LuDecomposition> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be finite and >= 0".to_string(),
        });
    }
    if a.rows != a.cols {
        return Err(CoxphError::DimensionMismatch {
            context: "lu_decompose (expected square)".to_string(),
            expected: a.rows,
            actual: a.cols,
        });
    }
    let n = a.rows;
    let mut lu = a.clone();
    let mut piv: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_abs = lu.data[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu.data[i * n + k].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = i;
            }
        }
        if !max_abs.is_finite() || max_abs <= tol {
            return Err(CoxphError::SingularMatrix {
                context: "lu_decompose".to_string(),
                min_pivot: max_abs,
            });
        }
        if pivot_row != k {
            for j in 0..n {
                lu.data.swap(k * n + j, pivot_row * n + j);
            }
            piv.swap(k, pivot_row);
            sign = -sign;
        }
        let pivot = lu.data[k * n + k];
        for i in (k + 1)..n {
            let factor = lu.data[i * n + k] / pivot;
            lu.data[i * n + k] = factor;
            for j in (k + 1)..n {
                lu.data[i * n + j] -= factor * lu.data[k * n + j];
            }
        }
    }
    Ok(LuDecomposition { lu, piv, sign })
}

impl LuDecomposition {
    /// Solves $A x = b$ using the precomputed LU factors.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.rows;
        if b.len() != n {
            return Err(CoxphError::DimensionMismatch {
                context: "LuDecomposition::solve".to_string(),
                expected: n,
                actual: b.len(),
            });
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[self.piv[i]];
            for k in 0..i {
                sum -= self.lu.data[i * n + k] * y[k];
            }
            y[i] = sum;
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= self.lu.data[i * n + k] * x[k];
            }
            x[i] = sum / self.lu.data[i * n + i];
        }
        Ok(x)
    }

    /// Computes $\det(A)$ from the LU factors.
    #[must_use]
    pub fn determinant(&self) -> f64 {
        let n = self.lu.rows;
        let mut det = self.sign;
        for i in 0..n {
            det *= self.lu.data[i * n + i];
        }
        det
    }
}

/// Solves $A x = b$ via Gaussian elimination with partial pivoting.
pub fn solve_linear_pivoted(a: &Matrix, b: &[f64], tol: f64) -> Result<Vec<f64>> {
    let lu = lu_decompose(a, tol)?;
    lu.solve(b)
}

/// Solves $A x = b$ via Gaussian elimination with complete (row + column) pivoting.
pub fn solve_linear_complete_pivoted(a: &Matrix, b: &[f64], tol: f64) -> Result<Vec<f64>> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be finite and >= 0".to_string(),
        });
    }
    let n = a.rows;
    if a.cols != n || b.len() != n {
        return Err(CoxphError::DimensionMismatch {
            context: "solve_linear_complete_pivoted".to_string(),
            expected: n,
            actual: b.len(),
        });
    }
    let mut aug = a.data.clone();
    let mut rhs = b.to_vec();
    let mut col_perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut best_r = k;
        let mut best_c = k;
        let mut max_abs = 0.0_f64;
        for r in k..n {
            for c in k..n {
                let v = aug[r * n + c].abs();
                if v > max_abs {
                    max_abs = v;
                    best_r = r;
                    best_c = c;
                }
            }
        }
        if !max_abs.is_finite() || max_abs <= tol {
            return Err(CoxphError::SingularMatrix {
                context: "solve_linear_complete_pivoted".to_string(),
                min_pivot: max_abs,
            });
        }
        if best_r != k {
            for c in 0..n {
                aug.swap(k * n + c, best_r * n + c);
            }
            rhs.swap(k, best_r);
        }
        if best_c != k {
            for r in 0..n {
                aug.swap(r * n + k, r * n + best_c);
            }
            col_perm.swap(k, best_c);
        }
        let pivot = aug[k * n + k];
        for r in (k + 1)..n {
            let factor = aug[r * n + k] / pivot;
            aug[r * n + k] = 0.0;
            for c in (k + 1)..n {
                aug[r * n + c] -= factor * aug[k * n + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }

    let mut y = vec![0.0; n];
    for r in (0..n).rev() {
        let mut sum = rhs[r];
        for c in (r + 1)..n {
            sum -= aug[r * n + c] * y[c];
        }
        y[r] = sum / aug[r * n + r];
    }
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[col_perm[i]] = y[i];
    }
    Ok(x)
}

/// Solves a symmetric positive definite system $A x = b$, using Cholesky with complete-pivoted fallback.
pub fn solve_spd_or_pivoted(a: &Matrix, b: &[f64], tol: f64) -> Result<Vec<f64>> {
    match cholesky_decompose(a, tol) {
        Ok(l) => cholesky_solve_with_factor(&l, b),
        Err(_) => solve_linear_complete_pivoted(a, b, tol),
    }
}

/// Solves $A x = b$ for a symmetric information matrix, applying minimal Levenberg-Marquardt
/// diagonal damping $(A + \lambda I) x = b$ only if $A$ is nearly singular.
///
/// Returns `(solution, damping_used)` where `damping_used == 0.0` for undamped solves.
pub fn solve_spd_damped(a: &Matrix, b: &[f64], tol: f64) -> Result<(Vec<f64>, f64)> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be finite and >= 0".to_string(),
        });
    }
    if let Ok(sol) = solve_spd_or_pivoted(a, b, tol) {
        if sol.iter().all(|v| v.is_finite()) && dot_unrolled4(b, &sol) >= 0.0 {
            return Ok((sol, 0.0));
        }
    }
    let n = a.rows;
    if a.cols != n || b.len() != n {
        return Err(CoxphError::DimensionMismatch {
            context: "solve_spd_damped".to_string(),
            expected: n,
            actual: b.len(),
        });
    }
    let scale = (a.trace()?.abs() / (n.max(1) as f64)).max(1.0);
    let mut lambda = 1e-8 * scale;
    for _ in 0..8 {
        let mut reg = a.clone();
        for i in 0..n {
            reg.data[i * n + i] += lambda;
        }
        if let Ok(l) = cholesky_decompose(&reg, tol) {
            if let Ok(sol) = cholesky_solve_with_factor(&l, b) {
                if sol.iter().all(|v| v.is_finite()) {
                    return Ok((sol, lambda));
                }
            }
        }
        lambda *= 10.0;
    }
    Err(CoxphError::SingularMatrix {
        context: "solve_spd_damped".to_string(),
        min_pivot: 0.0,
    })
}

/// Inverts a symmetric matrix $A$, preferring Cholesky and falling back to complete-pivoted elimination.
pub fn invert_symmetric(a: &Matrix, tol: f64) -> Result<Matrix> {
    if a.rows != a.cols {
        return Err(CoxphError::DimensionMismatch {
            context: "invert_symmetric (expected square)".to_string(),
            expected: a.rows,
            actual: a.cols,
        });
    }
    let n = a.rows;
    if n == 0 {
        return Ok(Matrix::zeros(0, 0));
    }
    let mut inv = Matrix::zeros(n, n);
    let chol = cholesky_decompose(a, tol);
    let mut e = vec![0.0; n];
    for col in 0..n {
        e[col] = 1.0;
        let x = match &chol {
            Ok(l) => cholesky_solve_with_factor(l, &e)?,
            Err(_) => solve_linear_complete_pivoted(a, &e, tol)?,
        };
        for row in 0..n {
            inv.data[row * n + col] = x[row];
        }
        e[col] = 0.0;
    }
    inv.symmetrize()?;
    Ok(inv)
}

/// Householder QR decomposition $A = Q R$ for $m \times n$ ($m \ge n$) matrices.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Orthogonal $m \times m$ matrix $Q$.
    pub q: Matrix,
    /// Upper-triangular $m \times n$ matrix $R$.
    pub r: Matrix,
}

/// Computes the Householder QR factorization of an $m \times n$ matrix ($m \ge n$).
pub fn qr_decompose(a: &Matrix) -> Result<QrDecomposition> {
    let m = a.rows;
    let n = a.cols;
    if m < n {
        return Err(CoxphError::DimensionMismatch {
            context: "qr_decompose (requires nrows >= ncols)".to_string(),
            expected: n,
            actual: m,
        });
    }
    let mut r = a.clone();
    let mut q = Matrix::identity(m);
    let mut v = vec![0.0; m];

    for k in 0..n {
        let mut norm_sq = 0.0;
        for i in k..m {
            let val = r.data[i * n + k];
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = r.data[k * n + k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm;
        v[k] = x0 - alpha;
        for i in (k + 1)..m {
            v[i] = r.data[i * n + k];
        }
        let mut v_norm_sq = 0.0;
        for val in &v[k..m] {
            v_norm_sq += val * val;
        }
        if v_norm_sq <= 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H = I - beta v v^T to R[:, k..n] from the left
        for j in k..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += v[i] * r.data[i * n + j];
            }
            let scale = beta * dot;
            for i in k..m {
                r.data[i * n + j] -= scale * v[i];
            }
        }
        r.data[k * n + k] = alpha;
        for i in (k + 1)..m {
            r.data[i * n + k] = 0.0;
        }

        // Accumulate Q <- Q H
        for i in 0..m {
            let mut dot = 0.0;
            for j in k..m {
                dot += q.data[i * m + j] * v[j];
            }
            let scale = beta * dot;
            for j in k..m {
                q.data[i * m + j] -= scale * v[j];
            }
        }
    }
    Ok(QrDecomposition { q, r })
}

/// Solves the least-squares problem $\min_x \|A x - b\|_2$ via Householder QR.
pub fn qr_solve_least_squares(a: &Matrix, b: &[f64], tol: f64) -> Result<Vec<f64>> {
    if !tol.is_finite() || tol < 0.0 {
        return Err(CoxphError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be finite and >= 0".to_string(),
        });
    }
    let m = a.rows;
    let n = a.cols;
    if b.len() != m {
        return Err(CoxphError::DimensionMismatch {
            context: "qr_solve_least_squares".to_string(),
            expected: m,
            actual: b.len(),
        });
    }
    let qr = qr_decompose(a)?;
    let qt_b = qr.q.transpose().matvec(b)?;
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let diag = qr.r.data[i * n + i];
        if !diag.is_finite() || diag.abs() <= tol {
            return Err(CoxphError::SingularMatrix {
                context: "qr_solve_least_squares".to_string(),
                min_pivot: diag.abs(),
            });
        }
        let mut sum = qt_b[i];
        for j in (i + 1)..n {
            sum -= qr.r.data[i * n + j] * x[j];
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Eigen-decomposition $A = V \operatorname{diag}(\lambda) V^\top$ of a real symmetric matrix.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Matrix whose columns are the corresponding orthonormal eigenvectors.
    pub eigenvectors: Matrix,
}

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix via cyclic Jacobi rotations.
pub fn symmetric_eigen(a: &Matrix, max_sweeps: usize, tol: f64) -> Result<SymmetricEigen> {
    if a.rows != a.cols {
        return Err(CoxphError::DimensionMismatch {
            context: "symmetric_eigen (expected square)".to_string(),
            expected: a.rows,
            actual: a.cols,
        });
    }
    let n = a.rows;
    if n == 0 {
        return Ok(SymmetricEigen {
            eigenvalues: Vec::new(),
            eigenvectors: Matrix::zeros(0, 0),
        });
    }
    let mut mat = a.clone();
    mat.symmetrize()?;
    let mut v = Matrix::identity(n);
    let scale = mat.frobenius_norm().max(1.0);

    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat.data[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol * scale {
                    continue;
                }
                let app = mat.data[p * n + p];
                let aqq = mat.data[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                mat.data[p * n + p] = app - t * apq;
                mat.data[q * n + q] = aqq + t * apq;
                mat.data[p * n + q] = 0.0;
                mat.data[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = mat.data[r * n + p];
                    let arq = mat.data[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    mat.data[r * n + p] = new_rp;
                    mat.data[p * n + r] = new_rp;
                    mat.data[r * n + q] = new_rq;
                    mat.data[q * n + r] = new_rq;
                }
                for r in 0..n {
                    let vrp = v.data[r * n + p];
                    let vrq = v.data[r * n + q];
                    v.data[r * n + p] = c * vrp - s * vrq;
                    v.data[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol * scale {
            break;
        }
    }

    let raw_vals: Vec<f64> = (0..n).map(|i| mat.data[i * n + i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| raw_vals[j].total_cmp(&raw_vals[i]));

    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = Matrix::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(raw_vals[old_col]);
        for r in 0..n {
            eigenvectors.data[r * n + new_col] = v.data[r * n + old_col];
        }
    }
    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors,
    })
}

/// Computes the quadratic form $v^\top M v$ for a square matrix $M$ and vector $v$.
pub fn quadratic_form(v: &[f64], m: &Matrix) -> Result<f64> {
    let mv = m.matvec(v)?;
    dot_compensated(v, &mv)
}
