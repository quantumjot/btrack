//! Probability density and similarity functions.

use nalgebra::Vector3;
use statrs::function::erf::erf;

use crate::types::Prediction;

const ROOT_TWO: f64 = std::f64::consts::SQRT_2;
const ROOT_TWO_PI: f64 = 2.5066282746310002; // sqrt(2 * PI)

/// Multivariate Gaussian probability density function under independence (diagonal covariance).
pub fn multivariate_normal(pred: &Prediction, obj_pos: &Vector3<f64>) -> f64 {
    let mut prob_density = 1.0;
    for axis in 0..3 {
        let var = pred.covar[(axis, axis)];
        let std_dev = var.sqrt();
        let diff = obj_pos[axis] - pred.mu[axis];
        let p = (1.0 / (ROOT_TWO_PI * std_dev)) * (-0.5 * (diff * diff) / var).exp();
        prob_density *= p;
    }
    prob_density
}

/// Integrates the 3D Gaussian over an observation window `[-accuracy, +accuracy]` using erf.
///
/// Matches C++ `ProbabilityDensityFunctions::multivariate_erf`.
pub fn multivariate_erf(pred: &Prediction, obj_pos: &Vector3<f64>, accuracy: f64) -> f64 {
    let mut phi = 1.0;

    for axis in 0..3 {
        let var = pred.covar[(axis, axis)].max(1e-12);
        let std_x = var.sqrt();
        let d_x = obj_pos[axis] - pred.mu[axis];

        let phi_x = erf((d_x + accuracy) / (std_x * ROOT_TWO))
            - erf((d_x - accuracy) / (std_x * ROOT_TWO));

        phi *= 0.5 * phi_x;
    }

    if phi.is_nan() {
        0.0
    } else {
        phi
    }
}

/// Precomputed inverse denominator for fast erf calculation across many objects:
/// `inv_denom[axis] = 1.0 / (std_x * ROOT_TWO)`.
#[inline]
pub fn precompute_erf_inv_denom(pred: &Prediction) -> [f64; 3] {
    let mut inv = [0.0; 3];
    for axis in 0..3 {
        let var = pred.covar[(axis, axis)].max(1e-12);
        let std_x = var.sqrt();
        inv[axis] = 1.0 / (std_x * ROOT_TWO);
    }
    inv
}

/// Fast multivariate erf calculation using precomputed means and inverse denominators.
///
/// When `is_2d` is true, integrates over `(x, y)` only so flat 2D datasets are not
/// scaled down by an arbitrary z-axis variance.
#[inline]
pub fn multivariate_erf_fast(
    mu: &[f64; 3],
    inv_denom: &[f64; 3],
    obj_pos: &[f64; 3],
    accuracy: f64,
    is_2d: bool,
) -> f64 {
    let n_dims = if is_2d { 2 } else { 3 };
    let mut phi = 1.0;

    for axis in 0..n_dims {
        let d_x = obj_pos[axis] - mu[axis];
        let phi_x = erf((d_x + accuracy) * inv_denom[axis])
            - erf((d_x - accuracy) * inv_denom[axis]);
        phi *= 0.5 * phi_x;
    }

    if phi.is_nan() {
        0.0
    } else {
        phi
    }
}

/// Precomputed full-covariance eigenbasis parameters for exact continuous multivariate
/// Gaussian likelihood evaluation in the principal-axis frame of innovation covariance `S = Q Λ Q^T`.
///
/// Evaluates `(2 * accuracy)^D * N(z; mu, S)`, avoiding both catastrophic floating-point
/// cancellation in `erf(x + a) - erf(x - a)` at large Mahalanobis distances and artificial
/// peak saturation for high-confidence (small-variance) tracks, while replacing `2 * D`
/// `erf()` evaluations with a single `exp()`.
#[derive(Debug, Clone, Copy)]
pub struct GaussianLikelihoodParams {
    pub mu: [f64; 3],
    /// Orthonormal eigenvector rows `Q^T` (2x2 used in 2D, 3x3 in 3D).
    pub rot_t: [[f64; 3]; 3],
    /// Inverse eigenvalues `1.0 / lambda_i` along each principal axis.
    pub inv_var: [f64; 3],
    /// Precomputed normalization factor `(2 * accuracy)^D / ((2 * pi)^(D/2) * sqrt(det(S)))`.
    pub peak_factor: f64,
    pub is_2d: bool,
}

/// Precomputes the symmetric eigendecomposition `S = Q Λ Q^T` once per active track for
/// full-covariance continuous Gaussian likelihood evaluation.
#[inline]
pub fn precompute_gaussian_params(
    pred: &Prediction,
    accuracy: f64,
    is_2d: bool,
) -> GaussianLikelihoodParams {
    let mu = [pred.mu[0], pred.mu[1], pred.mu[2]];
    let mut rot_t = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut inv_var = [0.0; 3];
    let acc = accuracy.max(1e-12);
    let peak_factor;

    if is_2d {
        let s00 = pred.covar[(0, 0)].max(1e-12);
        let s11 = pred.covar[(1, 1)].max(1e-12);
        let s01 = 0.5 * (pred.covar[(0, 1)] + pred.covar[(1, 0)]);

        if s01.abs() <= 1e-12 {
            // Fast path: already diagonal
            inv_var[0] = 1.0 / s00;
            inv_var[1] = 1.0 / s11;
            peak_factor = erf(acc / (s00.sqrt() * ROOT_TWO)) * erf(acc / (s11.sqrt() * ROOT_TWO));
        } else {
            // Closed-form 2x2 symmetric eigendecomposition
            let tr = s00 + s11;
            let diff = s00 - s11;
            let disc = (diff * diff + 4.0 * s01 * s01).sqrt();
            let lam0 = (0.5 * (tr + disc)).max(1e-12);
            let lam1 = (0.5 * (tr - disc)).max(1e-12);

            let theta = 0.5 * (2.0 * s01).atan2(diff);
            let (sin_t, cos_t) = theta.sin_cos();
            // Q = [[cos, -sin], [sin, cos]] => Q^T = [[cos, sin], [-sin, cos]]
            rot_t[0][0] = cos_t;
            rot_t[0][1] = sin_t;
            rot_t[1][0] = -sin_t;
            rot_t[1][1] = cos_t;

            inv_var[0] = 1.0 / lam0;
            inv_var[1] = 1.0 / lam1;
            peak_factor = erf(acc / (lam0.sqrt() * ROOT_TWO)) * erf(acc / (lam1.sqrt() * ROOT_TWO));
        }
    } else {
        let s00 = pred.covar[(0, 0)].max(1e-12);
        let s11 = pred.covar[(1, 1)].max(1e-12);
        let s22 = pred.covar[(2, 2)].max(1e-12);
        let s01 = 0.5 * (pred.covar[(0, 1)] + pred.covar[(1, 0)]);
        let s02 = 0.5 * (pred.covar[(0, 2)] + pred.covar[(2, 0)]);
        let s12 = 0.5 * (pred.covar[(1, 2)] + pred.covar[(2, 1)]);

        if s01.abs() <= 1e-12 && s02.abs() <= 1e-12 && s12.abs() <= 1e-12 {
            inv_var[0] = 1.0 / s00;
            inv_var[1] = 1.0 / s11;
            inv_var[2] = 1.0 / s22;
            peak_factor = erf(acc / (s00.sqrt() * ROOT_TWO))
                * erf(acc / (s11.sqrt() * ROOT_TWO))
                * erf(acc / (s22.sqrt() * ROOT_TWO));
        } else {
            let s = nalgebra::Matrix3::new(s00, s01, s02, s01, s11, s12, s02, s12, s22);
            let eig = s.symmetric_eigen();
            let mut pf = 1.0;
            for i in 0..3 {
                let lam = eig.eigenvalues[i].max(1e-12);
                inv_var[i] = 1.0 / lam;
                pf *= erf(acc / (lam.sqrt() * ROOT_TWO));
                // Column i of Q is row i of Q^T
                rot_t[i][0] = eig.eigenvectors[(0, i)];
                rot_t[i][1] = eig.eigenvectors[(1, i)];
                rot_t[i][2] = eig.eigenvectors[(2, i)];
            }
            peak_factor = pf;
        }
    }

    GaussianLikelihoodParams {
        mu,
        rot_t,
        inv_var,
        peak_factor,
        is_2d,
    }
}

/// Evaluates the full-covariance continuous Gaussian likelihood scaled by reference box volume
/// `(2 * accuracy)^D * N(z; mu, S)` using the precomputed eigenbasis of `S_t`.
#[inline]
pub fn multivariate_gaussian_likelihood(
    params: &GaussianLikelihoodParams,
    obj_pos: &[f64; 3],
) -> f64 {
    let dx = obj_pos[0] - params.mu[0];
    let dy = obj_pos[1] - params.mu[1];

    let d2 = if params.is_2d {
        let u0 = params.rot_t[0][0] * dx + params.rot_t[0][1] * dy;
        let u1 = params.rot_t[1][0] * dx + params.rot_t[1][1] * dy;
        u0 * u0 * params.inv_var[0] + u1 * u1 * params.inv_var[1]
    } else {
        let dz = obj_pos[2] - params.mu[2];
        let u0 = params.rot_t[0][0] * dx + params.rot_t[0][1] * dy + params.rot_t[0][2] * dz;
        let u1 = params.rot_t[1][0] * dx + params.rot_t[1][1] * dy + params.rot_t[1][2] * dz;
        let u2 = params.rot_t[2][0] * dx + params.rot_t[2][1] * dy + params.rot_t[2][2] * dz;
        u0 * u0 * params.inv_var[0] + u1 * u1 * params.inv_var[1] + u2 * u2 * params.inv_var[2]
    };

    let val = params.peak_factor * (-0.5 * d2).exp();
    if val.is_finite() { val } else { 0.0 }
}

/// Computes the Euclidean L2 norm of a feature slice.
#[inline]
pub fn feature_norm(f: &[f64]) -> f64 {
    f.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Computes a heavy-tailed Gaussian Bayesian likelihood ratio (Bayes factor) for
/// standardized scalar features:
/// `exp(kappa * (1.0 - 2.0 * mse / (1.0 + mse)))`.
///
/// * Matching features (`mse < 1.0`) yield a Bayes factor `> 1.0` (evidence *for* linking),
///   avoiding the systematic bias toward `lost` of unnormalized densities `<= 1.0`.
/// * Neutral crossover at `mse == 1.0` yields `1.0`.
/// * Mismatched features (`mse > 1.0`) yield `< 1.0` (evidence *against* linking), with
///   saturation in `(-kappa, +kappa]` so single-frame outliers cannot overpower motion.
/// * Missing or mismatched-length features return `1.0` (neutral evidence).
#[inline]
pub fn gaussian_feature_bayes_factor(f1: &[f64], f2: &[f64], kappa: f64) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() || kappa <= 0.0 {
        return 1.0;
    }

    let sq_sum: f64 = f1
        .iter()
        .zip(f2.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    let mse = sq_sum / (f1.len() as f64);
    // Heavy-tailed saturation maps mse in [0, inf) smoothly to [0, 2) with exact fixed points
    // at 0 -> 0 and 1 -> 1, preventing single-frame segmentation outliers from overpowering
    // the Kalman motion likelihood.
    let bounded_mse = (2.0 * mse) / (1.0 + mse);
    (kappa * (1.0 - bounded_mse)).exp()
}

/// Computes an isotropic Gaussian feature likelihood ratio:
/// `exp(-kappa * mean_squared_diff(f1, f2))`.
///
/// * When features are identical, returns `1.0`.
/// * When features are missing or mismatched in length, returns `1.0` (neutral evidence).
/// * Dimension-invariant and free of the origin singularity of cosine/vMF similarity on
///   zero-centered (e.g. z-scored) scalar features.
#[inline]
pub fn gaussian_feature_likelihood_ratio(f1: &[f64], f2: &[f64], kappa: f64) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() || kappa <= 0.0 {
        return 1.0;
    }

    let sq_sum: f64 = f1
        .iter()
        .zip(f2.iter())
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    let mse = sq_sum / (f1.len() as f64);
    (-kappa * mse).exp()
}

/// Computes the directional von Mises-Fisher (vMF) feature likelihood ratio with precomputed L2 norms:
/// `exp(-kappa * (1.0 - cos_sim))`.
///
/// * When features are identical (`cos_sim == 1.0`), returns `1.0`.
/// * When features are missing or zero-norm, returns `1.0` (uninformative neutral evidence).
/// * When features diverge, decays exponentially at rate `kappa`.
#[inline]
pub fn vmf_likelihood_ratio_fast(
    f1: &[f64],
    norm1: f64,
    f2: &[f64],
    norm2: f64,
    kappa: f64,
) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() {
        return 1.0;
    }

    let mag = norm1 * norm2;
    if mag <= 1e-12 {
        return 1.0;
    }

    let dot: f64 = f1.iter().zip(f2.iter()).map(|(&a, &b)| a * b).sum();
    let cos_sim = (dot / mag).clamp(-1.0, 1.0);
    (-kappa * (1.0 - cos_sim)).exp()
}

/// Computes the directional von Mises-Fisher (vMF) feature likelihood ratio:
/// `exp(-kappa * (1.0 - cos_sim))`.
pub fn vmf_likelihood_ratio(f1: &[f64], f2: &[f64], kappa: f64) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() {
        return 1.0;
    }

    let mut dot = 0.0;
    let mut norm1 = 0.0;
    let mut norm2 = 0.0;

    for (&a, &b) in f1.iter().zip(f2.iter()) {
        dot += a * b;
        norm1 += a * a;
        norm2 += b * b;
    }

    let mag = norm1.sqrt() * norm2.sqrt();
    if mag <= 1e-12 {
        return 1.0;
    }

    let cos_sim = (dot / mag).clamp(-1.0, 1.0);
    (-kappa * (1.0 - cos_sim)).exp()
}

/// Cosine similarity with precomputed L2 norms, rescaled to `[0.0, 1.0]`.
#[inline]
pub fn cosine_similarity_fast(f1: &[f64], norm1: f64, f2: &[f64], norm2: f64) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() {
        return 0.5;
    }

    let mag = norm1 * norm2;
    if mag <= 1e-12 {
        return 0.5;
    }

    let dot: f64 = f1.iter().zip(f2.iter()).map(|(&a, &b)| a * b).sum();
    let cos_sim = (dot / mag).clamp(-1.0, 1.0);
    0.5 * (cos_sim + 1.0)
}

/// Cosine similarity between two feature slices, rescaled to `[0.0, 1.0]`.
pub fn cosine_similarity(f1: &[f64], f2: &[f64]) -> f64 {
    if f1.is_empty() || f2.is_empty() || f1.len() != f2.len() {
        return 0.5; // neutral similarity
    }

    let mut dot = 0.0;
    let mut norm1 = 0.0;
    let mut norm2 = 0.0;

    for (&a, &b) in f1.iter().zip(f2.iter()) {
        dot += a * b;
        norm1 += a * a;
        norm2 += b * b;
    }

    let mag = norm1.sqrt() * norm2.sqrt();
    if mag <= 1e-12 {
        return 0.5;
    }

    let cos_sim = dot / mag;
    let clamped = cos_sim.clamp(-1.0, 1.0);

    // Rescale from [-1, 1] to [0, 1]
    (clamped + 1.0) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn test_multivariate_erf_centered() {
        let mut covar = DMatrix::zeros(6, 6);
        covar[(0, 0)] = 4.0;
        covar[(1, 1)] = 4.0;
        covar[(2, 2)] = 4.0;

        let mu = DVector::from_vec(vec![10.0, 10.0, 10.0, 0.0, 0.0, 0.0]);
        let pred = Prediction::new(mu, covar);

        let pos = Vector3::new(10.0, 10.0, 10.0);
        let p = multivariate_erf(&pred, &pos, 2.0);

        assert!(p > 0.0 && p <= 1.0);
    }

    #[test]
    fn test_cosine_similarity() {
        let f1 = vec![1.0, 0.0, 0.0];
        let f2 = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&f1, &f2) - 1.0).abs() < 1e-6);

        let f3 = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&f1, &f3) - 0.0).abs() < 1e-6);

        let f4 = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&f1, &f4) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_gaussian_feature_likelihood_ratio() {
        let f1 = [1.0, 0.0];
        let f2 = [1.0, 0.0];
        let f3 = [0.0, 1.0];
        let kappa = 3.0;

        // Identical -> 1.0
        assert!((gaussian_feature_likelihood_ratio(&f1, &f2, kappa) - 1.0).abs() < 1e-12);
        // Orthogonal unit vectors: mse = (1 + 1)/2 = 1.0 -> exp(-kappa)
        assert!(
            (gaussian_feature_likelihood_ratio(&f1, &f3, kappa) - (-kappa).exp()).abs() < 1e-12
        );
        // Near-origin sign flip (no origin singularity!)
        let a = [0.05, -0.05];
        let b = [-0.05, 0.05];
        let near = gaussian_feature_likelihood_ratio(&a, &b, kappa);
        assert!(near > 0.95, "Expected >0.95 near origin, got {near}");
        // Empty -> 1.0
        assert_eq!(gaussian_feature_likelihood_ratio(&[], &f1, kappa), 1.0);

        // Bayes factor: identical -> exp(+kappa) > 1, mse=1 -> 1.0, mse=2 -> exp(-kappa) < 1
        assert!((gaussian_feature_bayes_factor(&f1, &f2, kappa) - kappa.exp()).abs() < 1e-12);
        assert!((gaussian_feature_bayes_factor(&f1, &f3, kappa) - 1.0).abs() < 1e-12);
        assert!(gaussian_feature_bayes_factor(&[0.0, 0.0], &[2.0, 2.0], kappa) < 1.0);
        assert_eq!(gaussian_feature_bayes_factor(&[], &f1, kappa), 1.0);
    }

    #[test]
    fn test_vmf_likelihood_ratio() {
        let f1 = vec![1.0, 0.0, 0.0];
        let f2 = vec![1.0, 0.0, 0.0]; // identical
        let f3 = vec![0.0, 1.0, 0.0]; // orthogonal
        let f4 = vec![-1.0, 0.0, 0.0]; // opposite
        let kappa = 3.0;

        let ratio_match = vmf_likelihood_ratio(&f1, &f2, kappa);
        assert!((ratio_match - 1.0).abs() < 1e-12);

        let ratio_ortho = vmf_likelihood_ratio(&f1, &f3, kappa);
        assert!((ratio_ortho - (-kappa).exp()).abs() < 1e-12);

        let ratio_opp = vmf_likelihood_ratio(&f1, &f4, kappa);
        assert!((ratio_opp - (-2.0 * kappa).exp()).abs() < 1e-12);

        // Missing features -> neutral (1.0)
        assert_eq!(vmf_likelihood_ratio(&[], &f1, kappa), 1.0);
    }

    #[test]
    fn test_multivariate_erf_fast_2d_invariant_to_z_variance() {
        let mu = [10.0, 10.0, 0.0];
        let pos = [10.5, 10.0, 0.0];

        let mut cov_a = DMatrix::zeros(3, 3);
        cov_a[(0, 0)] = 4.0;
        cov_a[(1, 1)] = 4.0;
        cov_a[(2, 2)] = 1.0;

        let mut cov_b = cov_a.clone();
        cov_b[(2, 2)] = 100.0;

        let inv_a = precompute_erf_inv_denom(&Prediction::new(DVector::from_vec(mu.to_vec()), cov_a));
        let inv_b = precompute_erf_inv_denom(&Prediction::new(DVector::from_vec(mu.to_vec()), cov_b));

        let p_2d_a = multivariate_erf_fast(&mu, &inv_a, &pos, 2.0, true);
        let p_2d_b = multivariate_erf_fast(&mu, &inv_b, &pos, 2.0, true);
        assert!((p_2d_a - p_2d_b).abs() < 1e-12, "2D erf must be invariant to z variance");

        let p_3d_a = multivariate_erf_fast(&mu, &inv_a, &pos, 2.0, false);
        assert!(p_2d_a > p_3d_a, "2D erf should not be attenuated by flat z-axis factor");
    }

    #[test]
    fn test_full_covariance_gaussian_captures_off_diagonal_correlation() {
        let mu = DVector::from_vec(vec![0.0, 0.0, 0.0]);
        // Strongly positively correlated x-y covariance: variance 4, covariance +3.5
        let mut cov = DMatrix::zeros(3, 3);
        cov[(0, 0)] = 4.0;
        cov[(1, 1)] = 4.0;
        cov[(0, 1)] = 3.5;
        cov[(1, 0)] = 3.5;
        cov[(2, 2)] = 1.0;

        let pred = Prediction::new(mu, cov);
        let params = precompute_gaussian_params(&pred, 2.0, true);

        // Point along the correlated major axis (2, 2) vs orthogonal minor axis (2, -2)
        // Both have identical Euclidean distance from (0, 0), but (2, 2) has much smaller Mahalanobis distance
        let p_major = multivariate_gaussian_likelihood(&params, &[2.0, 2.0, 0.0]);
        let p_minor = multivariate_gaussian_likelihood(&params, &[2.0, -2.0, 0.0]);
        assert!(
            p_major > p_minor * 5.0,
            "Full-covariance Gaussian must strongly prefer major axis: major={p_major}, minor={p_minor}"
        );
    }

    #[test]
    fn test_continuous_gaussian_avoids_erf_tail_cancellation() {
        let mu = DVector::from_vec(vec![0.0, 0.0, 0.0]);
        let cov = DMatrix::identity(3, 3);
        let pred = Prediction::new(mu, cov);
        let params = precompute_gaussian_params(&pred, 1.0, true);

        // At 10 sigma, erf((10+1)/sqrt(2)) - erf((10-1)/sqrt(2)) cancels to 0.0 in f64,
        // whereas continuous Gaussian remains strictly positive and finite.
        let p_far = multivariate_gaussian_likelihood(&params, &[10.0, 0.0, 0.0]);
        assert!(p_far > 0.0 && p_far.is_finite(), "Expected strictly positive tail, got {p_far}");
    }
}
