//! Kalman filter motion model implementation.

use nalgebra::{DMatrix, DVector, SMatrix, SVector, Vector3};

use crate::types::{Prediction, TrackObject};

/// Internal storage for Kalman filter matrices, providing a stack-allocated fast path
/// for the standard 6-state / 3-measurement model, a 2-mode CV+RW IMM fast path,
/// and a dynamic fallback for arbitrary dimensions.
#[derive(Debug, Clone)]
enum KalmanStorage {
    Fixed6x3 {
        a: SMatrix<f64, 6, 6>,
        h: SMatrix<f64, 3, 6>,
        p: SMatrix<f64, 6, 6>,
        q: SMatrix<f64, 6, 6>,
        r: SMatrix<f64, 3, 3>,
        x_hat: SVector<f64, 6>,
    },
    ImmFixed6x3 {
        a_cv: SMatrix<f64, 6, 6>,
        a_rw: SMatrix<f64, 6, 6>,
        h: SMatrix<f64, 3, 6>,
        q_cv: SMatrix<f64, 6, 6>,
        q_rw: SMatrix<f64, 6, 6>,
        r: SMatrix<f64, 3, 3>,
        x_cv: SVector<f64, 6>,
        p_cv: SMatrix<f64, 6, 6>,
        x_rw: SVector<f64, 6>,
        p_rw: SMatrix<f64, 6, 6>,
        mu_cv: f64,
        mu_rw: f64,
        p_switch: f64,
        /// Moment-matched combined state `(x_hat, P)` for `predict()` and RTS smoothing.
        x_hat: SVector<f64, 6>,
        p: SMatrix<f64, 6, 6>,
    },
    Dynamic {
        a: DMatrix<f64>,
        h: DMatrix<f64>,
        p: DMatrix<f64>,
        q: DMatrix<f64>,
        r: DMatrix<f64>,
        identity: DMatrix<f64>,
        x_hat: DVector<f64>,
    },
}

/// Implements a discrete linear Kalman filter for object motion prediction and state tracking.
#[derive(Debug, Clone)]
pub struct MotionModel {
    storage: KalmanStorage,

    /// Number of state variables and measurements
    pub states: usize,
    pub measurements: usize,

    /// 3D motion displacement vector
    pub motion_vector: Vector3<f64>,

    /// Filter initialization flag
    pub initialised: bool,
    pub dt: f64,
    pub accuracy: f64,
    pub max_lost: usize,
    pub prob_not_assign: f64,
}

impl MotionModel {
    pub fn new(
        a: DMatrix<f64>,
        h: DMatrix<f64>,
        p: DMatrix<f64>,
        r: DMatrix<f64>,
        q: DMatrix<f64>,
    ) -> Self {
        let states = a.nrows();
        let measurements = h.nrows();
        assert_eq!(a.ncols(), states);
        assert_eq!(h.ncols(), states);
        assert_eq!(p.nrows(), states);
        assert_eq!(p.ncols(), states);
        assert_eq!(q.nrows(), states);
        assert_eq!(q.ncols(), states);
        assert_eq!(r.nrows(), measurements);
        assert_eq!(r.ncols(), measurements);

        let storage = if states == 6 && measurements == 3 {
            KalmanStorage::Fixed6x3 {
                a: SMatrix::<f64, 6, 6>::from_iterator(a.iter().copied()),
                h: SMatrix::<f64, 3, 6>::from_iterator(h.iter().copied()),
                p: SMatrix::<f64, 6, 6>::from_iterator(p.iter().copied()),
                q: SMatrix::<f64, 6, 6>::from_iterator(q.iter().copied()),
                r: SMatrix::<f64, 3, 3>::from_iterator(r.iter().copied()),
                x_hat: SVector::<f64, 6>::zeros(),
            }
        } else {
            let identity = DMatrix::identity(states, states);
            let x_hat = DVector::zeros(states);
            KalmanStorage::Dynamic {
                a,
                h,
                p,
                q,
                r,
                identity,
                x_hat,
            }
        };

        Self {
            storage,
            states,
            measurements,
            motion_vector: Vector3::zeros(),
            initialised: true,
            dt: 1.0,
            accuracy: 2.0,
            max_lost: 5,
            prob_not_assign: 0.01,
        }
    }

    /// Converts a `Fixed6x3` constant-velocity motion model into a 2-mode
    /// Interacting Multiple Model (IMM) filter switching between Constant-Velocity (CV)
    /// and Random-Walk / Brownian Diffusion (RW) with symmetric switching probability `p_switch`.
    pub fn enable_imm(&mut self, p_switch: f64) {
        let p_sw = p_switch.clamp(0.01, 0.49);
        if let KalmanStorage::Fixed6x3 { a, h, p, q, r, x_hat } = self.storage.clone() {
            // Random-Walk transition: position persists, velocity resets to 0
            let mut a_rw = SMatrix::<f64, 6, 6>::zeros();
            a_rw[(0, 0)] = 1.0;
            a_rw[(1, 1)] = 1.0;
            a_rw[(2, 2)] = 1.0;

            // Random-Walk process noise: absorb 1-step velocity variance into position diffusion
            let mut q_rw = q;
            for d in 0..3 {
                q_rw[(d, d)] = q[(d, d)] + q[(d + 3, d + 3)];
                q_rw[(d, d + 3)] = 0.0;
                q_rw[(d + 3, d)] = 0.0;
            }

            self.storage = KalmanStorage::ImmFixed6x3 {
                a_cv: a,
                a_rw,
                h,
                q_cv: q,
                q_rw,
                r,
                x_cv: x_hat,
                p_cv: p,
                x_rw: x_hat,
                p_rw: p,
                mu_cv: 0.5,
                mu_rw: 0.5,
                p_switch: p_sw,
                x_hat,
                p,
            };
        }
    }

    /// Returns the current IMM mode probabilities `(mu_cv, mu_rw)` if IMM is active.
    pub fn imm_mode_probs(&self) -> Option<(f64, f64)> {
        match &self.storage {
            KalmanStorage::ImmFixed6x3 { mu_cv, mu_rw, .. } => Some((*mu_cv, *mu_rw)),
            _ => None,
        }
    }

    /// Computes IMM interaction/mixing step for 2 modes (CV=0, RW=1).
    #[inline]
    #[allow(clippy::type_complexity)]
    fn imm_mix(
        x_cv: &SVector<f64, 6>,
        p_cv: &SMatrix<f64, 6, 6>,
        x_rw: &SVector<f64, 6>,
        p_rw: &SMatrix<f64, 6, 6>,
        mu_cv: f64,
        mu_rw: f64,
        p_switch: f64,
    ) -> (f64, f64, SVector<f64, 6>, SMatrix<f64, 6, 6>, SVector<f64, 6>, SMatrix<f64, 6, 6>) {
        let stay = 1.0 - p_switch;
        let c_cv = (stay * mu_cv + p_switch * mu_rw).max(1e-12);
        let c_rw = (p_switch * mu_cv + stay * mu_rw).max(1e-12);

        let w00 = (stay * mu_cv) / c_cv;
        let w10 = (p_switch * mu_rw) / c_cv;
        let w01 = (p_switch * mu_cv) / c_rw;
        let w11 = (stay * mu_rw) / c_rw;

        let x0_cv = *x_cv * w00 + *x_rw * w10;
        let d00 = *x_cv - x0_cv;
        let d10 = *x_rw - x0_cv;
        let p0_cv = (*p_cv + d00 * d00.transpose()) * w00 + (*p_rw + d10 * d10.transpose()) * w10;

        let x0_rw = *x_cv * w01 + *x_rw * w11;
        let d01 = *x_cv - x0_rw;
        let d11 = *x_rw - x0_rw;
        let p0_rw = (*p_cv + d01 * d01.transpose()) * w01 + (*p_rw + d11 * d11.transpose()) * w11;

        (c_cv, c_rw, x0_cv, p0_cv, x0_rw, p0_rw)
    }

    /// Sets the initial state position from an observation.
    pub fn setup(&mut self, obj: &TrackObject) {
        match &mut self.storage {
            KalmanStorage::Fixed6x3 { x_hat, .. } => {
                x_hat[0] = obj.x;
                x_hat[1] = obj.y;
                x_hat[2] = obj.z;
            }
            KalmanStorage::ImmFixed6x3 {
                x_cv,
                x_rw,
                x_hat,
                mu_cv,
                mu_rw,
                ..
            } => {
                for v in [x_cv, x_rw, x_hat] {
                    v[0] = obj.x;
                    v[1] = obj.y;
                    v[2] = obj.z;
                }
                *mu_cv = 0.5;
                *mu_rw = 0.5;
            }
            KalmanStorage::Dynamic { x_hat, .. } => {
                if self.states >= 3 {
                    x_hat[0] = obj.x;
                    x_hat[1] = obj.y;
                    x_hat[2] = obj.z;
                } else {
                    if self.states > 0 {
                        x_hat[0] = obj.x;
                    }
                    if self.states > 1 {
                        x_hat[1] = obj.y;
                    }
                }
            }
        }
    }

    /// Returns the current filtered state estimate `(x_hat, P)`.
    pub fn predict(&self) -> Prediction {
        match &self.storage {
            KalmanStorage::Fixed6x3 { x_hat, p, .. }
            | KalmanStorage::ImmFixed6x3 { x_hat, p, .. } => Prediction::new(
                DVector::from_column_slice(x_hat.as_slice()),
                DMatrix::from_column_slice(6, 6, p.as_slice()),
            ),
            KalmanStorage::Dynamic { x_hat, p, .. } => Prediction::new(x_hat.clone(), p.clone()),
        }
    }

    /// Computes the true one-step-ahead measurement prediction and innovation covariance:
    /// * Prior state: `x_pred = A * x_hat`
    /// * Prior covariance: `P_pred = A * P * A^T + Q`
    /// * Predicted measurement: `z_pred = H * x_pred` (padded to 3D)
    /// * Innovation covariance: `S = H * P_pred * H^T + R` (3x3, padded with 1.0 on unused diagonal)
    pub fn predict_measurement(&self) -> Prediction {
        match &self.storage {
            KalmanStorage::Fixed6x3 {
                a,
                h,
                p,
                q,
                r,
                x_hat,
            } => {
                let x_pred = *a * *x_hat;
                let p_pred = *a * *p * a.transpose() + *q;
                let z_pred = *h * x_pred;
                let s = *h * p_pred * h.transpose() + *r;
                Prediction::new(
                    DVector::from_column_slice(z_pred.as_slice()),
                    DMatrix::from_column_slice(3, 3, s.as_slice()),
                )
            }
            KalmanStorage::ImmFixed6x3 {
                a_cv,
                a_rw,
                h,
                q_cv,
                q_rw,
                r,
                x_cv,
                p_cv,
                x_rw,
                p_rw,
                mu_cv,
                mu_rw,
                p_switch,
                ..
            } => {
                let (c_cv, c_rw, x0_cv, p0_cv, x0_rw, p0_rw) =
                    Self::imm_mix(x_cv, p_cv, x_rw, p_rw, *mu_cv, *mu_rw, *p_switch);
                let h_t = h.transpose();

                let xp_cv = *a_cv * x0_cv;
                let pp_cv = *a_cv * p0_cv * a_cv.transpose() + *q_cv;
                let z_cv = *h * xp_cv;
                let s_cv = *h * pp_cv * h_t + *r;

                let xp_rw = *a_rw * x0_rw;
                let pp_rw = *a_rw * p0_rw * a_rw.transpose() + *q_rw;
                let z_rw = *h * xp_rw;
                let s_rw = *h * pp_rw * h_t + *r;

                let z_mix = z_cv * c_cv + z_rw * c_rw;
                let dz_cv = z_cv - z_mix;
                let dz_rw = z_rw - z_mix;
                let s_mix = (s_cv + dz_cv * dz_cv.transpose()) * c_cv
                    + (s_rw + dz_rw * dz_rw.transpose()) * c_rw;

                Prediction::new(
                    DVector::from_column_slice(z_mix.as_slice()),
                    DMatrix::from_column_slice(3, 3, s_mix.as_slice()),
                )
            }
            KalmanStorage::Dynamic {
                a,
                h,
                p,
                q,
                r,
                x_hat,
                ..
            } => {
                let x_pred = a * x_hat;
                let p_pred = a * p * a.transpose() + q;
                let z_pred = h * &x_pred;
                let s = h * &p_pred * h.transpose() + r;

                let mut mu = DVector::zeros(3);
                for i in 0..self.measurements.min(3) {
                    mu[i] = z_pred[i];
                }
                let mut covar = DMatrix::identity(3, 3);
                let dims = self.measurements.min(3);
                for i in 0..dims {
                    for j in 0..dims {
                        covar[(i, j)] = s[(i, j)];
                    }
                }
                Prediction::new(mu, covar)
            }
        }
    }

    /// Advances the filter state and covariance by `n_steps` prediction-only steps
    /// (`x_hat <- A x_hat`, `P <- A P A^T + Q`) without a measurement update.
    /// Useful when bridging unobserved frame gaps during tracklet merging.
    pub fn propagate_time(&mut self, n_steps: usize) {
        if n_steps == 0 {
            return;
        }
        match &mut self.storage {
            KalmanStorage::Fixed6x3 { a, p, q, x_hat, .. } => {
                let a_t = a.transpose();
                for _ in 0..n_steps {
                    *x_hat = *a * *x_hat;
                    *p = *a * *p * a_t + *q;
                }
            }
            KalmanStorage::ImmFixed6x3 {
                a_cv,
                a_rw,
                q_cv,
                q_rw,
                x_cv,
                p_cv,
                x_rw,
                p_rw,
                mu_cv,
                mu_rw,
                p_switch,
                x_hat,
                p,
                ..
            } => {
                let a_cv_t = a_cv.transpose();
                let a_rw_t = a_rw.transpose();
                for _ in 0..n_steps {
                    let (c_cv, c_rw, x0_cv, p0_cv, x0_rw, p0_rw) =
                        Self::imm_mix(x_cv, p_cv, x_rw, p_rw, *mu_cv, *mu_rw, *p_switch);
                    *x_cv = *a_cv * x0_cv;
                    *p_cv = *a_cv * p0_cv * a_cv_t + *q_cv;
                    *x_rw = *a_rw * x0_rw;
                    *p_rw = *a_rw * p0_rw * a_rw_t + *q_rw;
                    *mu_cv = c_cv;
                    *mu_rw = c_rw;
                    *x_hat = *x_cv * *mu_cv + *x_rw * *mu_rw;
                    let d_cv = *x_cv - *x_hat;
                    let d_rw = *x_rw - *x_hat;
                    *p = (*p_cv + d_cv * d_cv.transpose()) * *mu_cv
                        + (*p_rw + d_rw * d_rw.transpose()) * *mu_rw;
                }
            }
            KalmanStorage::Dynamic { a, p, q, x_hat, .. } => {
                let a_t = a.transpose();
                for _ in 0..n_steps {
                    *x_hat = &*a * &*x_hat;
                    *p = &*a * &*p * &a_t + &*q;
                }
            }
        }
    }

    /// Read-only extrapolation of the predicted 3D measurement position `n_steps` frames ahead
    /// (`H * A^n_steps * x_hat`).
    pub fn predict_position_after(&self, n_steps: usize) -> Vector3<f64> {
        match &self.storage {
            KalmanStorage::Fixed6x3 { a, h, x_hat, .. } => {
                let mut x = *x_hat;
                for _ in 0..n_steps {
                    x = *a * x;
                }
                let z = *h * x;
                Vector3::new(z[0], z[1], z[2])
            }
            KalmanStorage::ImmFixed6x3 {
                a_cv,
                a_rw,
                h,
                x_cv,
                x_rw,
                mu_cv,
                mu_rw,
                ..
            } => {
                let mut xc = *x_cv;
                let mut xr = *x_rw;
                for _ in 0..n_steps {
                    xc = *a_cv * xc;
                    xr = *a_rw * xr;
                }
                let z = *h * (xc * *mu_cv + xr * *mu_rw);
                Vector3::new(z[0], z[1], z[2])
            }
            KalmanStorage::Dynamic { a, h, x_hat, .. } => {
                let mut x = x_hat.clone();
                for _ in 0..n_steps {
                    x = a * &x;
                }
                let z = h * &x;
                Vector3::new(
                    z.get(0).copied().unwrap_or(0.0),
                    z.get(1).copied().unwrap_or(0.0),
                    z.get(2).copied().unwrap_or(0.0),
                )
            }
        }
    }

    /// Runs a Rauch-Tung-Striebel (RTS) backward smoothing pass over a sequence of
    /// forward-filtered Kalman states `(x_{k|k}, P_{k|k})` with inter-frame gaps `dts[k] = t[k+1] - t[k]`.
    ///
    /// Produces minimum-variance posterior estimates `(x_{k|T}, P_{k|T})` incorporating both
    /// past and future observations (particularly improving dummy gap interpolation).
    pub fn rts_smooth(&self, filtered: &[Prediction], dts: &[usize]) -> Vec<Prediction> {
        let n = filtered.len();
        if n <= 1 || dts.len() + 1 != n {
            return filtered.to_vec();
        }

        let mut smoothed = filtered.to_vec();

        match &self.storage {
            KalmanStorage::Fixed6x3 { a, q, .. }
            | KalmanStorage::ImmFixed6x3 {
                a_cv: a, q_cv: q, ..
            } => {
                let a_t = a.transpose();
                for k in (0..(n - 1)).rev() {
                    let dt = dts[k].max(1);
                    let x_k = SVector::<f64, 6>::from_column_slice(filtered[k].mu.as_slice());
                    let p_k = SMatrix::<f64, 6, 6>::from_column_slice(filtered[k].covar.as_slice());

                    // Propagate dt steps: F = A^dt, x_pred = F x_k, P_pred = F P_k F^T + Q_dt
                    let mut f_mat = *a;
                    let mut p_pred = *a * p_k * a_t + *q;
                    for _ in 1..dt {
                        f_mat = *a * f_mat;
                        p_pred = *a * p_pred * a_t + *q;
                    }
                    let x_pred = f_mat * x_k;

                    let Some(p_pred_inv) = p_pred.try_inverse() else {
                        continue;
                    };

                    let gain = p_k * f_mat.transpose() * p_pred_inv;
                    let x_next_s = SVector::<f64, 6>::from_column_slice(smoothed[k + 1].mu.as_slice());
                    let p_next_s =
                        SMatrix::<f64, 6, 6>::from_column_slice(smoothed[k + 1].covar.as_slice());

                    let x_s = x_k + gain * (x_next_s - x_pred);
                    let p_s = p_k + gain * (p_next_s - p_pred) * gain.transpose();

                    smoothed[k] = Prediction::new(
                        DVector::from_column_slice(x_s.as_slice()),
                        DMatrix::from_column_slice(6, 6, p_s.as_slice()),
                    );
                }
            }
            KalmanStorage::Dynamic { a, q, .. } => {
                let a_t = a.transpose();
                for k in (0..(n - 1)).rev() {
                    let dt = dts[k].max(1);
                    let x_k = &filtered[k].mu;
                    let p_k = &filtered[k].covar;

                    let mut f_mat = a.clone();
                    let mut p_pred = a * p_k * &a_t + q;
                    for _ in 1..dt {
                        f_mat = a * &f_mat;
                        p_pred = a * &p_pred * &a_t + q;
                    }
                    let x_pred = &f_mat * x_k;

                    let Some(p_pred_inv) = p_pred.clone().try_inverse() else {
                        continue;
                    };

                    let gain = p_k * f_mat.transpose() * p_pred_inv;
                    let x_s = x_k + &gain * (&smoothed[k + 1].mu - &x_pred);
                    let p_s = p_k + &gain * (&smoothed[k + 1].covar - &p_pred) * gain.transpose();

                    smoothed[k] = Prediction::new(x_s, p_s);
                }
            }
        }

        smoothed
    }

    /// Runs a Kalman filter update with a new observation (or dummy observation),
    /// using the numerically stable Joseph form for the covariance update.
    pub fn update(&mut self, obj: &TrackObject) {
        match &mut self.storage {
            KalmanStorage::Fixed6x3 {
                a,
                h,
                p,
                q,
                r,
                x_hat,
            } => {
                // 1. Time update (predict step)
                let x_hat_pred = *a * *x_hat;
                let p_pred = *a * *p * a.transpose() + *q;

                if obj.dummy {
                    *x_hat = x_hat_pred;
                    *p = p_pred;
                    return;
                }

                // 2. Measurement update
                let h_trans = h.transpose();
                let s = *h * p_pred * h_trans + *r;
                let Some(s_inv) = s.try_inverse() else {
                    *x_hat = x_hat_pred;
                    *p = p_pred;
                    return;
                };

                let k = p_pred * h_trans * s_inv;
                let z = Vector3::new(obj.x, obj.y, obj.z);
                let innovation = z - *h * x_hat_pred;
                let x_hat_new = x_hat_pred + k * innovation;

                self.motion_vector = Vector3::new(
                    x_hat_new[0] - x_hat[0],
                    x_hat_new[1] - x_hat[1],
                    x_hat_new[2] - x_hat[2],
                );

                // Joseph form: P = (I - K H) P (I - K H)^T + K R K^T
                let i_kh = SMatrix::<f64, 6, 6>::identity() - k * *h;
                *p = i_kh * p_pred * i_kh.transpose() + k * *r * k.transpose();
                *x_hat = x_hat_new;
            }
            KalmanStorage::ImmFixed6x3 {
                a_cv,
                a_rw,
                h,
                q_cv,
                q_rw,
                r,
                x_cv,
                p_cv,
                x_rw,
                p_rw,
                mu_cv,
                mu_rw,
                p_switch,
                x_hat,
                p,
            } => {
                let prev_x = *x_hat;
                let (c_cv, c_rw, x0_cv, p0_cv, x0_rw, p0_rw) =
                    Self::imm_mix(x_cv, p_cv, x_rw, p_rw, *mu_cv, *mu_rw, *p_switch);

                let xp_cv = *a_cv * x0_cv;
                let pp_cv = *a_cv * p0_cv * a_cv.transpose() + *q_cv;
                let xp_rw = *a_rw * x0_rw;
                let pp_rw = *a_rw * p0_rw * a_rw.transpose() + *q_rw;

                if obj.dummy {
                    *x_cv = xp_cv;
                    *p_cv = pp_cv;
                    *x_rw = xp_rw;
                    *p_rw = pp_rw;
                    *mu_cv = c_cv;
                    *mu_rw = c_rw;
                } else {
                    let h_t = h.transpose();
                    let z = Vector3::new(obj.x, obj.y, obj.z);
                    let eye6 = SMatrix::<f64, 6, 6>::identity();

                    let update_mode = |xp: SVector<f64, 6>,
                                           pp: SMatrix<f64, 6, 6>|
                     -> (SVector<f64, 6>, SMatrix<f64, 6, 6>, f64) {
                        let s = *h * pp * h_t + *r;
                        let Some(s_inv) = s.try_inverse() else {
                            return (xp, pp, 1e-30);
                        };
                        let innov = z - *h * xp;
                        let d2 = innov.dot(&(s_inv * innov)).max(0.0);
                        let det = s.determinant().max(1e-30);
                        let lik = (det.sqrt().recip()) * (-0.5 * d2).exp();

                        let k = pp * h_t * s_inv;
                        let xn = xp + k * innov;
                        let i_kh = eye6 - k * *h;
                        let pn = i_kh * pp * i_kh.transpose() + k * *r * k.transpose();
                        (xn, pn, lik.max(1e-300))
                    };

                    let (xn_cv, pn_cv, lik_cv) = update_mode(xp_cv, pp_cv);
                    let (xn_rw, pn_rw, lik_rw) = update_mode(xp_rw, pp_rw);

                    *x_cv = xn_cv;
                    *p_cv = pn_cv;
                    *x_rw = xn_rw;
                    *p_rw = pn_rw;

                    let num_cv = c_cv * lik_cv;
                    let num_rw = c_rw * lik_rw;
                    let denom = num_cv + num_rw;
                    if denom > 0.0 && denom.is_finite() {
                        *mu_cv = (num_cv / denom).clamp(0.01, 0.99);
                        *mu_rw = 1.0 - *mu_cv;
                    } else {
                        *mu_cv = c_cv;
                        *mu_rw = c_rw;
                    }
                }

                *x_hat = *x_cv * *mu_cv + *x_rw * *mu_rw;
                let d_cv = *x_cv - *x_hat;
                let d_rw = *x_rw - *x_hat;
                *p = (*p_cv + d_cv * d_cv.transpose()) * *mu_cv
                    + (*p_rw + d_rw * d_rw.transpose()) * *mu_rw;

                if !obj.dummy {
                    self.motion_vector = Vector3::new(
                        x_hat[0] - prev_x[0],
                        x_hat[1] - prev_x[1],
                        x_hat[2] - prev_x[2],
                    );
                }
            }
            KalmanStorage::Dynamic {
                a,
                h,
                p,
                q,
                r,
                identity,
                x_hat,
            } => {
                // 1. Time update (predict step)
                let x_hat_pred = &*a * &*x_hat;
                let p_pred = &*a * &*p * a.transpose() + &*q;

                if obj.dummy {
                    *x_hat = x_hat_pred;
                    *p = p_pred;
                    return;
                }

                // 2. Measurement update
                let h_trans = h.transpose();
                let s = &*h * &p_pred * &h_trans + &*r;

                let Some(s_inv) = s.try_inverse() else {
                    *x_hat = x_hat_pred;
                    *p = p_pred;
                    return;
                };

                let k = &p_pred * &h_trans * &s_inv;
                let mut z = DVector::zeros(self.measurements);
                if self.measurements > 0 {
                    z[0] = obj.x;
                }
                if self.measurements > 1 {
                    z[1] = obj.y;
                }
                if self.measurements > 2 {
                    z[2] = obj.z;
                }
                let innovation = z - &*h * &x_hat_pred;
                let x_hat_new = &x_hat_pred + &k * &innovation;

                if self.states >= 3 {
                    self.motion_vector = Vector3::new(
                        x_hat_new[0] - x_hat[0],
                        x_hat_new[1] - x_hat[1],
                        x_hat_new[2] - x_hat[2],
                    );
                }

                // Joseph form: P = (I - K H) P (I - K H)^T + K R K^T
                let i_kh = &*identity - &k * &*h;
                *p = &i_kh * &p_pred * i_kh.transpose() + &k * &*r * k.transpose();
                *x_hat = x_hat_new;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kalman_filter_tracking() {
        // Simple 1D constant velocity model: state = [x, vx], measurement = [x]
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]);
        let h = DMatrix::from_row_slice(1, 2, &[1.0, 0.0]);
        let p = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let r = DMatrix::from_row_slice(1, 1, &[0.1]);
        let q = DMatrix::from_row_slice(2, 2, &[0.01, 0.0, 0.0, 0.01]);

        let mut model = MotionModel::new(a, h, p, r, q);
        let obj0 = TrackObject::new(1, 0.0, 0.0, 0.0, 0);
        model.setup(&obj0);

        let obj1 = TrackObject::new(2, 1.05, 0.0, 0.0, 1);
        model.update(&obj1);

        let pred = model.predict();
        assert!((pred.mu[0] - 1.05).abs() < 0.2);
        assert!(pred.mu[1] > 0.0); // positive velocity estimated
        // Covariance must remain symmetric under Joseph form
        assert!((pred.covar[(0, 1)] - pred.covar[(1, 0)]).abs() < 1e-12);
    }

    #[test]
    fn test_fixed6x3_matches_dynamic_and_stays_symmetric() {
        let mut a = DMatrix::identity(6, 6);
        a[(0, 3)] = 1.0;
        a[(1, 4)] = 1.0;
        a[(2, 5)] = 1.0;

        let mut h = DMatrix::zeros(3, 6);
        h[(0, 0)] = 1.0;
        h[(1, 1)] = 1.0;
        h[(2, 2)] = 1.0;

        let p = DMatrix::identity(6, 6) * 10.0;
        let r = DMatrix::identity(3, 3) * 0.2;
        let q = DMatrix::identity(6, 6) * 0.1;

        let mut fixed = MotionModel::new(a.clone(), h.clone(), p.clone(), r.clone(), q.clone());
        let mut dynamic = MotionModel {
            storage: KalmanStorage::Dynamic {
                a,
                h,
                p,
                q,
                r,
                identity: DMatrix::identity(6, 6),
                x_hat: DVector::zeros(6),
            },
            states: 6,
            measurements: 3,
            motion_vector: Vector3::zeros(),
            initialised: true,
            dt: 1.0,
            accuracy: 2.0,
            max_lost: 5,
            prob_not_assign: 0.01,
        };

        let objs = [
            TrackObject::new(0, 1.0, 2.0, 3.0, 0),
            TrackObject::new(1, 2.5, 2.1, 3.0, 1),
            TrackObject::new(2, 4.1, 2.3, 3.1, 2),
        ];

        fixed.setup(&objs[0]);
        dynamic.setup(&objs[0]);
        for obj in &objs[1..] {
            fixed.update(obj);
            dynamic.update(obj);
        }

        let pf = fixed.predict();
        let pd = dynamic.predict();
        for i in 0..6 {
            assert!((pf.mu[i] - pd.mu[i]).abs() < 1e-12);
            for j in 0..6 {
                assert!((pf.covar[(i, j)] - pd.covar[(i, j)]).abs() < 1e-12);
                assert!((pf.covar[(i, j)] - pf.covar[(j, i)]).abs() < 1e-12);
            }
        }
        assert!((fixed.motion_vector - dynamic.motion_vector).norm() < 1e-12);
    }

    #[test]
    fn test_predict_measurement_propagates_state_and_innovation_covariance() {
        let mut a = DMatrix::identity(6, 6);
        a[(0, 3)] = 1.0;
        a[(1, 4)] = 1.0;
        a[(2, 5)] = 1.0;

        let mut h = DMatrix::zeros(3, 6);
        h[(0, 0)] = 1.0;
        h[(1, 1)] = 1.0;
        h[(2, 2)] = 1.0;

        let p = DMatrix::identity(6, 6) * 2.0;
        let r = DMatrix::identity(3, 3) * 0.5;
        let q = DMatrix::identity(6, 6) * 0.25;

        let mut model = MotionModel::new(a, h, p, r, q);
        model.setup(&TrackObject::new(0, 10.0, 0.0, 0.0, 0));

        // Initial innovation variance along x: P_xx + P_vxvx + Q_xx + R_xx = 2 + 2 + 0.25 + 0.5 = 4.75
        let pred0 = model.predict_measurement();
        assert!((pred0.mu[0] - 10.0).abs() < 1e-12);
        assert!((pred0.covar[(0, 0)] - 4.75).abs() < 1e-12);

        // After moving +2 in x, predicted next x should extrapolate beyond filtered x
        model.update(&TrackObject::new(1, 12.0, 0.0, 0.0, 1));
        let filtered = model.predict();
        let pred1 = model.predict_measurement();
        assert!(pred1.mu[0] > filtered.mu[0], "Predicted mean should extrapolate with velocity");
        assert!(pred1.covar[(0, 0)] > filtered.covar[(0, 0)], "Innovation covariance must exceed filtered P");

        // During a dummy frame, innovation variance should grow further
        let dummy = TrackObject::new_dummy(2, pred1.mu[0], pred1.mu[1], pred1.mu[2]);
        model.update(&dummy);
        let pred2 = model.predict_measurement();
        assert!(pred2.covar[(0, 0)] > pred1.covar[(0, 0)], "Uncertainty should grow across dummy frames");
    }

    #[test]
    fn test_rts_smoother_interpolates_dummy_gap_and_reduces_uncertainty() {
        let mut a = DMatrix::identity(6, 6);
        a[(0, 3)] = 1.0;
        a[(1, 4)] = 1.0;
        a[(2, 5)] = 1.0;

        let mut h = DMatrix::zeros(3, 6);
        h[(0, 0)] = 1.0;
        h[(1, 1)] = 1.0;
        h[(2, 2)] = 1.0;

        let p = DMatrix::identity(6, 6) * 5.0;
        let r = DMatrix::identity(3, 3) * 0.1;
        let q = DMatrix::identity(6, 6) * 0.1;

        let mut model = MotionModel::new(a, h, p, r, q);
        let o0 = TrackObject::new(0, 0.0, 0.0, 0.0, 0);
        let o1 = TrackObject::new_dummy(1, 0.0, 0.0, 0.0); // dummy at t=1 (forward pred stayed near 0)
        let o2 = TrackObject::new(2, 10.0, 0.0, 0.0, 2);   // reappears at x=10 at t=2

        model.setup(&o0);
        let mut filtered = vec![model.predict()];
        model.update(&o1);
        filtered.push(model.predict());
        model.update(&o2);
        filtered.push(model.predict());

        let smoothed = model.rts_smooth(&filtered, &[1, 1]);
        // Forward filter at t=1 had x ~ 0; RTS smoother should pull it toward the midpoint ~ 5.0
        assert!(
            smoothed[1].mu[0] > 3.0 && smoothed[1].mu[0] < 7.0,
            "RTS should pull dummy gap toward midpoint ~5.0, got {}",
            smoothed[1].mu[0]
        );
        // Smoothed variance at t=1 must be strictly smaller than forward-filtered variance
        assert!(smoothed[1].covar[(0, 0)] < filtered[1].covar[(0, 0)]);
    }

    #[test]
    fn test_imm_switches_between_cv_and_rw() {
        let mut a = DMatrix::identity(6, 6);
        a[(0, 3)] = 1.0;
        a[(1, 4)] = 1.0;
        a[(2, 5)] = 1.0;

        let mut h = DMatrix::zeros(3, 6);
        h[(0, 0)] = 1.0;
        h[(1, 1)] = 1.0;
        h[(2, 2)] = 1.0;

        let p = DMatrix::identity(6, 6) * 25.0;
        let r = DMatrix::identity(3, 3) * 1.0;
        let q = DMatrix::identity(6, 6) * 2.0;

        let mut model = MotionModel::new(a, h, p, r, q);
        model.enable_imm(0.15);
        model.setup(&TrackObject::new(0, 0.0, 0.0, 0.0, 0));

        // Phase 1: persistent constant velocity (+10 px/frame) -> CV mode should dominate
        for t in 1..=8 {
            model.update(&TrackObject::new(t as i64, (t * 10) as f64, 0.0, 0.0, t));
        }
        let (mu_cv_fast, _mu_rw_fast) = model.imm_mode_probs().unwrap();
        assert!(
            mu_cv_fast > 0.75,
            "Expected CV mode to dominate on persistent linear motion, got mu_cv={mu_cv_fast}"
        );

        // Phase 2: abrupt arrest (cell stops at x=80) -> RW mode should take over
        for t in 9..=14 {
            model.update(&TrackObject::new(t as i64, 80.0, 0.0, 0.0, t));
        }
        let (_mu_cv_stop, mu_rw_stop) = model.imm_mode_probs().unwrap();
        assert!(
            mu_rw_stop > 0.65,
            "Expected RW mode to dominate after abrupt arrest, got mu_rw={mu_rw_stop}"
        );
    }
}
