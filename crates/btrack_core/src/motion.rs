//! Kalman filter motion model implementation.

use nalgebra::{DMatrix, DVector, SMatrix, SVector, Vector3};

use crate::types::{Prediction, TrackObject};

/// Internal storage for Kalman filter matrices, providing a stack-allocated fast path
/// for the standard 6-state / 3-measurement model and a dynamic fallback for arbitrary dimensions.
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

    /// Sets the initial state position from an observation.
    pub fn setup(&mut self, obj: &TrackObject) {
        match &mut self.storage {
            KalmanStorage::Fixed6x3 { x_hat, .. } => {
                x_hat[0] = obj.x;
                x_hat[1] = obj.y;
                x_hat[2] = obj.z;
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
            KalmanStorage::Fixed6x3 { x_hat, p, .. } => Prediction::new(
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
            KalmanStorage::Fixed6x3 { a, q, .. } => {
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
}
