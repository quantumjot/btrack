//! Tracklet container representing a single contiguous object trajectory.

use nalgebra::Vector3;

use crate::motion::MotionModel;
use crate::pdf::feature_norm;
use crate::types::{HypothesisType, Prediction, TrackObject, MAX_LOST};

/// Smoothing factor (alpha) for normalized exponential moving average of visual features.
const FEATURE_EMA_ALPHA: f64 = 0.3;

/// A tracklet container managing observation history, motion model predictions, and lineage IDs.
#[derive(Debug, Clone)]
pub struct Tracklet {
    pub id: usize,
    pub track: Vec<TrackObject>,
    pub motion_model: MotionModel,
    pub kalman: Vec<Prediction>,
    pub prediction: Vec<Prediction>,
    /// Normalized exponential moving average of non-dummy visual appearance features.
    pub feature_ema: Vec<f64>,
    /// L2 norm of `feature_ema` (1.0 when populated, 0.0 when empty).
    pub feature_ema_norm: f64,
    pub lost: usize,
    pub max_lost: usize,
    pub root: usize,
    pub parent: usize,
    pub child_one: usize,
    pub child_two: usize,
    pub renamed_id: usize,
    pub fate: HypothesisType,
    pub generation: usize,
    pub remove_flag: bool,
}

impl Tracklet {
    pub fn new(id: usize, initial_object: TrackObject, max_lost: usize, mut motion_model: MotionModel) -> Self {
        motion_model.setup(&initial_object);

        let mut trk = Self {
            id,
            track: Vec::new(),
            motion_model,
            kalman: Vec::new(),
            prediction: Vec::new(),
            feature_ema: Vec::new(),
            feature_ema_norm: 0.0,
            lost: 0,
            max_lost: if max_lost == 0 { MAX_LOST } else { max_lost },
            root: 0,
            parent: 0,
            child_one: 0,
            child_two: 0,
            renamed_id: id,
            fate: HypothesisType::Undefined,
            generation: 0,
            remove_flag: false,
        };

        trk.append(initial_object, false);
        trk
    }

    fn update_feature_ema(&mut self, features: &[f64]) {
        if features.is_empty() {
            return;
        }
        let norm = feature_norm(features);
        if norm <= 1e-12 {
            return;
        }
        let inv_norm = 1.0 / norm;
        if self.feature_ema.len() != features.len() {
            self.feature_ema = features.iter().map(|&x| x * inv_norm).collect();
            self.feature_ema_norm = 1.0;
        } else {
            let one_minus_a = 1.0 - FEATURE_EMA_ALPHA;
            for (ema, &raw) in self.feature_ema.iter_mut().zip(features.iter()) {
                *ema = one_minus_a * *ema + FEATURE_EMA_ALPHA * (raw * inv_norm);
            }
            let new_norm = feature_norm(&self.feature_ema);
            if new_norm > 1e-12 {
                let inv_new = 1.0 / new_norm;
                for ema in &mut self.feature_ema {
                    *ema *= inv_new;
                }
                self.feature_ema_norm = 1.0;
            }
        }
    }

    /// Appends a new object to the trajectory, optionally updating the motion model.
    pub fn append(&mut self, obj: TrackObject, update_model: bool) {
        let is_dummy = obj.dummy;
        if !is_dummy && !obj.features.is_empty() {
            self.update_feature_ema(obj.features.as_slice());
        }
        self.track.push(obj);

        // Store one-step prior prediction before measurement update, then filtered Kalman state after update
        self.prediction.push(self.predict());
        if update_model {
            self.motion_model.update(self.track.last().unwrap());
        }
        self.kalman.push(self.motion_model.predict());

        if is_dummy {
            self.lost += 1;
        } else {
            self.lost = 0;
        }
    }

    /// Appends a dummy object to fill a missing observation.
    pub fn append_dummy(&mut self, update_position: bool) {
        if self.lost > self.max_lost {
            return;
        }

        let last = self.track.last().expect("Tracklet cannot be empty");
        let (x, y, z) = if update_position {
            let p = self.predict();
            (p.mu[0], p.mu[1], p.mu[2])
        } else {
            (last.x, last.y, last.z)
        };

        let mut dummy = TrackObject::new_dummy(last.t + 1, x, y, z);
        dummy.label = last.label;
        dummy.features = last.features.clone();

        self.append(dummy, true);
    }

    /// Trims any trailing dummy objects from the end of the tracklet.
    pub fn trim(&mut self) -> bool {
        let mut trimmed = false;
        while let Some(last) = self.track.last() {
            if last.dummy {
                self.track.pop();
                self.prediction.pop();
                self.kalman.pop();
                trimmed = true;
            } else {
                break;
            }
        }
        trimmed
    }

    /// Runs an RTS backward smoothing pass over the tracklet's Kalman trajectory,
    /// updating interior dummy positions and filtered states (`k >= 1`) with smoothed
    /// posterior estimates while keeping `kalman[0]` anchored at the initial observation.
    pub fn smooth(&mut self) {
        let n = self.track.len();
        if n <= 2 || self.kalman.len() != n {
            return;
        }
        let mut dts = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            dts.push(self.track[i + 1].t.saturating_sub(self.track[i].t).max(1));
        }
        let smoothed = self.motion_model.rts_smooth(&self.kalman, &dts);
        for i in 1..n {
            if self.track[i].dummy {
                let mu = &smoothed[i].mu;
                if mu.len() >= 3 {
                    self.track[i].x = mu[0];
                    self.track[i].y = mu[1];
                    self.track[i].z = mu[2];
                }
            }
            self.kalman[i] = smoothed[i].clone();
        }
    }

    /// One-step-ahead predicted measurement `(H A x_hat)` and innovation covariance `(H (A P A^T + Q) H^T + R)`.
    pub fn predict(&self) -> Prediction {
        self.motion_model.predict_measurement()
    }

    #[inline]
    pub fn length(&self) -> usize {
        self.track.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.track.is_empty()
    }

    #[inline]
    pub fn duration(&self) -> usize {
        if self.track.is_empty() {
            0
        } else {
            self.track.last().unwrap().t - self.track.first().unwrap().t
        }
    }

    #[inline]
    pub fn active(&self) -> bool {
        self.lost <= self.max_lost
    }

    #[inline]
    pub fn set_lost(&mut self) {
        self.lost = self.max_lost + 1;
    }

    #[inline]
    pub fn position(&self) -> Vector3<f64> {
        self.track.last().expect("Tracklet cannot be empty").position()
    }

    #[inline]
    pub fn has_children(&self) -> bool {
        self.child_one != 0 && self.child_two != 0 && self.child_one != self.child_two
    }
}
