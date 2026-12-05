//! Hypothesis generation engine for global track optimization.

use crate::hyperbin::HypercubeBin;
use crate::manager::TrackManager;
use crate::pdf::vmf_likelihood_ratio_fast;
use crate::tracklet::Tracklet;
use crate::types::{
    HypothesisType, ImagingVolume, ObjectStateLabel, DEFAULT_FEATURE_CONCENTRATION,
    DEFAULT_LOW_PROBABILITY,
};

/// Parameters for hypothesis probability evaluation and candidate filtering.
#[derive(Debug, Clone)]
pub struct HypothesisParams {
    pub lambda_time: f64,
    pub lambda_dist: f64,
    pub lambda_link: f64,
    pub lambda_branch: f64,
    pub eta: f64,
    pub theta_dist: f64,
    pub theta_time: f64,
    pub dist_thresh: f64,
    pub time_thresh: f64,
    pub apop_thresh: usize,
    pub segmentation_miss_rate: f64,
    pub apoptosis_rate: f64,
    pub relax: bool,
    pub hypotheses_to_generate: u32,
    pub feature_concentration: f64,
}

impl Default for HypothesisParams {
    fn default() -> Self {
        Self {
            lambda_time: 5.0,
            lambda_dist: 3.0,
            lambda_link: 10.0,
            lambda_branch: 50.0,
            eta: 1e-5,
            theta_dist: 20.0,
            theta_time: 5.0,
            dist_thresh: 40.0,
            time_thresh: 5.0,
            apop_thresh: 5,
            segmentation_miss_rate: 0.1,
            apoptosis_rate: 0.001,
            relax: true,
            hypotheses_to_generate: 0b1111111, // all allowed
            feature_concentration: DEFAULT_FEATURE_CONCENTRATION,
        }
    }
}

/// Represents a single candidate association hypothesis.
#[derive(Debug, Clone)]
pub struct Hypothesis {
    pub hypothesis_type: HypothesisType,
    pub id: usize,
    pub probability: f64, // log-likelihood
    pub link_id: usize,
    pub child_one_id: usize,
    pub child_two_id: usize,
    pub parent_one_id: usize,
    pub parent_two_id: usize,
}

impl Hypothesis {
    pub fn new(hypothesis_type: HypothesisType, id: usize, probability: f64) -> Self {
        Self {
            hypothesis_type,
            id,
            probability,
            link_id: 0,
            child_one_id: 0,
            child_two_id: 0,
            parent_one_id: 0,
            parent_two_id: 0,
        }
    }
}

#[inline]
pub fn safe_log(value: f64) -> f64 {
    if value <= 0.0 {
        DEFAULT_LOW_PROBABILITY.ln()
    } else {
        value.ln()
    }
}

/// HypothesisEngine generates track hypotheses (false positives, linkages, divisions, terminations, etc.).
pub struct HypothesisEngine<'a> {
    pub params: HypothesisParams,
    pub volume: &'a ImagingVolume,
    pub frame_range: (usize, usize),
    cube: HypercubeBin<usize>, // maps coordinates -> track index in manager
}

impl<'a> HypothesisEngine<'a> {
    pub fn new(params: HypothesisParams, volume: &'a ImagingVolume, frame_range: (usize, usize)) -> Self {
        let cube = HypercubeBin::new(params.dist_thresh, params.time_thresh);
        Self {
            params,
            volume,
            frame_range,
            cube,
        }
    }

    #[inline]
    fn hypothesis_allowed(&self, h_type: HypothesisType) -> bool {
        let bit = 1 << (h_type as u32);
        (self.params.hypotheses_to_generate & bit) != 0
    }

    fn dist_from_border(&self, trk: &Tracklet, at_start: bool) -> f64 {
        let pos = if at_start {
            trk.track.first().unwrap().position()
        } else {
            trk.track.last().unwrap().position()
        };
        self.volume.dist_from_border(&pos)
    }

    /// Counts apoptotic observations near the end of a tracklet, tolerating up to 1 isolated
    /// misclassified frame (stops after 2 consecutive non-apoptotic frames).
    fn count_apoptosis(&self, trk: &Tracklet) -> usize {
        let mut count = 0;
        let mut non_apop_streak = 0;
        for obj in trk.track.iter().rev() {
            if obj.label == ObjectStateLabel::Apoptosis as u32 {
                count += 1;
                non_apop_streak = 0;
            } else {
                non_apop_streak += 1;
                if non_apop_streak >= 2 {
                    break;
                }
            }
        }
        count
    }

    fn p_fp(&self, trk: &Tracklet) -> f64 {
        // Count only real (non-dummy) observations so interpolated gaps do not inflate TP confidence
        let n_real = trk.track.iter().filter(|o| !o.dummy).count().max(1);
        self.params.segmentation_miss_rate.powi(n_real as i32)
    }

    fn p_tp(&self, trk: &Tracklet) -> f64 {
        1.0 - self.p_fp(trk)
    }

    fn p_init_border(&self, trk: &Tracklet) -> f64 {
        let mut dist = self.dist_from_border(trk, true);
        dist = dist.min(self.params.theta_dist);

        if dist < self.params.theta_dist || self.params.relax {
            (-dist / self.params.lambda_dist).exp()
        } else {
            self.params.eta
        }
    }

    fn p_init_front(&self, trk: &Tracklet) -> f64 {
        let t = trk.track.first().unwrap().t;
        if t >= self.frame_range.0 && ((t - self.frame_range.0) as f64) < self.params.theta_time {
            let dt = (t - self.frame_range.0 + 1) as f64;
            (-dt / self.params.lambda_time).exp()
        } else {
            self.params.eta
        }
    }

    fn p_term_border(&self, trk: &Tracklet) -> f64 {
        let mut dist = self.dist_from_border(trk, false);
        dist = dist.min(self.params.theta_dist);

        if dist < self.params.theta_dist || self.params.relax {
            (-dist / self.params.lambda_dist).exp()
        } else {
            self.params.eta
        }
    }

    fn p_term_back(&self, trk: &Tracklet) -> f64 {
        let t = trk.track.last().unwrap().t;
        if self.frame_range.1 >= t && ((self.frame_range.1 - t) as f64) < self.params.theta_time {
            let dt = (self.frame_range.1 - t) as f64;
            (-dt / self.params.lambda_time).exp()
        } else {
            self.params.eta
        }
    }

    fn p_dead(&self, _trk: &Tracklet, n_apoptosis: usize) -> f64 {
        if n_apoptosis == 0 {
            return 0.0;
        }
        1.0 - self.params.apoptosis_rate.powi(n_apoptosis as i32)
    }

    fn p_link(&self, trk1: &Tracklet, trk2: &Tracklet, d: f64, dt: f64) -> f64 {
        let mut penalty = 1.0;
        let last_label = trk1.track.last().unwrap().label;
        let first_label = trk2.track.first().unwrap().label;

        if (last_label == ObjectStateLabel::Metaphase as u32
            || last_label == ObjectStateLabel::Prometaphase as u32)
            && first_label == ObjectStateLabel::Anaphase as u32
        {
            penalty = 10.0;
        }

        // Use Kalman forward extrapolation AND bidirectional meeting-in-the-middle
        // (extrapolating trk1 forward and trk2 backward) when velocity history exists,
        // taking the minimum effective distance so moving/curving cells get motion credit
        // without penalizing cells that paused before an occlusion.
        let mut d_eff = d;
        if trk1.length() >= 2 && dt >= 1.0 {
            let dt_steps = dt.round() as usize;
            let cand_pos = trk2.track.first().unwrap().position();
            let pred_pos = trk1.motion_model.predict_position_after(dt_steps);
            let pred_dist = (cand_pos - pred_pos).norm();

            // Check whether trk1 has strong directed velocity and candidate reverses direction
            let mut real_rev = trk1.track.iter().rev().filter(|o| !o.dummy);
            let mut reversed_fast = false;
            if let (Some(last_o), Some(prev_o)) = (real_rev.next(), real_rev.next()) {
                if last_o.t > prev_o.t {
                    let v1 = (last_o.position() - prev_o.position()) / ((last_o.t - prev_o.t) as f64);
                    let v1_speed = v1.norm();
                    let disp = cand_pos - last_o.position();
                    let disp_norm = disp.norm();
                    let speed_thresh = 0.35 * self.params.lambda_link.max(1e-6);
                    let disp_thresh = 0.1 * self.params.lambda_link.max(1e-6);
                    if v1_speed > speed_thresh && disp_norm > disp_thresh {
                        let cos_vel = disp.dot(&v1) / (disp_norm * v1_speed);
                        if cos_vel < -0.5 {
                            reversed_fast = true;
                        }
                    }
                }
            }

            if reversed_fast {
                // Penalize sharp velocity reversal on fast-moving tracks instead of granting stationary credit
                d_eff = 0.5 * d + 0.5 * pred_dist;
            } else {
                d_eff = d_eff.min(pred_dist);

                // Bidirectional meeting-in-the-middle using trk2's initial real velocity
                let mut real_iter = trk2.track.iter().filter(|o| !o.dummy);
                if let (Some(o0), Some(o1)) = (real_iter.next(), real_iter.next()) {
                    if o1.t > o0.t {
                        let v2 = (o1.position() - o0.position()) / ((o1.t - o0.t) as f64);
                        let fwd_steps = (dt_steps / 2).max(1);
                        let bwd_dt = (dt - fwd_steps as f64).max(0.0);
                        let p1_mid = trk1.motion_model.predict_position_after(fwd_steps);
                        let p2_mid = o0.position() - v2 * bwd_dt;
                        d_eff = d_eff.min((p1_mid - p2_mid).norm());
                    }
                }
            }
        }

        let time_penalty = if self.params.lambda_time > 0.0 {
            (dt - 1.0).max(0.0) / self.params.lambda_time
        } else {
            0.0
        };

        let p_motion = (-d_eff * penalty / self.params.lambda_link - time_penalty).exp();

        // Incorporate visual appearance similarity when both tracklets carry EMA features
        // (returns 1.0 neutrally when features are absent).
        let p_visual = vmf_likelihood_ratio_fast(
            &trk1.feature_ema,
            trk1.feature_ema_norm,
            &trk2.feature_ema,
            trk2.feature_ema_norm,
            self.params.feature_concentration,
        );

        p_motion * p_visual
    }

    fn p_branch(&self, trk: &Tracklet, c0: &Tracklet, c1: &Tracklet) -> f64 {
        let parent_last = trk.track.last().unwrap();
        let c0_first = c0.track.first().unwrap();
        let c1_first = c1.track.first().unwrap();

        let p0 = c0_first.position();
        let p1 = c1_first.position();
        let mid_pos = 0.5 * (p0 + p1);

        // Galilean-invariant mother reference: apply damped Kalman drift extrapolation only
        // when the mother has substantial directed drift (> 10% of dist_thresh per frame) so
        // collective sheet migration is compensated without perturbing stationary cells.
        let static_ref = parent_last.position();
        let drift_thresh = 0.1 * self.params.dist_thresh.max(1e-6);
        let ref_pos = if trk.length() >= 3 {
            let pred1 = trk.motion_model.predict_position_after(1);
            if (pred1 - static_ref).norm() > drift_thresh {
                let drift_ref = 0.5 * static_ref + 0.5 * pred1;
                if (mid_pos - drift_ref).norm() < (mid_pos - static_ref).norm() {
                    drift_ref
                } else {
                    static_ref
                }
            } else {
                static_ref
            }
        } else {
            static_ref
        };

        let d_c0 = p0 - ref_pos;
        let d_c1 = p1 - ref_pos;

        let norm_c0 = d_c0.norm();
        let norm_c1 = d_c1.norm();
        let dot_product = if norm_c0 > 1e-9 && norm_c1 > 1e-9 {
            (d_c0 / norm_c0).dot(&(d_c1 / norm_c1))
        } else {
            0.0
        };

        let mean_dist = 0.5 * (norm_c0 + norm_c1);
        let mid_dist = (mid_pos - ref_pos).norm();
        let dist_penalty = if self.params.lambda_branch > 0.0 {
            (mean_dist + 0.5 * mid_dist) / self.params.lambda_branch
        } else {
            0.0
        };

        let dt_c0 = c0_first.t.saturating_sub(parent_last.t) as f64;
        let dt_c1 = c1_first.t.saturating_sub(parent_last.t) as f64;
        let mean_dt_excess = 0.5 * ((dt_c0 - 1.0).max(0.0) + (dt_c1 - 1.0).max(0.0));
        let time_penalty = if self.params.lambda_time > 0.0 {
            mean_dt_excess / self.params.lambda_time
        } else {
            0.0
        };

        // Daughter appearance symmetry (1.0 neutrally when visual features are absent)
        let daughter_visual = vmf_likelihood_ratio_fast(
            &c0.feature_ema,
            c0.feature_ema_norm,
            &c1.feature_ema,
            c1.feature_ema_norm,
            0.5 * self.params.feature_concentration,
        );

        let parent_label = parent_last.label;
        let c0_label = c0_first.label;
        let c1_label = c1_first.label;

        let daughter_angle = 1.0 - ((1.0 - statrs::function::erf::erf(dot_product * 3.0)) / 2.0);

        let mut unlabeled = false;
        let weight = if parent_label == ObjectStateLabel::Metaphase as u32 {
            if c0_label == ObjectStateLabel::Anaphase as u32 && c1_label == ObjectStateLabel::Anaphase as u32 {
                0.01 // Best division match
            } else if c0_label == ObjectStateLabel::Anaphase as u32 || c1_label == ObjectStateLabel::Anaphase as u32 {
                0.1
            } else {
                2.0
            }
        } else if c0_label == ObjectStateLabel::Anaphase as u32 && c1_label == ObjectStateLabel::Anaphase as u32 {
            1.0
        } else if c0_label == ObjectStateLabel::Anaphase as u32 || c1_label == ObjectStateLabel::Anaphase as u32 {
            2.0
        } else {
            unlabeled = true;
            let n_apop_c0 = self.count_apoptosis(c0);
            let n_apop_c1 = self.count_apoptosis(c1);
            5.0 + 10.0 * self.p_dead(c0, n_apop_c0) + 10.0 * self.p_dead(c1, n_apop_c1)
        };

        // When no mitotic state labels are present, penalize strictly non-mitotic geometries
        // (same-side `dot_product > 0`, extreme radial asymmetry `ratio > 4.0`, off-center
        // midpoint `mid_dist > 0.75 * r_max`, or multi-frame asynchronous births) scaled
        // relative to the config's interior `InitLazy` cost (`theta_dist / lambda_dist`),
        // while leaving all plausible opposing divisions (`dot_product <= 0.0`, `ratio <= 4.0`)
        // completely unpenalized.
        let mut unlabeled_geom_penalty = 0.0;
        if unlabeled {
            let lazy_cost = self.params.theta_dist / self.params.lambda_dist.max(1e-6);
            let lazy_scale = (lazy_cost / 4.0).clamp(0.5, 2.5);
            let min_step = 0.025 * self.params.dist_thresh.max(1e-6);

            if dot_product > 0.0 {
                unlabeled_geom_penalty += 3.5 * lazy_scale * dot_product;
            }
            let r_max = norm_c0.max(norm_c1);
            let r_min = norm_c0.min(norm_c1).max(min_step);
            let ratio = r_max / r_min;
            if ratio > 4.0 {
                unlabeled_geom_penalty += 1.5 * lazy_scale * (ratio - 4.0).min(4.0);
            }
            if r_max > min_step && mid_dist > 0.75 * r_max {
                unlabeled_geom_penalty += 3.0 * lazy_scale * ((mid_dist / r_max) - 0.75);
            }
            let async_dt = (dt_c0 - dt_c1).abs();
            if async_dt > 1.0 {
                unlabeled_geom_penalty += 2.5 * lazy_scale * (async_dt - 1.0);
            }
        }

        (-weight * daughter_angle / (2.0 * self.params.lambda_branch)
            - dist_penalty
            - time_penalty
            - unlabeled_geom_penalty)
            .exp()
            * daughter_visual
    }

    /// Evaluates and generates all association hypotheses for tracks in the manager.
    pub fn create(&mut self, manager: &mut TrackManager) -> Vec<Hypothesis> {
        // Split any tracklets containing internal forbidden mitotic transitions or severe
        // visual feature inversions so the global MILP can resolve them.
        manager.split_ambiguous_tracks();
        // Also split tracklets at symmetric opposing-daughter geometries so Stage 2 can
        // evaluate P_branch when Stage 1 greedily linked mother -> one daughter.
        if self.hypothesis_allowed(HypothesisType::Branch) {
            manager.split_geometric_divisions(self.params.dist_thresh);
        }

        let mut hypotheses = Vec::with_capacity(manager.num_tracks() * 5);
        if manager.num_tracks() == 0 {
            return hypotheses;
        }

        let store_graph = manager.store_candidate_graph;
        let mut hyperlink_edges: Vec<(i64, i64, f64)> = Vec::new();

        self.cube.clear();
        for (idx, trk) in manager.tracks.iter().enumerate() {
            if let Some(first) = trk.track.first() {
                self.cube.add(&first.position(), first.t, idx);
            }
        }

        for (i, trk) in manager.tracks.iter().enumerate() {
            // 1. False Positive
            let log_p_fp = safe_log(self.p_fp(trk));
            hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, trk.id, log_p_fp));

            let log_p_tp_half = 0.5 * safe_log(self.p_tp(trk));

            // 2. Initialization
            if self.hypothesis_allowed(HypothesisType::Init) {
                let d_start = self.dist_from_border(trk, true);
                let first_t = trk.track.first().unwrap().t;
                let near_front = first_t >= self.frame_range.0
                    && ((first_t - self.frame_range.0) as f64) < self.params.theta_time;

                if self.params.relax || near_front || d_start < self.params.theta_dist {
                    let p_border = self.p_init_border(trk);
                    let p_front = self.p_init_front(trk);

                    if p_border > p_front {
                        let h_type = if d_start >= self.params.theta_dist {
                            HypothesisType::InitLazy
                        } else {
                            HypothesisType::InitBorder
                        };
                        hypotheses.push(Hypothesis::new(h_type, trk.id, safe_log(p_border) + log_p_tp_half));
                    } else {
                        let h_type = if !near_front {
                            HypothesisType::InitLazy
                        } else {
                            HypothesisType::InitFront
                        };
                        hypotheses.push(Hypothesis::new(h_type, trk.id, safe_log(p_front) + log_p_tp_half));
                    }
                }
            }

            // 3. Termination
            if self.hypothesis_allowed(HypothesisType::Term) {
                let d_stop = self.dist_from_border(trk, false);
                let last_t = trk.track.last().unwrap().t;
                let near_back = self.frame_range.1 >= last_t
                    && ((self.frame_range.1 - last_t) as f64) < self.params.theta_time;

                if self.params.relax || near_back || d_stop < self.params.theta_dist {
                    let p_border = self.p_term_border(trk);
                    let p_back = self.p_term_back(trk);

                    if p_border > p_back {
                        let h_type = if d_stop >= self.params.theta_dist {
                            HypothesisType::TermLazy
                        } else {
                            HypothesisType::TermBorder
                        };
                        hypotheses.push(Hypothesis::new(h_type, trk.id, safe_log(p_border) + log_p_tp_half));
                    } else {
                        let h_type = if !near_back {
                            HypothesisType::TermLazy
                        } else {
                            HypothesisType::TermBack
                        };
                        hypotheses.push(Hypothesis::new(h_type, trk.id, safe_log(p_back) + log_p_tp_half));
                    }
                }
            }

            // 4. Apoptosis / Dead
            let n_apoptosis = self.count_apoptosis(trk);
            if self.hypothesis_allowed(HypothesisType::Apop) && n_apoptosis >= self.params.apop_thresh {
                let p_dead = self.p_dead(trk, n_apoptosis);
                hypotheses.push(Hypothesis::new(HypothesisType::Apop, trk.id, safe_log(p_dead) + log_p_tp_half));
            }

            // 5. Linkage and Division candidates
            let end_obj = trk.track.last().unwrap();
            let end_pos = end_obj.position();
            let end_t = end_obj.t;

            let candidate_indices = self.cube.get_candidates(&end_pos, end_t);
            let mut valid_conflicts = Vec::new();

            for &cand_idx in &candidate_indices {
                if cand_idx == i {
                    continue;
                }
                let cand_trk = &manager.tracks[cand_idx];
                let start_obj = cand_trk.track.first().unwrap();
                let start_pos = start_obj.position();
                let start_t = start_obj.t;

                if start_t <= end_t {
                    continue;
                }

                let dt = (start_t - end_t) as f64;
                let d = (start_pos - end_pos).norm();

                if d > self.params.dist_thresh || dt > self.params.time_thresh {
                    continue;
                }

                if self.hypothesis_allowed(HypothesisType::Link) {
                    let p_lnk = self.p_link(trk, cand_trk, d, dt);
                    let score = safe_log(p_lnk) + log_p_tp_half + 0.5 * safe_log(self.p_tp(cand_trk));
                    let mut h = Hypothesis::new(HypothesisType::Link, trk.id, score);
                    h.link_id = cand_trk.id;
                    hypotheses.push(h);

                    if store_graph {
                        hyperlink_edges.push((end_obj.id, start_obj.id, score.exp()));
                    }
                }

                valid_conflicts.push(cand_idx);
            }

            // 6. Branch / Division
            if self.hypothesis_allowed(HypothesisType::Branch) && valid_conflicts.len() >= 2 {
                for p in 0..(valid_conflicts.len() - 1) {
                    let c0 = &manager.tracks[valid_conflicts[p]];
                    for q in (p + 1)..valid_conflicts.len() {
                        let c1 = &manager.tracks[valid_conflicts[q]];
                        let p_br = self.p_branch(trk, c0, c1);
                        let score = safe_log(p_br)
                            + log_p_tp_half
                            + 0.5 * safe_log(self.p_tp(c0))
                            + 0.5 * safe_log(self.p_tp(c1));

                        let mut h = Hypothesis::new(HypothesisType::Branch, trk.id, score);
                        h.child_one_id = c0.id;
                        h.child_two_id = c1.id;
                        hypotheses.push(h);

                        if store_graph {
                            let prob = score.exp();
                            hyperlink_edges.push((end_obj.id, c0.track.first().unwrap().id, prob));
                            hyperlink_edges.push((end_obj.id, c1.track.first().unwrap().id, prob));
                        }
                    }
                }
            }
        }

        if store_graph {
            for (src, dst, prob) in hyperlink_edges {
                manager.push_edge(src, dst, prob, 1); // GRAPH_EDGE_hyperlink = 1
            }
        }

        hypotheses
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::MotionModel;
    use crate::types::TrackObject;
    use nalgebra::DMatrix;

    fn dummy_motion_model() -> MotionModel {
        MotionModel::new(
            DMatrix::identity(6, 6),
            DMatrix::zeros(3, 6),
            DMatrix::identity(6, 6),
            DMatrix::identity(3, 3),
            DMatrix::identity(6, 6),
        )
    }

    #[test]
    fn test_short_frame_range_no_underflow() {
        let mut mgr = TrackManager::new();
        let mm = dummy_motion_model();
        let trk = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 1), 5, mm);
        mgr.push_track(trk);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let mut params = HypothesisParams::default();
        params.theta_time = 10.0; // larger than frame_range.1 (2)
        params.relax = false;

        let mut engine = HypothesisEngine::new(params, &vol, (0, 2));
        let hyps = engine.create(&mut mgr);
        assert!(hyps.iter().any(|h| h.hypothesis_type == HypothesisType::InitFront));
        assert!(hyps.iter().any(|h| h.hypothesis_type == HypothesisType::TermBack));
    }

    #[test]
    fn test_p_branch_non_mitotic_angular_and_distance_scoring() {
        let mm = dummy_motion_model();
        let parent = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 0), 5, mm.clone());
        // Daughters on exact opposite sides (dot_product = -1.0 -> daughter_angle ~ 0.0)
        let c0 = Tracklet::new(2, TrackObject::new(2, 40.0, 50.0, 0.0, 1), 5, mm.clone());
        let c1 = Tracklet::new(3, TrackObject::new(3, 60.0, 50.0, 0.0, 1), 5, mm.clone());
        // Daughters on same side at identical radial distance (dot_product = +1.0)
        let c0_same = Tracklet::new(6, TrackObject::new(6, 60.0, 50.0, 0.0, 1), 5, mm.clone());
        let c1_same = Tracklet::new(7, TrackObject::new(7, 60.0, 50.0, 0.0, 1), 5, mm);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let params = HypothesisParams::default();
        let engine = HypothesisEngine::new(params, &vol, (0, 10));

        let p_opp = engine.p_branch(&parent, &c0, &c1);
        let p_same = engine.p_branch(&parent, &c0_same, &c1_same);
        assert!(
            p_opp > p_same,
            "Opposing daughters should score strictly higher than same-side daughters: opp={p_opp}, same={p_same}"
        );

        // Closer daughters should score strictly higher than distant daughters at the same angle
        let c0_near = Tracklet::new(4, TrackObject::new(4, 48.0, 50.0, 0.0, 1), 5, dummy_motion_model());
        let c1_near = Tracklet::new(5, TrackObject::new(5, 52.0, 50.0, 0.0, 1), 5, dummy_motion_model());
        let p_near = engine.p_branch(&parent, &c0_near, &c1_near);
        assert!(p_near > p_opp, "Closer daughters should receive higher branch probability");
    }

    #[test]
    fn test_p_fp_ignores_dummy_observations() {
        let mm = dummy_motion_model();
        let mut trk = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 0), 5, mm);
        trk.append_dummy(false);
        trk.append_dummy(false);
        trk.append(TrackObject::new(2, 51.0, 50.0, 0.0, 3), false);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let params = HypothesisParams::default();
        let engine = HypothesisEngine::new(params.clone(), &vol, (0, 10));

        // Only 2 real observations (t=0 and t=3), even though duration is 3
        let expected = params.segmentation_miss_rate.powi(2);
        assert!((engine.p_fp(&trk) - expected).abs() < 1e-12);
    }

    #[test]
    fn test_p_link_penalizes_longer_time_gap() {
        let mm = dummy_motion_model();
        let t1 = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 0), 5, mm.clone());
        let t2_near = Tracklet::new(2, TrackObject::new(2, 55.0, 50.0, 0.0, 1), 5, mm.clone());
        let t2_late = Tracklet::new(3, TrackObject::new(3, 55.0, 50.0, 0.0, 4), 5, mm);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let engine = HypothesisEngine::new(HypothesisParams::default(), &vol, (0, 10));

        let p_dt1 = engine.p_link(&t1, &t2_near, 5.0, 1.0);
        let p_dt4 = engine.p_link(&t1, &t2_late, 5.0, 4.0);
        assert!(p_dt1 > p_dt4, "Shorter time gap must score higher at equal distance");
    }

    #[test]
    fn test_candidate_graph_stores_hyperlinks() {
        let mut mgr = TrackManager::new();
        mgr.store_candidate_graph = true;
        let mm = dummy_motion_model();

        mgr.push_track(Tracklet::new(1, TrackObject::new(10, 50.0, 50.0, 0.0, 0), 5, mm.clone()));
        mgr.push_track(Tracklet::new(2, TrackObject::new(20, 52.0, 50.0, 0.0, 1), 5, mm));

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let mut engine = HypothesisEngine::new(HypothesisParams::default(), &vol, (0, 10));
        let _hyps = engine.create(&mut mgr);

        assert!(mgr.graph_edges.iter().any(|e| e.source == 10 && e.target == 20 && e.edge_type == 1));
    }

    #[test]
    fn test_count_apoptosis_tolerates_single_trailing_noise_frame() {
        let mm = dummy_motion_model();
        let mut trk = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 0), 5, mm);
        for t in 1..=4 {
            let mut o = TrackObject::new(t as i64 + 1, 50.0, 50.0, 0.0, t);
            o.label = ObjectStateLabel::Apoptosis as u32;
            trk.append(o, false);
        }
        // Single misclassified Null frame at the very end
        let mut noise = TrackObject::new(10, 50.0, 50.0, 0.0, 5);
        noise.label = ObjectStateLabel::Null as u32;
        trk.append(noise, false);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let engine = HypothesisEngine::new(HypothesisParams::default(), &vol, (0, 10));
        assert_eq!(engine.count_apoptosis(&trk), 4);
    }

    #[test]
    fn test_p_link_uses_visual_features_when_present() {
        let mm = dummy_motion_model();
        let mut o1 = TrackObject::new(1, 50.0, 50.0, 0.0, 0);
        o1.features = nalgebra::DVector::from_vec(vec![1.0, 0.0]);
        let mut o2_same = TrackObject::new(2, 55.0, 50.0, 0.0, 1);
        o2_same.features = nalgebra::DVector::from_vec(vec![1.0, 0.0]);
        let mut o2_diff = TrackObject::new(3, 55.0, 50.0, 0.0, 1);
        o2_diff.features = nalgebra::DVector::from_vec(vec![0.0, 1.0]);

        let t1 = Tracklet::new(1, o1, 5, mm.clone());
        let t2_same = Tracklet::new(2, o2_same, 5, mm.clone());
        let t2_diff = Tracklet::new(3, o2_diff, 5, mm);

        let vol = ImagingVolume::new((0.0, 100.0), (0.0, 100.0), (0.0, 0.0));
        let engine = HypothesisEngine::new(HypothesisParams::default(), &vol, (0, 10));

        assert!(engine.p_link(&t1, &t2_same, 5.0, 1.0) > engine.p_link(&t1, &t2_diff, 5.0, 1.0));
    }

    #[test]
    fn test_scale_invariance_submicron_division() {
        // Verify that scaling all coordinates and spatial config parameters by 1e-3
        // (e.g. pixels -> millimeters/sub-microns) produces identical geometric splitting
        // and branch hypothesis generation.
        let run_at_scale = |s: f64| {
            let mm = dummy_motion_model();
            let mut mgr = TrackManager::new();

            // Mother at 50*s greedily linked to daughter 1 at 60*s -> 62*s
            let mut mother = Tracklet::new(1, TrackObject::new(1, 50.0 * s, 50.0 * s, 0.0, 0), 5, mm.clone());
            mother.append(TrackObject::new(2, 60.0 * s, 50.0 * s, 0.0, 1), false);
            mother.append(TrackObject::new(3, 62.0 * s, 50.0 * s, 0.0, 2), false);
            mgr.push_track(mother);

            // Daughter 2 on opposite side at 40*s -> 38*s
            let mut d2 = Tracklet::new(2, TrackObject::new(4, 40.0 * s, 50.0 * s, 0.0, 1), 5, mm);
            d2.append(TrackObject::new(5, 38.0 * s, 50.0 * s, 0.0, 2), false);
            mgr.push_track(d2);

            let vol = ImagingVolume::new((0.0, 100.0 * s), (0.0, 100.0 * s), (0.0, 0.0));
            let mut params = HypothesisParams::default();
            params.dist_thresh *= s;
            params.theta_dist *= s;
            params.lambda_dist *= s;
            params.lambda_link *= s;
            params.lambda_branch *= s;

            let mut engine = HypothesisEngine::new(params, &vol, (0, 5));
            let hyps = engine.create(&mut mgr);
            let branch_hyps: Vec<&Hypothesis> = hyps
                .iter()
                .filter(|h| h.hypothesis_type == HypothesisType::Branch)
                .collect();
            (mgr.num_tracks(), branch_hyps.len(), branch_hyps[0].probability)
        };

        let (n_px, nb_px, p_px) = run_at_scale(1.0);
        let (n_mm, nb_mm, p_mm) = run_at_scale(1e-3);

        assert_eq!(n_px, 3, "Mother should split at pixel scale");
        assert_eq!(n_mm, n_px, "Mother should split identically at 1e-3 scale");
        assert_eq!(nb_mm, nb_px, "Branch hypothesis count should be scale-invariant");
        assert!(
            (p_px - p_mm).abs() < 1e-3,
            "Branch log-likelihood should remain consistent across scales: px={p_px}, mm={p_mm}"
        );
    }
}
