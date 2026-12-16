//! Bayesian multi-object tracking engine.

use std::collections::HashMap;
use std::time::Instant;
use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::hyperbin::ObjectBin;
use crate::lap::{solve_partial_lap, LapEdge};
use crate::manager::TrackManager;
use crate::motion::MotionModel;
use crate::pdf::{
    gaussian_feature_bayes_factor, multivariate_gaussian_likelihood,
    precompute_gaussian_params,
};
use crate::tracklet::Tracklet;
use crate::types::{
    ImagingVolume, ObjectStateLabel, TrackObject, TrackingError, TrackingInfo,
    DEFAULT_ACCURACY, DEFAULT_FEATURE_CONCENTRATION, MAX_LOST, MAX_SEARCH_RADIUS, PROB_NOT_ASSIGN,
};

/// Configuration parameters for the BayesianTracker.
#[derive(Debug, Clone)]
pub struct TrackerConfig {
    /// Maximum search radius for candidate object linkage.
    pub max_search_radius: f64,
    /// Spatial integration bound around predicted position for erf CDF calculation.
    pub accuracy: f64,
    /// Probability of spatial non-assignment (clutter / background detection rate).
    pub prob_not_assign: f64,
    /// Concentration parameter ($\kappa$) for directional von Mises-Fisher visual feature likelihood.
    pub feature_concentration: f64,
    /// Maximum number of frames a track can remain lost before termination.
    pub max_lost: usize,
    /// Whether to evaluate Kalman motion prediction likelihoods.
    pub use_motion_features: bool,
    /// Whether to evaluate visual appearance feature likelihoods.
    pub use_visual_features: bool,
    /// Belief matrix computation mode (0 = Exact, 1 = Approximate local search).
    pub update_mode: usize,
    /// Biological constraint to prevent incorrect links from metaphase into anaphase.
    pub disallow_metaphase_anaphase_linking: bool,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            max_search_radius: MAX_SEARCH_RADIUS,
            accuracy: DEFAULT_ACCURACY,
            prob_not_assign: PROB_NOT_ASSIGN,
            feature_concentration: DEFAULT_FEATURE_CONCENTRATION,
            max_lost: MAX_LOST,
            use_motion_features: true,
            use_visual_features: false,
            update_mode: 0,
            disallow_metaphase_anaphase_linking: true,
        }
    }
}

/// Bayesian multi-object tracker coordinating state estimation, belief matrix computation, and track linkage.
#[derive(Debug, Clone)]
pub struct BayesianTracker {
    pub manager: TrackManager,
    pub volume: ImagingVolume,
    pub motion_model: MotionModel,
    pub config: TrackerConfig,
    pub statistics: TrackingInfo,

    frames: Vec<usize>,
    current_frame: usize,
    active_indices: Vec<usize>,
    initialised: bool,
    track_id_counter: usize,
    node_cursor: usize,
}

impl BayesianTracker {
    pub fn new(motion_model: MotionModel, config: TrackerConfig) -> Self {
        Self {
            manager: TrackManager::new(),
            volume: ImagingVolume::default(),
            motion_model,
            config,
            statistics: TrackingInfo::default(),
            frames: Vec::new(),
            current_frame: 0,
            active_indices: Vec::new(),
            initialised: false,
            track_id_counter: 1,
            node_cursor: 0,
        }
    }

    pub fn append(&mut self, objects: Vec<TrackObject>) {
        for obj in objects {
            self.volume.update(&obj.position());
            self.manager.push_node(obj);
        }
        self.initialised = false;
    }

    pub fn set_store_candidate_graph(&mut self, store: bool) {
        self.manager.store_candidate_graph = store;
    }

    fn next_track_id(&mut self) -> usize {
        let id = self.track_id_counter;
        self.track_id_counter += 1;
        id
    }

    /// Initializes tracking from the first frame of observations.
    pub fn initialise(&mut self) -> Result<(), TrackingError> {
        if self.manager.num_nodes() == 0 {
            self.statistics.error = TrackingError::EmptyQueue;
            return Err(TrackingError::EmptyQueue);
        }

        self.manager.sort_nodes();

        // Extract sorted unique frame numbers
        let mut frames: Vec<usize> = self.manager.graph_nodes.iter().map(|o| o.t).collect();
        frames.sort_unstable();
        frames.dedup();

        if frames.is_empty() {
            self.statistics.error = TrackingError::NoTracks;
            return Err(TrackingError::NoTracks);
        }

        // Validate frame continuity against max_lost
        let mut usable = false;
        for i in 1..frames.len() {
            if (frames[i] - frames[i - 1]) <= self.config.max_lost {
                usable = true;
                break;
            }
        }
        if frames.len() == 1 {
            usable = true;
        }

        if !usable {
            self.statistics.error = TrackingError::NoUseableFrames;
            return Err(TrackingError::NoUseableFrames);
        }

        self.frames = frames;
        self.current_frame = self.frames[0];
        self.node_cursor = 0;
        self.track_id_counter = 1;

        // Initialize first tracklets from objects in the first frame
        while self.node_cursor < self.manager.num_nodes()
            && self.manager.graph_nodes[self.node_cursor].t == self.current_frame
        {
            let obj = self.manager.graph_nodes[self.node_cursor].clone();
            let trk = Tracklet::new(
                self.next_track_id(),
                obj,
                self.config.max_lost,
                self.motion_model.clone(),
            );
            self.manager.push_track(trk);
            self.node_cursor += 1;
        }

        self.current_frame += 1;
        self.initialised = true;
        self.statistics.error = TrackingError::None;
        Ok(())
    }

    fn update_active(&mut self) {
        self.active_indices.clear();

        for i in 0..self.manager.tracks.len() {
            let trk = &mut self.manager.tracks[i];
            if !self.volume.inside(&trk.position()) {
                trk.set_lost();
                continue;
            }

            if trk.active() {
                self.active_indices.push(i);
            } else {
                trk.trim();
            }
        }
    }

    /// Advances the tracker by `n_steps` frames.
    pub fn step(&mut self, n_steps: usize) -> Result<TrackingInfo, TrackingError> {
        if n_steps == 0 {
            return Ok(self.statistics.clone());
        }

        if !self.initialised {
            self.initialise()?;
        }

        let step_start = Instant::now();
        let mut step = 0;
        let last_frame = *self.frames.last().unwrap_or(&0);

        while step < n_steps && self.current_frame <= last_frame {
            self.update_active();

            // Collect observations in current frame
            let mut new_objects = Vec::new();
            while self.node_cursor < self.manager.num_nodes()
                && self.manager.graph_nodes[self.node_cursor].t == self.current_frame
            {
                new_objects.push(self.manager.graph_nodes[self.node_cursor].clone());
                self.node_cursor += 1;
            }

            let n_active = self.active_indices.len();
            let n_obs = new_objects.len();

            // Handle empty frame
            if new_objects.is_empty() {
                for &idx in &self.active_indices {
                    self.manager.tracks[idx].append_dummy(self.config.use_motion_features);
                }
                step += 1;
                self.current_frame += 1;
                continue;
            }

            // Fast O(N) sparse path for Approximate mode when full candidate graph is not requested
            if self.config.update_mode == 1 && !self.manager.store_candidate_graph {
                self.step_approximate_sparse(&new_objects);
                step += 1;
                self.current_frame += 1;
                continue;
            }

            // Compute belief matrix: rows = (n_obs + 1), cols = n_active
            let mut belief = DMatrix::zeros(n_obs + 1, n_active);

            let t_belief = Instant::now();
            if self.config.update_mode == 1 {
                self.cost_approximate(&mut belief, &new_objects);
            } else {
                self.cost_exact(&mut belief, &new_objects);
            }
            self.statistics.t_update_belief = t_belief.elapsed().as_secs_f32() * 1000.0;

            // Store candidate graph edges if enabled
            if self.manager.store_candidate_graph {
                for (col, &trk_idx) in self.active_indices.iter().enumerate() {
                    let last_id = self.manager.tracks[trk_idx].track.last().unwrap().id;
                    for (row, new_obj) in new_objects.iter().enumerate() {
                        let score = belief[(row, col)];
                        self.manager.push_edge(last_id, new_obj.id, score, 0);
                    }
                }
            }

            // Link tracks with observations based on posterior belief
            let t_link = Instant::now();
            self.link(&belief, &new_objects);
            self.statistics.t_update_link = t_link.elapsed().as_secs_f32() * 1000.0;

            step += 1;
            self.current_frame += 1;
        }

        if self.current_frame > last_frame {
            self.statistics.complete = true;
            self.manager.finalise();
        }

        self.statistics.t_total_time += step_start.elapsed().as_secs_f32() * 1000.0;
        self.statistics.n_tracks = self.manager.num_tracks();
        self.statistics.n_active = self.active_indices.len();
        Ok(self.statistics.clone())
    }

    /// Computes local spatial clutter probability inside the reference box `(2 * accuracy)^D`
    /// given `n_near` observations within `max_search_radius` of the predicted track position.
    #[inline]
    fn local_clutter_prob(&self, n_near: usize, is_2d: bool) -> f64 {
        if n_near <= 1 {
            return 0.0;
        }
        let two_a = (2.0 * self.config.accuracy).max(1e-12);
        let r = self.config.max_search_radius.max(1e-12);
        let others = (n_near - 1) as f64;
        if is_2d {
            (others * two_a * two_a) / (std::f64::consts::PI * r * r)
        } else {
            (others * two_a * two_a * two_a) / ((4.0 / 3.0) * std::f64::consts::PI * r * r * r)
        }
    }

    /// Geometric prior survival/detection odds decay for tracks missing for `lost` consecutive frames.
    #[inline]
    fn lost_prior_weight(lost: usize) -> f64 {
        if lost == 0 {
            1.0
        } else {
            0.5_f64.powi(lost.min(30) as i32)
        }
    }

    /// Computes full exact belief matrix for all active tracks and candidate observations
    /// using closed-form symmetric categorical Bayesian updates (order-invariant).
    ///
    /// For each active tracklet $k$ and candidate observation $i \in \{0, \dots, M-1\}$:
    /// $$\Lambda_i = w_{\text{prior}}(\text{lost}_k) \times \lambda_i^{\text{motion}} \times \lambda_i^{\text{visual}}, \quad \Lambda_{\text{lost}} = 1.0$$
    ///
    /// The posterior distribution over mutually exclusive linkages is evaluated in $\mathcal{O}(M)$ time:
    /// $$P(H_i \mid Z) = \frac{\Lambda_i}{1.0 + \sum_j \Lambda_j}, \quad P(H_{\text{lost}} \mid Z) = \frac{1.0}{1.0 + \sum_j \Lambda_j}$$
    fn cost_exact(&self, belief: &mut DMatrix<f64>, new_objects: &[TrackObject]) {
        let n_obs = new_objects.len();
        if n_obs == 0 {
            for col in 0..self.active_indices.len() {
                belief[(0, col)] = 1.0;
            }
            return;
        }

        let obj_positions: Vec<[f64; 3]> = new_objects.iter().map(|o| [o.x, o.y, o.z]).collect();

        let is_2d = self.volume.is_2d();
        let p_not_assign_spatial = if is_2d {
            self.config.prob_not_assign.max(1e-99)
        } else {
            self.config.prob_not_assign.max(1e-99).powf(1.5).max(1e-99)
        };
        let r_sq = self.config.max_search_radius * self.config.max_search_radius;
        let col_len = n_obs + 1;

        let compute_col = |col: usize, col_slice: &mut [f64]| {
            let trk_idx = self.active_indices[col];
            let trk = &self.manager.tracks[trk_idx];

            let (gauss_params, last_label) = if self.config.use_motion_features {
                let pred = trk.predict();
                let label = trk.track.last().map(|o| o.label).unwrap_or(0);
                (
                    Some(precompute_gaussian_params(&pred, self.config.accuracy, is_2d)),
                    label,
                )
            } else {
                (None, 0)
            };

            let p_clutter = if let Some(ref gp) = gauss_params {
                let mut n_near = 0usize;
                for pos in &obj_positions {
                    let dx = pos[0] - gp.mu[0];
                    let dy = pos[1] - gp.mu[1];
                    let d2 = if is_2d {
                        dx * dx + dy * dy
                    } else {
                        let dz = pos[2] - gp.mu[2];
                        dx * dx + dy * dy + dz * dz
                    };
                    if d2 <= r_sq {
                        n_near += 1;
                    }
                }
                p_not_assign_spatial * (1.0 + self.local_clutter_prob(n_near, is_2d))
            } else {
                p_not_assign_spatial
            };
            let prior_w = Self::lost_prior_weight(trk.lost);

            let last_features = if self.config.use_visual_features {
                if !trk.feature_ema.is_empty() {
                    Some(trk.feature_ema.as_slice())
                } else {
                    Some(trk.track.last().unwrap().features.as_slice())
                }
            } else {
                None
            };

            let mut sum_lambda = 0.0;

            for (row, obj) in new_objects.iter().enumerate() {
                let mut ratio = prior_w;

                if let Some(ref gp) = gauss_params {
                    let mut prob_assign = multivariate_gaussian_likelihood(gp, &obj_positions[row]);

                    if self.config.disallow_metaphase_anaphase_linking
                        && (last_label == ObjectStateLabel::Metaphase as u32
                            || last_label == ObjectStateLabel::Prometaphase as u32)
                        && obj.label == ObjectStateLabel::Anaphase as u32
                    {
                        prob_assign = 0.0;
                    }

                    ratio *= prob_assign / p_clutter;
                }

                if let Some(lf) = last_features {
                    let ratio_visual = gaussian_feature_bayes_factor(
                        lf,
                        obj.features.as_slice(),
                        self.config.feature_concentration,
                    );
                    ratio *= ratio_visual;
                }

                col_slice[row] = ratio;
                sum_lambda += ratio;
            }

            let inv_s = 1.0 / (1.0 + sum_lambda);
            for v in col_slice.iter_mut().take(n_obs) {
                *v *= inv_s;
            }
            col_slice[n_obs] = inv_s;
        };

        // DMatrix is column-major, so chunks of `n_obs + 1` correspond directly to columns.
        if self.active_indices.len() >= 64 {
            belief
                .as_mut_slice()
                .par_chunks_exact_mut(col_len)
                .enumerate()
                .for_each(|(col, col_slice)| compute_col(col, col_slice));
        } else {
            belief
                .as_mut_slice()
                .chunks_exact_mut(col_len)
                .enumerate()
                .for_each(|(col, col_slice)| compute_col(col, col_slice));
        }
    }

    /// Computes approximate belief matrix restricted to neighboring spatial bins
    /// using closed-form symmetric categorical Bayesian updates (order-invariant).
    ///
    /// Candidates outside the local neighborhood $\mathcal{N}$ are assigned zero probability,
    /// while candidates inside $\mathcal{N}$ and the lost hypothesis are normalized in closed-form:
    /// $$S = 1.0 + \sum_{i \in \mathcal{N}} \Lambda_i$$
    /// $$P(H_i \mid Z) = \frac{\Lambda_i}{S} \; (i \in \mathcal{N}), \quad P(H_{\text{lost}} \mid Z) = \frac{1.0}{S}$$
    fn cost_approximate(&self, belief: &mut DMatrix<f64>, new_objects: &[TrackObject]) {
        let n_obs = new_objects.len();
        if n_obs == 0 {
            for col in 0..self.active_indices.len() {
                belief[(0, col)] = 1.0;
            }
            return;
        }

        let mut bin = ObjectBin::new(self.config.max_search_radius, 1.0);
        for (i, obj) in new_objects.iter().enumerate() {
            bin.add_object(&obj.position(), i);
        }

        let obj_positions: Vec<[f64; 3]> = new_objects.iter().map(|o| [o.x, o.y, o.z]).collect();

        let is_2d = self.volume.is_2d();
        let p_not_assign_spatial = if is_2d {
            self.config.prob_not_assign.max(1e-99)
        } else {
            self.config.prob_not_assign.max(1e-99).powf(1.5).max(1e-99)
        };
        let r_sq = self.config.max_search_radius * self.config.max_search_radius;

        for (col, &trk_idx) in self.active_indices.iter().enumerate() {
            let trk = &self.manager.tracks[trk_idx];

            let (gauss_params, last_label, query_pos) = if self.config.use_motion_features {
                let pred = trk.predict();
                let label = trk.track.last().map(|o| o.label).unwrap_or(0);
                let pred_pos = pred.position();
                (
                    Some(precompute_gaussian_params(&pred, self.config.accuracy, is_2d)),
                    label,
                    pred_pos,
                )
            } else {
                (None, 0, trk.position())
            };

            let neighbors = bin.get_near(&query_pos);

            if neighbors.is_empty() {
                for r in 0..n_obs {
                    belief[(r, col)] = 0.0;
                }
                belief[(n_obs, col)] = 1.0;
                continue;
            }

            let p_clutter = if let Some(ref gp) = gauss_params {
                let mut n_near = 0usize;
                for &idx in &neighbors {
                    let pos = &obj_positions[idx];
                    let dx = pos[0] - gp.mu[0];
                    let dy = pos[1] - gp.mu[1];
                    let d2 = if is_2d {
                        dx * dx + dy * dy
                    } else {
                        let dz = pos[2] - gp.mu[2];
                        dx * dx + dy * dy + dz * dz
                    };
                    if d2 <= r_sq {
                        n_near += 1;
                    }
                }
                p_not_assign_spatial * (1.0 + self.local_clutter_prob(n_near, is_2d))
            } else {
                p_not_assign_spatial
            };
            let prior_w = Self::lost_prior_weight(trk.lost);

            let last_features = if self.config.use_visual_features {
                if !trk.feature_ema.is_empty() {
                    Some(trk.feature_ema.as_slice())
                } else {
                    Some(trk.track.last().unwrap().features.as_slice())
                }
            } else {
                None
            };

            // Clear column
            for r in 0..n_obs {
                belief[(r, col)] = 0.0;
            }

            let mut sum_lambda = 0.0;

            for &idx in &neighbors {
                let obj = &new_objects[idx];
                let mut ratio = prior_w;

                if let Some(ref gp) = gauss_params {
                    let mut prob_assign = multivariate_gaussian_likelihood(gp, &obj_positions[idx]);

                    if self.config.disallow_metaphase_anaphase_linking
                        && (last_label == ObjectStateLabel::Metaphase as u32
                            || last_label == ObjectStateLabel::Prometaphase as u32)
                        && obj.label == ObjectStateLabel::Anaphase as u32
                    {
                        prob_assign = 0.0;
                    }

                    ratio *= prob_assign / p_clutter;
                }

                if let Some(lf) = last_features {
                    let ratio_visual = gaussian_feature_bayes_factor(
                        lf,
                        obj.features.as_slice(),
                        self.config.feature_concentration,
                    );
                    ratio *= ratio_visual;
                }

                belief[(idx, col)] = ratio;
                sum_lambda += ratio;
            }

            let s = 1.0 + sum_lambda;
            let inv_s = 1.0 / s;

            for &idx in &neighbors {
                belief[(idx, col)] *= inv_s;
            }
            belief[(n_obs, col)] = 1.0 * inv_s;
        }
    }

    /// Sparse O(N) belief evaluation + LAP linking for Approximate update mode,
    /// avoiding dense `O(N_obs * N_active)` matrix allocation and scanning.
    fn step_approximate_sparse(&mut self, new_objects: &[TrackObject]) {
        let n_active = self.active_indices.len();
        let n_obs = new_objects.len();

        let t_belief = Instant::now();
        let mut bin = ObjectBin::new(self.config.max_search_radius, 1.0);
        for (i, obj) in new_objects.iter().enumerate() {
            bin.add_object(&obj.position(), i);
        }

        let obj_positions: Vec<[f64; 3]> = new_objects.iter().map(|o| [o.x, o.y, o.z]).collect();

        let is_2d = self.volume.is_2d();
        let p_not_assign_spatial = if is_2d {
            self.config.prob_not_assign.max(1e-99)
        } else {
            self.config.prob_not_assign.max(1e-99).powf(1.5).max(1e-99)
        };
        let max_r = self.config.max_search_radius;
        let r_sq = max_r * max_r;

        let col_results: Vec<(f64, Option<usize>, Vec<(LapEdge, f64)>)> = {
            // Per-column result: (inv_s = p_lost, best_obs_if_gt_lost, Vec<(LapEdge, ratio)>)
            let eval_col = |col: usize| -> (f64, Option<usize>, Vec<(LapEdge, f64)>) {
                let trk_idx = self.active_indices[col];
                let trk = &self.manager.tracks[trk_idx];

                let (gauss_params, last_label, query_pos) = if self.config.use_motion_features {
                    let pred = trk.predict();
                    let label = trk.track.last().map(|o| o.label).unwrap_or(0);
                    let pred_pos = pred.position();
                    (
                        Some(precompute_gaussian_params(&pred, self.config.accuracy, is_2d)),
                        label,
                        pred_pos,
                    )
                } else {
                    (None, 0, trk.position())
                };

                let neighbors = bin.get_near(&query_pos);
                if neighbors.is_empty() {
                    return (1.0, None, Vec::new());
                }

                let p_clutter = if let Some(ref gp) = gauss_params {
                    let mut n_near = 0usize;
                    for &idx in &neighbors {
                        let pos = &obj_positions[idx];
                        let dx = pos[0] - gp.mu[0];
                        let dy = pos[1] - gp.mu[1];
                        let d2 = if is_2d {
                            dx * dx + dy * dy
                        } else {
                            let dz = pos[2] - gp.mu[2];
                            dx * dx + dy * dy + dz * dz
                        };
                        if d2 <= r_sq {
                            n_near += 1;
                        }
                    }
                    p_not_assign_spatial * (1.0 + self.local_clutter_prob(n_near, is_2d))
                } else {
                    p_not_assign_spatial
                };
                let prior_w = Self::lost_prior_weight(trk.lost);

                let last_features = if self.config.use_visual_features {
                    if !trk.feature_ema.is_empty() {
                        Some(trk.feature_ema.as_slice())
                    } else {
                        Some(trk.track.last().unwrap().features.as_slice())
                    }
                } else {
                    None
                };

                let mut sum_lambda = 0.0;
                let mut col_edges: Vec<(LapEdge, f64)> = Vec::new();
                let mut best_obs: Option<usize> = None;
                let mut best_ratio = 1.0; // threshold > 1.0 corresponds to p_obs > p_lost

                for &idx in &neighbors {
                    let obj = &new_objects[idx];
                    let mut ratio = prior_w;

                    if let Some(ref gp) = gauss_params {
                        let mut prob_assign =
                            multivariate_gaussian_likelihood(gp, &obj_positions[idx]);

                        if self.config.disallow_metaphase_anaphase_linking
                            && (last_label == ObjectStateLabel::Metaphase as u32
                                || last_label == ObjectStateLabel::Prometaphase as u32)
                            && obj.label == ObjectStateLabel::Anaphase as u32
                        {
                            prob_assign = 0.0;
                        }

                        ratio *= prob_assign / p_clutter;
                    }

                    if let Some(lf) = last_features {
                        let ratio_visual = gaussian_feature_bayes_factor(
                            lf,
                            obj.features.as_slice(),
                            self.config.feature_concentration,
                        );
                        ratio *= ratio_visual;
                    }

                    sum_lambda += ratio;

                    // p_obs > p_lost <=> ratio > 1.0
                    if ratio > 1.0 {
                        let dist = (query_pos - obj.position()).norm();
                        if dist <= max_r {
                            col_edges.push((
                                LapEdge {
                                    track: col,
                                    obs: idx,
                                    obs_pos: obj_positions[idx],
                                    delta_cost: -ratio.ln(),
                                },
                                ratio,
                            ));
                            if ratio > best_ratio {
                                best_ratio = ratio;
                                best_obs = Some(idx);
                            }
                        }
                    }
                }

                let inv_s = 1.0 / (1.0 + sum_lambda);
                (inv_s, best_obs, col_edges)
            };

            if n_active >= 64 {
                (0..n_active).into_par_iter().map(eval_col).collect()
            } else {
                (0..n_active).map(eval_col).collect()
            }
        };
        self.statistics.t_update_belief = t_belief.elapsed().as_secs_f32() * 1000.0;

        let t_link = Instant::now();
        let mut edges: Vec<LapEdge> = Vec::with_capacity(n_active * 2);
        let mut top_choice_counts: HashMap<usize, usize> = HashMap::new();

        for (_, best_obs, col_edges) in &col_results {
            if let Some(obs_idx) = *best_obs {
                *top_choice_counts.entry(obs_idx).or_insert(0) += 1;
            }
            for (edge, _) in col_edges {
                edges.push(*edge);
            }
        }

        self.statistics.n_conflicts += top_choice_counts.values().filter(|&&c| c > 1).count();

        let assignment = solve_partial_lap(n_active, n_obs, &edges);
        let mut matched_obs = vec![false; n_obs];

        for (col, &trk_idx) in self.active_indices.iter().enumerate() {
            let (inv_s, _, ref col_edges) = col_results[col];
            if let Some(obj_idx) = assignment[col] {
                self.manager.tracks[trk_idx]
                    .append(new_objects[obj_idx].clone(), self.config.use_motion_features);
                matched_obs[obj_idx] = true;
                let ratio = col_edges
                    .iter()
                    .find(|(e, _)| e.obs == obj_idx)
                    .map(|(_, r)| *r)
                    .unwrap_or(1.0);
                self.statistics.p_link = (ratio * inv_s) as f32;
            } else {
                self.manager.tracks[trk_idx].append_dummy(self.config.use_motion_features);
                self.statistics.n_lost += 1;
                self.statistics.p_lost = inv_s as f32;
            }
        }

        for (obj_idx, obj) in new_objects.iter().enumerate() {
            if !matched_obs[obj_idx] {
                let new_trk = Tracklet::new(
                    self.next_track_id(),
                    obj.clone(),
                    self.config.max_lost,
                    self.motion_model.clone(),
                );
                self.manager.push_track(new_trk);
            }
        }
        self.statistics.t_update_link = t_link.elapsed().as_secs_f32() * 1000.0;
    }

    /// Associates tracks with observations via optimal 1-to-1 Linear Assignment (LAP)
    /// over negative log-likelihood ratios, with explicit per-track lost options.
    fn link(&mut self, belief: &DMatrix<f64>, new_objects: &[TrackObject]) {
        let n_active = self.active_indices.len();
        let n_obs = new_objects.len();

        let mut edges: Vec<LapEdge> = Vec::with_capacity(n_active * 2);
        let mut top_choice_counts: HashMap<usize, usize> = HashMap::new();

        for (col, &trk_idx) in self.active_indices.iter().enumerate() {
            let p_lost = belief[(n_obs, col)].max(1e-300);
            let trk = &self.manager.tracks[trk_idx];
            let gate_pos = if self.config.use_motion_features {
                trk.predict().position()
            } else {
                trk.position()
            };

            let mut best_obs: Option<usize> = None;
            let mut best_prob = p_lost;

            for (row, obj) in new_objects.iter().enumerate() {
                let p_obs = belief[(row, col)];
                if p_obs > p_lost {
                    let dist = (gate_pos - obj.position()).norm();
                    if dist <= self.config.max_search_radius {
                        edges.push(LapEdge {
                            track: col,
                            obs: row,
                            obs_pos: [obj.x, obj.y, obj.z],
                            delta_cost: -(p_obs / p_lost).ln(),
                        });
                        if p_obs > best_prob {
                            best_prob = p_obs;
                            best_obs = Some(row);
                        }
                    }
                }
            }

            if let Some(obs_idx) = best_obs {
                *top_choice_counts.entry(obs_idx).or_insert(0) += 1;
            }
        }

        self.statistics.n_conflicts += top_choice_counts.values().filter(|&&c| c > 1).count();

        let assignment = solve_partial_lap(n_active, n_obs, &edges);
        let mut matched_obs = vec![false; n_obs];

        for (col, &trk_idx) in self.active_indices.iter().enumerate() {
            if let Some(obj_idx) = assignment[col] {
                self.manager.tracks[trk_idx]
                    .append(new_objects[obj_idx].clone(), self.config.use_motion_features);
                matched_obs[obj_idx] = true;
                self.statistics.p_link = belief[(obj_idx, col)] as f32;
            } else {
                self.manager.tracks[trk_idx].append_dummy(self.config.use_motion_features);
                self.statistics.n_lost += 1;
                self.statistics.p_lost = belief[(n_obs, col)] as f32;
            }
        }

        // Unmatched observations initialize new tracklets
        for (obj_idx, obj) in new_objects.iter().enumerate() {
            if !matched_obs[obj_idx] {
                let new_trk = Tracklet::new(
                    self.next_track_id(),
                    obj.clone(),
                    self.config.max_lost,
                    self.motion_model.clone(),
                );
                self.manager.push_track(new_trk);
            }
        }
    }

    /// Runs tracking to completion across all ingested frames.
    pub fn track_all(&mut self) -> Result<TrackingInfo, TrackingError> {
        if !self.initialised {
            self.initialise()?;
        }
        let first = *self.frames.first().unwrap_or(&0);
        let last = *self.frames.last().unwrap_or(&0);
        let total_span = if last >= first { last - first + 1 } else { 1 };
        self.step(total_span + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    fn test_motion_model() -> MotionModel {
        // 6 states: x, y, z, vx, vy, vz; 3 measurements: x, y, z
        let mut a = DMatrix::identity(6, 6);
        a[(0, 3)] = 1.0;
        a[(1, 4)] = 1.0;
        a[(2, 5)] = 1.0;

        let mut h = DMatrix::zeros(3, 6);
        h[(0, 0)] = 1.0;
        h[(1, 1)] = 1.0;
        h[(2, 2)] = 1.0;

        let p = DMatrix::identity(6, 6) * 10.0;
        let r = DMatrix::identity(3, 3) * 0.1;
        let q = DMatrix::identity(6, 6) * 0.1;

        MotionModel::new(a, h, p, r, q)
    }

    #[test]
    fn test_simple_tracker_synthetic() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        // Create linear trajectory of 5 observations across 5 frames
        let mut objects = Vec::new();
        for t in 0..5 {
            let obj = TrackObject::new(t as i64, 10.0 + (t as f64) * 2.0, 10.0, 0.0, t);
            objects.push(obj);
        }

        tracker.append(objects);
        let info = tracker.track_all().expect("Tracking should succeed");

        assert_eq!(info.n_tracks, 1);
        assert_eq!(tracker.manager.tracks.len(), 1);
        assert_eq!(tracker.manager.tracks[0].length(), 5);
        assert_eq!(tracker.manager.tracks[0].track.last().unwrap().t, 4);
    }

    #[test]
    fn test_tracker_with_missing_frame_dummy_insertion() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        // Trajectory with missing frame at t = 2 (frames: 0, 1, 3)
        let mut objects = Vec::new();
        objects.push(TrackObject::new(10, 10.0, 10.0, 0.0, 0));
        objects.push(TrackObject::new(11, 12.0, 10.0, 0.0, 1));
        objects.push(TrackObject::new(12, 16.0, 10.0, 0.0, 3));

        tracker.append(objects);
        let info = tracker.track_all().expect("Tracking should succeed");

        assert_eq!(info.n_tracks, 1);
        let trk = &tracker.manager.tracks[0];
        // Length should be 4: frame 0, frame 1, dummy in frame 2, frame 3
        assert_eq!(trk.length(), 4);
        assert!(trk.track[2].dummy);
        assert_eq!(trk.track[2].t, 2);
    }

    #[test]
    fn test_cost_exact_permutation_symmetry() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        // Ingest objects across frame 0 and 1
        let obj0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        let dummy_f1 = TrackObject::new(99, 10.0, 10.0, 0.0, 1);
        tracker.append(vec![obj0, dummy_f1]);
        tracker.initialise().unwrap();
        tracker.update_active();

        assert_eq!(tracker.active_indices.len(), 1);

        // Frame 1 has two identical candidates at equal distance
        let obj_a = TrackObject::new(2, 11.0, 10.0, 0.0, 1);
        let obj_b = TrackObject::new(3, 11.0, 10.0, 0.0, 1);

        let mut belief_ab = DMatrix::zeros(3, 1);
        tracker.cost_exact(&mut belief_ab, &[obj_a.clone(), obj_b.clone()]);

        // Assert exact symmetry between identical candidates
        assert!(
            (belief_ab[(0, 0)] - belief_ab[(1, 0)]).abs() < 1e-12,
            "Candidates A and B must receive equal probabilities! Got A={}, B={}",
            belief_ab[(0, 0)],
            belief_ab[(1, 0)]
        );

        // Assert sum to 1.0
        let total_ab = belief_ab[(0, 0)] + belief_ab[(1, 0)] + belief_ab[(2, 0)];
        assert!((total_ab - 1.0).abs() < 1e-12);

        // Test reversed order: B then A
        let mut belief_ba = DMatrix::zeros(3, 1);
        tracker.cost_exact(&mut belief_ba, &[obj_b, obj_a]);

        assert!((belief_ba[(0, 0)] - belief_ab[(0, 0)]).abs() < 1e-12);
        assert!((belief_ba[(1, 0)] - belief_ab[(1, 0)]).abs() < 1e-12);
        assert!((belief_ba[(2, 0)] - belief_ab[(2, 0)]).abs() < 1e-12);
    }

    #[test]
    fn test_cost_approximate_permutation_symmetry() {
        let mm = test_motion_model();
        let mut cfg = TrackerConfig::default();
        cfg.update_mode = 1; // Approximate
        let mut tracker = BayesianTracker::new(mm, cfg);

        let obj0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        let dummy_f1 = TrackObject::new(99, 10.0, 10.0, 0.0, 1);
        tracker.append(vec![obj0, dummy_f1]);
        tracker.initialise().unwrap();
        tracker.update_active();

        assert_eq!(tracker.active_indices.len(), 1);

        let obj_a = TrackObject::new(2, 11.0, 10.0, 0.0, 1);
        let obj_b = TrackObject::new(3, 11.0, 10.0, 0.0, 1);

        let mut belief = DMatrix::zeros(3, 1);
        tracker.cost_approximate(&mut belief, &[obj_a, obj_b]);

        assert!(
            (belief[(0, 0)] - belief[(1, 0)]).abs() < 1e-12,
            "Approximate update must be symmetric! Got A={}, B={}",
            belief[(0, 0)],
            belief[(1, 0)]
        );

        let total = belief[(0, 0)] + belief[(1, 0)] + belief[(2, 0)];
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_visual_only_tracking_links_matching_features() {
        let mm = test_motion_model();
        let mut cfg = TrackerConfig::default();
        cfg.use_motion_features = false;
        cfg.use_visual_features = true;
        cfg.feature_concentration = 5.0;
        let mut tracker = BayesianTracker::new(mm, cfg);

        let mut obj0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        obj0.features = nalgebra::DVector::from_vec(vec![1.0, 0.0]);
        let mut obj1 = TrackObject::new(2, 12.0, 10.0, 0.0, 1);
        obj1.features = nalgebra::DVector::from_vec(vec![1.0, 0.0]);

        tracker.append(vec![obj0, obj1]);
        let info = tracker.track_all().expect("Visual-only tracking should succeed");

        assert_eq!(info.n_tracks, 1);
        assert_eq!(tracker.manager.tracks[0].length(), 2);
    }

    #[test]
    fn test_max_search_radius_rejection_does_not_drop_observation() {
        let mm = test_motion_model();
        let mut cfg = TrackerConfig::default();
        cfg.max_search_radius = 5.0;
        // Very small prob_not_assign so the distant observation still wins belief over lost,
        // exercising the max_search_radius rejection branch in link().
        cfg.prob_not_assign = 1e-90;
        let mut tracker = BayesianTracker::new(mm, cfg);

        let obj0 = TrackObject::new(1, 0.0, 0.0, 0.0, 0);
        let obj1 = TrackObject::new(2, 20.0, 0.0, 0.0, 1); // dist = 20 > max_search_radius (5)
        tracker.append(vec![obj0, obj1]);
        let info = tracker.track_all().expect("Tracking should succeed");

        assert_eq!(info.n_tracks, 2, "Rejected observation must start a new tracklet instead of being dropped");
        let all_ids: std::collections::HashSet<i64> = tracker
            .manager
            .tracks
            .iter()
            .flat_map(|t| t.track.iter().filter(|o| !o.dummy).map(|o| o.id))
            .collect();
        assert!(all_ids.contains(&1));
        assert!(all_ids.contains(&2));
    }

    #[test]
    fn test_prometaphase_to_anaphase_linking_blocked() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        let mut obj0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        obj0.label = ObjectStateLabel::Prometaphase as u32;
        let mut obj1 = TrackObject::new(2, 10.0, 10.0, 0.0, 1);
        obj1.label = ObjectStateLabel::Anaphase as u32;

        tracker.append(vec![obj0, obj1]);
        let info = tracker.track_all().expect("Tracking should succeed");

        assert_eq!(info.n_tracks, 2, "Prometaphase -> Anaphase should not link directly");
    }

    #[test]
    fn test_lap_conflict_resolution_prevents_fragmentation() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        // Frame 0: T1 at x=0, T2 at x=6
        // Frame 1: O1 at x=1 (closest to T1, also closest to T2? Wait: dist(T1,O1)=1, dist(T2,O1)=5)
        // Make both T1 and T2 closest to O1 (at x=3.5):
        //   T1 at x=0.0, T2 at x=5.0
        //   O1 at x=3.0 (dist to T1 = 3.0, dist to T2 = 2.0 -> closest for BOTH T1 and T2!)
        //   O2 at x=-3.5 (dist to T1 = 3.5 -> second-best for T1; dist to T2 = 8.5 -> far from T2)
        // Greedy argmax would link T2->O1, leave T1 lost, and start a 3rd tracklet for O2!
        // Optimal LAP links T2->O1 and falls back T1->O2 -> 2 clean tracks, 0 fragmentation!
        let objs = vec![
            TrackObject::new(1, 0.0, 0.0, 0.0, 0),
            TrackObject::new(2, 5.0, 0.0, 0.0, 0),
            TrackObject::new(3, 3.0, 0.0, 0.0, 1),
            TrackObject::new(4, -3.5, 0.0, 0.0, 1),
        ];

        tracker.append(objs);
        let info = tracker.track_all().expect("Tracking should succeed");

        assert_eq!(info.n_tracks, 2, "LAP should resolve conflict without creating a 3rd fragment");
        assert_eq!(tracker.manager.tracks[0].length(), 2);
        assert_eq!(tracker.manager.tracks[1].length(), 2);
        assert_eq!(tracker.manager.tracks[0].track[1].id, 4);
        assert_eq!(tracker.manager.tracks[1].track[1].id, 3);
    }

    #[test]
    fn test_approximate_sparse_matches_exact() {
        let objs = vec![
            TrackObject::new(1, 10.0, 10.0, 0.0, 0),
            TrackObject::new(2, 80.0, 80.0, 0.0, 0),
            TrackObject::new(3, 12.0, 11.0, 0.0, 1),
            TrackObject::new(4, 82.0, 79.0, 0.0, 1),
            TrackObject::new(5, 14.0, 12.0, 0.0, 2),
            TrackObject::new(6, 84.0, 78.0, 0.0, 2),
        ];

        let mut exact_tracker = BayesianTracker::new(test_motion_model(), TrackerConfig::default());
        exact_tracker.append(objs.clone());
        exact_tracker.track_all().unwrap();

        let mut approx_cfg = TrackerConfig::default();
        approx_cfg.update_mode = 1;
        let mut approx_tracker = BayesianTracker::new(test_motion_model(), approx_cfg);
        approx_tracker.append(objs);
        approx_tracker.track_all().unwrap();

        assert_eq!(exact_tracker.manager.tracks.len(), approx_tracker.manager.tracks.len());
        for (te, ta) in exact_tracker
            .manager
            .tracks
            .iter()
            .zip(approx_tracker.manager.tracks.iter())
        {
            let ids_e: Vec<i64> = te.track.iter().map(|o| o.id).collect();
            let ids_a: Vec<i64> = ta.track.iter().map(|o| o.id).collect();
            assert_eq!(ids_e, ids_a);
        }
    }

    #[test]
    fn test_lost_prior_and_local_clutter_adjust_posterior() {
        let mm = test_motion_model();
        let mut tracker = BayesianTracker::new(mm, TrackerConfig::default());

        let t0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        let dummy_f1 = TrackObject::new(99, 10.0, 10.0, 0.0, 1);
        tracker.append(vec![t0, dummy_f1]);
        tracker.initialise().unwrap();
        tracker.update_active();

        let obs = TrackObject::new(2, 11.0, 10.0, 0.0, 1);

        // Active track (lost = 0) vs lost track (lost = 2) at the same position
        let mut belief_active = DMatrix::zeros(2, 1);
        tracker.cost_exact(&mut belief_active, &[obs.clone()]);

        tracker.manager.tracks[0].lost = 2;
        let mut belief_lost = DMatrix::zeros(2, 1);
        tracker.cost_exact(&mut belief_lost, &[obs.clone()]);

        assert!(
            belief_active[(0, 0)] > belief_lost[(0, 0)],
            "Lost track must have lower link posterior than active track: active={}, lost={}",
            belief_active[(0, 0)],
            belief_lost[(0, 0)]
        );

        // Isolated candidate vs crowded neighborhood (higher local clutter lowers link odds)
        tracker.manager.tracks[0].lost = 0;
        let mut crowded = vec![obs];
        for i in 0..10 {
            crowded.push(TrackObject::new(10 + i, 25.0 + (i as f64), 25.0, 0.0, 1));
        }
        let mut belief_crowded = DMatrix::zeros(crowded.len() + 1, 1);
        tracker.cost_exact(&mut belief_crowded, &crowded);
        assert!(
            belief_active[(0, 0)] > belief_crowded[(0, 0)],
            "Crowded local clutter must reduce link posterior: isolated={}, crowded={}",
            belief_active[(0, 0)],
            belief_crowded[(0, 0)]
        );
    }

    #[test]
    fn test_visual_feature_ema_preserves_scale_and_rejects_mismatch() {
        let mm = test_motion_model();
        let mut cfg = TrackerConfig::default();
        cfg.use_motion_features = false;
        cfg.use_visual_features = true;
        cfg.feature_concentration = 2.0;

        // 1. High-magnitude identical features ([3.0, 3.0, 3.0]) must link cleanly
        //    (previously L2-normalizing feature_ema penalized identical bright/large cells).
        let mut tracker = BayesianTracker::new(mm.clone(), cfg.clone());
        let mut obj0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        obj0.features = nalgebra::DVector::from_vec(vec![3.0, 3.0, 3.0]);
        let mut obj1 = TrackObject::new(2, 12.0, 10.0, 0.0, 1);
        obj1.features = nalgebra::DVector::from_vec(vec![3.0, 3.0, 3.0]);
        tracker.append(vec![obj0, obj1]);
        let info = tracker.track_all().unwrap();
        assert_eq!(info.n_tracks, 1, "Identical high-magnitude features must link");
        assert!((tracker.manager.tracks[0].feature_ema[0] - 3.0).abs() < 1e-12);

        // 2. Strongly mismatched 1D scalar features ([0.1] vs [3.0]) must NOT link in visual-only mode
        //    (previously L2-normalization collapsed both to [+1.0] and /p_not_assign inflated by 100x).
        let mut tracker_mm = BayesianTracker::new(mm, cfg);
        let mut a0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        a0.features = nalgebra::DVector::from_vec(vec![0.1]);
        let mut a1 = TrackObject::new(2, 10.5, 10.0, 0.0, 1);
        a1.features = nalgebra::DVector::from_vec(vec![3.0]);
        tracker_mm.append(vec![a0, a1]);
        let info_mm = tracker_mm.track_all().unwrap();
        assert_eq!(info_mm.n_tracks, 2, "Mismatched 1D scalar features must not link");
    }
}
