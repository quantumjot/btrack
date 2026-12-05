//! Tracklet and graph manager.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::hypothesis::Hypothesis;
use crate::pdf::cosine_similarity;
use crate::tracklet::Tracklet;
use crate::types::{HypothesisType, ObjectStateLabel, TrackObject};

/// Directed graph edge representation for candidate linkages.
#[derive(Debug, Clone)]
pub struct GraphEdge {
    pub source: i64,
    pub target: i64,
    pub score: f64,
    pub edge_type: u32,
}

/// Node in lineage tree for generation depth and root calculation.
#[derive(Debug, Clone)]
struct LineageTreeNode {
    track_id: usize,
    depth: usize,
}

/// TrackManager manages the pool of raw observations, active/lost tracklets, and graph edges.
#[derive(Debug, Clone, Default)]
pub struct TrackManager {
    pub graph_nodes: Vec<TrackObject>,
    pub tracks: Vec<Tracklet>,
    pub dummies: Vec<TrackObject>,
    pub graph_edges: Vec<GraphEdge>,
    pub store_candidate_graph: bool,
}

impl TrackManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.graph_nodes.clear();
        self.tracks.clear();
        self.dummies.clear();
        self.graph_edges.clear();
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.graph_nodes.len()
    }

    #[inline]
    pub fn num_tracks(&self) -> usize {
        self.tracks.len()
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.graph_edges.len()
    }

    pub fn push_node(&mut self, obj: TrackObject) {
        self.graph_nodes.push(obj);
    }

    pub fn push_track(&mut self, trk: Tracklet) {
        self.tracks.push(trk);
    }

    pub fn push_edge(&mut self, source: i64, target: i64, score: f64, edge_type: u32) {
        if self.store_candidate_graph {
            self.graph_edges.push(GraphEdge {
                source,
                target,
                score,
                edge_type,
            });
        }
    }

    /// Sorts input graph nodes chronologically by frame number `t`.
    pub fn sort_nodes(&mut self) {
        self.graph_nodes.sort_by_key(|obj| obj.t);
    }

    pub fn get_track_by_id(&self, id: usize) -> Option<&Tracklet> {
        self.tracks.iter().find(|t| t.id == id)
    }

    pub fn get_track_by_id_mut(&mut self, id: usize) -> Option<&mut Tracklet> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    /// Builds lineage trees, computing generational depths and assigning root track IDs.
    pub fn build_trees(&mut self) {
        let mut used = HashSet::new();

        // Sort tracks by start time
        self.tracks.sort_by_key(|t| t.track.first().map(|o| o.t).unwrap_or(0));

        let id_to_idx: HashMap<usize, usize> = self
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id, i))
            .collect();
        let track_ids: Vec<usize> = self.tracks.iter().map(|t| t.id).collect();

        for root_id in track_ids {
            if used.contains(&root_id) {
                continue;
            }

            let mut queue = VecDeque::new();
            queue.push_back(LineageTreeNode {
                track_id: root_id,
                depth: 0,
            });
            used.insert(root_id);

            while let Some(node) = queue.pop_front() {
                let (child_one, child_two) = id_to_idx
                    .get(&node.track_id)
                    .map(|&idx| {
                        let t = &self.tracks[idx];
                        if t.has_children() {
                            (t.child_one, t.child_two)
                        } else {
                            (0, 0)
                        }
                    })
                    .unwrap_or((0, 0));

                if child_one != 0 && child_two != 0 {
                    let child_depth = node.depth + 1;

                    if let Some(&idx) = id_to_idx.get(&child_one) {
                        self.tracks[idx].root = root_id;
                        self.tracks[idx].generation = child_depth;
                    }
                    if let Some(&idx) = id_to_idx.get(&child_two) {
                        self.tracks[idx].root = root_id;
                        self.tracks[idx].generation = child_depth;
                    }

                    queue.push_back(LineageTreeNode {
                        track_id: child_one,
                        depth: child_depth,
                    });
                    queue.push_back(LineageTreeNode {
                        track_id: child_two,
                        depth: child_depth,
                    });

                    used.insert(child_one);
                    used.insert(child_two);
                }
            }
        }
    }

    /// Finalizes all tracks by trimming trailing dummies, assigning unique negative IDs to dummy objects,
    /// and verifying root/parent references.
    pub fn finalise(&mut self) {
        let mut dummy_id: i64 = -1;
        self.dummies.clear();

        for trk in self.tracks.iter_mut() {
            trk.trim();
            trk.smooth();

            for obj in trk.track.iter_mut() {
                if obj.dummy {
                    obj.id = dummy_id;
                    dummy_id -= 1;
                    self.dummies.push(obj.clone());
                }
            }

            if trk.root == 0 {
                trk.root = trk.id;
            }
            if trk.parent == 0 {
                trk.parent = trk.id;
            }
        }
    }

    /// Splits tracklets at internal anomalies before global MILP optimization so Stage 2 can
    /// re-solve ambiguous crossings or divisions:
    /// * Forbidden mitotic transitions (`Metaphase`/`Prometaphase` -> `Anaphase`)
    /// * Severe visual feature inversions between consecutive real observations (`cosine_similarity < 0.25`,
    ///   i.e. raw cosine `< -0.5`) when appearance features are present.
    ///
    /// Returns the number of splits performed.
    pub fn split_ambiguous_tracks(&mut self) -> usize {
        let mut max_id = self.tracks.iter().map(|t| t.id).max().unwrap_or(0);
        let mut new_tracks: Vec<Tracklet> = Vec::with_capacity(self.tracks.len());
        let mut total_splits = 0usize;

        for trk in self.tracks.drain(..) {
            if trk.track.len() < 2 {
                new_tracks.push(trk);
                continue;
            }

            let mut split_points: Vec<usize> = Vec::new();
            let mut prev_real_idx: Option<usize> = None;

            for i in 0..trk.track.len() {
                if trk.track[i].dummy {
                    continue;
                }
                if let Some(p_idx) = prev_real_idx {
                    let prev_obj = &trk.track[p_idx];
                    let curr_obj = &trk.track[i];

                    let forbidden_mitosis = (prev_obj.label == ObjectStateLabel::Metaphase as u32
                        || prev_obj.label == ObjectStateLabel::Prometaphase as u32)
                        && curr_obj.label == ObjectStateLabel::Anaphase as u32;

                    let visual_inversion = !prev_obj.features.is_empty()
                        && prev_obj.features.len() == curr_obj.features.len()
                        && cosine_similarity(
                            prev_obj.features.as_slice(),
                            curr_obj.features.as_slice(),
                        ) < 0.25;

                    if forbidden_mitosis || visual_inversion {
                        split_points.push(i);
                    }
                }
                prev_real_idx = Some(i);
            }

            if split_points.is_empty() {
                new_tracks.push(trk);
                continue;
            }

            total_splits += split_points.len();
            let base_mm = trk.motion_model.clone();
            let max_lost = trk.max_lost;
            let orig_id = trk.id;
            let objects = trk.track;

            let mut start = 0usize;
            split_points.push(objects.len());

            for (seg_idx, end) in split_points.into_iter().enumerate() {
                // Trim leading/trailing dummies from each segment
                let mut seg_start = start;
                while seg_start < end && objects[seg_start].dummy {
                    seg_start += 1;
                }
                let mut seg_end = end;
                while seg_end > seg_start && objects[seg_end - 1].dummy {
                    seg_end -= 1;
                }

                if seg_start < seg_end {
                    let seg_id = if seg_idx == 0 {
                        orig_id
                    } else {
                        max_id += 1;
                        max_id
                    };
                    let mut seg_trk = Tracklet::new(
                        seg_id,
                        objects[seg_start].clone(),
                        max_lost,
                        base_mm.clone(),
                    );
                    for obj in &objects[(seg_start + 1)..seg_end] {
                        seg_trk.append(obj.clone(), true);
                    }
                    new_tracks.push(seg_trk);
                }
                start = end;
            }
        }

        self.tracks = new_tracks;
        total_splits
    }

    /// Splits tracklets at likely mitotic events where Stage 1 Kalman linking greedily
    /// continued a mother track onto one daughter while the second daughter started a new
    /// tracklet nearby.
    ///
    /// Uses the same opposing-daughter / midpoint geometry as `p_branch`:
    /// for each new tracklet $D_2$ (with at least 2 real observations) starting at frame $t$,
    /// searches for the best existing tracklet $M$ stepping $(t-1 \to t)$ where $d_1 = M_t$
    /// and $d_2 = D_{2,t}$ lie on opposite sides of $m = M_{t-1}$ within `dist_thresh`.
    ///
    /// Splitting does not force a division: it simply exposes `P_branch(M_pre -> D_1, D_2)`
    /// alongside `P_link(M_pre -> D_1) + P_init(D_2)` so the global MILP can decide.
    pub fn split_geometric_divisions(&mut self, dist_thresh: f64) -> usize {
        if dist_thresh <= 0.0 || self.tracks.len() < 2 {
            return 0;
        }

        // Index consecutive real (t-1 -> t) transitions by arrival frame t:
        // frame_steps[t] = Vec<(trk_idx, prev2_obs_idx, prev_obs_idx, curr_obs_idx)>
        let mut frame_steps: HashMap<usize, Vec<(usize, Option<usize>, usize, usize)>> =
            HashMap::new();
        for (trk_idx, trk) in self.tracks.iter().enumerate() {
            let mut prev2_real: Option<(usize, usize)> = None;
            let mut prev_real: Option<(usize, usize)> = None;
            for (i, obj) in trk.track.iter().enumerate() {
                if obj.dummy {
                    continue;
                }
                if let Some((prev_i, prev_t)) = prev_real {
                    if obj.t == prev_t + 1 {
                        let p2_idx = prev2_real.and_then(|(i2, t2)| {
                            if prev_t == t2 + 1 {
                                Some(i2)
                            } else {
                                None
                            }
                        });
                        frame_steps
                            .entry(obj.t)
                            .or_default()
                            .push((trk_idx, p2_idx, prev_i, i));
                    }
                }
                prev2_real = prev_real;
                prev_real = Some((i, obj.t));
            }
        }

        // For each qualifying new tracklet D2, find at most one best mother track M to split.
        let mut splits_by_trk: HashMap<usize, Vec<usize>> = HashMap::new();

        for (d2_idx, d2_trk) in self.tracks.iter().enumerate() {
            let mut real_count = 0usize;
            let mut first_real_obj = None;
            for obj in &d2_trk.track {
                if !obj.dummy {
                    if first_real_obj.is_none() {
                        first_real_obj = Some(obj);
                    }
                    real_count += 1;
                    if real_count >= 2 {
                        break;
                    }
                }
            }
            // Ignore 1-frame noise specks
            if real_count < 2 {
                continue;
            }
            let d2_obj = match first_real_obj {
                Some(o) if o.t > 0 => o,
                _ => continue,
            };

            let Some(candidates) = frame_steps.get(&d2_obj.t) else {
                continue;
            };

            let p2 = d2_obj.position();
            let mut best: Option<(f64, usize, usize)> = None; // (score, m_trk_idx, curr_i)

            for &(m_idx, prev2_i, prev_i, curr_i) in candidates {
                if m_idx == d2_idx {
                    continue;
                }
                let m_trk = &self.tracks[m_idx];
                let prev_obj = &m_trk.track[prev_i];
                let curr_obj = &m_trk.track[curr_i];

                let m_static = prev_obj.position();
                let d1_pos = curr_obj.position();

                // Evaluate static mother position, plus drift-compensated position only when
                // the mother has substantial directed drift (> 10% of dist_thresh per frame)
                // so Brownian jiggle in dense stationary monolayers does not create false splits.
                let min_step = 0.025 * dist_thresh;
                let drift_thresh = 0.1 * dist_thresh;
                let mut refs = vec![m_static];
                if let Some(i2) = prev2_i {
                    let v_pre = m_static - m_trk.track[i2].position();
                    if v_pre.norm() > drift_thresh {
                        refs.push(m_static + 0.5 * v_pre);
                    }
                }

                for m_pos in refs {
                    let v1 = d1_pos - m_pos;
                    let v2 = p2 - m_pos;
                    let r1 = v1.norm();
                    let r2 = v2.norm();

                    if r1 <= min_step || r2 <= min_step || r1 > dist_thresh || r2 > dist_thresh {
                        continue;
                    }

                    let r_max = r1.max(r2);
                    let r_min = r1.min(r2);
                    if r_max > 3.5 * r_min {
                        continue;
                    }

                    let cos_theta = v1.dot(&v2) / (r1 * r2);
                    if cos_theta >= -0.35 {
                        continue;
                    }

                    let mid_dist = (0.5 * (d1_pos + p2) - m_pos).norm();
                    if mid_dist >= 0.65 * r_max {
                        continue;
                    }

                    let score = mid_dist / dist_thresh + 0.5 * (1.0 + cos_theta);
                    if best.map_or(true, |(best_score, _, _)| score < best_score) {
                        best = Some((score, m_idx, curr_i));
                    }
                }
            }

            if let Some((_, m_idx, curr_i)) = best {
                splits_by_trk.entry(m_idx).or_default().push(curr_i);
            }
        }

        if splits_by_trk.is_empty() {
            return 0;
        }

        let mut max_id = self.tracks.iter().map(|t| t.id).max().unwrap_or(0);
        let mut new_tracks: Vec<Tracklet> = Vec::with_capacity(self.tracks.len() + splits_by_trk.len());
        let mut total_splits = 0usize;

        for (trk_idx, trk) in self.tracks.drain(..).enumerate() {
            let Some(mut split_points) = splits_by_trk.remove(&trk_idx) else {
                new_tracks.push(trk);
                continue;
            };
            split_points.sort_unstable();
            split_points.dedup();
            if split_points.is_empty() {
                new_tracks.push(trk);
                continue;
            }

            total_splits += split_points.len();
            let base_mm = trk.motion_model.clone();
            let max_lost = trk.max_lost;
            let orig_id = trk.id;
            let objects = trk.track;

            let mut start = 0usize;
            split_points.push(objects.len());

            for (seg_idx, end) in split_points.into_iter().enumerate() {
                let mut seg_start = start;
                while seg_start < end && objects[seg_start].dummy {
                    seg_start += 1;
                }
                let mut seg_end = end;
                while seg_end > seg_start && objects[seg_end - 1].dummy {
                    seg_end -= 1;
                }

                if seg_start < seg_end {
                    let seg_id = if seg_idx == 0 {
                        orig_id
                    } else {
                        max_id += 1;
                        max_id
                    };
                    let mut seg_trk = Tracklet::new(
                        seg_id,
                        objects[seg_start].clone(),
                        max_lost,
                        base_mm.clone(),
                    );
                    for obj in &objects[(seg_start + 1)..seg_end] {
                        seg_trk.append(obj.clone(), true);
                    }
                    new_tracks.push(seg_trk);
                }
                start = end;
            }
        }

        self.tracks = new_tracks;
        total_splits
    }

    /// Merges linked tracklets, assigns branch daughter relationships, removes fragments,
    /// and recalculates lineage roots and generational depths.
    pub fn merge(&mut self, selected_hypotheses: &[Hypothesis]) {
        if selected_hypotheses.is_empty() || self.tracks.is_empty() {
            return;
        }

        let id_to_idx: HashMap<usize, usize> = self
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id, i))
            .collect();

        let mut links: HashMap<usize, usize> = HashMap::new();
        let mut link_targets: HashSet<usize> = HashSet::new();
        let mut branches: Vec<(usize, usize, usize)> = Vec::new();

        let is_init_fate = |h: HypothesisType| {
            matches!(
                h,
                HypothesisType::Init
                    | HypothesisType::InitBorder
                    | HypothesisType::InitFront
                    | HypothesisType::InitLazy
            )
        };

        // Assign fates in an order-independent way: Init* hypotheses only set fate if no
        // terminal/branch/link/FP fate has been assigned yet.
        for h in selected_hypotheses {
            if let Some(&idx) = id_to_idx.get(&h.id) {
                let trk = &mut self.tracks[idx];
                if !is_init_fate(h.hypothesis_type) || trk.fate == HypothesisType::Undefined {
                    trk.fate = h.hypothesis_type;
                }
            }

            match h.hypothesis_type {
                HypothesisType::Link => {
                    links.insert(h.id, h.link_id);
                    link_targets.insert(h.link_id);
                }
                HypothesisType::Branch => {
                    branches.push((h.id, h.child_one_id, h.child_two_id));
                }
                _ => {}
            }
        }

        // Set division branches
        for (parent_id, c1_id, c2_id) in branches {
            if let Some(&idx) = id_to_idx.get(&c1_id) {
                self.tracks[idx].parent = parent_id;
            }
            if let Some(&idx) = id_to_idx.get(&c2_id) {
                self.tracks[idx].parent = parent_id;
            }
            if let Some(&idx) = id_to_idx.get(&parent_id) {
                let parent = &mut self.tracks[idx];
                parent.child_one = c1_id;
                parent.child_two = c2_id;
                parent.fate = HypothesisType::Branch;
            }
        }

        // Process linkages starting from chain heads (tracks that are link sources but not targets),
        // then fall back to any remaining unvisited sources (e.g. if a malformed cycle exists).
        let mut used = HashSet::new();
        let track_ids: Vec<usize> = self.tracks.iter().map(|t| t.id).collect();
        let mut ordered_starts: Vec<usize> = track_ids
            .iter()
            .copied()
            .filter(|id| links.contains_key(id) && !link_targets.contains(id))
            .collect();
        for &id in &track_ids {
            if links.contains_key(&id) && link_targets.contains(&id) {
                ordered_starts.push(id);
            }
        }

        for parent_id in ordered_starts {
            if used.contains(&parent_id) {
                continue;
            }
            let Some(&parent_idx) = id_to_idx.get(&parent_id) else {
                continue;
            };

            used.insert(parent_id);
            let mut curr = parent_id;

            while let Some(&next_id) = links.get(&curr) {
                if !used.insert(next_id) {
                    // Cycle guard: stop if we encounter an already-visited track ID
                    break;
                }

                let Some(&next_idx) = id_to_idx.get(&next_id) else {
                    break;
                };

                let (next_objects, next_fate, next_c1, next_c2) = {
                    let next_trk = &mut self.tracks[next_idx];
                    next_trk.remove_flag = true;
                    next_trk.renamed_id = parent_id;
                    (
                        std::mem::take(&mut next_trk.track),
                        next_trk.fate,
                        next_trk.child_one,
                        next_trk.child_two,
                    )
                };

                let p_trk = &mut self.tracks[parent_idx];
                // Re-run Kalman filtering continuously across spliced observations,
                // propagating prediction-only steps across any unobserved multi-frame gaps.
                for obj in next_objects {
                    if let Some(last) = p_trk.track.last() {
                        if obj.t > last.t + 1 {
                            p_trk.motion_model.propagate_time(obj.t - last.t - 1);
                        }
                    }
                    p_trk.append(obj, true);
                }
                p_trk.fate = next_fate;
                if next_c1 != 0 && next_c2 != 0 {
                    p_trk.child_one = next_c1;
                    p_trk.child_two = next_c2;
                }

                curr = next_id;
            }
        }

        // Remove tracks marked for removal
        self.tracks.retain(|t| !t.remove_flag);

        // Verify reverse parent lookups in O(N) using a fresh index map
        let post_id_to_idx: HashMap<usize, usize> = self
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.id, i))
            .collect();
        let parent_child_pairs: Vec<(usize, usize, usize)> = self
            .tracks
            .iter()
            .filter(|t| t.has_children())
            .map(|t| (t.id, t.child_one, t.child_two))
            .collect();

        for (id, c1, c2) in parent_child_pairs {
            if let Some(&idx) = post_id_to_idx.get(&c1) {
                self.tracks[idx].parent = id;
            }
            if let Some(&idx) = post_id_to_idx.get(&c2) {
                self.tracks[idx].parent = id;
            }
        }

        self.build_trees();
        self.finalise();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    use crate::motion::MotionModel;

    fn test_motion_model() -> MotionModel {
        let a = DMatrix::identity(6, 6);
        let h = DMatrix::zeros(3, 6);
        let p = DMatrix::identity(6, 6);
        let r = DMatrix::identity(3, 3);
        let q = DMatrix::identity(6, 6);
        MotionModel::new(a, h, p, r, q)
    }

    #[test]
    fn test_manager_merge_link() {
        let mut mgr = TrackManager::new();
        let mm = test_motion_model();

        let obj1 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        let obj2 = TrackObject::new(2, 12.0, 10.0, 0.0, 1);
        let mut t1 = Tracklet::new(1, obj1, 5, mm.clone());
        t1.append(obj2, false);

        let obj3 = TrackObject::new(3, 14.0, 10.0, 0.0, 4);
        let obj4 = TrackObject::new(4, 16.0, 10.0, 0.0, 5);
        let mut t2 = Tracklet::new(2, obj3, 5, mm.clone());
        t2.append(obj4, false);

        mgr.push_track(t1);
        mgr.push_track(t2);

        assert_eq!(mgr.num_tracks(), 2);

        let mut link_hyp = Hypothesis::new(HypothesisType::Link, 1, -0.1);
        link_hyp.link_id = 2;

        mgr.merge(&[link_hyp]);

        assert_eq!(mgr.num_tracks(), 1);
        let merged = &mgr.tracks[0];
        assert_eq!(merged.id, 1);
        assert_eq!(merged.length(), 4);
        assert_eq!(merged.track[0].id, 1);
        assert_eq!(merged.track[3].id, 4);
    }

    #[test]
    fn test_split_ambiguous_tracks_breaks_forbidden_mitosis_and_visual_jump() {
        let mut mgr = TrackManager::new();
        let mm = test_motion_model();

        let mut o0 = TrackObject::new(1, 10.0, 10.0, 0.0, 0);
        o0.label = ObjectStateLabel::Metaphase as u32;
        let mut o1 = TrackObject::new(2, 12.0, 10.0, 0.0, 1);
        o1.label = ObjectStateLabel::Anaphase as u32;
        let o2 = TrackObject::new(3, 14.0, 10.0, 0.0, 2);

        let mut trk = Tracklet::new(1, o0, 5, mm);
        trk.append(o1, false);
        trk.append(o2, false);
        mgr.push_track(trk);

        let splits = mgr.split_ambiguous_tracks();
        assert_eq!(splits, 1);
        assert_eq!(mgr.num_tracks(), 2);
        assert_eq!(mgr.tracks[0].length(), 1);
        assert_eq!(mgr.tracks[1].length(), 2);
        assert_ne!(mgr.tracks[0].id, mgr.tracks[1].id);
    }

    #[test]
    fn test_split_geometric_divisions() {
        let mut mgr = TrackManager::new();
        let mm = test_motion_model();

        // Mother at (50, 50) at t=0, greedily linked to daughter 1 at (60, 50) at t=1 -> (62, 50) at t=2
        let mut mother = Tracklet::new(1, TrackObject::new(1, 50.0, 50.0, 0.0, 0), 5, mm.clone());
        mother.append(TrackObject::new(2, 60.0, 50.0, 0.0, 1), false);
        mother.append(TrackObject::new(3, 62.0, 50.0, 0.0, 2), false);
        mgr.push_track(mother);

        // Daughter 2 appears on opposite side at (40, 50) at t=1 -> (38, 50) at t=2
        let mut d2 = Tracklet::new(2, TrackObject::new(4, 40.0, 50.0, 0.0, 1), 5, mm.clone());
        d2.append(TrackObject::new(5, 38.0, 50.0, 0.0, 2), false);
        mgr.push_track(d2);

        // 1-frame noise speck on opposite side of another track should NOT trigger a split
        let mut bystander = Tracklet::new(3, TrackObject::new(6, 200.0, 200.0, 0.0, 0), 5, mm.clone());
        bystander.append(TrackObject::new(7, 210.0, 200.0, 0.0, 1), false);
        mgr.push_track(bystander);
        let speck = Tracklet::new(4, TrackObject::new(8, 190.0, 200.0, 0.0, 1), 5, mm);
        mgr.push_track(speck);

        let splits = mgr.split_geometric_divisions(40.0);
        assert_eq!(splits, 1);
        assert_eq!(mgr.num_tracks(), 5);
        // Mother segment ends at t=0 (len 1), new daughter 1 starts at t=1 (len 2)
        assert_eq!(mgr.tracks[0].length(), 1);
        assert_eq!(mgr.tracks[1].length(), 2);
        assert_eq!(mgr.tracks[1].track[0].t, 1);
    }
}
