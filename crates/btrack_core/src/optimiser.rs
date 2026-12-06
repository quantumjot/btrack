//! Mixed-Integer Linear Programming (MILP) track association optimizer.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use microlp::{
    ComparisonOp, Error as MicroLpError, OptimizationDirection, Problem, SolutionStatus,
    SolveOptions, SolveOutcome,
};
use rayon::prelude::*;
use thiserror::Error;

use crate::hypothesis::Hypothesis;
use crate::types::HypothesisType;

/// Configuration options for the MILP solver.
#[derive(Debug, Clone)]
pub struct OptimiserOptions {
    /// Optional wall-clock time limit for solving the MILP.
    pub time_limit: Option<Duration>,
    /// Optional branch-and-bound node limit.
    pub node_limit: Option<u64>,
    /// Relative MIP optimality gap (0.0 requires proven optimality within numerical tolerances).
    pub mip_gap: f64,
}

impl Default for OptimiserOptions {
    fn default() -> Self {
        Self {
            time_limit: None,
            node_limit: None,
            mip_gap: 0.0,
        }
    }
}

/// Solution status returned by the MILP optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimiserStatus {
    /// Proven optimal within numerical tolerances.
    Optimal,
    /// Feasible integer solution found (e.g., stopped early by time limit, node limit, or MIP gap).
    Feasible,
}

/// Result of a successful MILP optimization.
#[derive(Debug, Clone)]
pub struct OptimiserResult {
    /// Indices into the input hypothesis slice that were selected (`x_k == 1`).
    pub selected: Vec<usize>,
    /// Optimality status of the returned solution.
    pub status: OptimiserStatus,
    /// Total objective value (sum of selected hypothesis log-likelihoods).
    pub objective: f64,
}

/// Errors that can occur during ILP formulation or solving.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum OptimiserError {
    #[error("Unknown or unsupported hypothesis type: {0:?}")]
    UnknownHypothesisType(HypothesisType),

    #[error("Invalid track ID 0 in hypothesis {hypothesis_index} ({field})")]
    InvalidTrackId {
        hypothesis_index: usize,
        field: &'static str,
    },

    #[error("Non-finite probability ({probability}) in hypothesis {hypothesis_index}")]
    NonFiniteProbability {
        hypothesis_index: usize,
        probability: f64,
    },

    #[error("Optimization problem is infeasible: {0}")]
    Infeasible(String),

    #[error("Optimization problem is unbounded")]
    Unbounded,

    #[error("Optimization interrupted before finding a feasible solution ({0})")]
    Interrupted(String),

    #[error("Solver error: {0}")]
    SolverError(String),
}

/// TrackOptimiser solves the global data association problem using binary integer linear programming.
pub struct TrackOptimiser<'a> {
    pub hypotheses: &'a [Hypothesis],
}

impl<'a> TrackOptimiser<'a> {
    pub fn new(hypotheses: &'a [Hypothesis]) -> Self {
        Self { hypotheses }
    }

    /// Solves the global association problem with default options, returning selected hypothesis indices.
    ///
    /// Returns an empty `Vec` if the hypothesis list is empty or optimization fails.
    /// Prefer [`TrackOptimiser::optimise_with_options`] when you need status and error diagnostics.
    pub fn optimise(&self) -> Vec<usize> {
        match self.optimise_with_options(&OptimiserOptions::default()) {
            Ok(res) => res.selected,
            Err(_) => Vec::new(),
        }
    }

    /// Solves the global association problem with explicit solver options and full error/status reporting.
    pub fn optimise_with_options(
        &self,
        options: &OptimiserOptions,
    ) -> Result<OptimiserResult, OptimiserError> {
        if self.hypotheses.is_empty() {
            return Ok(OptimiserResult {
                selected: Vec::new(),
                status: OptimiserStatus::Optimal,
                objective: 0.0,
            });
        }

        // 1. Validate all hypotheses and collect every referenced track ID into a deterministic dense index.
        // Using a dense map handles non-contiguous track IDs cleanly and guarantees that IDs appearing
        // only in link_id / child_*_id / parent_*_id are never silently dropped.
        let mut track_id_to_idx: BTreeMap<usize, usize> = BTreeMap::new();
        let mut register_track = |track_id: usize, hyp_idx: usize, field: &'static str| -> Result<(), OptimiserError> {
            if track_id == 0 {
                return Err(OptimiserError::InvalidTrackId {
                    hypothesis_index: hyp_idx,
                    field,
                });
            }
            track_id_to_idx.entry(track_id).or_insert(0);
            Ok(())
        };

        for (k, h) in self.hypotheses.iter().enumerate() {
            if !h.probability.is_finite() {
                return Err(OptimiserError::NonFiniteProbability {
                    hypothesis_index: k,
                    probability: h.probability,
                });
            }

            match h.hypothesis_type {
                HypothesisType::FalsePositive
                | HypothesisType::Init
                | HypothesisType::InitBorder
                | HypothesisType::InitFront
                | HypothesisType::InitLazy
                | HypothesisType::Term
                | HypothesisType::TermBorder
                | HypothesisType::TermBack
                | HypothesisType::TermLazy
                | HypothesisType::Apop => {
                    register_track(h.id, k, "id")?;
                }
                HypothesisType::Link => {
                    register_track(h.id, k, "id")?;
                    register_track(h.link_id, k, "link_id")?;
                }
                HypothesisType::Branch => {
                    register_track(h.id, k, "id")?;
                    register_track(h.child_one_id, k, "child_one_id")?;
                    register_track(h.child_two_id, k, "child_two_id")?;
                }
                HypothesisType::Merge => {
                    register_track(h.id, k, "id")?;
                    register_track(h.parent_one_id, k, "parent_one_id")?;
                    register_track(h.parent_two_id, k, "parent_two_id")?;
                }
                other => {
                    return Err(OptimiserError::UnknownHypothesisType(other));
                }
            }
        }

        let n_tracks = track_id_to_idx.len();
        let mut idx_to_track_id = Vec::with_capacity(n_tracks);
        for (dense_idx, (&track_id, slot)) in track_id_to_idx.iter_mut().enumerate() {
            *slot = dense_idx;
            idx_to_track_id.push(track_id);
        }

        // 2. Build constraint rows:
        //    row in 0..n_tracks:          Outflow constraint for track (sum == 1)
        //    row in n_tracks..2*n_tracks: Inflow constraint for track  (sum == 1)
        // Use BTreeMap<usize, f64> per row to aggregate any duplicate variable entries
        // (e.g., if a malformed Branch has child_one_id == child_two_id).
        let mut row_constraints: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); 2 * n_tracks];

        for (k, h) in self.hypotheses.iter().enumerate() {
            let trk = track_id_to_idx[&h.id];

            match h.hypothesis_type {
                HypothesisType::FalsePositive => {
                    *row_constraints[trk].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[n_tracks + trk].entry(k).or_insert(0.0) += 1.0;
                }
                HypothesisType::Init
                | HypothesisType::InitBorder
                | HypothesisType::InitFront
                | HypothesisType::InitLazy => {
                    *row_constraints[n_tracks + trk].entry(k).or_insert(0.0) += 1.0;
                }
                HypothesisType::Term
                | HypothesisType::TermBorder
                | HypothesisType::TermBack
                | HypothesisType::TermLazy
                | HypothesisType::Apop => {
                    *row_constraints[trk].entry(k).or_insert(0.0) += 1.0;
                }
                HypothesisType::Link => {
                    let trk_j = track_id_to_idx[&h.link_id];
                    *row_constraints[trk].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[n_tracks + trk_j].entry(k).or_insert(0.0) += 1.0;
                }
                HypothesisType::Branch => {
                    let c1 = track_id_to_idx[&h.child_one_id];
                    let c2 = track_id_to_idx[&h.child_two_id];
                    *row_constraints[trk].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[n_tracks + c1].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[n_tracks + c2].entry(k).or_insert(0.0) += 1.0;
                }
                HypothesisType::Merge => {
                    let p1 = track_id_to_idx[&h.parent_one_id];
                    let p2 = track_id_to_idx[&h.parent_two_id];
                    *row_constraints[n_tracks + trk].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[p1].entry(k).or_insert(0.0) += 1.0;
                    *row_constraints[p2].entry(k).or_insert(0.0) += 1.0;
                }
                _ => unreachable!("validated above"),
            }
        }

        // 3. Verify flow conservation: every referenced track must have at least one
        //    inflow hypothesis and at least one outflow hypothesis.
        for trk_idx in 0..n_tracks {
            if row_constraints[trk_idx].is_empty() {
                return Err(OptimiserError::Infeasible(format!(
                    "Track {} has no outflow hypotheses",
                    idx_to_track_id[trk_idx]
                )));
            }
            if row_constraints[n_tracks + trk_idx].is_empty() {
                return Err(OptimiserError::Infeasible(format!(
                    "Track {} has no inflow hypotheses",
                    idx_to_track_id[trk_idx]
                )));
            }
        }

        // 4. Decompose into independent connected components of tracks linked by
        //    Link / Branch / Merge hypotheses and solve each component independently.
        let mut dsu_parent: Vec<usize> = (0..n_tracks).collect();
        fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn dsu_union(parent: &mut [usize], a: usize, b: usize) {
            let ra = dsu_find(parent, a);
            let rb = dsu_find(parent, b);
            if ra != rb {
                parent[rb] = ra;
            }
        }

        for h in self.hypotheses {
            let trk = track_id_to_idx[&h.id];
            match h.hypothesis_type {
                HypothesisType::Link => {
                    dsu_union(&mut dsu_parent, trk, track_id_to_idx[&h.link_id]);
                }
                HypothesisType::Branch => {
                    dsu_union(&mut dsu_parent, trk, track_id_to_idx[&h.child_one_id]);
                    dsu_union(&mut dsu_parent, trk, track_id_to_idx[&h.child_two_id]);
                }
                HypothesisType::Merge => {
                    dsu_union(&mut dsu_parent, trk, track_id_to_idx[&h.parent_one_id]);
                    dsu_union(&mut dsu_parent, trk, track_id_to_idx[&h.parent_two_id]);
                }
                _ => {}
            }
        }

        let mut comp_tracks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for trk_idx in 0..n_tracks {
            let root = dsu_find(&mut dsu_parent, trk_idx);
            comp_tracks.entry(root).or_default().push(trk_idx);
        }

        let mut comp_hyps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (k, h) in self.hypotheses.iter().enumerate() {
            let root = dsu_find(&mut dsu_parent, track_id_to_idx[&h.id]);
            comp_hyps.entry(root).or_default().push(k);
        }

        let solve_start = Instant::now();
        let mut all_selected: Vec<usize> = Vec::new();
        let mut total_objective = 0.0;
        let mut overall_status = OptimiserStatus::Optimal;
        let mut milp_components: Vec<(&[usize], &[usize])> = Vec::new();

        for (root, tracks_in_comp) in &comp_tracks {
            let hyp_indices = match comp_hyps.get(root) {
                Some(v) if !v.is_empty() => v,
                _ => continue,
            };

            // Fast path for isolated single-track components with no multi-track hypothesis types:
            // optimal choice is max(best FP, best Init + best Term/Apop) in O(k).
            let is_simple_single_track = tracks_in_comp.len() == 1
                && hyp_indices.iter().all(|&k| {
                    !matches!(
                        self.hypotheses[k].hypothesis_type,
                        HypothesisType::Link | HypothesisType::Branch | HypothesisType::Merge
                    )
                });

            if is_simple_single_track {
                let mut best_fp: Option<(usize, f64)> = None;
                let mut best_init: Option<(usize, f64)> = None;
                let mut best_term: Option<(usize, f64)> = None;

                for &k in hyp_indices {
                    let h = &self.hypotheses[k];
                    match h.hypothesis_type {
                        HypothesisType::FalsePositive => {
                            if best_fp.map_or(true, |(_, p)| h.probability > p) {
                                best_fp = Some((k, h.probability));
                            }
                        }
                        HypothesisType::Init
                        | HypothesisType::InitBorder
                        | HypothesisType::InitFront
                        | HypothesisType::InitLazy => {
                            if best_init.map_or(true, |(_, p)| h.probability > p) {
                                best_init = Some((k, h.probability));
                            }
                        }
                        HypothesisType::Term
                        | HypothesisType::TermBorder
                        | HypothesisType::TermBack
                        | HypothesisType::TermLazy
                        | HypothesisType::Apop => {
                            if best_term.map_or(true, |(_, p)| h.probability > p) {
                                best_term = Some((k, h.probability));
                            }
                        }
                        _ => unreachable!(),
                    }
                }

                let init_term = match (best_init, best_term) {
                    (Some((ki, pi)), Some((kt, pt))) => Some((ki, kt, pi + pt)),
                    _ => None,
                };

                match (best_fp, init_term) {
                    (Some((kfp, pfp)), Some((ki, kt, pit))) => {
                        if pfp >= pit {
                            all_selected.push(kfp);
                            total_objective += pfp;
                        } else {
                            all_selected.push(ki);
                            all_selected.push(kt);
                            total_objective += pit;
                        }
                    }
                    (Some((kfp, pfp)), None) => {
                        all_selected.push(kfp);
                        total_objective += pfp;
                    }
                    (None, Some((ki, kt, pit))) => {
                        all_selected.push(ki);
                        all_selected.push(kt);
                        total_objective += pit;
                    }
                    (None, None) => {
                        return Err(OptimiserError::Infeasible(format!(
                            "No feasible assignment for track {}",
                            idx_to_track_id[tracks_in_comp[0]]
                        )));
                    }
                }
                continue;
            }

            milp_components.push((tracks_in_comp.as_slice(), hyp_indices.as_slice()));
        }

        // Solve non-trivial connected components (in parallel when >= 2 components exist).
        let solve_component = |tracks_in_comp: &[usize],
                               hyp_indices: &[usize]|
         -> Result<(Vec<usize>, f64, OptimiserStatus), OptimiserError> {
            let mut global_to_local_hyp: HashMap<usize, usize> =
                HashMap::with_capacity(hyp_indices.len());
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let mut local_vars = Vec::with_capacity(hyp_indices.len());

            for (local_i, &global_k) in hyp_indices.iter().enumerate() {
                global_to_local_hyp.insert(global_k, local_i);
                local_vars.push(problem.add_binary_var(self.hypotheses[global_k].probability));
            }

            for &global_trk in tracks_in_comp {
                let out_terms: Vec<(microlp::Variable, f64)> = row_constraints[global_trk]
                    .iter()
                    .map(|(&global_k, &coeff)| (local_vars[global_to_local_hyp[&global_k]], coeff))
                    .collect();
                problem.add_constraint(&out_terms, ComparisonOp::Eq, 1.0);

                let in_terms: Vec<(microlp::Variable, f64)> =
                    row_constraints[n_tracks + global_trk]
                        .iter()
                        .map(|(&global_k, &coeff)| {
                            (local_vars[global_to_local_hyp[&global_k]], coeff)
                        })
                        .collect();
                problem.add_constraint(&in_terms, ComparisonOp::Eq, 1.0);
            }

            let mut solve_options = SolveOptions::default();
            if let Some(total_limit) = options.time_limit {
                match total_limit.checked_sub(solve_start.elapsed()) {
                    Some(rem) if !rem.is_zero() => solve_options.time_limit = Some(rem),
                    _ => {
                        return Err(OptimiserError::Interrupted("TimeLimit".to_string()));
                    }
                }
            }
            solve_options.node_limit = options.node_limit;
            solve_options.mip_gap = options.mip_gap;

            let outcome = problem.solve_with(solve_options).map_err(|e| match e {
                MicroLpError::Infeasible => {
                    OptimiserError::Infeasible("No feasible integer assignment exists".to_string())
                }
                MicroLpError::Unbounded => OptimiserError::Unbounded,
                other => OptimiserError::SolverError(other.to_string()),
            })?;

            match outcome {
                SolveOutcome::Solution(solution) => {
                    let status = match solution.status() {
                        SolutionStatus::Optimal => OptimiserStatus::Optimal,
                        SolutionStatus::Feasible => OptimiserStatus::Feasible,
                    };
                    let mut selected = Vec::new();
                    for (local_i, &v) in local_vars.iter().enumerate() {
                        if solution.var_value(v).round() >= 1.0 {
                            selected.push(hyp_indices[local_i]);
                        }
                    }
                    Ok((selected, solution.objective(), status))
                }
                SolveOutcome::Interrupted(interrupted) => Err(OptimiserError::Interrupted(
                    format!("{:?}", interrupted.termination_reason()),
                )),
            }
        };

        let comp_results: Vec<(Vec<usize>, f64, OptimiserStatus)> = if milp_components.len() >= 2 {
            milp_components
                .par_iter()
                .map(|&(tracks_in_comp, hyp_indices)| solve_component(tracks_in_comp, hyp_indices))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            milp_components
                .iter()
                .map(|&(tracks_in_comp, hyp_indices)| solve_component(tracks_in_comp, hyp_indices))
                .collect::<Result<Vec<_>, _>>()?
        };

        for (mut selected, obj, status) in comp_results {
            if status == OptimiserStatus::Feasible {
                overall_status = OptimiserStatus::Feasible;
            }
            total_objective += obj;
            all_selected.append(&mut selected);
        }

        all_selected.sort_unstable();

        Ok(OptimiserResult {
            selected: all_selected,
            status: overall_status,
            objective: total_objective,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimiser_simple_link() {
        let mut hypotheses = Vec::new();
        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 1, -10.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 1, -1.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 1, -1.0));

        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 2, -10.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 2, -1.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 2, -1.0));

        let mut link = Hypothesis::new(HypothesisType::Link, 1, -0.1);
        link.link_id = 2;
        hypotheses.push(link);

        let opt = TrackOptimiser::new(&hypotheses);
        let res = opt
            .optimise_with_options(&OptimiserOptions::default())
            .expect("Should find optimal solution");

        assert_eq!(res.status, OptimiserStatus::Optimal);
        assert!((res.objective - (-2.1)).abs() < 1e-6);
        assert!(res.selected.contains(&1), "Should initialize T1");
        assert!(res.selected.contains(&6), "Should link T1 -> T2");
        assert!(res.selected.contains(&5), "Should terminate T2");
        assert_eq!(res.selected.len(), 3);
    }

    #[test]
    fn test_optimiser_branch_division() {
        // Parent T1 divides into T2 and T3
        let mut hypotheses = Vec::new();
        for id in [1, 2, 3] {
            hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, id, -20.0));
            hypotheses.push(Hypothesis::new(HypothesisType::InitBorder, id, -5.0));
            hypotheses.push(Hypothesis::new(HypothesisType::TermBorder, id, -5.0));
        }
        // T1 init at start is cheap; T2 & T3 terminate at end is cheap
        hypotheses[1].probability = -0.1; // T1 Init
        hypotheses[5].probability = -0.1; // T2 Term
        hypotheses[8].probability = -0.1; // T3 Term

        let mut branch = Hypothesis::new(HypothesisType::Branch, 1, -0.2);
        branch.child_one_id = 2;
        branch.child_two_id = 3;
        hypotheses.push(branch);

        let opt = TrackOptimiser::new(&hypotheses);
        let res = opt
            .optimise_with_options(&OptimiserOptions::default())
            .expect("Should solve division");

        assert_eq!(res.status, OptimiserStatus::Optimal);
        assert!(res.selected.contains(&1), "T1 Init");
        assert!(res.selected.contains(&9), "T1 -> (T2, T3) Branch");
        assert!(res.selected.contains(&5), "T2 Term");
        assert!(res.selected.contains(&8), "T3 Term");
        assert_eq!(res.selected.len(), 4);
    }

    #[test]
    fn test_optimiser_fractional_lp_relaxation_hypergraph() {
        // Construct a 3-track hypergraph where the LP relaxation is strictly fractional (0.5 each)
        // for three overlapping branches, verifying true integer MILP solving.
        // Tracks 1, 2, 3 all have Init & Term with cost -1.0, FP with cost -10.0.
        // Branches:
        //   B1: 1 -> (2, 3) cost -0.1
        //   B2: 2 -> (1, 3) cost -0.1
        //   B3: 3 -> (1, 2) cost -0.1
        // LP relaxation can set B1=B2=B3=0.5 (outflow 0.5, inflow 1.0) + Term=0.5 for each:
        //   obj_LP = 3*(-0.05) + 3*(-0.5) = -1.65 (strictly better than any integer solution!).
        // Best integer solution picks at most ONE branch (e.g. B1: 1 -> (2, 3)), plus Init(1), Term(2), Term(3):
        //   obj_ILP = -0.1 + -1.0 + -1.0 + -1.0 = -3.1.
        let mut hypotheses = Vec::new();
        for id in [1, 2, 3] {
            hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, id, -10.0));
            hypotheses.push(Hypothesis::new(HypothesisType::Init, id, -1.0));
            hypotheses.push(Hypothesis::new(HypothesisType::Term, id, -1.0));
        }

        for &(p, c1, c2) in &[(1, 2, 3), (2, 1, 3), (3, 1, 2)] {
            let mut b = Hypothesis::new(HypothesisType::Branch, p, -0.1);
            b.child_one_id = c1;
            b.child_two_id = c2;
            hypotheses.push(b);
        }

        let opt = TrackOptimiser::new(&hypotheses);
        let res = opt
            .optimise_with_options(&OptimiserOptions::default())
            .expect("Should find optimal integer solution");

        assert_eq!(res.status, OptimiserStatus::Optimal);
        assert!((res.objective - (-3.1)).abs() < 1e-6);
        assert_eq!(res.selected.len(), 4);
    }

    #[test]
    fn test_optimiser_non_contiguous_track_ids() {
        // Track IDs 10 and 42 (non-contiguous) linked together
        let mut hypotheses = Vec::new();
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 10, -0.5));
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 10, -5.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 42, -5.0));
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 42, -0.5));

        let mut link = Hypothesis::new(HypothesisType::Link, 10, -0.1);
        link.link_id = 42;
        hypotheses.push(link);

        let opt = TrackOptimiser::new(&hypotheses);
        let res = opt
            .optimise_with_options(&OptimiserOptions::default())
            .expect("Should handle non-contiguous track IDs");

        assert_eq!(res.selected, vec![0, 3, 4]);
    }

    #[test]
    fn test_optimiser_missing_outflow_is_infeasible() {
        // Track 1 has Init only, no outflow -> must be infeasible (not silently skipped)
        let hypotheses = vec![Hypothesis::new(HypothesisType::Init, 1, -1.0)];
        let opt = TrackOptimiser::new(&hypotheses);
        let err = opt
            .optimise_with_options(&OptimiserOptions::default())
            .unwrap_err();
        assert!(matches!(err, OptimiserError::Infeasible(_)));
    }

    #[test]
    fn test_optimiser_rejects_zero_track_id() {
        let hypotheses = vec![Hypothesis::new(HypothesisType::FalsePositive, 0, -1.0)];
        let opt = TrackOptimiser::new(&hypotheses);
        let err = opt
            .optimise_with_options(&OptimiserOptions::default())
            .unwrap_err();
        assert!(matches!(err, OptimiserError::InvalidTrackId { .. }));
    }

    #[test]
    fn test_optimiser_rejects_unknown_hypothesis_type() {
        let hypotheses = vec![Hypothesis::new(HypothesisType::Undefined, 1, -1.0)];
        let opt = TrackOptimiser::new(&hypotheses);
        let err = opt
            .optimise_with_options(&OptimiserOptions::default())
            .unwrap_err();
        assert!(matches!(
            err,
            OptimiserError::UnknownHypothesisType(HypothesisType::Undefined)
        ));
    }

    #[test]
    fn test_optimiser_rejects_nan_probability() {
        let hypotheses = vec![Hypothesis::new(HypothesisType::FalsePositive, 1, f64::NAN)];
        let opt = TrackOptimiser::new(&hypotheses);
        let err = opt
            .optimise_with_options(&OptimiserOptions::default())
            .unwrap_err();
        assert!(matches!(err, OptimiserError::NonFiniteProbability { .. }));
    }

    #[test]
    fn test_optimiser_multi_component_decomposition() {
        // Component A (isolated track 1): Init(-1.0) + Term(-1.0) = -2.0 beats FP(-5.0)
        // Component B (isolated track 2): FP(-0.5) beats Init(-2.0) + Term(-2.0) = -4.0
        // Component C (linked pair 3 -> 4): Init(3)(-1.0) + Link(3->4)(-0.2) + Term(4)(-1.0) = -2.2
        // Expected total objective: -2.0 + -0.5 + -2.2 = -4.7
        let mut hypotheses = Vec::new();
        // Track 1
        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 1, -5.0)); // 0
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 1, -1.0));          // 1
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 1, -1.0));          // 2
        // Track 2
        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 2, -0.5)); // 3
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 2, -2.0));          // 4
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 2, -2.0));          // 5
        // Tracks 3 & 4
        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 3, -10.0));// 6
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 3, -1.0));          // 7
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 3, -5.0));          // 8
        hypotheses.push(Hypothesis::new(HypothesisType::FalsePositive, 4, -10.0));// 9
        hypotheses.push(Hypothesis::new(HypothesisType::Init, 4, -5.0));          // 10
        hypotheses.push(Hypothesis::new(HypothesisType::Term, 4, -1.0));          // 11
        let mut link = Hypothesis::new(HypothesisType::Link, 3, -0.2);            // 12
        link.link_id = 4;
        hypotheses.push(link);

        let opt = TrackOptimiser::new(&hypotheses);
        let res = opt
            .optimise_with_options(&OptimiserOptions::default())
            .expect("Should solve multi-component problem");

        assert_eq!(res.status, OptimiserStatus::Optimal);
        assert!((res.objective - (-4.7)).abs() < 1e-6);
        assert_eq!(res.selected, vec![1, 2, 3, 7, 11, 12]);
    }
}
