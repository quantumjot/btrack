//! Optimal 1-to-1 frame data association via rectangular Linear Assignment (Jonker-Volgenant / Hungarian).
//!
//! Solves minimum-weight partial bipartite matching between active tracks and candidate observations,
//! decomposing favorable edges into connected components first so sparse frames run in near-linear time.

use std::collections::{BTreeMap, HashMap};

/// A favorable candidate assignment edge between a track (row) and an observation (col),
/// with negative net cost `delta_cost = -ln(P(obs|trk) / P(lost|trk)) < 0.0`.
#[derive(Debug, Clone, Copy)]
pub struct LapEdge {
    pub track: usize,
    pub obs: usize,
    pub delta_cost: f64,
}

/// Solves minimum-weight partial bipartite matching for `n_tracks` tracks and `n_obs` observations.
///
/// Only edges with `delta_cost < 0.0` (strictly better than leaving the track lost at cost 0.0)
/// can improve the objective. The favorable bipartite graph is decomposed into connected components:
/// - Isolated tracks remain unassigned (`None`).
/// - 1-to-1 components are matched immediately in O(1).
/// - Larger conflict clusters are solved to exact global optimality via the shortest-augmenting-path
///   Hungarian algorithm on a compact `n_r x (n_c + n_r)` matrix.
///
/// Returns a `Vec<Option<usize>>` of length `n_tracks`, where `result[t] = Some(obs)` if track `t`
/// is matched to observation `obs`, or `None` if track `t` is left lost.
pub fn solve_partial_lap(n_tracks: usize, n_obs: usize, edges: &[LapEdge]) -> Vec<Option<usize>> {
    let mut assignment = vec![None; n_tracks];
    if n_tracks == 0 || n_obs == 0 || edges.is_empty() {
        return assignment;
    }

    // Filter to strictly favorable edges (delta_cost < 0.0 and finite)
    let favorable: Vec<LapEdge> = edges
        .iter()
        .copied()
        .filter(|e| e.track < n_tracks && e.obs < n_obs && e.delta_cost.is_finite() && e.delta_cost < 0.0)
        .collect();

    if favorable.is_empty() {
        return assignment;
    }

    // Union-Find over bipartite vertices: tracks in 0..n_tracks, obs in n_tracks..(n_tracks + n_obs)
    let total_nodes = n_tracks + n_obs;
    let mut parent: Vec<usize> = (0..total_nodes).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    for e in &favorable {
        union(&mut parent, e.track, n_tracks + e.obs);
    }

    // Group edges by component root (BTreeMap for deterministic iteration)
    let mut comp_edges: BTreeMap<usize, Vec<LapEdge>> = BTreeMap::new();
    for e in favorable {
        let root = find(&mut parent, e.track);
        comp_edges.entry(root).or_default().push(e);
    }

    for (_root, c_edges) in comp_edges {
        // Fast path: single edge in component (1 track, 1 obs)
        if c_edges.len() == 1 {
            let e = c_edges[0];
            assignment[e.track] = Some(e.obs);
            continue;
        }

        // Collect unique local tracks and observations in deterministic sorted order
        let mut local_tracks: Vec<usize> = c_edges.iter().map(|e| e.track).collect();
        local_tracks.sort_unstable();
        local_tracks.dedup();

        let mut local_obs: Vec<usize> = c_edges.iter().map(|e| e.obs).collect();
        local_obs.sort_unstable();
        local_obs.dedup();

        let n_r = local_tracks.len();
        let n_c = local_obs.len();

        // Fast path: 1 track choosing among multiple observations -> pick minimum delta_cost
        if n_r == 1 {
            let best = c_edges
                .iter()
                .min_by(|a, b| {
                    a.delta_cost
                        .partial_cmp(&b.delta_cost)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.obs.cmp(&b.obs))
                })
                .unwrap();
            assignment[best.track] = Some(best.obs);
            continue;
        }

        // Fast path: multiple tracks competing for 1 observation -> pick minimum delta_cost
        if n_c == 1 {
            let best = c_edges
                .iter()
                .min_by(|a, b| {
                    a.delta_cost
                        .partial_cmp(&b.delta_cost)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.track.cmp(&b.track))
                })
                .unwrap();
            assignment[best.track] = Some(best.obs);
            continue;
        }

        // General conflict cluster: solve rectangular Hungarian on n_r x (n_c + n_r)
        // Columns 0..n_c are candidate observations; column (n_c + r) is track r's lost option (cost 0.0).
        let track_to_local: HashMap<usize, usize> = local_tracks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();
        let obs_to_local: HashMap<usize, usize> = local_obs
            .iter()
            .enumerate()
            .map(|(i, &o)| (o, i))
            .collect();

        let n_cols = n_c + n_r;
        const FORBIDDEN: f64 = 1e12;
        let mut cost = vec![FORBIDDEN; n_r * n_cols];

        // Each track r can always be lost at cost 0.0
        for r in 0..n_r {
            cost[r * n_cols + (n_c + r)] = 0.0;
        }

        for e in &c_edges {
            let r = track_to_local[&e.track];
            let c = obs_to_local[&e.obs];
            let slot = &mut cost[r * n_cols + c];
            if e.delta_cost < *slot {
                *slot = e.delta_cost;
            }
        }

        let local_match = hungarian_rectangular(n_r, n_cols, &cost);
        for (r, &c) in local_match.iter().enumerate() {
            if c < n_c && cost[r * n_cols + c] < 0.0 {
                assignment[local_tracks[r]] = Some(local_obs[c]);
            }
        }
    }

    assignment
}

/// Exact shortest-augmenting-path Hungarian algorithm for an `n_rows x n_cols` cost matrix
/// with `n_rows <= n_cols`.
///
/// Returns `row_to_col` of length `n_rows` minimizing `sum_r cost[r * n_cols + row_to_col[r]]`.
fn hungarian_rectangular(n_rows: usize, n_cols: usize, cost: &[f64]) -> Vec<usize> {
    debug_assert!(n_rows <= n_cols);
    debug_assert_eq!(cost.len(), n_rows * n_cols);

    // 1-indexed potentials u[0..=n_rows], v[0..=n_cols] and column matching p[0..=n_cols]
    let mut u = vec![0.0f64; n_rows + 1];
    let mut v = vec![0.0f64; n_cols + 1];
    let mut p = vec![0usize; n_cols + 1];
    let mut way = vec![0usize; n_cols + 1];

    for i in 1..=n_rows {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n_cols + 1];
        let mut used = vec![false; n_cols + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;

            let row_offset = (i0 - 1) * n_cols;
            for j in 1..=n_cols {
                if !used[j] {
                    let cur = cost[row_offset + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=n_cols {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        // Augment along the alternating path
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n_rows];
    for j in 1..=n_cols {
        if p[j] > 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lap_resolves_conflict_with_second_best_fallback() {
        // Track 0 prefers O0 (-5.0) slightly over O1 (-4.0).
        // Track 1 strongly prefers O0 (-6.0) and has no favorable match to O1.
        // Greedy argmax would assign T1->O0 and leave T0 lost (-6.0).
        // Optimal LAP assigns T1->O0 and T0->O1 (-10.0).
        let edges = vec![
            LapEdge { track: 0, obs: 0, delta_cost: -5.0 },
            LapEdge { track: 0, obs: 1, delta_cost: -4.0 },
            LapEdge { track: 1, obs: 0, delta_cost: -6.0 },
        ];

        let res = solve_partial_lap(2, 2, &edges);
        assert_eq!(res, vec![Some(1), Some(0)]);
    }

    #[test]
    fn test_lap_leaves_unfavorable_tracks_lost() {
        // Track 0 has only non-negative delta_cost (worse than lost) -> must stay None
        // Track 1 has a favorable match to O0
        let edges = vec![
            LapEdge { track: 0, obs: 0, delta_cost: 0.5 },
            LapEdge { track: 1, obs: 0, delta_cost: -2.0 },
        ];

        let res = solve_partial_lap(2, 1, &edges);
        assert_eq!(res, vec![None, Some(0)]);
    }

    #[test]
    fn test_lap_partial_matching_leaves_weaker_competitor_lost() {
        // Two tracks compete for a single observation O0: T1 (-3.0) beats T0 (-1.0), T0 is lost.
        let edges = vec![
            LapEdge { track: 0, obs: 0, delta_cost: -1.0 },
            LapEdge { track: 1, obs: 0, delta_cost: -3.0 },
        ];

        let res = solve_partial_lap(2, 1, &edges);
        assert_eq!(res, vec![None, Some(0)]);
    }

    #[test]
    fn test_lap_3x3_global_optimum() {
        // Classic assignment where greedy fails:
        // T0: O0(-10), O1(-9)
        // T1: O0(-9),  O1(-1), O2(-1)
        // T2: O2(-5)
        // Optimal: T0->O1 (-9), T1->O0 (-9), T2->O2 (-5) = -23
        // (Greedy would pick T0->O0 (-10), T1->O1 (-1), T2->O2 (-5) = -16)
        let edges = vec![
            LapEdge { track: 0, obs: 0, delta_cost: -10.0 },
            LapEdge { track: 0, obs: 1, delta_cost: -9.0 },
            LapEdge { track: 1, obs: 0, delta_cost: -9.0 },
            LapEdge { track: 1, obs: 1, delta_cost: -1.0 },
            LapEdge { track: 1, obs: 2, delta_cost: -1.0 },
            LapEdge { track: 2, obs: 2, delta_cost: -5.0 },
        ];

        let res = solve_partial_lap(3, 3, &edges);
        assert_eq!(res, vec![Some(1), Some(0), Some(2)]);
    }
}
