// Belief-propagation phases for large / propagation-resistant nonograms.
//
// Why: on large random planted puzzles (45x48 and up), single-line DP
// deduction forces almost no cells (~0.2%), so line-DFS and row-sequential
// search thrash. Belief propagation gives every cell a useful probability:
// each line factor sends messages to its cells computed by a *weighted*
// placement DP (forward/backward path counts where a filled cell weighs
// its current odds). Measured argmax agreement with the planted grid:
// 70–91% on the large practice instances (vs ~55% for the heuristic).
//
// Two uses:
//   * bpDecimateSolve — exact phase. Iteratively: propagate hard
//     deductions, run BP, fix the most confident cells as one batch
//     (batch size limited by an expected-error budget), recurse with
//     batch-splitting / single-cell-flip backtracking, and finish with
//     the exact line-DFS once the grid is dense. Sound throughout:
//     fixed cells are only ever *assumptions* — propagation proves
//     contradictions, verifyGrid proves solutions. Aborts (returns
//     null) when its deterministic budgets are spent or the search
//     thrashes (too many backtracks — on some instances BP beliefs
//     settle into an inconsistent "ghost" cluster; the abort keeps
//     those instances cheap and leaves them to the heuristic).
//   * bpAnnealCandidate — fallback candidate. BP argmax grid improved
//     by simulated annealing under the total run-edit cost. It
//     satisfies fewer whole lines than the row-exact heuristic grid
//     but with 3–5x lower total run cost and much higher cell
//     agreement; solveDetailed keeps whichever candidate scores
//     better under (satisfied lines, then total cost).
//
// Everything is deterministic: fixed damping, fixed iteration counts,
// seeded annealing RNG, no wall-clock dependence.

import { Solver, verifyGrid } from "./solver.ts";
import { annealImprove, lineCost } from "./heuristic.ts";

// ---------------------------------------------------------------------------
// Weighted line marginals (BP factor -> cell probabilities)
// ---------------------------------------------------------------------------

interface LineScratch {
  fwd: Float64Array;
  bwd: Float64Array;
  oddPre: Float64Array;
  zeroPre: Int32Array;
  diff: Float64Array;
}

function makeScratch(maxN: number, maxK: number): LineScratch {
  const size = (maxN + 1) * (maxK + 1) * 2;
  return {
    fwd: new Float64Array(size),
    bwd: new Float64Array(size),
    oddPre: new Float64Array(maxN + 1),
    zeroPre: new Int32Array(maxN + 1),
    diff: new Float64Array(maxN + 1),
  };
}

// Weighted marginals for one line. cells: -1 unknown / 0 / 1 (hard).
// odds[i]: fill odds for unknown cells. Writes P(filled) into `out`.
// Returns false on contradiction (no consistent placement).
export function weightedMarginals(
  sc: LineScratch,
  cells: Int8Array, n: number, clues: number[], odds: Float64Array,
  out: Float64Array,
): boolean {
  const k = clues.length;
  const Wd = k + 1;
  const { fwd, bwd, oddPre, zeroPre, diff } = sc;
  const size = (n + 1) * Wd * 2;
  fwd.fill(0, 0, size);
  bwd.fill(0, 0, size);
  oddPre[0] = 1;
  zeroPre[0] = 0;
  for (let i = 0; i < n; i++) {
    oddPre[i + 1] = oddPre[i] * (cells[i] === -1 ? odds[i] : 1);
    zeroPre[i + 1] = zeroPre[i] + (cells[i] === 0 ? 1 : 0);
  }
  const idx = (pos: number, b: number, f: number) => (pos * Wd + b) * 2 + f;
  const blockFits = (s: number, len: number) => s + len <= n && zeroPre[s + len] - zeroPre[s] === 0;
  const sepOk = (pos: number) => pos >= n || cells[pos] !== 1;
  fwd[idx(0, 0, 0)] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      for (let f = 0; f <= 1; f++) {
        const v = fwd[idx(pos, b, f)];
        if (v === 0) continue;
        if (pos < n && cells[pos] !== 1) fwd[idx(pos + 1, b, 0)] += v;
        if (b < k && f === 0) {
          const len = clues[b];
          if (blockFits(pos, len) && sepOk(pos + len)) {
            fwd[idx(pos + len, b + 1, 1)] += v * (oddPre[pos + len] / oddPre[pos]);
          }
        }
      }
    }
  }
  const total = fwd[idx(n, k, 0)] + fwd[idx(n, k, 1)];
  if (total === 0 || !Number.isFinite(total)) return false;
  bwd[idx(n, k, 0)] = 1;
  bwd[idx(n, k, 1)] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      for (let f = 0; f <= 1; f++) {
        if (pos === n && b === k) continue;
        let v = 0;
        if (pos < n && cells[pos] !== 1) v += bwd[idx(pos + 1, b, 0)];
        if (b < k && f === 0) {
          const len = clues[b];
          if (blockFits(pos, len) && sepOk(pos + len)) {
            v += (oddPre[pos + len] / oddPre[pos]) * bwd[idx(pos + len, b + 1, 1)];
          }
        }
        bwd[idx(pos, b, f)] = v;
      }
    }
  }
  diff.fill(0, 0, n + 1);
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len) || !sepOk(s + len)) continue;
      const fv = fwd[idx(s, b, 0)];
      if (fv === 0) continue;
      const bv = bwd[idx(s + len, b + 1, 1)];
      if (bv === 0) continue;
      const wgt = fv * (oddPre[s + len] / oddPre[s]) * bv;
      if (wgt === 0) continue;
      diff[s] += wgt;
      diff[s + len] -= wgt;
    }
  }
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += diff[i];
    out[i] = cells[i] !== -1 ? cells[i] : acc / total;
  }
  return true;
}

// ---------------------------------------------------------------------------
// BP engine (warm-startable message state)
// ---------------------------------------------------------------------------

export class BPEngine {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  msgR: Float64Array;
  msgC: Float64Array;
  lam: Float64Array;
  private sc: LineScratch;
  private odds: Float64Array;
  private cellsBuf: Int8Array;
  private pBuf: Float64Array;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.msgR = new Float64Array(W * H);
    this.msgC = new Float64Array(W * H);
    this.lam = new Float64Array(W * H);
    const maxN = Math.max(W, H);
    const maxK = Math.max(0, ...rowClues.map((c) => c.length), ...colClues.map((c) => c.length));
    this.sc = makeScratch(maxN, maxK);
    this.odds = new Float64Array(maxN);
    this.cellsBuf = new Int8Array(maxN);
    this.pBuf = new Float64Array(maxN);
  }

  // Run BP iterations against `fixed` (-1/0/1). Returns belief log-odds
  // (this.lam) or null on contradiction. Warm-starts from stored messages.
  run(fixed: Int8Array, maxIter: number, damping = 0.5): Float64Array | null {
    const { W, H } = this;
    const { msgR, msgC, lam } = this;
    const clampLO = (x: number) => Math.max(-25, Math.min(25, x));
    for (let i = 0; i < W * H; i++) {
      lam[i] = fixed[i] !== -1 ? (fixed[i] === 1 ? 30 : -30) : clampLO(msgR[i] + msgC[i]);
    }
    const cellsBuf = this.cellsBuf, odds = this.odds, pBuf = this.pBuf;
    for (let iter = 0; iter < maxIter; iter++) {
      let maxDelta = 0;
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          cellsBuf[c] = fixed[r * W + c];
          odds[c] = Math.exp(clampLO(lam[r * W + c] - msgR[r * W + c]));
        }
        if (!weightedMarginals(this.sc, cellsBuf, W, this.rowClues[r], odds, pBuf)) return null;
        for (let c = 0; c < W; c++) {
          const i = r * W + c;
          if (fixed[i] !== -1) continue;
          const pc = Math.min(1 - 1e-10, Math.max(1e-10, pBuf[c]));
          const mNew = Math.log(pc / (1 - pc)) - (lam[i] - msgR[i]);
          const m = msgR[i] + damping * (clampLO(mNew) - msgR[i]);
          const d = Math.abs(m - msgR[i]);
          if (d > maxDelta) maxDelta = d;
          msgR[i] = m;
        }
      }
      for (let c = 0; c < W; c++) {
        for (let r = 0; r < H; r++) {
          cellsBuf[r] = fixed[r * W + c];
          odds[r] = Math.exp(clampLO(lam[r * W + c] - msgC[r * W + c]));
        }
        if (!weightedMarginals(this.sc, cellsBuf, H, this.colClues[c], odds, pBuf)) return null;
        for (let r = 0; r < H; r++) {
          const i = r * W + c;
          if (fixed[i] !== -1) continue;
          const pc = Math.min(1 - 1e-10, Math.max(1e-10, pBuf[r]));
          const mNew = Math.log(pc / (1 - pc)) - (lam[i] - msgC[i]);
          const m = msgC[i] + damping * (clampLO(mNew) - msgC[i]);
          const d = Math.abs(m - msgC[i]);
          if (d > maxDelta) maxDelta = d;
          msgC[i] = m;
        }
      }
      for (let i = 0; i < W * H; i++) {
        lam[i] = fixed[i] !== -1 ? (fixed[i] === 1 ? 30 : -30) : clampLO(msgR[i] + msgC[i]);
      }
      if (maxDelta < 1e-3) break;
    }
    return lam;
  }
}

// ---------------------------------------------------------------------------
// Candidate scoring (shared proxy: satisfied lines first, then total cost)
// ---------------------------------------------------------------------------

export function scoreGrid(
  grid: number[][], W: number, H: number,
  rowClues: number[][], colClues: number[][],
): { linesSat: number; totalCost: number } {
  let linesSat = 0;
  let totalCost = 0;
  const col = new Int8Array(H);
  for (let r = 0; r < H; r++) {
    const cost = lineCost(Int8Array.from(grid[r]), rowClues[r]);
    totalCost += cost;
    if (cost === 0) linesSat++;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) col[r] = grid[r][c];
    const cost = lineCost(col, colClues[c]);
    totalCost += cost;
    if (cost === 0) linesSat++;
  }
  return { linesSat, totalCost };
}

// ---------------------------------------------------------------------------
// Exact phase: BP decimation with batch backtracking
// ---------------------------------------------------------------------------

export interface BPDecimateStats {
  bpRuns: number;
  nodes: number;
  dfsNodes: number;
  backtracks: number;
}

export interface BPDecimateOptions {
  errBudget?: number;
  minLam?: number;
  batchCap?: number;
  coldIters?: number;
  warmIters?: number;
  maxBpRuns?: number;
  maxNodes?: number;
  maxBacktracks?: number;
  dfsBudget?: number;
}

export function bpDecimateSolve(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
  opts: BPDecimateOptions = {},
): { grid: number[][] | null; stats: BPDecimateStats } {
  const errBudget = opts.errBudget ?? 1.0;
  const minLam = opts.minLam ?? 3.0;
  const batchCap = opts.batchCap ?? 400;
  const coldIters = opts.coldIters ?? 60;
  const warmIters = opts.warmIters ?? 20;
  const maxBpRuns = opts.maxBpRuns ?? 120;
  const maxNodes = opts.maxNodes ?? 1000;
  const maxBacktracks = opts.maxBacktracks ?? 12;
  const dfsBudget = opts.dfsBudget ?? 300_000;
  const total = W * H;
  const engine = new BPEngine(W, H, rowClues, colClues);
  const stats: BPDecimateStats = { bpRuns: 0, nodes: 0, dfsNodes: 0, backtracks: 0 };
  const prop = new Solver(W, H, rowClues, colClues, { maxNodes: 1 });
  const allRows = new Array(H).fill(true);
  const allCols = new Array(W).fill(true);
  let lastDfsUnknown = Infinity;
  const toRows = (g: Int8Array): number[][] => {
    const rows: number[][] = [];
    for (let r = 0; r < H; r++) {
      const row: number[] = [];
      for (let c = 0; c < W; c++) row.push(g[r * W + c]);
      rows.push(row);
    }
    return rows;
  };
  const sigmoidErr = (lam: number) => 1 / (1 + Math.exp(Math.abs(lam)));

  function solveNode(gridIn: Int8Array, beliefHint: Float64Array | null, depth: number): Int8Array | null {
    if (stats.nodes >= maxNodes || stats.backtracks > maxBacktracks) return null;
    stats.nodes++;
    const grid = gridIn.slice();
    if (!prop.propagate(grid, allRows, allCols)) return null;
    let unknown = 0;
    for (let i = 0; i < total; i++) if (grid[i] === -1) unknown++;
    if (unknown === 0) return grid;
    {
      // Tiered opportunistic exact-DFS finish, throttled so it is only
      // retried after the unknown count drops by at least 25%.
      const frac = unknown / total;
      let budget = 0;
      if (frac <= 0.04) budget = Math.min(dfsBudget, 60_000);
      else if (frac <= 0.08) budget = 10_000;
      else if (frac <= 0.15) budget = 800;
      if (budget > 0 && unknown < lastDfsUnknown * 0.75) {
        lastDfsUnknown = unknown;
        const fin = new Solver(W, H, rowClues, colClues, { maxNodes: budget });
        const found = fin.dfs(grid.slice());
        stats.dfsNodes += fin.nodes;
        if (found) return found;
      }
    }
    let belief = beliefHint;
    if (!belief) {
      if (stats.bpRuns >= maxBpRuns) return null;
      stats.bpRuns++;
      belief = engine.run(grid, stats.bpRuns === 1 ? coldIters : warmIters);
      if (!belief) return null;
    }
    const cand: Array<{ i: number; lam: number }> = [];
    for (let i = 0; i < total; i++) if (grid[i] === -1) cand.push({ i, lam: belief[i] });
    cand.sort((a, b) => Math.abs(b.lam) - Math.abs(a.lam));
    const batch: Array<{ i: number; lam: number }> = [];
    let errSum = 0;
    for (const cd of cand) {
      if (batch.length >= batchCap) break;
      const e = sigmoidErr(cd.lam);
      if (batch.length > 0 && (Math.abs(cd.lam) < minLam || errSum + e > errBudget)) break;
      batch.push(cd);
      errSum += e;
    }
    if (!batch.length) batch.push(cand[0]);
    return tryBatch(grid, batch, belief, depth);
  }

  function tryBatch(
    grid: Int8Array, batch: Array<{ i: number; lam: number }>,
    belief: Float64Array, depth: number,
  ): Int8Array | null {
    const g2 = grid.slice();
    for (const cd of batch) g2[cd.i] = cd.lam >= 0 ? 1 : 0;
    const r = solveNode(g2, null, depth + 1);
    if (r) return r;
    stats.backtracks++;
    if (stats.backtracks > maxBacktracks) return null;
    if (batch.length > 1) {
      return tryBatch(grid, batch.slice(0, Math.ceil(batch.length / 2)), belief, depth);
    }
    const cd = batch[0];
    const g3 = grid.slice();
    g3[cd.i] = cd.lam >= 0 ? 0 : 1;
    return solveNode(g3, null, depth + 1);
  }

  const found = solveNode(new Int8Array(total).fill(-1), null, 0);
  if (found) {
    const rows = toRows(found);
    if (verifyGrid(rows, W, H, rowClues, colClues)) return { grid: rows, stats };
  }
  return { grid: null, stats };
}

// ---------------------------------------------------------------------------
// Fallback candidate: BP argmax + annealing
// ---------------------------------------------------------------------------

export function bpAnnealCandidate(
  W: number, H: number,
  rowClues: number[][], colClues: number[][],
): number[][] | null {
  const engine = new BPEngine(W, H, rowClues, colClues);
  const belief = engine.run(new Int8Array(W * H).fill(-1), 60);
  if (!belief) return null;
  const argmax: number[][] = [];
  for (let r = 0; r < H; r++) {
    const row: number[] = [];
    for (let c = 0; c < W; c++) row.push(belief[r * W + c] >= 0 ? 1 : 0);
    argmax.push(row);
  }
  if (verifyGrid(argmax, W, H, rowClues, colClues)) return argmax;
  const iterations = Math.min(600_000, Math.max(100_000, 20 * W * H));
  const ann = annealImprove(argmax, W, H, rowClues, colClues, iterations, 777);
  return ann.grid;
}
