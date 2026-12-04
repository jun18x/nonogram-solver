// Heuristic completion for large / propagation-resistant instances.
//
// Method (deterministic throughout):
//   1. Greedy row-by-row construction: for each row, generate up to K
//      candidate placements (block starts ordered by the columns' remaining
//      fill demand) and keep the one with the lowest total column cost.
//      The result satisfies every row clue exactly.
//   2. Alternating-projection improvement: repeat rounds of
//        - a column pass: each column is replaced by the candidate placement
//          (of its own clue) that minimises the total ROW cost, and
//        - a row pass: each row is replaced by the candidate placement that
//          minimises the total COLUMN cost,
//      keeping the current line whenever no candidate is better (so the
//      total cost never increases). Stop when the total cost is 0 (an exact
//      solution — the caller verifies) or a full round makes no improvement.
//
// Line cost: encode the line's runs of 1s, then an edit distance to the clue
// where substituting a run length a->b costs |a-b|, deleting a run costs its
// length, inserting a block costs its length. Cost is 0 iff the runs equal
// the clue exactly.

export function lineCost(line: Int8Array, clue: number[]): number {
  // runs of 1s
  let R = 0;
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === 1) run++;
    else if (run > 0) { runs.push(run); run = 0; }
  }
  if (run > 0) runs.push(run);
  R = runs.length;
  const C = clue.length;
  let prev = new Float64Array(C + 1);
  let cur = new Float64Array(C + 1);
  for (let j = 1; j <= C; j++) prev[j] = prev[j - 1] + clue[j - 1];
  for (let i = 1; i <= R; i++) {
    cur[0] = prev[0] + runs[i - 1];
    for (let j = 1; j <= C; j++) {
      const sub = prev[j - 1] + Math.abs(runs[i - 1] - clue[j - 1]);
      const del = prev[j] + runs[i - 1];
      const ins = cur[j - 1] + clue[j - 1];
      cur[j] = Math.min(sub, del, ins);
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  return prev[C];
}

// Backwards-compatible alias (earlier name).
export const columnCost = lineCost;

function totalCostInDirection(
  grid: Int8Array, W: number, H: number,
  clues: number[][], byColumn: boolean,
): number {
  let total = 0;
  if (byColumn) {
    const col = new Int8Array(H);
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) col[r] = grid[r * W + c];
      total += lineCost(col, clues[c]);
    }
  } else {
    for (let r = 0; r < H; r++) total += lineCost(grid.subarray(r * W, (r + 1) * W), clues[r]);
  }
  return total;
}

// Generate up to `limit` placements for a line of length n, best
// demand-score first (score = log-likelihood under per-cell fill ratios).
function genCandidates(n: number, clue: number[], ratio: Float64Array, limit: number): Int8Array[] {
  const k = clue.length;
  const sufNeed = new Int32Array(k + 1);
  for (let i = k - 1; i >= 0; i--) sufNeed[i] = sufNeed[i + 1] + clue[i] + (i + 1 < k ? 1 : 0);
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  function rec(pos: number, b: number): void {
    if (out.length >= limit) return;
    if (b === k) { out.push(cur.slice()); return; }
    const len = clue[b];
    const maxStart = n - sufNeed[b];
    const starts: Array<{ s: number; score: number }> = [];
    for (let s = pos; s <= maxStart; s++) {
      let score = 0;
      for (let c = s; c < s + len; c++) score += Math.log(ratio[c]);
      for (let c = pos; c < s; c++) score += Math.log(1 - ratio[c]);
      starts.push({ s, score });
    }
    starts.sort((a, z) => z.score - a.score || a.s - z.s);
    for (const { s } of starts) {
      for (let c = s; c < s + len; c++) cur[c] = 1;
      rec(s + len + 1, b + 1);
      for (let c = s; c < s + len; c++) cur[c] = 0;
      if (out.length >= limit) return;
    }
  }
  rec(0, 0);
  return out;
}

// Deterministic RNG (mulberry32) for the annealer — fixed seeds only, so
// repeated runs produce identical output.
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Simulated-annealing improvement of a complete grid under the true total
 * cost (sum of lineCost over all rows and columns; 0 = exact solution).
 * Moves flip one cell; the delta only needs that cell's row and column
 * costs recomputed. Deterministic: seeded RNG, fixed iteration count,
 * geometric cooling. Returns the best grid seen (by total cost).
 */
export function annealImprove(
  start: number[][],
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  iterations: number,
  seed = 0xc0ffee,
): { grid: number[][]; totalCost: number } {
  const W = width;
  const H = height;
  const grid = new Int8Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) grid[r * W + c] = start[r][c] ? 1 : 0;
  const rowCosts = new Float64Array(H);
  const colCosts = new Float64Array(W);
  const colBuf = new Int8Array(H);
  const colCostAt = (c: number): number => {
    for (let r = 0; r < H; r++) colBuf[r] = grid[r * W + c];
    return lineCost(colBuf, colClues[c]);
  };
  let total = 0;
  for (let r = 0; r < H; r++) { rowCosts[r] = lineCost(grid.subarray(r * W, (r + 1) * W), rowClues[r]); total += rowCosts[r]; }
  for (let c = 0; c < W; c++) { colCosts[c] = colCostAt(c); total += colCosts[c]; }
  let best = grid.slice();
  let bestTotal = total;
  const rand = mulberry32(seed);
  const T0 = 2.5;
  const T1 = 0.05;
  for (let i = 0; i < iterations && total > 0; i++) {
    const T = T0 * Math.pow(T1 / T0, i / iterations);
    const r = Math.floor(rand() * H);
    const c = Math.floor(rand() * W);
    const idx = r * W + c;
    grid[idx] = grid[idx] === 1 ? 0 : 1;
    const newRow = lineCost(grid.subarray(r * W, (r + 1) * W), rowClues[r]);
    const newCol = colCostAt(c);
    const delta = newRow - rowCosts[r] + (newCol - colCosts[c]);
    if (delta <= 0 || rand() < Math.exp(-delta / T)) {
      total += delta;
      rowCosts[r] = newRow;
      colCosts[c] = newCol;
      if (total < bestTotal) { bestTotal = total; best = grid.slice(); }
    } else {
      grid[idx] = grid[idx] === 1 ? 0 : 1; // revert
    }
  }
  const rows: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(Array.from(best.slice(r * W, (r + 1) * W)));
  return { grid: rows, totalCost: bestTotal };
}

export interface HeuristicResult {
  grid: number[][];
  columnCostTotal: number;
  columnsSatisfied: number;
}

/**
 * Alternating-projection improvement of an arbitrary complete grid:
 * repeat rounds of a column pass (columns become exact, total row cost
 * minimised) and a row pass (rows become exact, total column cost
 * minimised), keeping the current line whenever no candidate is better.
 * Ends with a row pass, so the result satisfies every row clue exactly.
 * Exported so other phases (e.g. BP-guided search) can use it as a
 * candidate generator from a better starting point.
 */
export function alternatingProject(
  start: number[][],
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  candidatesPerLine = 8,
  maxRounds = 4,
): number[][] {
  const W = width;
  const H = height;
  const rowNeed = rowClues.map((cl) => cl.reduce((a, b) => a + b, 0));
  const colNeed = colClues.map((cl) => cl.reduce((a, b) => a + b, 0));
  const g = new Int8Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) g[r * W + c] = start[r][c] ? 1 : 0;
  const getRow = (r: number) => g.slice(r * W, (r + 1) * W);
  const getCol = (c: number) => {
    const col = new Int8Array(H);
    for (let r = 0; r < H; r++) col[r] = g[r * W + c];
    return col;
  };
  const setCol = (c: number, vals: Int8Array) => {
    for (let r = 0; r < H; r++) g[r * W + c] = vals[r];
  };
  let prevTotal = Infinity;
  for (let round = 0; round < maxRounds; round++) {
    const total = totalCostInDirection(g, W, H, rowClues, false) +
      totalCostInDirection(g, W, H, colClues, true);
    if (total === 0 || total >= prevTotal) break;
    prevTotal = total;
    for (let c = 0; c < W; c++) {
      const ratio = new Float64Array(H);
      for (let r = 0; r < H; r++) {
        let filledOthers = 0;
        for (let q = 0; q < W; q++) if (q !== c) filledOthers += g[r * W + q];
        ratio[r] = rowNeed[r] - filledOthers >= 1 ? 0.9 : 0.1;
      }
      const current = getCol(c);
      let best: Int8Array = current;
      let bestCost = totalCostInDirection(g, W, H, rowClues, false);
      for (const cand of genCandidates(H, colClues[c], ratio, candidatesPerLine)) {
        setCol(c, cand);
        const cost = totalCostInDirection(g, W, H, rowClues, false);
        if (cost < bestCost) { bestCost = cost; best = cand; }
      }
      setCol(c, best);
    }
    for (let r = 0; r < H; r++) {
      const ratio = new Float64Array(W);
      for (let c = 0; c < W; c++) {
        let filledOthers = 0;
        for (let q = 0; q < H; q++) if (q !== r) filledOthers += g[q * W + c];
        ratio[c] = colNeed[c] - filledOthers >= 1 ? 0.9 : 0.1;
      }
      const current = getRow(r);
      let best: Int8Array = current;
      let bestCost = totalCostInDirection(g, W, H, colClues, true);
      for (const cand of genCandidates(W, rowClues[r], ratio, candidatesPerLine)) {
        g.set(cand, r * W);
        const cost = totalCostInDirection(g, W, H, colClues, true);
        if (cost < bestCost) { bestCost = cost; best = cand; }
      }
      g.set(best, r * W);
    }
  }
  const rows: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(Array.from(g.slice(r * W, (r + 1) * W)));
  return rows;
}

export function heuristicSolve(
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  candidatesPerLine = 8,
  maxRounds = 4,
): HeuristicResult {
  const W = width;
  const H = height;
  const grid = new Int8Array(W * H);
  const rowNeed = rowClues.map((cl) => cl.reduce((a, b) => a + b, 0));
  const colNeed = colClues.map((cl) => cl.reduce((a, b) => a + b, 0));

  // ---- Phase 1: greedy row construction (rows exact, columns minimised).
  for (let r = 0; r < H; r++) {
    const ratio = new Float64Array(W);
    for (let c = 0; c < W; c++) {
      let filled = 0;
      for (let q = 0; q < r; q++) filled += grid[q * W + c];
      ratio[c] = Math.min(0.98, Math.max(0.02, (colNeed[c] - filled) / (H - r)));
    }
    const cands = genCandidates(W, rowClues[r], ratio, candidatesPerLine);
    let best: Int8Array | null = null;
    let bestCost = Infinity;
    for (const cand of cands) {
      grid.set(cand, r * W);
      const cost = totalCostInDirection(grid, W, H, colClues, true);
      if (cost < bestCost) { bestCost = cost; best = cand; }
    }
    if (best) grid.set(best, r * W);
  }

  // ---- Phase 2 (as a reusable step): alternating row/column passes
  // (see alternatingProject, exported above).
  const alternating = (start: Int8Array): Int8Array => {
    const rowsIn: number[][] = [];
    for (let r = 0; r < H; r++) rowsIn.push(Array.from(start.slice(r * W, (r + 1) * W)));
    const rowsOut = alternatingProject(rowsIn, W, H, rowClues, colClues, candidatesPerLine, maxRounds);
    const out = new Int8Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) out[r * W + c] = rowsOut[r][c];
    return out;
  };

  const toRows = (g: Int8Array): number[][] => {
    const rows: number[][] = [];
    for (let r = 0; r < H; r++) rows.push(Array.from(g.slice(r * W, (r + 1) * W)));
    return rows;
  };
  const toFlat = (rows: number[][]): Int8Array => {
    const g = new Int8Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) g[r * W + c] = rows[r][c];
    return g;
  };
  const score = (rows: number[][]): { linesSat: number; totalCost: number; colCost: number; colsSat: number } => {
    const g = new Int8Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) g[r * W + c] = rows[r][c];
    let linesSat = 0;
    let totalCost = 0;
    for (let r = 0; r < H; r++) {
      const cost = lineCost(g.subarray(r * W, (r + 1) * W), rowClues[r]);
      totalCost += cost;
      if (cost === 0) linesSat++;
    }
    let colCost = 0;
    let colsSat = 0;
    const col = new Int8Array(H);
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) col[r] = g[r * W + c];
      const cost = lineCost(col, colClues[c]);
      colCost += cost;
      totalCost += cost;
      if (cost === 0) { colsSat++; linesSat++; }
    }
    return { linesSat, totalCost, colCost, colsSat };
  };

  // Candidates: A = alternating(greedy), B = anneal(A),
  // C = alternating(B) — C restores one exact direction from a much better
  // starting point than the greedy grid. Pick the best by (most satisfied
  // lines, then lowest total cost).
  const better = (
    a: { linesSat: number; totalCost: number },
    b: { linesSat: number; totalCost: number },
  ) => a.linesSat > b.linesSat || (a.linesSat === b.linesSat && a.totalCost < b.totalCost);

  const altRows = toRows(alternating(grid));
  let chosen = altRows;
  let chosenScore = score(altRows);
  if (chosenScore.totalCost > 0) {
    // Large instances get a shorter anneal: the BP-guided phases in
    // solver.ts provide the strong low-cost candidate there, and the
    // wall-clock budget matters more than the last cost points here.
    const perCell = W * H > 2500 ? 30 : 60;
    const iterations = Math.min(900_000, Math.max(150_000, perCell * W * H));
    const ann = annealImprove(altRows, W, H, rowClues, colClues, iterations);
    const annScore = score(ann.grid);
    if (better(annScore, chosenScore)) { chosen = ann.grid; chosenScore = annScore; }
    const annAltRows = toRows(alternating(toFlat(ann.grid)));
    const annAltScore = score(annAltRows);
    if (better(annAltScore, chosenScore)) { chosen = annAltRows; chosenScore = annAltScore; }
  }
  return {
    grid: chosen,
    columnCostTotal: chosenScore.colCost,
    columnsSatisfied: chosenScore.colsSat,
  };
}
