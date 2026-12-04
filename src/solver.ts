// Nonogram solver core — dependency-free, deterministic.
//
// API:
//   solve(width, height, rowClues, colClues, options?) -> number[][] | null
//     rowClues: number[height][], colClues: number[width][]
//     returns grid of 0/1 rows, or null if no solution exists / search budget
//     was exhausted without even a partial fallback (see SolveResult below).
//   solveDetailed(...) -> { grid, solved, nodes, fallbackUsed }
//     grid may be a best-effort partial completion when solved === false.
//
// Method:
//   1. Line deduction by dynamic programming over block placements
//      (forward/backward reachability over (pos, block, prevFilled) states,
//      with O(1) block-fit checks via prefix sums). This computes, for every
//      cell of a line, whether it can be filled / can be empty in *some*
//      consistent placement — strictly stronger than naive placement
//      enumeration and polynomial in line length.
//   2. Constraint propagation with a dirty-line queue (only lines crossing a
//      changed cell are re-examined).
//   3. DFS search: at each node propagate, then branch on a whole line —
//      the tightest lines are ranked by slack (cheap) and the one with the
//      fewest consistent placements (exact DP count, evaluated for at most
//      8 candidates) is chosen; its placements are tried in an order scored
//      by the crossing lines' remaining fill demand. If the chosen line has
//      too many placements, branch on its first unknown cell instead.
//      Deterministic tie-breaking everywhere. No randomness, no wall-clock
//      dependence in the default configuration (the search budget is a node
//      count, so two runs on the same input produce identical output).
//      (An exact-marginal cell-branching variant was tried and measured
//      worse on random planted puzzles: whole-line assignments trigger far
//      stronger propagation cascades.)
//   4. Fallback: if the node budget is exhausted, return the most-assigned
//      contradiction-free partial grid seen, completed row-by-row with each
//      row's first consistent placement ("line-guess" style), so the caller
//      always gets a plausible grid rather than nothing.
//   solveDetailed orchestrates the phases: propagation -> line-DFS ->
//   row-sequential search -> (large instances) BP decimation (see bp.ts)
//   -> heuristic completion, with a BP-argmax+anneal grid as an extra
//   fallback candidate for large instances.

import { sequentialSolve } from "./sequential.ts";
import { heuristicSolve } from "./heuristic.ts";
import { bpDecimateSolve, bpAnnealCandidate, scoreGrid } from "./bp.ts";

export interface SolveOptions {
  /** Deterministic search budget (DFS nodes). Default scales with area. */
  maxNodes?: number;
  /** "propagateOnly" stops after propagation (used by tests to check whether
   *  pure line-solving finishes a puzzle). Default: all phases. */
  phases?: "all" | "propagateOnly";
  /**
   * Optional emergency wall-clock deadline (ms epoch, e.g. Date.now()+5000).
   * Off by default: using it can make output timing-dependent. It exists only
   * as a safety valve for a caller facing a hard external time limit.
   */
  deadlineMs?: number;
}

export interface SolveResult {
  grid: number[][] | null;
  solved: boolean;
  nodes: number;
  fallbackUsed: boolean;
}

const UNKNOWN = -1;

// ---------------------------------------------------------------------------
// Line DP
// ---------------------------------------------------------------------------

interface LineInfo {
  /** null on contradiction, else per-cell: bit1 = can be filled, bit2 = can be empty */
  cellMask: Int8Array | null;
  /** number of consistent placements (Float64; only when needCount) */
  count: number;
  /** per-cell number of placements in which the cell is filled (needCount only) */
  filledCount: Float64Array | null;
}

const COUNT_CAP = 1e300;

// Analyse one line. `cells` is an Int8Array view (length n) with -1/0/1.
// Returns forced deductions via cellMask, or null mask on contradiction.
export function analyseLine(cells: Int8Array, n: number, clues: number[], needCount = false): LineInfo {
  const k = clues.length;
  // Prefix counts: cnt0[i] = #cells in [0,i) that are 0 (cannot be filled),
  // cnt1[i] = #cells in [0,i) that are 1 (cannot be empty).
  const cnt0 = new Int32Array(n + 1);
  const cnt1 = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    cnt0[i + 1] = cnt0[i] + (cells[i] === 0 ? 1 : 0);
    cnt1[i + 1] = cnt1[i] + (cells[i] === 1 ? 1 : 0);
  }
  const blockFits = (start: number, len: number): boolean =>
    start + len <= n && cnt0[start + len] - cnt0[start] === 0;
  const sepOk = (pos: number): boolean => pos >= n || cells[pos] !== 1;

  // State: (pos, blockIdx, prevFilled 0/1). Index: ((pos*(k+1))+blockIdx)*2+f
  const W = k + 1;
  const size = (n + 1) * W * 2;
  const idx = (pos: number, b: number, f: number) => (pos * W + b) * 2 + f;
  const fwd = new Uint8Array(size);
  const bwd = new Uint8Array(size);
  const fwdCount = needCount ? new Float64Array(size) : null; // capped path counts

  fwd[idx(0, 0, 0)] = 1;
  if (fwdCount) fwdCount[idx(0, 0, 0)] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      for (let f = 0; f <= 1; f++) {
        const s = idx(pos, b, f);
        if (!fwd[s]) continue;
        const c = fwdCount ? fwdCount[s] : 0;
        if (pos < n && cells[pos] !== 1) {
          // place empty
          const t = idx(pos + 1, b, 0);
          fwd[t] = 1;
          if (fwdCount) fwdCount[t] = Math.min(COUNT_CAP, fwdCount[t] + c);
        }
        if (b < k && f === 0) {
          const len = clues[b];
          if (blockFits(pos, len) && sepOk(pos + len)) {
            const t = idx(pos + len, b + 1, 1);
            fwd[t] = 1;
            if (fwdCount) fwdCount[t] = Math.min(COUNT_CAP, fwdCount[t] + c);
          }
        }
      }
    }
  }
  const endA = idx(n, k, 0);
  const endB = idx(n, k, 1);
  if (!fwd[endA] && !fwd[endB]) return { cellMask: null, count: 0, filledCount: null };
  const count = fwdCount ? Math.min(COUNT_CAP, fwdCount[endA] + fwdCount[endB]) : -1;

  bwd[endA] = 1;
  bwd[endB] = 1;
  const bwdCount = fwdCount ? new Float64Array(size) : null;
  if (bwdCount) { bwdCount[endA] = 1; bwdCount[endB] = 1; }
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      for (let f = 0; f <= 1; f++) {
        const s = idx(pos, b, f);
        if (pos === n && b === k) continue;
        let ok = 0;
        let ways = 0;
        if (pos < n && cells[pos] !== 1 && bwd[idx(pos + 1, b, 0)]) {
          ok = 1;
          if (bwdCount) ways += bwdCount[idx(pos + 1, b, 0)];
        }
        if (b < k && f === 0) {
          const len = clues[b];
          if (blockFits(pos, len) && sepOk(pos + len) && bwd[idx(pos + len, b + 1, 1)]) {
            ok = 1;
            if (bwdCount) ways += bwdCount[idx(pos + len, b + 1, 1)];
          }
        }
        bwd[s] = ok;
        if (bwdCount) bwdCount[s] = Math.min(COUNT_CAP, ways);
      }
    }
  }

  // Derive per-cell possibilities from states that are on some full path.
  const cellMask = new Int8Array(n); // bit1 filled possible, bit2 empty possible
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      for (let f = 0; f <= 1; f++) {
        const s = idx(pos, b, f);
        if (!fwd[s] || !bwd[s]) continue;
        if (pos < n && cells[pos] !== 1 && bwd[idx(pos + 1, b, 0)]) {
          cellMask[pos] |= 2; // can be empty
        }
        if (b < k && f === 0) {
          const len = clues[b];
          if (blockFits(pos, len) && sepOk(pos + len) && bwd[idx(pos + len, b + 1, 1)]) {
            for (let p = pos; p < pos + len; p++) cellMask[p] |= 1; // can be filled
          }
        }
      }
    }
  }
  let filledCount: Float64Array | null = null;
  if (fwdCount && bwdCount) {
    filledCount = new Float64Array(n);
    for (let pos = 0; pos <= n; pos++) {
      for (let b = 0; b < k; b++) {
        const s = idx(pos, b, 0);
        if (!fwd[s] || fwdCount[s] === 0) continue;
        const len = clues[b];
        if (!blockFits(pos, len) || !sepOk(pos + len)) continue;
        const t = idx(pos + len, b + 1, 1);
        if (!bwd[t] || bwdCount[t] === 0) continue;
        const ways = Math.min(COUNT_CAP, fwdCount[s] * bwdCount[t]);
        for (let p = pos; p < pos + len; p++) filledCount[p] = Math.min(COUNT_CAP, filledCount[p] + ways);
      }
    }
  }
  return { cellMask, count, filledCount };
}

// Enumerate consistent placements of a line, in deterministic (leftmost-first)
// order, up to `limit`. A placement is an Int8Array of 0/1 of length n.
// Used only for branching lines whose placement count is small.
export function enumeratePlacements(
  cells: Int8Array,
  n: number,
  clues: number[],
  limit: number,
): Int8Array[] {
  const out: Int8Array[] = [];
  const cur = new Int8Array(n); // default 0 (empty)
  const k = clues.length;
  // suffix minimum space needed for blocks b..k-1 (blocks + separators)
  const suffixNeed = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) suffixNeed[b] = suffixNeed[b + 1] + clues[b] + (b + 1 < k ? 1 : 0);

  function rec(pos: number, b: number): void {
    if (out.length >= limit) return;
    if (b === k) {
      // rest must be empty-able
      for (let p = pos; p < n; p++) if (cells[p] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clues[b];
    const maxStart = n - suffixNeed[b];
    for (let s = pos; s <= maxStart; s++) {
      // cells [pos, s) become empty: must not contain a known 1
      let ok = true;
      for (let p = pos; p < s && ok; p++) if (cells[p] === 1) ok = false;
      // block [s, s+len): must not contain a known 0
      for (let p = s; p < s + len && ok; p++) if (cells[p] === 0) ok = false;
      // separator after block must not be a known 1
      if (ok && s + len < n && cells[s + len] === 1) ok = false;
      if (!ok) {
        // if cells[s] itself is a known 1 we cannot skip past it as empty
        if (cells[s] === 1) return;
        continue;
      }
      for (let p = s; p < s + len; p++) cur[p] = 1;
      rec(s + len + (s + len < n ? 1 : 0), b + 1);
      for (let p = s; p < s + len; p++) cur[p] = 0;
      if (out.length >= limit) return;
      // if cells[s] is a known 1, that 1 must be covered by this block start
      if (cells[s] === 1) return;
    }
  }
  rec(0, 0);
  return out;
}

// First consistent placement for a line (for the fallback completion).
function firstPlacement(cells: Int8Array, n: number, clues: number[]): Int8Array | null {
  const list = enumeratePlacements(cells, n, clues, 1);
  return list.length ? list[0] : null;
}

// ---------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------

export class Solver {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
  nodes = 0;
  maxNodes: number;
  deadlineMs: number | null;
  aborted = false;
  bestPartial: Int8Array | null = null;
  bestPartialAssigned = -1;

  constructor(w: number, h: number, rc: number[][], cc: number[][], opts: SolveOptions) {
    this.width = w;
    this.height = h;
    this.rowClues = rc;
    this.colClues = cc;
    this.maxNodes = opts.maxNodes ?? Math.max(20_000, 400 * w * h);
    this.deadlineMs = opts.deadlineMs ?? null;
  }

  rowCells(grid: Int8Array, r: number): Int8Array {
    return grid.subarray(r * this.width, (r + 1) * this.width);
  }

  colCells(grid: Int8Array, c: number): Int8Array {
    const out = new Int8Array(this.height);
    for (let r = 0; r < this.height; r++) out[r] = grid[r * this.width + c];
    return out;
  }

  setCol(grid: Int8Array, c: number, vals: Int8Array): void {
    for (let r = 0; r < this.height; r++) grid[r * this.width + c] = vals[r];
  }

  /**
   * Propagate. `dirtyRows`/`dirtyCols` are boolean arrays seeding the queue;
   * pass all-true for a fresh grid. Returns false on contradiction.
   * Mutates grid. Also records the best partial grid seen.
   */
  propagate(grid: Int8Array, dirtyRows: boolean[], dirtyCols: boolean[]): boolean {
    const { width: W, height: H } = this;
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const inRow = new Uint8Array(H);
    const inCol = new Uint8Array(W);
    for (let r = 0; r < H; r++) if (dirtyRows[r]) { rowQ.push(r); inRow[r] = 1; }
    for (let c = 0; c < W; c++) if (dirtyCols[c]) { colQ.push(c); inCol[c] = 1; }
    let qi = 0;
    let qj = 0;
    while (qi < rowQ.length || qj < colQ.length) {
      while (qi < rowQ.length) {
        const r = rowQ[qi++];
        inRow[r] = 0;
        const cells = this.rowCells(grid, r);
        const info = analyseLine(cells, W, this.rowClues[r]);
        if (!info.cellMask) return false;
        for (let c = 0; c < W; c++) {
          if (cells[c] === UNKNOWN) {
            const m = info.cellMask[c];
            if (m === 1) cells[c] = 1;
            else if (m === 2) cells[c] = 0;
            else if (m === 0) return false;
            else continue;
            if (!inCol[c]) { colQ.push(c); inCol[c] = 1; }
          } else if (info.cellMask[c] === 0) return false;
        }
      }
      while (qj < colQ.length) {
        const c = colQ[qj++];
        inCol[c] = 0;
        const cells = this.colCells(grid, c);
        const info = analyseLine(cells, H, this.colClues[c]);
        if (!info.cellMask) return false;
        const changedRows: number[] = [];
        for (let r = 0; r < H; r++) {
          if (cells[r] === UNKNOWN) {
            const m = info.cellMask[r];
            if (m === 1) { cells[r] = 1; changedRows.push(r); }
            else if (m === 2) { cells[r] = 0; changedRows.push(r); }
            else if (m === 0) return false;
          } else if (info.cellMask[r] === 0) return false;
        }
        if (changedRows.length) {
          this.setCol(grid, c, cells);
          for (const r of changedRows) if (!inRow[r]) { rowQ.push(r); inRow[r] = 1; }
        }
      }
    }
    // record best partial
    let assigned = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) assigned++;
    if (assigned > this.bestPartialAssigned) {
      this.bestPartialAssigned = assigned;
      this.bestPartial = grid.slice();
    }
    return true;
  }

  isComplete(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // Slack of a line: unknown cells minus the minimum space its remaining
  // blocks need. Small slack => few placements => good branching line.
  lineSlack(cells: Int8Array, n: number, clues: number[]): number {
    let unknown = 0;
    let filled = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === UNKNOWN) unknown++;
      else if (cells[i] === 1) filled++;
    }
    let need = 0;
    for (const v of clues) need += v;
    const remaining = need - filled;
    if (remaining < 0) return -1;
    // minimum unknown cells consumed: remaining filled + at least one
    // separator between not-yet-complete blocks (rough lower bound: use
    // remaining blocks estimate via clues count minus completed blocks is
    // complex; the filled-based bound is still a useful ranking key).
    return unknown - remaining;
  }

  // Pick a branching line: rank undecided lines by slack (cheap), then get
  // exact placement counts (line DP) for the few tightest lines and keep
  // the smallest count. Deterministic order: rows before columns, then index.
  pickBranchLine(grid: Int8Array): { isRow: boolean; index: number; count: number } | null {
    interface Cand { isRow: boolean; index: number; slack: number; ord: number }
    const cands: Cand[] = [];
    let ord = 0;
    for (let r = 0; r < this.height; r++) {
      const cells = this.rowCells(grid, r);
      let hasUnknown = false;
      for (let c = 0; c < this.width; c++) if (cells[c] === UNKNOWN) { hasUnknown = true; break; }
      if (hasUnknown) cands.push({ isRow: true, index: r, slack: this.lineSlack(cells, this.width, this.rowClues[r]), ord: ord++ });
    }
    for (let c = 0; c < this.width; c++) {
      const cells = this.colCells(grid, c);
      let hasUnknown = false;
      for (let r = 0; r < this.height; r++) if (cells[r] === UNKNOWN) { hasUnknown = true; break; }
      if (hasUnknown) cands.push({ isRow: false, index: c, slack: this.lineSlack(cells, this.height, this.colClues[c]), ord: ord++ });
    }
    if (!cands.length) return null;
    cands.sort((a, b) => a.slack - b.slack || a.ord - b.ord);
    let best: { isRow: boolean; index: number; count: number } | null = null;
    const MAX_COUNTED = 8;
    for (let i = 0; i < Math.min(MAX_COUNTED, cands.length); i++) {
      const cand = cands[i];
      const cells = cand.isRow ? this.rowCells(grid, cand.index) : this.colCells(grid, cand.index);
      const n = cand.isRow ? this.width : this.height;
      const clues = cand.isRow ? this.rowClues[cand.index] : this.colClues[cand.index];
      const info = analyseLine(cells, n, clues, true);
      if (!info.cellMask) continue;
      if (!best || info.count < best.count) best = { isRow: cand.isRow, index: cand.index, count: info.count };
      if (best.count <= 2) break;
    }
    if (!best) {
      const cand = cands[0];
      return { isRow: cand.isRow, index: cand.index, count: Number.POSITIVE_INFINITY };
    }
    return best;
  }

  // Per-position estimates in (0,1) of how likely each cell of the branch
  // line is filled, from the crossing lines: (clue sum - already filled) /
  // unknown cells. Used to order placements / cell values.
  demandRatios(grid: Int8Array, isRow: boolean, index: number): Float64Array {
    const n = isRow ? this.width : this.height;
    const out = new Float64Array(n);
    for (let p = 0; p < n; p++) {
      const clues = isRow ? this.colClues[p] : this.rowClues[p];
      let need = 0;
      for (const v of clues) need += v;
      let unknown = 0;
      const m = isRow ? this.height : this.width;
      for (let q = 0; q < m; q++) {
        const cross = isRow ? grid[q * this.width + p] : grid[p * this.width + q];
        if (cross === 1) need--;
        else if (cross === UNKNOWN) unknown++;
      }
      out[p] = unknown > 0 ? Math.min(0.98, Math.max(0.02, need / unknown)) : 0.5;
    }
    return out;
  }

  dfs(grid: Int8Array): Int8Array | null {
    if (this.aborted) return null;
    if (this.nodes >= this.maxNodes) { this.aborted = true; return null; }
    if (this.deadlineMs !== null && this.nodes % 64 === 0 && Date.now() > this.deadlineMs) {
      this.aborted = true;
      return null;
    }
    this.nodes++;
    const branch = this.pickBranchLine(grid);
    if (!branch) return this.isComplete(grid) ? grid : null;

    const BRANCH_ENUM_LIMIT = 64;
    if (branch.count <= BRANCH_ENUM_LIMIT) {
      const cells = branch.isRow
        ? this.rowCells(grid, branch.index).slice()
        : this.colCells(grid, branch.index);
      const n = branch.isRow ? this.width : this.height;
      const clues = branch.isRow ? this.rowClues[branch.index] : this.colClues[branch.index];
      const placements = enumeratePlacements(cells, n, clues, BRANCH_ENUM_LIMIT);
      // Try placements that agree with crossing lines' remaining demand
      // first (log-likelihood under per-column/row fill ratios).
      const ratio = this.demandRatios(grid, branch.isRow, branch.index);
      const scored = placements.map((p, ord) => {
        let s = 0;
        for (let i = 0; i < n; i++) {
          if (cells[i] !== UNKNOWN) continue;
          s += p[i] === 1 ? Math.log(ratio[i]) : Math.log(1 - ratio[i]);
        }
        return { p, ord, s };
      });
      scored.sort((a, b) => b.s - a.s || a.ord - b.ord);
      for (const { p } of scored) {
        const child = grid.slice();
        const dirtyRows = new Array(this.height).fill(false);
        const dirtyCols = new Array(this.width).fill(false);
        if (branch.isRow) {
          child.set(p, branch.index * this.width);
          dirtyRows[branch.index] = true;
          for (let c = 0; c < this.width; c++) dirtyCols[c] = true;
        } else {
          this.setCol(child, branch.index, p);
          dirtyCols[branch.index] = true;
          for (let r = 0; r < this.height; r++) dirtyRows[r] = true;
        }
        if (this.propagate(child, dirtyRows, dirtyCols)) {
          if (this.isComplete(child)) return child;
          const res = this.dfs(child);
          if (res) return res;
        }
        if (this.aborted) return null;
      }
      return null;
    }

    // Branch line has many placements: branch on its first unknown cell,
    // likelier value (by crossing demand) first.
    let cellPos = -1;
    if (branch.isRow) {
      const cells = this.rowCells(grid, branch.index);
      for (let c = 0; c < this.width; c++) if (cells[c] === UNKNOWN) { cellPos = c; break; }
    } else {
      const cells = this.colCells(grid, branch.index);
      for (let r = 0; r < this.height; r++) if (cells[r] === UNKNOWN) { cellPos = r; break; }
    }
    if (cellPos < 0) return null;
    const ratio = this.demandRatios(grid, branch.isRow, branch.index);
    const order = ratio[cellPos] >= 0.5 ? [1, 0] : [0, 1];
    for (const v of order) {
      const child = grid.slice();
      const dirtyRows = new Array(this.height).fill(false);
      const dirtyCols = new Array(this.width).fill(false);
      if (branch.isRow) {
        child[branch.index * this.width + cellPos] = v;
        dirtyRows[branch.index] = true;
        dirtyCols[cellPos] = true;
      } else {
        child[cellPos * this.width + branch.index] = v;
        dirtyRows[cellPos] = true;
        dirtyCols[branch.index] = true;
      }
      if (this.propagate(child, dirtyRows, dirtyCols)) {
        if (this.isComplete(child)) return child;
        const res = this.dfs(child);
        if (res) return res;
      }
      if (this.aborted) return null;
    }
    return null;
  }

  fallbackGrid(): number[][] | null {
    const base = this.bestPartial ? this.bestPartial.slice() : new Int8Array(this.width * this.height).fill(UNKNOWN);
    // Complete row by row with each row's first consistent placement.
    for (let r = 0; r < this.height; r++) {
      const cells = this.rowCells(base, r).slice();
      let hasUnknown = false;
      for (let c = 0; c < this.width; c++) if (cells[c] === UNKNOWN) hasUnknown = true;
      if (!hasUnknown) continue;
      const p = firstPlacement(cells, this.width, this.rowClues[r]);
      if (p) base.set(p, r * this.width);
      else for (let c = 0; c < this.width; c++) if (cells[c] === UNKNOWN) base[r * this.width + c] = 0;
    }
    for (let i = 0; i < base.length; i++) if (base[i] === UNKNOWN) base[i] = 0;
    return toRows(base, this.width, this.height);
  }
}

function toRows(grid: Int8Array, w: number, h: number): number[][] {
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) {
    const row: number[] = [];
    for (let c = 0; c < w; c++) row.push(grid[r * w + c] === 1 ? 1 : 0);
    rows.push(row);
  }
  return rows;
}

// Exact verification: does this 0/1 grid satisfy every row and column clue?
export function verifyGrid(
  grid: number[][],
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
): boolean {
  const runsEq = (line: number[], clue: number[]): boolean => {
    let idx = 0;
    let run = 0;
    for (const v of line) {
      if (v === 1) run++;
      else if (run > 0) {
        if (idx >= clue.length || clue[idx] !== run) return false;
        idx++;
        run = 0;
      }
    }
    if (run > 0) {
      if (idx >= clue.length || clue[idx] !== run) return false;
      idx++;
    }
    return idx === clue.length;
  };
  for (let r = 0; r < height; r++) if (!runsEq(grid[r], rowClues[r])) return false;
  for (let c = 0; c < width; c++) {
    const col: number[] = [];
    for (let r = 0; r < height; r++) col.push(grid[r][c]);
    if (!runsEq(col, colClues[c])) return false;
  }
  return true;
}

export function solveDetailed(
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  options: SolveOptions = {},
): SolveResult {
  const area = width * height;
  const large = Math.max(width, height) > 35 || area > 1225;
  // Phase budgets (deterministic node counts). Large instances get a small
  // exact-DFS budget because line propagation barely bites there (measured:
  // 99.8% of cells still unknown after propagation on a 45x48 random
  // instance); the sequential and heuristic phases serve them better.
  // (At 65x60, 400 DFS nodes measured ~13 s — ~30 ms/node — and found
  // nothing; large instances get a token exact-DFS budget of 50 nodes.)
  // Non-large budget is capped at 3,000 nodes: typical medium instances
  // solve in <500 nodes, but a rare pathological one (found at seed 2024:
  // a 30x20 that burns ~2.6 ms/node) would otherwise run toward the old
  // max(20_000, 400*area) budget for minutes and starve the whole set.
  // Capping lets the sequential / heuristic phases take over instead.
  const dfsBudget = options.maxNodes ?? (large ? 20 : 2_000);
  const solver = new Solver(width, height, rowClues, colClues, { ...options, maxNodes: dfsBudget });
  const grid = new Int8Array(width * height).fill(UNKNOWN);
  const allRows = new Array(height).fill(true);
  const allCols = new Array(width).fill(true);
  if (!solver.propagate(grid, allRows, allCols)) {
    return { grid: null, solved: false, nodes: 0, fallbackUsed: false };
  }
  if (solver.isComplete(grid)) {
    return { grid: toRows(grid, width, height), solved: true, nodes: 0, fallbackUsed: false };
  }
  if (options.phases === "propagateOnly") {
    return { grid: solver.fallbackGrid(), solved: false, nodes: 0, fallbackUsed: true };
  }
  // Phase A: exact DFS with line branching.
  const found = solver.dfs(grid);
  if (found) {
    return { grid: toRows(found, width, height), solved: true, nodes: solver.nodes, fallbackUsed: false };
  }
  if (options.maxNodes !== undefined) {
    // Caller set an explicit DFS budget (tests): do not run further phases.
    const fb = solver.fallbackGrid();
    return { grid: fb, solved: false, nodes: solver.nodes, fallbackUsed: fb !== null };
  }
  // Phase B: row-sequential exact search (column automaton states).
  const seq = sequentialSolve(width, height, rowClues, colClues, {
    maxRowNodes: large ? 15_000 : 20_000,
    perRowCap: 40,
    maxSteps: large ? 60_000 : 400_000,
  });
  if (seq.grid && verifyGrid(seq.grid, width, height, rowClues, colClues)) {
    return { grid: seq.grid, solved: true, nodes: solver.nodes + seq.rowNodes, fallbackUsed: false };
  }
  // Phase B2 (large only): belief-propagation decimation. On instances
  // where BP beliefs are consistent this exact-solves puzzles that every
  // other phase misses (measured: 45x48 practice instance in ~110 BP
  // rounds); where BP "ghosts" it aborts on its backtrack budget and
  // costs a few seconds at most.
  let bpNodes = 0;
  if (large) {
    // BP-run budget scales with area: mid-size instances (<= ~52 a side)
    // are the ones decimation can actually finish; the largest get a
    // smaller attempt so a failure stays cheap.
    const bp = bpDecimateSolve(width, height, rowClues, colClues, {
      maxBpRuns: area <= 2600 ? 130 : 28,
    });
    bpNodes = bp.stats.bpRuns + bp.stats.dfsNodes;
    if (bp.grid) {
      return { grid: bp.grid, solved: true, nodes: solver.nodes + seq.rowNodes + bpNodes, fallbackUsed: false };
    }
  }
  // Phase C: heuristic completion (all row clues exact, column cost
  // minimised). If it happens to satisfy every column too, it is an exact
  // solution; otherwise it is the fallback grid.
  const heur = heuristicSolve(width, height, rowClues, colClues);
  if (verifyGrid(heur.grid, width, height, rowClues, colClues)) {
    return { grid: heur.grid, solved: true, nodes: solver.nodes + seq.rowNodes + bpNodes, fallbackUsed: false };
  }
  let best = heur.grid;
  if (large) {
    // Extra fallback candidate: BP argmax + annealing. It satisfies
    // fewer whole lines than the heuristic grid but at 3–5x lower total
    // run-edit cost; keep whichever scores better under the proxy
    // (satisfied lines first, then total cost).
    const bpCand = bpAnnealCandidate(width, height, rowClues, colClues);
    if (bpCand) {
      if (verifyGrid(bpCand, width, height, rowClues, colClues)) {
        return { grid: bpCand, solved: true, nodes: solver.nodes + seq.rowNodes + bpNodes, fallbackUsed: false };
      }
      const sBest = scoreGrid(best, width, height, rowClues, colClues);
      const sCand = scoreGrid(bpCand, width, height, rowClues, colClues);
      if (sCand.linesSat > sBest.linesSat ||
          (sCand.linesSat === sBest.linesSat && sCand.totalCost < sBest.totalCost)) {
        best = bpCand;
      }
    }
  }
  return { grid: best, solved: false, nodes: solver.nodes + seq.rowNodes + bpNodes, fallbackUsed: true };
}

export function solve(
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  options: SolveOptions = {},
): number[][] | null {
  const res = solveDetailed(width, height, rowClues, colClues, options);
  return res.grid;
}
