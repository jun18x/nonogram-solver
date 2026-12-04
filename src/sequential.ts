// Row-sequential exact search for large / propagation-resistant nonograms.
//
// Why: for large random planted puzzles (density ~0.5), single-line DP
// deduction forces almost no cells (measured: 99.8% unknown on a 45x48
// instance), so line-based DFS thrashes. Assigning whole rows top-to-bottom
// instead keeps every column in a clean automaton state (which block it is
// in, how long the open run is), which makes each candidate row placement
// checkable — and prunable — cell by cell while it is being generated:
//   * a filled cell may not exceed its column block's length,
//   * an empty cell may only close a column run of exactly the right length,
//   * the column's remaining blocks must still fit in the rows below.
// Row placements are generated lazily, in an order scored by the columns'
// remaining fill demand, and the search backtracks over rows. Fully
// deterministic: fixed generation/scoring orders, no randomness, no clock
// (the budget is a count of complete row placements tried).

export interface SeqOptions {
  /** Max complete row placements tried across the whole search. */
  maxRowNodes?: number;
  /** Max placements tried per row position before backtracking. */
  perRowCap?: number;
  /** Max internal placement-generation steps (the generator's own search
   *  tree can be large even when few complete placements are yielded). */
  maxSteps?: number;
}

export interface SeqResult {
  grid: number[][] | null;
  rowNodes: number;
  exhausted: boolean;
}

interface ColState {
  next: Int32Array; // index of next / in-progress block per column
  open: Int32Array; // length of the in-progress (unfinished) run, 0 = none
}

export function sequentialSolve(
  width: number,
  height: number,
  rowClues: number[][],
  colClues: number[][],
  options: SeqOptions = {},
): SeqResult {
  const W = width;
  const H = height;
  const maxRowNodes = options.maxRowNodes ?? 200_000;
  const perRowCap = options.perRowCap ?? 400;
  const maxSteps = options.maxSteps ?? 400_000;
  let steps = 0;

  // Column clue suffix sums: suf[c][i] = sum of colClues[c][i..]
  const colSuf: Int32Array[] = colClues.map((cl) => {
    const s = new Int32Array(cl.length + 1);
    for (let i = cl.length - 1; i >= 0; i--) s[i] = s[i + 1] + cl[i];
    return s;
  });
  // Row clue suffix need: blocks i.. plus one separator between consecutive
  const rowSufNeed: Int32Array[] = rowClues.map((cl) => {
    const s = new Int32Array(cl.length + 1);
    for (let i = cl.length - 1; i >= 0; i--) s[i] = s[i + 1] + cl[i] + (i + 1 < cl.length ? 1 : 0);
    return s;
  });

  let rowNodes = 0;
  let aborted = false;
  const placements: Int8Array[] = new Array(H);

  // Apply value v to column c's state; returns false if invalid.
  // Mutates the passed arrays (callers pass copies when exploring).
  function colStep(c: number, v: number, next: Int32Array, open: Int32Array): boolean {
    const cl = colClues[c];
    if (v === 1) {
      if (open[c] === 0) {
        if (next[c] >= cl.length) return false;
        open[c] = 1;
      } else {
        if (open[c] + 1 > cl[next[c]]) return false;
        open[c]++;
      }
    } else {
      if (open[c] > 0) {
        if (open[c] !== cl[next[c]]) return false;
        next[c]++;
        open[c] = 0;
      }
    }
    return true;
  }

  // Can column c still be completed in `rem` rows after its current state?
  function colFeasible(c: number, rem: number, next: Int32Array, open: Int32Array): boolean {
    const cl = colClues[c];
    let idx = next[c];
    let need = 0;
    if (open[c] > 0) {
      need += cl[idx] - open[c];
      idx++;
      if (idx < cl.length) need += 1; // separator after the open block
    }
    if (idx < cl.length) need += colSuf[c][idx] + (cl.length - idx - 1); // blocks + separators between them
    return need <= rem;
  }

  function colAccepting(c: number, next: Int32Array, open: Int32Array): boolean {
    const cl = colClues[c];
    if (open[c] > 0) return next[c] === cl.length - 1 && open[c] === cl[next[c]];
    return next[c] === cl.length;
  }

  // Generate placements for row r, lazily, best-scored first. Yields
  // [placement, nextAfter, openAfter] with fresh state arrays per yield.
  function* genRow(
    r: number,
    next0: Int32Array,
    open0: Int32Array,
  ): Generator<{ placement: Int8Array; next: Int32Array; open: Int32Array }> {
    const cl = rowClues[r];
    const k = cl.length;
    const placement = new Int8Array(W); // 0 default
    // Column fill-demand ratios at this row (for scoring block starts).
    const ratio = new Float64Array(W);
    const remRows = H - r;
    for (let c = 0; c < W; c++) {
      let need = colSuf[c][next0[c]] - (open0[c] > 0 ? open0[c] : 0);
      ratio[c] = Math.min(0.98, Math.max(0.02, need / remRows));
    }

    function* rec(
      pos: number,
      b: number,
      next: Int32Array,
      open: Int32Array,
    ): Generator<{ placement: Int8Array; next: Int32Array; open: Int32Array }> {
      if (aborted) return;
      if (++steps > maxSteps) { aborted = true; return; }
      if (b === k) {
        // Remaining cells are empty.
        const n2 = next.slice();
        const o2 = open.slice();
        for (let c = pos; c < W; c++) if (!colStep(c, 0, n2, o2)) return;
        for (let c = 0; c < W; c++) if (!colFeasible(c, H - 1 - r, n2, o2)) return;
        yield { placement: placement.slice(), next: n2, open: o2 };
        return;
      }
      const len = cl[b];
      const maxStart = W - rowSufNeed[r][b];
      // Candidate starts, scored by column demand over the block's cells.
      const starts: Array<{ s: number; score: number }> = [];
      for (let s = pos; s <= maxStart; s++) {
        let score = 0;
        for (let c = s; c < s + len; c++) score += Math.log(ratio[c]);
        for (let c = pos; c < s; c++) score += Math.log(1 - ratio[c]);
        starts.push({ s, score });
      }
      starts.sort((a, z) => z.score - a.score || a.s - z.s);
      for (const { s } of starts) {
        const n2 = next.slice();
        const o2 = open.slice();
        let ok = true;
        for (let c = pos; c < s && ok; c++) ok = colStep(c, 0, n2, o2);
        for (let c = s; c < s + len && ok; c++) ok = colStep(c, 1, n2, o2);
        let nextPos = s + len;
        if (nextPos < W) {
          // mandatory separator after this block (unless it is the last
          // block and the rest is handled by the b===k branch — the
          // separator cell is still empty, so apply it now)
          if (!colStep(nextPos, 0, n2, o2)) ok = false;
          nextPos++;
        }
        if (!ok) continue;
        // quick feasibility on affected columns
        for (let c = pos; c < Math.min(W, s + len + 1) && ok; c++) {
          if (!colFeasible(c, H - 1 - r, n2, o2)) ok = false;
        }
        if (!ok) continue;
        for (let c = s; c < s + len; c++) placement[c] = 1;
        yield* rec(nextPos, b + 1, n2, o2);
        for (let c = s; c < s + len; c++) placement[c] = 0;
        if (aborted) return;
      }
    }

    yield* rec(0, 0, next0, open0);
  }

  function searchRow(r: number, next: Int32Array, open: Int32Array): boolean {
    if (aborted) return false;
    if (r === H) {
      for (let c = 0; c < W; c++) if (!colAccepting(c, next, open)) return false;
      return true;
    }
    let tried = 0;
    for (const cand of genRow(r, next, open)) {
      rowNodes++;
      if (rowNodes >= maxRowNodes) { aborted = true; return false; }
      placements[r] = cand.placement;
      if (searchRow(r + 1, cand.next, cand.open)) return true;
      if (++tried >= perRowCap) return false;
      if (aborted) return false;
    }
    return false;
  }

  const initNext = new Int32Array(W);
  const initOpen = new Int32Array(W);
  const found = searchRow(0, initNext, initOpen);
  if (!found) return { grid: null, rowNodes, exhausted: aborted };
  const grid: number[][] = placements.map((p) => Array.from(p));
  return { grid, rowNodes, exhausted: false };
}
