# Nonogram solver — make.fun entry

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/jun18x/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/jun18x/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

One program that answers nonogram instances: given width, height, row clues
and column clues, it writes a grid satisfying every clue (`#` = filled,
`.` = empty), or the best grid it can find within a deterministic budget.

## Run (confirmed against the official kit, 2026-12-04)

Graded run: `node /bot/main.ts` with no arguments. It reads
`$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (default `/input`) for i001..i010 and
writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`), creating
each output directory. Local test on the kit's practice set:

```
MAKEFUN_INPUT_DIR=../kit/nonogram-solver-01-run-20261202-kit/practice/input \
MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

Local single-puzzle fallback (development only): `node main.ts [puzzle-file]`
prints the grid on stdout.

Input format: the first line holds `width height`, then one clue line per
row (top to bottom), then one clue line per column (left to right). A clue
line is the space-separated block lengths; `0` means an empty clue.
Scoring is binary per instance: 1,000 points iff every clue is satisfied,
else 0 — so only exact solutions score; a fallback grid earns nothing
(but is still written, so the entry passes the format gate).

## How it works (`src/`)

- `solver.ts` — exact core. Line deduction by dynamic programming over
  block placements (forward/backward reachability over
  (position, block, previous-cell) states, O(1) block-fit checks via prefix
  sums), constraint propagation with a dirty-line queue, then DFS that
  branches on whole lines (tightest lines ranked by slack, fewest exact
  placements first, placements ordered by the crossing lines' remaining
  fill demand). Budgets are deterministic node counts — no randomness and
  no wall-clock dependence, so two runs on the same input produce
  identical bytes.
- `sequential.ts` — a second exact search for large instances: rows are
  assigned top-to-bottom while every column is tracked as an automaton
  state (current block, open run length), pruning placements cell-by-cell
  during generation. Used because, on large random planted puzzles, pure
  line deduction forces almost no cells (≈0.2% on a 45×48 instance).
- `heuristic.ts` — best-effort completion when the exact phases exhaust
  their budgets: greedy row construction, alternating row/column
  projection passes under a run-edit-distance line cost, and deterministic
  simulated annealing (seeded RNG, fixed iteration count). Always returns
  a complete grid; if it satisfies every clue it is used as an exact
  solution (verified before use).
- `bp.ts` — belief propagation for large instances (the v2 addition).
  Each line factor sends probability messages to its cells via a
  *weighted* placement DP (forward/backward path counts where a filled
  cell weighs its current odds); measured argmax agreement with the
  planted grid is 70–91% on large instances (vs ~55% heuristic). Two
  uses: (1) an exact phase — decimation: propagate, run BP, fix the
  most confident cells as an error-budgeted batch, recurse with
  batch-splitting/flip backtracking (aborts early when the search
  thrashes, which happens on instances where BP beliefs settle into an
  inconsistent "ghost" cluster), finishing with the exact line-DFS once
  the grid is dense; (2) a fallback candidate — BP argmax + annealing,
  which satisfies fewer whole lines than the heuristic grid but at
  3–5x lower total run-edit cost (measured 72–228 vs 366–930 summed
  over the six large practice instances) and higher cell agreement
  (56–91% vs 53–57%). The returned fallback is whichever candidate
  scores better under (satisfied lines, then total cost).

## Measured behaviour (official practice set, 2026-12-04 — this supersedes the synthetic-seed numbers below)

The kit's practice set (10 puzzles, densities 0.51–0.60 — the real
generator's tiers are 0.58–0.66 / 0.58–0.64 / 0.50–0.56 / 0.49–0.53, so
the feared 0.42–0.48 band never occurs): **10/10 exact**, total
10.6–10.8 s on this throttled 1.5-CPU VM (limit 60 s; slowest instance
i008 5.9 s), two runs byte-identical. Verified with an independent
clue-checker (not the kit's checker). Entry total 78,056 bytes
(LICENSE is the kit starter's verbatim MIT file, which counts 0 toward
the size). What would score 1,000,000 on the practice set — the scored
set is drawn fresh from drand round 34527612 after the deadline, so the
practice result is evidence, not a guarantee.

## Measured behaviour (synthetic practice sets, this machine — a throttled
## 1.5-CPU VM, so treat times as pessimistic)

Practice puzzles are generated exactly as the bounty describes (plant a
random grid at density 0.4–0.6, compute clues, keep only puzzles that pure
line-solving cannot finish), in the bounty's size mix.

- Seed 12345 (large instances all in the hardest density band
  0.42–0.47): 5/10 exact — all ≤30-side plus the 45×48 (10.1 s, BP
  decimation) — total 51.8 s. The other five large instances fall back.
- Seed 777 (several large at density 0.49–0.58): 7/10 exact, including
  70×70, 62×68 and 50×42; total 19.4 s.
- Seed 2024: 7/10 exact, including a 70×70 (30.6 s) — but the set
  total was 65.1 s on this VM, over the 60 s budget: worst-case sets
  with several hard large instances can overrun here. One medium
  instance (30×20, seed 2024) is pathological for line-DFS; its budget
  is now capped at 2,000 nodes so it falls back instead of starving
  the set (it previously could run for minutes).

Still not exact-solved: large instances at density ≈0.42–0.48 whose BP
beliefs ghost (50×42, 65×60, 70×70, 62×68, 70×64 at seed 12345). For
those the fallback grid is returned (all row clues satisfied, total
run-edit cost minimised among the candidates).
