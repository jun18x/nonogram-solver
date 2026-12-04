// make.fun nonogram solver — entry point (Node 22: `node /bot/main.ts`).
//
// ============================================================================
// I/O ADAPTER — CONFIRMED AGAINST THE OFFICIAL KIT (2026-12-04, dev phase)
// Kit: ~/workspace/makefun/nonogram/kit/nonogram-solver-01-run-20261202-kit/
// competition.yaml + starter/main.ts + program/scorer/score.ts:
//   * The program runs once for the whole set: `node /bot/main.ts`.
//   * Input: MAKEFUN_INPUT_DIR (default "/input") holds one directory per
//     instance (i001..i010), each with puzzle.txt: "<width> <height>", then
//     one line of block lengths per row (top to bottom), then one per
//     column (left to right), lengths separated by one space, empty clue "0".
//   * Output: the program creates MAKEFUN_OUTPUT_DIR/<id>/ (default
//     "/output") and writes solution.txt there: one row per line, '#' filled
//     and '.' empty. Scoring is binary per instance: 1000 points iff every
//     row and column clue is satisfied, else 0 (no partial credit, no time
//     term). A missing/invalid solution.txt scores 0 for that instance.
//   * Limits: 1 CPU, 512 MB, 60 s wall for the whole set; a run past the
//     wall earns nothing. Two executions must write identical bytes, so
//     budgets are deterministic node/step counts — the solver never reads
//     the wall clock in this path (deadlineMs stays null) and its RNG is
//     seeded (mulberry32).
//   * The whole repository is copied to /bot, so ./src/*.ts imports work.
//     Repo total must stay under 1 MiB (currently ~77 KB).
// Single-puzzle mode (argv[2] file, or stdin) is kept only as a local
// development fallback when the input directory does not exist.
// ============================================================================

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { solveDetailed } from "./src/solver.ts";

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parseClueLine(line: string): number[] {
  const nums = line.match(/-?\d+/g)?.map((s) => parseInt(s, 10)) ?? [];
  // "0" (or "0 0" etc.) alone means empty clue; drop zeros elsewhere too —
  // block lengths are positive by definition.
  return nums.filter((v) => v > 0);
}

function parsePuzzles(text: string): Puzzle[] {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#") && !l.startsWith("//"));
  const puzzles: Puzzle[] = [];
  let i = 0;
  while (i < lines.length) {
    const head = lines[i].match(/-?\d+/g)?.map((s) => parseInt(s, 10)) ?? [];
    if (head.length < 2) break;
    const [width, height] = [head[0], head[1]];
    i++;
    if (width <= 0 || height <= 0 || width > 1000 || height > 1000) break;
    if (i + height + width > lines.length) break; // incomplete — stop
    const rowClues: number[][] = [];
    for (let r = 0; r < height; r++) rowClues.push(parseClueLine(lines[i++]));
    const colClues: number[][] = [];
    for (let c = 0; c < width; c++) colClues.push(parseClueLine(lines[i++]));
    puzzles.push({ width, height, rowClues, colClues });
  }
  return puzzles;
}

function solvePuzzle(p: Puzzle): string[] {
  // Default phase budgets (see solver.ts): deterministic node/step counts,
  // no wall-clock dependence, so repeated runs produce identical bytes.
  // NOTE: do not pass an explicit maxNodes here — that selects the
  // tests-only single-phase path in solveDetailed.
  const res = solveDetailed(p.width, p.height, p.rowClues, p.colClues);
  if (process.env.NONOGRAM_DEBUG === "1") {
    console.error(
      `puzzle ${p.width}x${p.height}: solved=${res.solved} nodes=${res.nodes} fallback=${res.fallbackUsed}`,
    );
  }
  if (res.grid) {
    return res.grid.map((row) => row.map((v) => (v === 1 ? "#" : ".")).join(""));
  }
  // Unsatisfiable (or no grid produced): emit an all-empty grid of the
  // right shape rather than nothing, so the answer stays well-formed
  // (it scores 0 for that instance instead of breaking the run).
  return Array.from({ length: p.height }, () => ".".repeat(p.width));
}

function readInput(): string {
  const arg = process.argv[2];
  const path = arg && arg !== "-" ? arg : process.env.PUZZLE_FILE || process.env.NONOGRAM_INPUT || "puzzle.txt";
  try {
    return readFileSync(path, "utf8");
  } catch {
    // Fall back to stdin (fd 0).
    return readFileSync(0, "utf8");
  }
}

function main(): void {
  // Harness mode (the graded path): one directory per instance under the
  // input dir, one solution.txt per instance under the output dir.
  // Mirrors the kit's starter/main.ts env vars and defaults.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  if (existsSync(inputDir)) {
    for (const id of readdirSync(inputDir).sort()) {
      const puzzlePath = join(inputDir, id, "puzzle.txt");
      if (!existsSync(puzzlePath)) continue;
      const puzzles = parsePuzzles(readFileSync(puzzlePath, "utf8"));
      if (puzzles.length === 0) continue;
      const rows = solvePuzzle(puzzles[0]);
      const outIdDir = join(outputDir, id);
      mkdirSync(outIdDir, { recursive: true });
      writeFileSync(join(outIdDir, "solution.txt"), rows.join("\n") + "\n");
    }
    return;
  }
  // Local-development fallback: single puzzle from a file/stdin, grid on stdout.
  const puzzles = parsePuzzles(readInput());
  const out: string[] = [];
  for (const p of puzzles) out.push(...solvePuzzle(p));
  process.stdout.write(out.join("\n") + (out.length ? "\n" : ""));
}

main();
