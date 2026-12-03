// Nonogram solver: exact line DP + propagation, cell probing, depth-first search.
// Deterministic: all limits are counted in line solves, never the wall clock, so
// two runs on the same set produce byte-identical answers.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

type Clue = number[];
type Status = 'solved' | 'stuck' | 'bad';

interface Puz { w: number; h: number; rows: Clue[]; cols: Clue[]; }

// One puzzle's reusable scratch: every line solve reuses these buffers, so the
// search allocates almost nothing while it runs.
class Solver {
  w: number; h: number; rows: Clue[]; cols: Clue[];
  work = 0; budget: number; over = false;
  fwd: Uint8Array; bwd: Uint8Array; eb: Int32Array; fb: Int32Array;
  canE: Uint8Array; fm: Int32Array; lb: Int8Array; lo: Int8Array;
  rd: Uint8Array; cd: Uint8Array;
  constructor(p: Puz, budget: number) {
    this.w = p.w; this.h = p.h; this.rows = p.rows; this.cols = p.cols;
    this.budget = budget;
    const ml = Math.max(p.w, p.h);
    let mk = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > mk) mk = c.length;
    this.fwd = new Uint8Array((mk + 1) * (ml + 1));
    this.bwd = new Uint8Array((mk + 1) * (ml + 2));
    this.eb = new Int32Array(ml + 1); this.fb = new Int32Array(ml + 1);
    this.canE = new Uint8Array(ml); this.fm = new Int32Array(ml + 1);
    this.lb = new Int8Array(ml); this.lo = new Int8Array(ml);
    this.rd = new Uint8Array(p.h); this.cd = new Uint8Array(p.w);
  }
  // Exact line solve: writes into `out` every cell all placements agree on.
  // Returns false when no placement fits the known cells.
  line(line: Int8Array, L: number, clue: Clue, out: Int8Array): boolean {
    const k = clue.length;
    const { fwd, bwd, eb, fb, canE, fm } = this;
    // The DP tables are reused buffers: clear the region this call reads,
    // including the i=0 column the loops never write.
    const W1 = L + 1, W2 = L + 2;
    fwd.fill(0, 0, (k + 1) * W1);
    bwd.fill(0, 0, (k + 1) * W2);
    eb[0] = 0; fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === E ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === F ? 1 : 0);
    }
    const noE = (a: number, b: number) => eb[b] - eb[a] === 0;
    const noF = (a: number, b: number) => fb[b] - fb[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1, prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
        const s = i - len;
        if (!ok && s >= 0 && noE(s, i)) {
          ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2, next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== F && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noE(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let c = 0; c < L; c++) {
      canE[c] = 0;
      if (line[c] === F) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
      }
    }
    fm.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const base = j * W1, next = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== F && fwd[base + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[next + e + 1] === 1;
        if (!right) continue;
        fm[s]++; fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const f = run > 0, e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? U : f ? F : E;
    }
    return true;
  }
  // Propagate line solving to a fixed point. `g` changes in place.
  // `onlyRow`/`onlyCol` (-1 = all) seed the dirty sets for a cheap trial.
  propagate(g: Int8Array, onlyRow = -1, onlyCol = -1): Status {
    const { w, h, rd, cd } = this;
    rd.fill(0); cd.fill(0);
    if (onlyRow >= 0) rd[onlyRow] = 1; else rd.fill(1);
    if (onlyCol >= 0) cd[onlyCol] = 1; else cd.fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < h; y++) {
        if (!rd[y]) continue;
        rd[y] = 0;
        let unk = 0;
        for (let x = 0; x < w; x++) { this.lb[x] = g[y * w + x]; if (this.lb[x] === U) unk++; }
        if (!unk) continue;
        if (++this.work > this.budget) { this.over = true; return 'stuck'; }
        if (!this.line(this.lb, w, this.rows[y]!, this.lo)) return 'bad';
        for (let x = 0; x < w; x++) {
          if (this.lo[x] !== this.lb[x]) { g[y * w + x] = this.lo[x]; cd[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < w; x++) {
        if (!cd[x]) continue;
        cd[x] = 0;
        let unk = 0;
        for (let y = 0; y < h; y++) { this.lb[y] = g[y * w + x]; if (this.lb[y] === U) unk++; }
        if (!unk) continue;
        if (++this.work > this.budget) { this.over = true; return 'stuck'; }
        if (!this.line(this.lb, h, this.cols[x]!, this.lo)) return 'bad';
        for (let y = 0; y < h; y++) {
          if (this.lo[y] !== this.lb[y]) { g[y * w + x] = this.lo[y]; rd[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
    return this.verify(g) ? 'solved' : 'bad';
  }
  verify(g: Int8Array): boolean {
    const { w, h } = this;
    for (let y = 0; y < h; y++) if (!this.lineOk(g, y * w, w, 1, this.rows[y]!)) return false;
    for (let x = 0; x < w; x++) if (!this.lineOk(g, x, h, w, this.cols[x]!)) return false;
    return true;
  }
  lineOk(g: Int8Array, start: number, n: number, step: number, clue: Clue): boolean {
    let bi = 0, run = 0;
    for (let i = 0; i < n; i++) {
      if (g[start + i * step] === F) run++;
      else if (run > 0) { if (clue[bi++] !== run) return false; run = 0; }
    }
    if (run > 0) { if (clue[bi++] !== run) return false; }
    return bi === clue.length;
  }
  // Trial: copy `g`, set one cell, propagate from that cell's lines only.
  trial(g: Int8Array, cell: number, v: number): { g: Int8Array; st: Status } {
    const t = g.slice();
    t[cell] = v;
    const st = this.propagate(t, (cell / this.w) | 0, cell % this.w);
    return { g: t, st };
  }
  // Cell probing: every unknown cell tried both ways; a value that contradicts
  // is ruled out, and cells both trials agree on are kept. Work-budgeted.
  probe(g: Int8Array): Status {
    for (let moved = true; moved && !this.over;) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== U || this.over) continue;
        const a = this.trial(g, cell, F);
        if (a.st === 'solved') { g.set(a.g); return 'solved'; }
        const b = this.trial(g, cell, E);
        if (b.st === 'solved' && a.st === 'bad') { g.set(b.g); return 'solved'; }
        if (a.st === 'bad' && b.st === 'bad') return 'bad';
        if (a.st === 'bad') { g.set(b.g); moved = true; continue; }
        if (b.st === 'bad') { g.set(a.g); moved = true; continue; }
        let changed = false;
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.g[i] !== U && a.g[i] === b.g[i]) { g[i] = a.g[i]; changed = true; }
        }
        if (changed) {
          const st = this.propagate(g);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
    }
    return 'stuck';
  }
  // Branch cell: first unknown cell of the row or column with fewest unknowns.
  branchCell(g: Int8Array): number {
    const { w, h } = this;
    let best = -1, bestN = Infinity;
    for (let y = 0; y < h; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < w; x++) if (g[y * w + x] === U) { n++; if (first < 0) first = y * w + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    for (let x = 0; x < w; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < h; y++) if (g[y * w + x] === U) { n++; if (first < 0) first = y * w + x; }
      if (n > 0 && n < bestN) { bestN = n; best = first; }
    }
    return best;
  }
  // Depth-first search. Probing runs at shallow nodes only: it is the most
  // expensive step, and deeper nodes are already heavily constrained.
  search(g: Int8Array, depth: number): boolean {
    if (this.over) return false;
    let st = this.propagate(g);
    if (st === 'solved') return true;
    if (st === 'bad' || this.over) return false;
    if (depth <= 1) {
      st = this.probe(g);
      if (st === 'solved') return true;
      if (st === 'bad' || this.over) return false;
    }
    const cell = this.branchCell(g);
    if (cell < 0) return this.verify(g);
    for (const v of [F, E]) {
      const t = g.slice();
      t[cell] = v;
      if (this.search(t, depth + 1)) { g.set(t); return true; }
      if (this.over) return false;
    }
    return false;
  }
}

function parse(text: string): Puz {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    w: w!, h: h!,
    rows: lines.slice(1, 1 + h!).map(clue),
    cols: lines.slice(1 + h!, 1 + h! + w!).map(clue),
  };
}

function gridText(p: Puz, g: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += g[y * p.w + x] === F ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budget: line solves. Puzzles run smallest first so points are banked
// early; unsolved ones get a second pass with whatever budget is left.
const TOTAL_BUDGET = 900000;
const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({ id, p: parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
const results = new Map<string, Int8Array>();
let spent = 0;
for (let pass = 0; pass < 2; pass++) {
  for (const { id, p } of puzzles) {
    if (results.has(id)) continue;
    const left = TOTAL_BUDGET - spent;
    if (left <= 0) break;
    // First pass: cap a single puzzle so one hard case cannot eat the set.
    const cap = pass === 0 ? Math.min(left, Math.max(60000, Math.floor(TOTAL_BUDGET / 4))) : left;
    const s = new Solver(p, cap);
    const g = new Int8Array(p.w * p.h);
    const ok = s.search(g, 0);
    spent += s.work;
    if (ok) results.set(id, g);
    else if (pass === 1) results.set(id, g); // last pass: keep the partial grid
  }
}
for (const { id, p } of puzzles) {
  const g = results.get(id) ?? new Int8Array(p.w * p.h);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), gridText(p, g));
}
