"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import numpy as np
from . import grid as G
N = 9
BOX = 3
FULL = 511
BLANK = 0

def _masks(board: np.ndarray):
    rows = [FULL] * N
    cols = [FULL] * N
    boxes = [FULL] * N
    for r in range(N):
        for c in range(N):
            d = int(board[r, c])
            if d:
                bit = 1 << d - 1
                rows[r] &= ~bit
                cols[c] &= ~bit
                boxes[r // BOX * BOX + c // BOX] &= ~bit
    return (rows, cols, boxes)

def count_solutions(board: np.ndarray, limit: int=2, rng=None) -> int:
    b = board.copy()
    rows, cols, boxes = _masks(b)
    found = 0

    def rec() -> bool:
        nonlocal found
        best, best_mask, best_n = (None, 0, 10)
        for r in range(N):
            for c in range(N):
                if b[r, c]:
                    continue
                m = rows[r] & cols[c] & boxes[r // BOX * BOX + c // BOX]
                n = bin(m).count('1')
                if n == 0:
                    return False
                if n < best_n:
                    best, best_mask, best_n = ((r, c), m, n)
                    if n == 1:
                        break
            if best_n == 1:
                break
        if best is None:
            found += 1
            return found >= limit
        r, c = best
        bi = r // BOX * BOX + c // BOX
        digits = [d for d in range(1, N + 1) if best_mask & 1 << d - 1]
        if rng is not None:
            rng.shuffle(digits)
        for d in digits:
            bit = 1 << d - 1
            b[r, c] = d
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[bi] &= ~bit
            stop = rec()
            b[r, c] = 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[bi] |= bit
            if stop:
                return True
        return False
    rec()
    return found

def solve(board: np.ndarray, rng=None) -> np.ndarray | None:
    b = board.copy()
    rows, cols, boxes = _masks(b)

    def rec() -> bool:
        best, best_mask, best_n = (None, 0, 10)
        for r in range(N):
            for c in range(N):
                if b[r, c]:
                    continue
                m = rows[r] & cols[c] & boxes[r // BOX * BOX + c // BOX]
                n = bin(m).count('1')
                if n == 0:
                    return False
                if n < best_n:
                    best, best_mask, best_n = ((r, c), m, n)
                    if n == 1:
                        break
            if best_n == 1:
                break
        if best is None:
            return True
        r, c = best
        bi = r // BOX * BOX + c // BOX
        digits = [d for d in range(1, N + 1) if best_mask & 1 << d - 1]
        if rng is not None:
            rng.shuffle(digits)
        for d in digits:
            bit = 1 << d - 1
            b[r, c] = d
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[bi] &= ~bit
            if rec():
                return True
            b[r, c] = 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[bi] |= bit
        return False
    return b if rec() else None

def full_grid(rng: np.random.Generator) -> np.ndarray:
    sol = solve(np.zeros((N, N), dtype=np.int8), rng=rng)
    assert sol is not None
    return sol.astype(np.int8)

def punch(sol: np.ndarray, rng: np.random.Generator, givens: int) -> np.ndarray:
    puz = sol.copy()
    order = rng.permutation(N * N)
    for idx in order:
        if int((puz != BLANK).sum()) <= givens:
            break
        r, c = divmod(int(idx), N)
        if puz[r, c] == BLANK:
            continue
        keep = puz[r, c]
        puz[r, c] = BLANK
        if count_solutions(puz, limit=2) != 1:
            puz[r, c] = keep
    return puz

def sample(rng: np.random.Generator, givens: int=30):
    sol = full_grid(rng)
    return (punch(sol, rng, givens), sol)

def sample_pairs(n: int, seed: int=0, givens: int=30):
    rng = np.random.default_rng(seed)
    return [sample(rng, givens) for _ in range(n)]

def sample_ladder(n: int, seed: int, givens_list):
    rng = np.random.default_rng(seed)
    sols = [full_grid(rng) for _ in range(n)]
    out = {}
    for g in givens_list:
        prng = np.random.default_rng(seed + 1000 + g)
        out[g] = [(punch(s, prng, g), s) for s in sols]
    return out
LAYOUTS = ('origin', 'box4', 'native9')
BOX4 = 4
BOX4_EXTENT = BOX * BOX4

def layout_extent(layout: str='origin') -> int:
    if layout in ('origin', 'native9'):
        return N
    if layout == 'box4':
        return BOX4_EXTENT
    raise ValueError(f'unknown layout {layout!r}')

def layout_canvas(layout: str='origin') -> int:
    return N if layout == 'native9' else G.CANVAS

def box4_index() -> np.ndarray:
    rr = np.arange(N)
    return rr // BOX * BOX4 + rr % BOX

def place_layout(g: np.ndarray, layout: str='origin', oy: int=0, ox: int=0) -> np.ndarray:
    g = np.asarray(g, dtype=np.int8)
    assert g.shape == (N, N), g.shape
    if layout == 'native9':
        assert oy == 0 and ox == 0, 'native9 has no placement offsets'
        return g.copy()
    if layout == 'origin':
        return G.place_at(g, oy, ox)
    if layout == 'box4':
        win = np.full((BOX4_EXTENT, BOX4_EXTENT), G.VOID, dtype=np.int8)
        idx = box4_index()
        win[np.ix_(idx, idx)] = g
        canvas = np.full((G.CANVAS, G.CANVAS), G.VOID, dtype=np.int8)
        if oy < 0 or ox < 0 or oy + BOX4_EXTENT > G.CANVAS or (ox + BOX4_EXTENT > G.CANVAS):
            raise ValueError('box4 window exceeds canvas')
        canvas[oy:oy + BOX4_EXTENT, ox:ox + BOX4_EXTENT] = win
        return canvas
    raise ValueError(f'unknown layout {layout!r}')

def unplace_layout(arr: np.ndarray, layout: str='origin'):
    a = np.asarray(arr)
    e = layout_extent(layout)
    if a.ndim != 2 or a.shape[0] < e or a.shape[1] < e:
        return None
    if layout in ('origin', 'native9'):
        return a[:N, :N]
    idx = box4_index()
    return a[np.ix_(idx, idx)]

def is_valid_solution(g: np.ndarray) -> bool:
    want = set(range(1, N + 1))
    if g.shape != (N, N) or set(np.unique(g)) != want:
        return False
    for i in range(N):
        if set(g[i, :]) != want or set(g[:, i]) != want:
            return False
    for br in range(0, N, BOX):
        for bc in range(0, N, BOX):
            if set(g[br:br + BOX, bc:bc + BOX].ravel()) != want:
                return False
    return True

def agrees_on_givens(puz: np.ndarray, sol: np.ndarray) -> bool:
    m = puz != BLANK
    return bool(np.array_equal(puz[m], sol[m]))

def to_canvas(g: np.ndarray) -> np.ndarray:
    return G.place(np.asarray(g, dtype=np.int8))

def episode(puz: np.ndarray, sol: np.ndarray, task_id: str='sudoku') -> G.Episode:
    return G.Episode(task_id=task_id, support=(), query_x=np.asarray(puz, np.int8), query_y=np.asarray(sol, np.int8))
