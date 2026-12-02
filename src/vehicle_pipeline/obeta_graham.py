# SPDX-License-Identifier: AGPL-3.0-or-later  (cần tác giả mã gốc xác nhận giấy phép)
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Mã gốc Algorithm 1 do TS. Phong Thị Thu Huyền cung cấp kèm bản thảo bên dưới; nhóm sinh viên chỉ thêm
# header này và chuyển import scipy vào self-test. Ghép đa giác cho pipeline: hull_common.obeta_polygon.
"""Graham-type algorithm for the connected O_beta-convex hull (Algorithm 1 of the manuscript),
in one self-contained file. Uses numpy; scipy is used by the self-test, matplotlib only by plot().

Manuscript: "The connected O_beta-convex hull of a finite planar point set: uniqueness,
a Graham-type algorithm, and the interval of uniqueness".

Input
  points : array-like of shape (n, 2), repetitions allowed.
  beta   : either a float angle in (0, pi), or an integer direction vector (v1, v2) with v2 > 0
           for e_beta, i.e. cot(beta) = v1 / v2 (e.g. (0, 1) for 90 degrees, (1, 3) for arctan 3).
           With integer points and an integer direction vector every step is exact integer
           arithmetic (Theorem 4.7): we then work with S = v2*x - v1*y and T = y (eq. (exact)),
           which order the points exactly as x^beta and y^beta do. Integer data that could
           overflow int64 are kept as Python integers (numpy object arrays).

Output of graham_hull(points, beta): a dict with
  'unique'     : True iff O_beta H(P) is connected, i.e. beta in U(P) (Theorems 3.8 and 4.4)
  'gap_type'   : None, 'D' (witness on F_{++}) or 'C' (witness on F_{-+})
  'witness'    : None or (q, p), row indices into `points` of a witness pair (Theorem 4.4)
  'fronts'     : {'++','-+','--','+-'}: index arrays, in increasing order of eps1*x^beta
  'extreme'    : indices of the beta-extreme points of the hull, each point once (Prop. 4.1)
  'staircases' : {'++',...}: (2k-1, 2) array f_1, corner_1, f_2, ..., f_k in (x, y) coordinates
                 (Prop. 4.2; exact Fractions in the exact mode)
  'coords'     : (n, 2) array of beta-coordinates (x^beta, y^beta), or (S, T) in the exact mode

Usage
  python3 -m vehicle_pipeline.obeta_graham            running example of the manuscript
  python3 -m vehicle_pipeline.obeta_graham --test     self-test against the definition (Lemma 2.4)
"""
from __future__ import annotations

import math
import sys
from fractions import Fraction

import numpy as np

PATTERNS = [("++", 1, 1), ("-+", -1, 1), ("--", -1, -1), ("+-", 1, -1)]
_INT64_SAFE = 2 ** 62


# --------------------------------------------------------------------------- coordinates
def is_direction(beta):
    return isinstance(beta, (tuple, list))


def _as_points(points):
    P = np.asarray(points)
    if P.ndim != 2 or P.shape[1] != 2 or len(P) == 0:
        raise ValueError("points must be a nonempty array of shape (n, 2)")
    return P


def beta_coords(points, beta):
    """(x^beta, y^beta) = (x - y cot beta, y / sin beta) for a float angle;
    (S, T) = (v2 x - v1 y, y) for an integer direction vector v = (v1, v2)."""
    P = _as_points(points)
    if is_direction(beta):
        v1, v2 = int(beta[0]), int(beta[1])
        if v2 <= 0:
            raise ValueError("integer direction vector (v1, v2) needs v2 > 0")
        if np.issubdtype(P.dtype, np.integer) or P.dtype == object:
            big = max(abs(int(v)) for v in P.ravel()) * (abs(v1) + v2) >= _INT64_SAFE if P.size else False
            if big or P.dtype == object:
                P = P.astype(object)            # exact Python integers, no overflow
            else:
                P = P.astype(np.int64)
        return np.stack([v2 * P[:, 0] - v1 * P[:, 1], P[:, 1]], axis=1)
    if not 0 < beta < math.pi:
        raise ValueError("beta must lie in (0, pi)")
    P = P.astype(float)
    return np.stack([P[:, 0] - P[:, 1] / math.tan(beta), P[:, 1] / math.sin(beta)], axis=1)


def to_xy(U, beta):
    """Inverse of beta_coords, row by row (used for the staircase corners)."""
    U = np.asarray(U)
    if is_direction(beta):
        v1, v2 = int(beta[0]), int(beta[1])
        if np.issubdtype(U.dtype, np.floating):
            return np.stack([(U[:, 0] + v1 * U[:, 1]) / v2, U[:, 1]], axis=1)
        rows = []
        for a, b in U:
            x = Fraction(int(a) + v1 * int(b), v2)
            rows.append((x.numerator if x.denominator == 1 else x, int(b)))
        return np.array(rows, dtype=object).reshape(-1, 2)
    return np.stack([U[:, 0] + U[:, 1] * math.cos(beta), U[:, 1] * math.sin(beta)], axis=1)


# --------------------------------------------------------------------------- Algorithm 1
def _lexorder(a, b):
    """Indices sorting lexicographically by (a, b); works for numeric and object arrays."""
    idx = np.argsort(b, kind="stable")
    return idx[np.argsort(a[idx], kind="stable")]


def front(Q, e1, e2):
    """The eps-front: sort lexicographically by the signed coordinates (xh, yh), then push every
    point after popping each stack point it dominates (yh of the top <= yh of the new point).
    Returns indices from bottom to top: xh strictly increasing, yh strictly decreasing (Lemma 4.6).
    Repeated points are consecutive in the order, and a later copy pops an earlier one."""
    xh, yh = e1 * Q[:, 0], e2 * Q[:, 1]
    stack = []
    for w in _lexorder(xh, yh):
        yw = yh[w]
        while stack and yh[stack[-1]] <= yw:
            stack.pop()
        stack.append(int(w))
    return np.array(stack, dtype=int)


def certificate(Q, F):
    """Theorem 4.4. Returns (q, p, type) for the first witness pair, or None if the hull is connected.
    (i)  consecutive q, p on F_{++}: no point with x^b <= x^b_q and y^b <= y^b_p  -> gap of type D
    (ii) consecutive q, p on F_{-+}: no point with x^b >= x^b_q and y^b <= y^b_p  -> gap of type C
    m_le(xi) = min{y^b_z : x^b_z <= xi}, m_ge(xi) = min{y^b_z : x^b_z >= xi} by prefix/suffix minima;
    the minimum of the empty set is +infinity."""
    order = np.argsort(Q[:, 0], kind="stable")
    xs, ys = Q[order, 0], Q[order, 1]
    pre = np.minimum.accumulate(ys)                    # pre[j] = min ys[:j+1]
    suf = np.minimum.accumulate(ys[::-1])[::-1]        # suf[j] = min ys[j:]
    n = len(xs)

    f = F["++"]
    if len(f) > 1:
        q, p = f[:-1], f[1:]
        j = np.searchsorted(xs, Q[q, 0], side="right") - 1        # last index with x <= x_q (>= 0)
        hit = np.flatnonzero(pre[j] > Q[p, 1])
        if len(hit):
            k = hit[0]; return int(q[k]), int(p[k]), "D"
    f = F["-+"]
    if len(f) > 1:
        q, p = f[:-1], f[1:]
        j = np.searchsorted(xs, Q[q, 0], side="left")             # first index with x >= x_q (< n)
        assert np.all(j < n)
        hit = np.flatnonzero(suf[j] > Q[p, 1])
        if len(hit):
            k = hit[0]; return int(q[k]), int(p[k]), "C"
    return None


def staircase(Q, fr):
    """f_1, corner_1, f_2, ..., f_k in beta-coordinates; corner_i = (x^b of f_i, y^b of f_{i+1})."""
    k = len(fr)
    out = np.empty((2 * k - 1, 2), dtype=Q.dtype)
    out[0::2] = Q[fr]
    if k > 1:
        out[1::2, 0] = Q[fr[:-1], 0]
        out[1::2, 1] = Q[fr[1:], 1]
    return out


def graham_hull(points, beta):
    """Algorithm 1: four fronts, uniqueness certificate, staircases. O(n log n) time, O(n) space."""
    P = _as_points(points)
    Q = beta_coords(P, beta)
    F = {name: front(Q, e1, e2) for name, e1, e2 in PATTERNS}
    cert = certificate(Q, F)
    # extreme points: union of the fronts, each geometric point once
    seen, ext = set(), []
    for name, _, _ in PATTERNS:
        for i in F[name]:
            key = tuple(Q[i].tolist())
            if key not in seen:
                seen.add(key); ext.append(int(i))
    stairs = {name: to_xy(staircase(Q, F[name]), beta) for name, _, _ in PATTERNS}
    return {
        "unique": cert is None,
        "gap_type": None if cert is None else cert[2],
        "witness": None if cert is None else (cert[0], cert[1]),
        "fronts": F,
        "extreme": np.array(ext, dtype=int),
        "staircases": stairs,
        "coords": Q,
    }


def staircase_membership(res, X, Y):
    """Proposition 4.2, vectorised: (X, Y) in the coordinates of res['coords']; a point is in
    O_beta H(P) iff for every pattern eps some front point f has eps1*(x_f - X) >= 0 and
    eps2*(y_f - Y) >= 0."""
    Q = res["coords"]; X = np.asarray(X); Y = np.asarray(Y)
    inside = np.ones(np.broadcast(X, Y).shape, bool)
    for name, e1, e2 in PATTERNS:
        ok = np.zeros_like(inside)
        for f in res["fronts"][name]:
            ok |= ((Q[f, 0] - X) * e1 >= 0) & ((Q[f, 1] - Y) * e2 >= 0)
        inside &= ok
    return inside


def in_hull(z, res):
    """Membership of a single point z (in the coordinates of res['coords'])."""
    return bool(staircase_membership(res, z[0], z[1]))


def plot(points, beta, res=None, filename="obeta_hull.pdf"):
    """Draw the points and the four staircases in the (x, y)-plane, black and white (matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = _as_points(points)
    res = res or graham_hull(P, beta)
    fig, ax = plt.subplots(figsize=(5, 5))
    styles = {"++": "-", "-+": "--", "--": "-.", "+-": ":"}
    for name, st in res["staircases"].items():
        st = np.asarray(st, dtype=float)
        ax.plot(st[:, 0], st[:, 1], styles[name], color="black", lw=1.4, label="F_" + name)
    E = np.zeros(len(P), bool); E[res["extreme"]] = True
    ext_pts = {tuple(r) for r in P[E].tolist()}
    for p in {tuple(r) for r in P.tolist()}:
        ax.plot(float(p[0]), float(p[1]), "o", ms=5, mec="black", mfc="black" if p in ext_pts else "white")
    ax.set_aspect("equal"); ax.legend(fontsize=8)
    ax.set_title("unique" if res["unique"] else "not unique (gap of type %s)" % res["gap_type"])
    fig.tight_layout(); fig.savefig(filename); plt.close(fig)
    return filename


# --------------------------------------------------------------------------- self-test
def _reps(v):
    """Representatives of the cells of the line arrangement along one axis (for exact data the
    coordinates are doubled first, so midpoints stay integers)."""
    v = np.unique(v)
    mids = (v[:-1] + v[1:]) / 2
    return np.concatenate([[v[0] - 1], np.ravel(np.column_stack([v[:-1], mids])), [v[-1], v[-1] + 1]])


def brute_membership_grid(Q):
    """Membership of O_beta H(P) on the face grid, directly from the definition via Lemma 2.4:
    z is in the hull iff each of the four closed quadrants at z contains a point of P."""
    X, Y = np.meshgrid(_reps(Q[:, 0]), _reps(Q[:, 1]), indexing="ij")
    inside = np.ones_like(X, bool)
    for _, e1, e2 in PATTERNS:
        has = np.zeros_like(X, bool)
        for p in Q:
            has |= ((p[0] - X) * e1 >= 0) & ((p[1] - Y) * e2 >= 0)
        inside &= has
    return X, Y, inside


def selftest(trials=3000, seed=20261130):
    from scipy import ndimage  # chỉ self-test cần scipy
    rng = np.random.default_rng(seed)
    bad = dict(unique=0, membership=0, extreme=0, witness=0, xy=0)
    n_unique = 0
    for it in range(trials):
        n = int(rng.integers(1, 15))
        integer = rng.random() < 0.6
        P = rng.integers(0, int(rng.integers(1, 8)) + 1, (n, 2)) if integer else rng.random((n, 2))
        if it % 2 == 0 and integer:
            beta = (int(rng.integers(-5, 6)), int(rng.integers(1, 6)))
        else:
            beta = float(rng.uniform(0.05, math.pi - 0.05))
        res = graham_hull(P, beta); Q = res["coords"]
        Qd = 2 * Q if np.issubdtype(Q.dtype, np.integer) else Q        # exact midpoints
        X, Y, inside = brute_membership_grid(Qd)
        n_unique += res["unique"]
        bad["unique"] += res["unique"] != (ndimage.label(inside)[1] == 1)
        scale = 2 if Qd is not Q else 1
        bad["membership"] += bool(np.any(staircase_membership(res, X / scale, Y / scale) != inside))
        # beta-extreme points by definition: some closed quadrant at u meets the hull only in u
        ext = set()
        for u in {tuple(r) for r in Qd.tolist()}:
            for _, e1, e2 in PATTERNS:
                quad = ((X - u[0]) * e1 >= 0) & ((Y - u[1]) * e2 >= 0) & ~((X == u[0]) & (Y == u[1]))
                if not np.any(inside & quad):
                    ext.add(u); break
        got = [tuple(r) for r in Qd[res["extreme"]].tolist()]
        bad["extreme"] += set(got) != ext or len(got) != len(set(got))
        # the witness pair must give the separation of Theorem 4.4
        if res["witness"] is not None:
            q, p = res["witness"]; x, y = Q[:, 0], Q[:, 1]
            if res["gap_type"] == "D":
                A, B = x <= x[q], x > x[q]
                ok = A.any() and B.any() and x[A].max() < x[B].min() and y[A].min() > y[B].max()
            else:
                A, B = x >= x[q], x < x[q]
                ok = A.any() and B.any() and x[A].min() > x[B].max() and y[A].min() > y[B].max()
            bad["witness"] += not ok
        # staircase vertices map back to the input points
        for name, fr in res["fronts"].items():
            st = np.asarray(res["staircases"][name], dtype=float)[0::2]
            bad["xy"] += bool(np.abs(st - np.asarray(P, float)[fr]).max() > 1e-9)
    print("trials:", trials, " unique:", n_unique, " mismatches:", bad)
    return all(v == 0 for v in bad.values())


# --------------------------------------------------------------------------- demo
if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(0 if selftest() else 1)
    P = np.array([(0, 1), (10, 0), (7, 3), (5, 4), (1, 6), (12, 5), (7, 8), (6, 9), (8, 10)])  # running example
    for beta, label in [((1, 3), "beta = arctan 3, exact (v = (1,3))"), (math.radians(60), "beta = 60 deg, float")]:
        r = graham_hull(P, beta)
        print(label)
        print("  unique:", r["unique"], " gap type:", r["gap_type"],
              " witness (q, p):", None if r["witness"] is None else [tuple(int(c) for c in P[i]) for i in r["witness"]])
        for name, fr in r["fronts"].items():
            print("  F_%s:" % name, [tuple(int(c) for c in P[i]) for i in fr])
        print("  extreme points:", [tuple(int(c) for c in P[i]) for i in r["extreme"]])
        print("  ++ staircase (x,y):", np.round(np.asarray(r["staircases"]["++"], float), 4).tolist())
