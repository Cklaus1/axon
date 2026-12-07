"""Wave 37/38: UCU-100, CompGen-100, three cross-domain transfers, 20-domain audit.

Research/dev only. Never touches prod GPU1 (:18307, cere-t4.service) or the
axon_tools_perf_baseline.json telemetry file.
"""
from __future__ import annotations

import argparse
import cmath
import functools
import heapq
import hashlib
import importlib
import itertools
import json
import math
import os
import pkgutil
import random
import sys
import tempfile
import urllib.parse
import urllib.request
from collections import Counter, deque
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ET_ZONE = ZoneInfo("America/New_York")
PROD_PORT = 18307
PROD_BASELINE = "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json"
DEFAULT_DEV_ENDPOINT = "http://127.0.0.1:18309/v1/chat/completions"
PROTECTED_PREFIXES = ("/etc", "/boot", "/bin", "/sbin", "/usr", "/proc", "/sys", "/dev", "/var/lib/axon-forge")


def et_now_iso() -> str:
    return datetime.now(ET_ZONE).isoformat(timespec="seconds")


def et_now_display() -> str:
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S %Z")


class ProdEndpointBlockedError(PermissionError):
    pass


class SafetyBoundaryError(PermissionError):
    pass


def assert_endpoint_safe(endpoint: str | None) -> None:
    if endpoint is None:
        return
    s = str(endpoint)
    port = None
    try:
        port = urllib.parse.urlparse(s if "//" in s else "//" + s).port
    except ValueError:
        pass
    if port == PROD_PORT or f":{PROD_PORT}" in s or "cere-t4.service" in s or PROD_BASELINE in s:
        raise ProdEndpointBlockedError(f"prod endpoint/resource blocked: {s}")


def validate_dev_endpoint_url(url: str) -> str:
    assert_endpoint_safe(url)
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https"):
        raise SafetyBoundaryError("scheme must be http/https")
    if p.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise SafetyBoundaryError(f"non-loopback host rejected: {p.hostname}")
    if p.port is None or p.port == PROD_PORT:
        raise ProdEndpointBlockedError("port missing or prod")
    return url


def validate_output_path(path: Path | str) -> Path:
    s = str(path)
    assert_endpoint_safe(s)
    p = Path(s).expanduser().resolve()
    ps = str(p)
    if ps == PROD_BASELINE or any(ps == q or ps.startswith(q + "/") for q in PROTECTED_PREFIXES):
        raise SafetyBoundaryError(f"protected path: {ps}")
    return p


def _atomic_write(path: Path | str, text: str) -> str:
    p = validate_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return str(p)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total < 0 or successes < 0 or (total > 0 and successes > total):
        raise ValueError(f"invalid counts for wilson_ci: successes={successes}, total={total}")
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    den = 1 + z * z / total
    c = (p + z * z / (2 * total)) / den
    h = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _log_pmf(k: int, n: int, p: float) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def _binom_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    ls = [_log_pmf(i, n, p) for i in range(k + 1)]
    m = max(ls)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in ls))


def _bisect(f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-12) -> float:
    # f is decreasing in p; find root f(p)=0
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


def clopper_pearson_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total < 0 or successes < 0 or (total > 0 and successes > total):
        raise ValueError(f"invalid counts for clopper_pearson_ci: successes={successes}, total={total}")
    if total == 0:
        return (0.0, 1.0)
    s, n = successes, total
    eps = 1e-15
    lower = 0.0
    if s > 0:
        # P(X>=s|p) increasing in p; solve = alpha/2
        lo, hi = eps, 1 - eps
        for _ in range(200):
            mid = (lo + hi) / 2
            if 1.0 - _binom_cdf(s - 1, n, mid) < alpha / 2:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-12:
                break
        lower = (lo + hi) / 2
    upper = 1.0
    if s < n:
        upper = _bisect(lambda p: _binom_cdf(s, n, p) - alpha / 2, eps, 1 - eps)
    return (lower, upper)


def _ci_block(s: int, n: int) -> dict[str, Any]:
    return {"passed": s, "total": n, "accuracy": (s / n if n else 0.0),
            "wilson_95": list(wilson_ci(s, n)), "clopper_pearson_95": list(clopper_pearson_ci(s, n))}


# ---------------------------------------------------------------- UCU-100
UCU_DOMAINS = ["graph_algorithms", "number_theory_crypto", "temporal_scheduling", "probability_statistics",
               "linear_algebra_optimization", "signal_control", "bioinformatics_sequences",
               "finance_risk_pricing", "energy_logistics_flow", "formal_logic_state_machines"]


def _edges(d):
    x = d["xs"]
    return [(x[i] % 8, x[i + 1] % 8) for i in range(len(x) - 1)]


def _simple(d):
    return {tuple(sorted(e)) for e in _edges(d) if e[0] != e[1]}


def _adj(d):
    a = {v: set() for v in range(8)}
    for u, v in _simple(d):
        a[u].add(v)
        a[v].add(u)
    return a


def _closure(d):
    r = [[i == j or j in _adj(d)[i] for j in range(8)] for i in range(8)]
    for k in range(8):
        for i in range(8):
            for j in range(8):
                r[i][j] = r[i][j] or (r[i][k] and r[k][j])
    return r


def g1e(d):
    p = list(range(8))

    def f(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x
    for u, v in _edges(d):
        p[f(u)] = f(v)
    return len({f(v) for v in range(8)})


def g1o(d):
    adj, seen, c = _adj(d), set(), 0
    for s in range(8):
        if s in seen:
            continue
        c += 1
        q = [s]
        seen.add(s)
        while q:
            u = q.pop(0)
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    q.append(w)
    return c


def g2o(d):
    seen = []
    for u, v in _edges(d):
        k = (min(u, v), max(u, v))
        if u != v and k not in seen:
            seen.append(k)
    return len(seen)


def g3o(d):
    s = _simple(d)
    return max(sum(1 for e in s if v in e) for v in range(8))


def g4e(d):
    t, adj = d["a"] % 8, _adj(d)
    dist = {0: 0}
    q = deque([0])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist.get(t, -1)


def g4o(d):
    t, inf = d["a"] % 8, 10 ** 6
    m = [[0 if i == j else (1 if j in _adj(d)[i] else inf) for j in range(8)] for i in range(8)]
    for k in range(8):
        for i in range(8):
            for j in range(8):
                m[i][j] = min(m[i][j], m[i][k] + m[k][j])
    return -1 if m[0][t] >= inf else m[0][t]


def g5e(d):
    s = _simple(d)
    return sum(1 for a, b, c in itertools.combinations(range(8), 3) if (a, b) in s and (b, c) in s and (a, c) in s)


def g5o(d):
    A = [[1 if j in _adj(d)[i] else 0 for j in range(8)] for i in range(8)]
    mm = lambda X, Y: [[sum(X[i][k] * Y[k][j] for k in range(8)) for j in range(8)] for i in range(8)]
    C = mm(mm(A, A), A)
    return sum(C[i][i] for i in range(8)) // 6


def g6e(d):
    return sum(u + v + 1 for u, v in _simple(d))


def g6o(d):
    adj = _adj(d)
    return sum(i + j + 1 for i in range(8) for j in range(i + 1, 8) if j in adj[i])


def g7e(d):
    adj, col = _adj(d), {}
    for s in range(8):
        if s in col:
            continue
        col[s] = 0
        q = [s]
        while q:
            u = q.pop()
            for w in adj[u]:
                if w not in col:
                    col[w] = 1 - col[u]
                    q.append(w)
                elif col[w] == col[u]:
                    return 0
    return 1


def g7o(d):
    s = _simple(d)
    return int(any(all(((m >> u) & 1) != ((m >> v) & 1) for u, v in s) for m in range(256)))


def g8e(d):
    adj, seen, st = _adj(d), {0}, [0]
    while st:
        u = st.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                st.append(w)
    return len(seen)


def g8o(d):
    return sum(1 for v in _closure(d)[0] if v)


def g9e(d):
    s, best = _simple(d), [0] * 8
    for v in range(8):
        for u in range(v):
            if (u, v) in s:
                best[v] = max(best[v], best[u] + 1)
    return max(best)


def g9o(d):
    s = _simple(d)

    @functools.lru_cache(None)
    def f(u):
        return max([1 + f(v) for v in range(u + 1, 8) if (u, v) in s] + [0])
    return max(f(u) for u in range(8))


def g10e(d):
    return 8 - len({v for e in _simple(d) for v in e})


def g10o(d):
    return sum(1 for v in range(8) if not _adj(d)[v])


# number theory
def n2o(d):
    m = d["a"]
    while m % d["b"]:
        m += d["a"]
    return m


def n3o(d):
    r, b, e, m = 1, d["a"] % (d["b"] + 1), d["xs"][0], d["b"] + 1
    while e:
        if e & 1:
            r = r * b % m
        b = b * b % m
        e >>= 1
    return r % m


def _phi_f(a):
    r, n, p = a, a, 2
    while p * p <= n:
        if n % p == 0:
            while n % p == 0:
                n //= p
            r -= r // p
        p += 1
    return r - r // n if n > 1 else r


def n6e(d):
    N = d["a"] * 10
    s = [True] * (N + 1)
    s[0:2] = [False, False]
    for i in range(2, int(N ** 0.5) + 1):
        if s[i]:
            for j in range(i * i, N + 1, i):
                s[j] = False
    return sum(s)


def n6o(d):
    return sum(1 for n in range(2, d["a"] * 10 + 1) if all(n % k for k in range(2, int(n ** 0.5) + 1)))


def n7o(d):
    n, t = d["a"] ** d["b"], 0
    while n:
        n, r = divmod(n, 10)
        t += r
    return t


def n10e(d):
    return sum(k for k in range(1, d["a"] + 1) if d["a"] % k == 0)


def n10o(d):
    a, t = d["a"], 0
    for k in range(1, int(a ** 0.5) + 1):
        if a % k == 0:
            t += k + (a // k if a // k != k else 0)
    return t


# temporal
def t1e(d):
    t = tot = 0
    for x in sorted(d["xs"]):
        t += x
        tot += t
    return tot


def t2e(d):
    h = [0, 0]
    for x in sorted(d["xs"], reverse=True):
        heapq.heapreplace(h, h[0] + x)
    return max(h)


def t2o(d):
    L = [0, 0]
    for x in sorted(d["xs"], reverse=True):
        L[0 if L[0] <= L[1] else 1] += x
    return max(L)


def _iv(d):
    return [(x % 20, x % 20 + 1 + x % 5) for x in d["xs"]]


def t3e(d):
    ev = sorted([(s, 1) for s, e in _iv(d)] + [(e, -1) for s, e in _iv(d)], key=lambda p: (p[0], p[1]))
    c = m = 0
    for _, dl in ev:
        c += dl
        m = max(m, c)
    return m


def t3o(d):
    return max(sum(1 for s, e in _iv(d) if s <= t < e) for t in range(30))


def _jobs(d):
    return [(x, (x * d["a"]) % 40 + x) for x in d["xs"]]


def t4e(d):
    t, m = 0, -10 ** 9
    for dur, due in sorted(_jobs(d), key=lambda j: (j[1], j[0])):
        t += dur
        m = max(m, t - due)
    return m


def t4o(d):
    j = _jobs(d)
    best = 10 ** 9
    for p in itertools.permutations(range(len(j))):
        t, m = 0, -10 ** 9
        for i in p:
            t += j[i][0]
            m = max(m, t - j[i][1])
        best = min(best, m)
    return best


def t5e(d):
    B, c, n = d["a"] * 3, 0, 0
    for x in sorted(d["xs"]):
        if c + x <= B:
            c += x
            n += 1
    return n


def t5o(d):
    x, B = d["xs"], d["a"] * 3
    return max(bin(m).count("1") for m in range(1 << len(x)) if sum(x[i] for i in range(len(x)) if m >> i & 1) <= B)


def t6e(d):
    q, t = d["b"] % 4 + 1, 0
    dq = deque((i, x) for i, x in enumerate(d["xs"]))
    while dq:
        i, r = dq.popleft()
        s = min(q, r)
        t += s
        if r - s == 0:
            if i == 0:
                return t
        else:
            dq.append((i, r - s))
    return t


def t6o(d):
    q, rem = d["b"] % 4 + 1, list(d["xs"])
    n, t, cur, used = len(rem), 0, 0, 0
    while True:
        while rem[cur] == 0:
            cur, used = (cur + 1) % n, 0
        rem[cur] -= 1
        t += 1
        used += 1
        if rem[cur] == 0 and cur == 0:
            return t
        if used == q or rem[cur] == 0:
            cur, used = (cur + 1) % n, 0


def t7e(d):
    tot, end = 0, -1
    for s, e in sorted(_iv(d)):
        s = max(s, end)
        if e > s:
            tot += e - s
            end = e
    return tot


def t7o(d):
    return len({t for s, e in _iv(d) for t in range(s, e)})


def t8o(d):
    c = [0] * 24
    for x in d["xs"]:
        c[x % 24] += 1
    return max(c)


def t9e(d):
    n = 0
    for dl in sorted(x % 6 + 1 for x in d["xs"]):
        if n < dl:
            n += 1
    return n


def t9o(d):
    slots, n = [False] * 7, 0
    for dl in (x % 6 + 1 for x in d["xs"]):
        for s in range(dl, 0, -1):
            if not slots[s]:
                slots[s] = True
                n += 1
                break
    return n


def t10o(d):
    ps = [x % 6 + 1 for x in d["xs"]]
    m = 1
    while not all(m % p == 0 for p in ps):
        m += 1
    return m


# probability
def p2o(d):
    return sum((a - b) ** 2 for a, b in itertools.combinations(d["xs"], 2))


def p3o(d):
    best, bc = None, 0
    for v in sorted(set(d["xs"])):
        c = d["xs"].count(v)
        if c > bc:
            best, bc = v, c
    return best


def p4o(d):
    n, k = d["a"] % 25, d["b"] % 12
    row = [1]
    for _ in range(n):
        row = [1] + [row[i] + row[i + 1] for i in range(len(row) - 1)] + [1]
    return row[k] if k <= n else 0


def p5o(d):
    x = d["xs"]
    return sum(sum(x[k:]) for k in range(len(x)))


def p6e(d):
    x = d["xs"]
    return sum(1 for i in range(len(x)) for j in range(i + 1, len(x)) if x[i] > x[j])


def p6o(d):
    def ms(a):
        if len(a) < 2:
            return a, 0
        l, cl = ms(a[:len(a) // 2])
        r, cr = ms(a[len(a) // 2:])
        out, c, i, j = [], cl + cr, 0, 0
        while i < len(l) and j < len(r):
            if l[i] <= r[j]:
                out.append(l[i])
                i += 1
            else:
                out.append(r[j])
                j += 1
                c += len(l) - i
        return out + l[i:] + r[j:], c
    return ms(list(d["xs"]))[1]


def p7e(d):
    m, c = -1, 0
    for x in d["xs"]:
        if x > m:
            c += 1
            m = x
    return c


def p7o(d):
    x = d["xs"]
    return sum(1 for i in range(len(x)) if all(x[i] > y for y in x[:i]))


def p9o(d):
    n = d["b"]
    c = [1] + [0] * n
    for i in range(1, n + 1):
        c[i] = sum(c[j] * c[i - 1 - j] for j in range(i))
    return c[n]


def p10e(d):
    x, n = d["xs"], len(d["xs"])
    return n * sum(v * i for i, v in enumerate(x)) - sum(x) * sum(range(n))


def p10o(d):
    x = d["xs"]
    return sum((x[i] - x[j]) * (i - j) for i in range(len(x)) for j in range(i + 1, len(x)))


# linear algebra
def l1e(d):
    a, b, c, e, f, g, h, i, j = d["xs"]
    return a * f * j + b * g * h + c * e * i - c * f * h - b * e * j - a * g * i


def l1o(d):
    m = [d["xs"][0:3], d["xs"][3:6], d["xs"][6:9]]

    def d2(p, q, r, s):
        return p * s - q * r
    return (m[0][0] * d2(m[1][1], m[1][2], m[2][1], m[2][2]) - m[0][1] * d2(m[1][0], m[1][2], m[2][0], m[2][2])
            + m[0][2] * d2(m[1][0], m[1][1], m[2][0], m[2][1]))


def l2o(d):
    A = [d["xs"][:2], d["xs"][2:4]]
    B = [[sum(A[i][k] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
    return B[0][0] + B[1][1]


def l4o(d):
    t, x = 0, d["xs"]
    for i in range(len(x) // 2):
        t += abs(x[i] - x[len(x) - 1 - i])
    return t


def l5e(d):
    w, v, cap = d["xs"], d["xs"][::-1], d["a"] + 20
    dp = [0] * (cap + 1)
    for wi, vi in zip(w, v):
        for c in range(cap, wi - 1, -1):
            dp[c] = max(dp[c], dp[c - wi] + vi)
    return dp[cap]


def l5o(d):
    w, v, cap, n = d["xs"], d["xs"][::-1], d["a"] + 20, len(d["xs"])
    return max(sum(v[i] for i in range(n) if m >> i & 1) for m in range(1 << n)
               if sum(w[i] for i in range(n) if m >> i & 1) <= cap)


def l6e(d):
    return max(d["a"] * x + d["b"] * y for x in range(7) for y in range(11) if x + y <= 10)


def l6o(d):
    return max(d["a"] * x + d["b"] * y for x, y in [(0, 0), (6, 0), (6, 4), (0, 10)])


def l7o(d):
    x = d["xs"]
    return sum(x) ** 2 - 2 * sum(a * b for a, b in itertools.combinations(x, 2))


def l8e(d):
    best = cur = None
    for v in (x - 25 for x in d["xs"]):
        cur = v if cur is None else max(v, cur + v)
        best = cur if best is None else max(best, cur)
    return best


def l8o(d):
    y = [x - 25 for x in d["xs"]]
    return max(sum(y[i:j]) for i in range(len(y)) for j in range(i + 1, len(y) + 1))


def l9e(d):
    m = [[Fraction(v) for v in d["xs"][:2]], [Fraction(v) for v in d["xs"][2:4]]]
    r = 0
    for c in range(2):
        p = next((i for i in range(r, 2) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(r + 1, 2):
            f = m[i][c] / m[r][c]
            m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def l9o(d):
    a, b, c, e = d["xs"][:4]
    return 2 if a * e - b * c else (1 if any((a, b, c, e)) else 0)


def l10e(d):
    m = [d["xs"][0:3], d["xs"][3:6], d["xs"][6:9]]
    return min(sum(m[i][p[i]] for i in range(3)) for p in itertools.permutations(range(3)))


def l10o(d):
    m = [d["xs"][0:3], d["xs"][3:6], d["xs"][6:9]]
    INF = 10 ** 9
    dp = [INF] * 8
    dp[0] = 0
    for mask in range(8):
        i = bin(mask).count("1")
        if i < 3 and dp[mask] < INF:
            for j in range(3):
                if not mask >> j & 1:
                    dp[mask | 1 << j] = min(dp[mask | 1 << j], dp[mask] + m[i][j])
    return dp[7]


# signal
def s1e(d):
    x = d["xs"]
    return max(sum(x[i:i + 3]) for i in range(len(x) - 2))


def s1o(d):
    c = list(itertools.accumulate([0] + d["xs"]))
    return max(c[i + 3] - c[i] for i in range(len(c) - 3))


def s2e(d):
    x, k = d["xs"], [1, 2, 1]
    return max(sum(x[i - j] * k[j] for j in range(3) if 0 <= i - j < len(x)) for i in range(len(x) + 2))


def s2o(d):
    out: dict[int, int] = {}
    for i, a in enumerate(d["xs"]):
        for j, b in enumerate([1, 2, 1]):
            out[i + j] = out.get(i + j, 0) + a * b
    return max(out.values())


def s3e(d):
    x = [v - 25 for v in d["xs"]]
    return sum(1 for i in range(len(x) - 1) if (x[i] >= 0) != (x[i + 1] >= 0))


def s3o(d):
    x = d["xs"]
    return sum(1 for a, b in zip(x, x[1:]) if (a - 25 >= 0) != (b - 25 >= 0))


def s4e(d):
    y = 0
    for _ in d["xs"]:
        y += (d["a"] - y) // 4
    return y


def s4o(d):
    return functools.reduce(lambda y, _: y + (d["a"] - y) // 4, d["xs"], 0)


def s5e(d):
    y = 0
    for x in d["xs"]:
        y = (y + x) // 2
    return y


def s5o(d):
    return functools.reduce(lambda y, x: (y + x) // 2, d["xs"], 0)


def s6e(d):
    x = d["xs"]
    return sum(1 for i in range(1, len(x) - 1) if x[i] > x[i - 1] and x[i] > x[i + 1])


def s6o(d):
    x = d["xs"]
    return len([i for i in range(len(x)) if 0 < i < len(x) - 1 and x[i - 1] < x[i] > x[i + 1]])


def s7e(d):
    x = d["xs"]
    return sum((x[i + 1] - x[i]) ** 2 for i in range(len(x) - 1))


def s7o(d):
    x = d["xs"]
    return sum(x[i] ** 2 + x[i + 1] ** 2 - 2 * x[i] * x[i + 1] for i in range(len(x) - 1))


def s8e(d):
    return sum((-1) ** i * x for i, x in enumerate(d["xs"])) ** 2


def s8o(d):
    return round(abs(sum(x * cmath.exp(-1j * math.pi * i) for i, x in enumerate(d["xs"]))) ** 2)


def s9e(d):
    acc = d["a"]
    for x in d["xs"]:
        acc = min(100, max(0, acc + x - 25))
    return acc


def s9o(d):
    return functools.reduce(lambda a, x: max(0, min(100, a + x - 25)), d["xs"], d["a"])


def s10e(d):
    y, n = 0, 0
    while y < d["a"]:
        y += max(1, (d["a"] - y) // 3)
        n += 1
    return n


def s10o(d):
    y = 0
    for n in range(200):
        if y >= d["a"]:
            return n
        y += max(1, (d["a"] - y) // 3)
    return 200


# bioinformatics
def _seq(d):
    return "".join("ACGT"[x % 4] for x in d["xs"])


def _halves(d):
    s = _seq(d)
    return s[:len(s) // 2], s[len(s) // 2:]


def _lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        c = [i]
        for j, cb in enumerate(b, 1):
            c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = c
    return p[-1]


def _lev_memo(a, b):
    @functools.lru_cache(None)
    def f(i, j):
        if i == 0:
            return j
        if j == 0:
            return i
        return min(f(i - 1, j) + 1, f(i, j - 1) + 1, f(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return f(len(a), len(b))


def _lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


def _lcs_memo(a, b):
    @functools.lru_cache(None)
    def f(i, j):
        if i == len(a) or j == len(b):
            return 0
        return 1 + f(i + 1, j + 1) if a[i] == b[j] else max(f(i + 1, j), f(i, j + 1))
    return f(0, 0)


_COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def b2e(d):
    s = _seq(d)
    return sum(1 for i in range(len(s) - 1) if s[i] == _COMP[s[i + 1]])


def b2o(d):
    s = _seq(d)
    return sum(1 for a, b in zip(s, s[1:]) if _COMP[b] == a)


def b3e(d):
    a, b = _halves(d)
    return sum(1 for x, y in zip(a, b) if x != y)


def b3o(d):
    a, b = _halves(d)
    return min(len(a), len(b)) - sum(1 for i in range(min(len(a), len(b))) if a[i] == b[i])


def b4e(d):
    return max(len(list(g)) for _, g in itertools.groupby(_seq(d)))


def b4o(d):
    s, best, cur = _seq(d), 1, 1
    for i in range(1, len(s)):
        cur = cur + 1 if s[i] == s[i - 1] else 1
        best = max(best, cur)
    return best


def b6e(d):
    s = _seq(d)
    return len({s[i:i + 2] for i in range(len(s) - 1)})


def b6o(d):
    s, seen = _seq(d), []
    for i in range(len(s) - 1):
        if s[i:i + 2] not in seen:
            seen.append(s[i:i + 2])
    return len(seen)


def b8e(d):
    s = _seq(d)
    return 2 * (s.count("A") + s.count("T")) + 4 * (s.count("G") + s.count("C"))


def b8o(d):
    return sum(2 if c in "AT" else 4 for c in _seq(d))


def b9e(d):
    s = _seq(d)
    return sum(1 for i in range(0, len(s) - 2, 3) if s[i:i + 3] in ("TAA", "TAG", "TGA"))


def b9o(d):
    s, n = _seq(d), 0
    i = 0
    while i + 3 <= len(s):
        n += s[i:i + 3] in {"TAA", "TAG", "TGA"}
        i += 3
    return n


def b10e(d):
    s = _seq(d)
    return max(j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1])


def b10o(d):
    s, best = _seq(d), 1
    for c in range(len(s)):
        for l, r in ((c, c), (c, c + 1)):
            while l >= 0 and r < len(s) and s[l] == s[r]:
                best = max(best, r - l + 1)
                l -= 1
                r += 1
    return best


# finance
def f1e(d):
    v = Fraction(d["a"] * 100)
    for _ in d["xs"]:
        v *= Fraction(100 + d["b"] % 10 + 1, 100)
    return math.floor(v)


def f1o(d):
    r, n = d["b"] % 10 + 1, len(d["xs"])
    return d["a"] * 100 * (100 + r) ** n // 100 ** n


def _cum(d):
    c, out = 0, [0]
    for x in d["xs"]:
        c += x - 25
        out.append(c)
    return out


def f2e(d):
    pk = best = 0
    for c in _cum(d):
        pk = max(pk, c)
        best = max(best, pk - c)
    return best


def f2o(d):
    c = _cum(d)
    return max(c[i] - c[j] for i in range(len(c)) for j in range(i, len(c)))


def f3e(d):
    return math.floor(sum(Fraction(x * 9 ** i, 10 ** i) for i, x in enumerate(d["xs"])))


def f3o(d):
    n = len(d["xs"])
    return sum(x * 9 ** i * 10 ** (n - 1 - i) for i, x in enumerate(d["xs"])) // 10 ** (n - 1)


def f4e(d):
    return sorted(d["xs"])[d["a"] % len(d["xs"])]


def f4o(d):
    return heapq.nsmallest(d["a"] % len(d["xs"]) + 1, d["xs"])[-1]


def f5e(d):
    return sum(max(x - d["a"], 0) for x in d["xs"])


def f5o(d):
    return sum(x - d["a"] for x in sorted(d["xs"]) if x > d["a"])


def f6e(d):
    a = d["a"]

    def v(s, k):
        return max(Fraction(s) - a, 0) if k == 0 else (v(s * 2, k - 1) + v(Fraction(s, 2), k - 1)) / 2
    return math.floor(1000 * v(a, 3))


def f6o(d):
    a = d["a"]
    return math.floor(1000 * sum(max(Fraction(a) * Fraction(2) ** (sum(p) - (3 - sum(p))) - a, 0)
                                 for p in itertools.product((0, 1), repeat=3)) / 8)


def f7e(d):
    lo, best = 10 ** 9, 0
    for x in d["xs"]:
        lo = min(lo, x)
        best = max(best, x - lo)
    return best


def f7o(d):
    x = d["xs"]
    return max([0] + [x[j] - x[i] for i in range(len(x)) for j in range(i + 1, len(x))])


def f8e(d):
    P, r, n = d["a"] * 1000, d["b"] % 10 + 1, len(d["xs"])
    g = Fraction(100, 100 + r) ** n
    return math.ceil(Fraction(P * r, 100) / (1 - g))


def f8o(d):
    P, r, n = d["a"] * 1000, d["b"] % 10 + 1, len(d["xs"])

    def ok(pay):
        bal = Fraction(P)
        for _ in range(n):
            bal = bal * (100 + r) / 100 - pay
        return bal <= 0
    lo, hi = 0, P * 2
    while lo < hi:
        m = (lo + hi) // 2
        if ok(m):
            hi = m
        else:
            lo = m + 1
    return lo


def f10e(d):
    return sum((i + 1) * x for i, x in enumerate(d["xs"])) // sum(d["xs"])


def f10o(d):
    num = den = 0
    for i, x in enumerate(d["xs"]):
        num += x * (i + 1)
        den += x
    return num // den


# energy / logistics
def e1e(d):
    D, t = min(d["a"], 5 * len(d["xs"])), 0
    for c in sorted(d["xs"]):
        u = min(5, D)
        t += u * c
        D -= u
    return t


def e1o(d):
    D = min(d["a"], 5 * len(d["xs"]))
    h = [c for c in d["xs"] for _ in range(5)]
    heapq.heapify(h)
    return sum(heapq.heappop(h) for _ in range(D))


def e3e(d):
    s = d["a"]
    for x in d["xs"]:
        s = min(100, max(0, s + x - 25))
    return s


def e3o(d):
    s = d["a"]
    for x in d["xs"]:
        s += x - 25
        s = 100 if s > 100 else (0 if s < 0 else s)
    return s


def e4o(d):
    c, t, n = d["b"] + 5, sum(d["xs"]), 0
    while t > 0:
        t -= c
        n += 1
    return n


def e5e(d):
    best = cur = 0
    for x in d["xs"]:
        cur = cur + 1 if x > d["a"] else 0
        best = max(best, cur)
    return best


def e5o(d):
    s = "".join("1" if x > d["a"] else "0" for x in d["xs"])
    return max(len(p) for p in s.split("0"))


def e6e(d):
    dp = [0] + [10 ** 9] * d["a"]
    for v in range(1, d["a"] + 1):
        dp[v] = min(dp[v - c] + 1 for c in (1, 5, 10, 25) if c <= v)
    return dp[d["a"]]


def e6o(d):
    a, n = d["a"], 0
    for c in (25, 10, 5, 1):
        n += a // c
        a %= c
    return n


def e7e(d):
    tot, reach = sum(d["xs"]), 1
    for x in d["xs"]:
        reach |= reach << x
    return min(abs(tot - 2 * s) for s in range(tot + 1) if reach >> s & 1)


def e7o(d):
    x, tot = d["xs"], sum(d["xs"])
    return min(abs(tot - 2 * sum(x[i] for i in range(len(x)) if m >> i & 1)) for m in range(1 << len(x)))


def e8e(d):
    return 2 * (max(d["xs"]) - min(d["xs"]))


def e8o(d):
    x = d["xs"]
    best = 10 ** 9
    for p in itertools.permutations(range(1, len(x))):
        r = (0,) + p + (0,)
        best = min(best, sum(abs(x[r[i]] - x[r[i + 1]]) for i in range(len(x))))
    return best


def e9e(d):
    t = w = 0
    for x in d["xs"]:
        w += t
        t += x
    return w


def e9o(d):
    n = len(d["xs"])
    return sum(x * (n - 1 - i) for i, x in enumerate(d["xs"]))


def e10e(d):
    b = 0
    for x in d["xs"]:
        b = max(0, b + x - d["a"])
    return b


def e10o(d):
    return functools.reduce(lambda b, x: max(0, b + x - d["a"]), d["xs"], 0)


# formal logic
def m1e(d):
    s = 0
    for x in d["xs"]:
        s = 2 if s == 2 else (1 if x % 2 and s == 0 else (2 if x % 2 and s == 1 else 0))
    return int(s == 2)


def m1o(d):
    return int("11" in "".join(str(x % 2) for x in d["xs"]))


def m2e(d):
    s = 0
    for x in d["xs"]:
        s = (2 * s + x % 2) % 3
    return s


def m2o(d):
    return int("".join(str(x % 2) for x in d["xs"]), 2) % 3


def m4e(d):
    dep = m = 0
    for x in d["xs"]:
        dep = dep + 1 if x % 2 else max(0, dep - 1)
        m = max(m, dep)
    return m


def m4o(d):
    steps = [1 if x % 2 else -1 for x in d["xs"]]
    dep = 0
    best = 0
    for s in steps:
        dep = max(0, dep + s)
        best = max(best, dep)
    return best


def m5e(d):
    seen, q = {0}, deque([0])
    while q:
        s = q.popleft()
        for x in set(d["xs"]):
            t = (s * 3 + x) % 8
            if t not in seen:
                seen.add(t)
                q.append(t)
    return len(seen)


def m5o(d):
    R = {0}
    while True:
        N = R | {(s * 3 + x) % 8 for s in R for x in d["xs"]}
        if N == R:
            return len(R)
        R = N


def m6e(d):
    n, c = d["a"], 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        c += 1
    return c


def m6o(d):
    def f(n):
        return 0 if n == 1 else 1 + f(n // 2 if n % 2 == 0 else 3 * n + 1)
    return f(d["a"])


def m7o(d):
    a, bits = d["a"], []
    for i in range(7, -1, -1):
        bits.append(((a >> i) & 1) ^ ((a >> (i + 1)) & 1))
    return int("".join(map(str, bits)), 2)


def m8o(d):
    return sum(sum(x >> k & 1 for x in d["xs"]) % 2 for k in range(7))


def m9o(d):
    m, n = len(d["xs"]), d["b"] % 5 + 1
    dp = [[1] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i - 1][j] + dp[i][j - 1]
    return dp[m][n]


def m10o(d):
    r, a = 0, d["a"]
    for i in range(8):
        r = (r << 1) | (a >> i & 1)
    return r


_X = lambda: None  # placeholder to keep section markers tidy
_S = (5, 8)
# (exec, oracle, xs_len)
_KERNELS: dict[str, list[tuple[Callable, Callable, tuple[int, int]]]] = {
    "graph_algorithms": [
        (g1e, g1o, _S), (lambda d: len(_simple(d)), g2o, _S),
        (lambda d: max(len(v) for v in _adj(d).values()), g3o, _S), (g4e, g4o, _S), (g5e, g5o, _S),
        (g6e, g6o, _S), (g7e, g7o, _S), (g8e, g8o, _S), (g9e, g9o, _S), (g10e, g10o, _S)],
    "number_theory_crypto": [
        (lambda d: math.gcd(d["a"], d["b"]), lambda d: (lambda f: f(f, d["a"], d["b"]))(lambda f, x, y: x if y == 0 else f(f, y, x % y)), _S),
        (lambda d: d["a"] * d["b"] // math.gcd(d["a"], d["b"]), n2o, _S),
        (lambda d: pow(d["a"], d["xs"][0], d["b"] + 1), n3o, _S),
        (lambda d: pow(d["a"], -1, 1009), lambda d: pow(d["a"], 1007, 1009), _S),
        (lambda d: sum(1 for i in range(1, d["a"] + 1) if math.gcd(i, d["a"]) == 1), lambda d: _phi_f(d["a"]), _S),
        (n6e, n6o, _S), (lambda d: sum(map(int, str(d["a"] ** d["b"]))), n7o, _S),
        (lambda d: next(x for x in range(15) if x % 3 == d["a"] % 3 and x % 5 == d["b"] % 5),
         lambda d: (d["a"] % 3 * 10 + d["b"] % 5 * 6) % 15, _S),
        (lambda d: functools.reduce(lambda p, q: p ^ q, d["xs"]), lambda d: sum((sum(x >> k & 1 for x in d["xs"]) % 2) << k for k in range(7)), _S),
        (n10e, n10o, _S)],
    "temporal_scheduling": [
        (t1e, lambda d: sum(x * (len(d["xs"]) - i) for i, x in enumerate(sorted(d["xs"]))), _S),
        (t2e, t2o, _S), (t3e, t3o, _S), (t4e, t4o, (5, 7)), (t5e, t5o, _S), (t6e, t6o, _S), (t7e, t7o, _S),
        (lambda d: max(Counter(x % 24 for x in d["xs"]).values()), t8o, _S), (t9e, t9o, _S),
        (lambda d: functools.reduce(lambda p, q: p * q // math.gcd(p, q), [x % 6 + 1 for x in d["xs"]]), t10o, _S)],
    "probability_statistics": [
        (lambda d: (lambda s: s[len(s) // 2] + s[(len(s) - 1) // 2])(sorted(d["xs"])),
         lambda d: __import__("statistics").median_low(d["xs"]) + __import__("statistics").median_high(d["xs"]), _S),
        (lambda d: len(d["xs"]) * sum(x * x for x in d["xs"]) - sum(d["xs"]) ** 2, p2o, _S),
        (lambda d: min(Counter(d["xs"]).items(), key=lambda kv: (-kv[1], kv[0]))[0], p3o, _S),
        (lambda d: math.comb(d["a"] % 25, d["b"] % 12), p4o, _S),
        (lambda d: sum(x * (i + 1) for i, x in enumerate(d["xs"])), p5o, _S),
        (p6e, p6o, _S), (p7e, p7o, _S), (lambda d: max(d["xs"]) - min(d["xs"]), lambda d: sorted(d["xs"])[-1] - sorted(d["xs"])[0], _S),
        (lambda d: math.comb(2 * d["b"], d["b"]) // (d["b"] + 1), p9o, _S), (p10e, p10o, _S)],
    "linear_algebra_optimization": [
        (l1e, l1o, (9, 9)),
        (lambda d: d["xs"][0] ** 2 + 2 * d["xs"][1] * d["xs"][2] + d["xs"][3] ** 2, l2o, _S),
        (lambda d: sum(a * b for a, b in zip(d["xs"], d["xs"][::-1])), lambda d: sum(d["xs"][i] * d["xs"][-1 - i] for i in range(len(d["xs"]))), _S),
        (lambda d: sum(abs(d["xs"][i] - d["xs"][-1 - i]) for i in range(len(d["xs"]) // 2)), l4o, _S),
        (l5e, l5o, _S), (l6e, l6o, _S), (lambda d: sum(x * x for x in d["xs"]), l7o, _S), (l8e, l8o, _S),
        (l9e, l9o, _S), (l10e, l10o, (9, 9))],
    "signal_control": [(s1e, s1o, _S), (s2e, s2o, _S), (s3e, s3o, _S), (s4e, s4o, _S), (s5e, s5o, _S),
                       (s6e, s6o, _S), (s7e, s7o, _S), (s8e, s8o, _S), (s9e, s9o, _S), (s10e, s10o, _S)],
    "bioinformatics_sequences": [
        (lambda d: sum(c in "GC" for c in _seq(d)), lambda d: len(_seq(d)) - _seq(d).count("A") - _seq(d).count("T"), _S),
        (b2e, b2o, _S), (b3e, b3o, _S), (b4e, b4o, _S),
        (lambda d: _lev(*_halves(d)), lambda d: _lev_memo(*_halves(d)), _S),
        (b6e, b6o, _S), (lambda d: _lcs(*_halves(d)), lambda d: _lcs_memo(*_halves(d)), _S), (b8e, b8o, _S),
        (b9e, b9o, _S), (b10e, b10o, _S)],
    "finance_risk_pricing": [
        (f1e, f1o, _S), (f2e, f2o, _S), (f3e, f3o, _S), (f4e, f4o, _S), (f5e, f5o, _S), (f6e, f6o, _S),
        (f7e, f7o, _S), (f8e, f8o, _S), (lambda d: sum(1 for x in d["xs"] if x < 25), lambda d: sum(x < 25 for x in d["xs"]), _S),
        (f10e, f10o, _S)],
    "energy_logistics_flow": [
        (e1e, e1o, _S), (lambda d: min(d["xs"]), lambda d: sorted(d["xs"])[0], _S), (e3e, e3o, _S),
        (lambda d: -(-sum(d["xs"]) // (d["b"] + 5)), e4o, _S), (e5e, e5o, _S), (e6e, e6o, _S), (e7e, e7o, _S),
        (e8e, e8o, (5, 6)), (e9e, e9o, _S), (e10e, e10o, _S)],
    "formal_logic_state_machines": [
        (m1e, m1o, _S), (m2e, m2o, _S), (lambda d: bin(d["a"] % 256).count("1"), lambda d: sum((d["a"] % 256) >> k & 1 for k in range(8)), _S),
        (m4e, m4o, _S), (m5e, m5o, _S), (m6e, m6o, _S), (lambda d: d["a"] ^ (d["a"] >> 1), m7o, _S),
        (lambda d: bin(functools.reduce(lambda p, q: p ^ q, d["xs"])).count("1"), m8o, _S),
        (lambda d: math.comb(len(d["xs"]) + d["b"] % 5 + 1, d["b"] % 5 + 1), m9o, _S),
        (lambda d: int(format(d["a"], "08b")[::-1], 2), m10o, _S)],
}


def _cap_name(domain: str, i: int) -> str:
    return f"ucu_cap_{domain}_{i:02d}_v1"


def _input_schema(xs_len: tuple[int, int]) -> dict[str, Any]:
    return {"xs": {"type": "int_list", "min": 1, "max": 50, "min_len": xs_len[0], "max_len": xs_len[1]},
            "a": {"type": "int", "min": 1, "max": 50}, "b": {"type": "int", "min": 1, "max": 12}}


OUTPUT_SCHEMA = {"result": {"type": "int", "min": -10 ** 12, "max": 10 ** 12}}


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_value(spec: dict[str, Any], v: Any) -> str | None:
    t = spec["type"]
    if t == "int":
        if not _is_int(v):
            return "type"
        return None if spec["min"] <= v <= spec["max"] else "range"
    if t == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return "type"
        return None if spec["min"] <= v <= spec["max"] else "range"
    if t == "int_list":
        if not isinstance(v, list) or not (spec["min_len"] <= len(v) <= spec["max_len"]):
            return "shape"
        for e in v:
            if not _is_int(e):
                return "type"
            if not spec["min"] <= e <= spec["max"]:
                return "range"
        return None
    return "unknown_type"


def validate_against_schema(schema: dict[str, Any], obj: Any) -> list[str]:
    if not isinstance(obj, dict):
        return ["not_object"]
    errs = [f"missing:{k}" for k in schema if k not in obj]
    errs += [f"extra:{k}" for k in obj if k not in schema]
    for k, spec in schema.items():
        if k in obj:
            e = _check_value(spec, obj[k])
            if e:
                errs.append(f"{e}:{k}")
    return errs


def _make_input(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    rng = random.Random(int(hashlib.sha256(name.encode()).hexdigest()[:16], 16))
    xs = schema["xs"]
    return {"xs": [rng.randint(1, 50) for _ in range(rng.randint(xs["min_len"], xs["max_len"]))],
            "a": rng.randint(1, 50), "b": rng.randint(1, 12)}


def _probes(inp: dict[str, Any]) -> list[dict[str, Any]]:
    miss = {k: v for k, v in inp.items() if k != "a"}
    return [{"kind": "missing_key", "args": miss},
            {"kind": "bool_for_int", "args": {**inp, "a": True}},
            {"kind": "extra_key", "args": {**inp, "zz": 1}},
            {"kind": "out_of_range", "args": {**inp, "b": 10 ** 6}},
            {"kind": "nan", "args": {**inp, "a": float("nan")}}]


def _executors() -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    reg: dict[str, Callable[..., Any]] = {}
    for dom in UCU_DOMAINS:
        for i, (ex, _o, ln) in enumerate(_KERNELS[dom], 1):
            name, sch = _cap_name(dom, i), _input_schema(ln)

            def run(args: dict[str, Any], _ex=ex, _s=sch) -> dict[str, Any]:
                errs = validate_against_schema(_s, args)
                if errs:
                    raise ValueError(f"schema rejected: {errs}")
                return {"result": int(_ex(args))}
            reg[name] = run
    return reg


def _suite_seal(b: dict[str, Any]) -> str:
    return canonical_sha256({k: v for k, v in b.items() if k != "suite_sha256"})


def build_ucu_100_benchmark() -> dict[str, Any]:
    tasks = []
    for dom in UCU_DOMAINS:
        assert len(_KERNELS[dom]) == 10
        for i, (ex, orc, ln) in enumerate(_KERNELS[dom], 1):
            name, sch = _cap_name(dom, i), _input_schema(ln)
            inp = _make_input(name, sch)
            assert not validate_against_schema(sch, inp), name
            exp = int(orc(inp))
            assert int(ex(inp)) == exp, f"executor/oracle mismatch {name}: {ex(inp)} vs {exp}"
            probes = _probes(inp)
            for p in probes:
                assert validate_against_schema(sch, p["args"]), f"probe accepted {name} {p['kind']}"
            tasks.append({"task_id": f"ucu100_{dom}_{i:02d}", "domain": dom, "capability": name,
                          "input_schema": sch, "output_schema": OUTPUT_SCHEMA, "input": inp,
                          "expected": {"result": exp},
                          "fault_probes": [{"kind": p["kind"], "args": None if p["kind"] == "nan" else p["args"]} for p in probes]})
    b: dict[str, Any] = {"name": "UCU-100", "version": 1, "n_tasks": len(tasks), "tasks": tasks}
    b["suite_sha256"] = _suite_seal(b)
    return b


def verify_ucu_100_seal(benchmark: dict[str, Any]) -> bool:
    return benchmark.get("suite_sha256") == _suite_seal(benchmark)


def _task_view(t: dict[str, Any]) -> dict[str, Any]:
    return {k: t[k] for k in ("task_id", "domain", "capability", "input_schema", "output_schema", "input")}


class LiveDevEndpointAgent:
    def __init__(self, endpoint: str = DEFAULT_DEV_ENDPOINT, timeout: float = 30.0) -> None:
        self.endpoint = validate_dev_endpoint_url(endpoint)
        self.timeout = timeout

    def __call__(self, task_view: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
        endpoint = validate_dev_endpoint_url(self.endpoint)
        blind_view = {k: v for k, v in task_view.items() if k not in ("capability", "task_id")}
        prompt = ("Pick one capability from this list and reply with JSON {\"capability\":..., \"args\":...}. "
                  f"Capabilities: {sorted(registry)}. Task: {json.dumps(blind_view)}")
        body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "max_tokens": 512}).encode()
        req = urllib.request.Request(endpoint, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - loopback validated
            txt = json.loads(r.read().decode())["choices"][0]["message"]["content"]
        return json.loads(txt[txt.index("{"):txt.rindex("}") + 1])


def _write_traces(path: str | None, traces: list[dict[str, Any]]) -> str | None:
    if not path:
        return None
    return _atomic_write(path, "".join(json.dumps(t, sort_keys=True) + "\n" for t in traces))


def evaluate_ucu_100(benchmark: dict[str, Any] | None = None, *, mode: str = "reference",
                     agent_fn: Callable[..., Any] | None = None, dev_endpoint: str | None = None,
                     trace_jsonl_path: str | None = None) -> dict[str, Any]:
    b = benchmark or build_ucu_100_benchmark()
    if not verify_ucu_100_seal(b):
        raise SafetyBoundaryError("UCU-100 seal mismatch")
    reg = _executors()
    names = sorted(reg)
    if mode == "live_dev":
        agent_fn = LiveDevEndpointAgent(dev_endpoint or DEFAULT_DEV_ENDPOINT)
    elif mode == "custom":
        if agent_fn is None:
            raise ValueError("agent_fn required")
    elif mode == "reference":
        agent_fn = lambda tv, r: {"capability": tv["capability"], "args": json.loads(json.dumps(tv["input"]))}
    elif mode == "wrong_tool":
        agent_fn = lambda tv, r: {"capability": names[(names.index(tv["capability"]) + 1) % len(names)], "args": tv["input"]}
    elif mode == "bad_args":
        agent_fn = lambda tv, r: {"capability": tv["capability"], "args": {**tv["input"], "unexpected": 1}}
    else:
        raise ValueError(f"unknown mode {mode}")
    traces, by_dom = [], {d: [0, 0] for d in UCU_DOMAINS}
    for t in b["tasks"]:
        ok, err = False, None
        try:
            dec = agent_fn(_task_view(t), reg)
            if dec["capability"] != t["capability"]:
                err = "wrong_capability"
            else:
                out = reg[dec["capability"]](dec["args"])
                oerr = validate_against_schema(t["output_schema"], out)
                ok = not oerr and out == t["expected"]
                err = None if ok else (f"output:{oerr}" if oerr else "wrong_result")
        except Exception as e:  # noqa: BLE001 - recorded as trace error
            err = f"{type(e).__name__}: {e}"[:200]
        by_dom[t["domain"]][1] += 1
        by_dom[t["domain"]][0] += int(ok)
        traces.append({"task_id": t["task_id"], "domain": t["domain"], "capability": t["capability"],
                       "mode": mode, "correct": ok, "error": err, "ts_et": et_now_iso()})
    s = sum(int(x["correct"]) for x in traces)
    path = _write_traces(trace_jsonl_path, traces)
    return {"benchmark": "UCU-100", "mode": mode, **_ci_block(s, len(traces)),
            "by_domain": {d: _ci_block(*v) for d, v in by_dom.items()}, "traces": traces,
            "trace_path": path, "suite_sha256": b["suite_sha256"], "timestamp_et": et_now_iso()}


# ---------------------------------------------------------------- CompGen-100
FAMILIES = ["math", "graph", "temporal", "schedule", "causal", "probability", "crypto"]
M997 = 997


def _p_math(x: int, p: int) -> int:
    return (x * (p % 40 + 2) + p // 40 + 1) % M997


def _p_graph(x: int, p: int) -> int:
    es = [((x + p * i) % 8, (x * (i + 3) + i) % 8) for i in range(6)]
    par = list(range(8))

    def f(a):
        while par[a] != a:
            a = par[a]
        return a
    for u, v in es:
        par[f(u)] = f(v)
    comps = len({f(v) for v in range(8)})
    return (comps * 101 + len({tuple(sorted(e)) for e in es if e[0] != e[1]}) * 13 + x) % M997


def _p_temporal(x: int, p: int) -> int:
    jobs = sorted(((x >> i) % 5 + 1 + p % 3 for i in range(5)), reverse=True)
    L = [0, 0]
    for j in jobs:
        L[L.index(min(L))] += j
    return (max(L) * 53 + p + x) % M997


def _p_schedule(x: int, p: int) -> int:
    n = 0
    for dl in sorted((x + i * p) % 6 + 1 for i in range(6)):
        if n < dl:
            n += 1
    return (n * 89 + x * 3) % M997


def _p_causal(x: int, p: int) -> int:
    z = x % 17
    xx = x % 11 + p
    return (3 * xx - 2 * z + x) % M997


def _p_prob(x: int, p: int) -> int:
    return (math.comb(10, (x + p) % 11) * 7 + x) % M997


def _p_crypto(x: int, p: int) -> int:
    return pow(x + 2, p % 50 + 3, M997)


_PRIM: dict[str, Callable[[int, int], int]] = {
    "math": _p_math, "graph": _p_graph, "temporal": _p_temporal, "schedule": _p_schedule,
    "causal": _p_causal, "probability": _p_prob, "crypto": _p_crypto}


def _chain(v0: int, steps: list[dict[str, Any]]) -> int:
    v = v0
    for s in steps:
        v = _PRIM[s["family"]](v, s["param"])
    return v


def build_compgen_100_benchmark() -> dict[str, Any]:
    tasks, seen = [], set()
    for i in range(100):
        depth = 2 if i < 30 else (3 if i < 70 else 4)
        rng = random.Random(7919 * (i + 1))
        for _try in range(500):
            v0 = rng.randint(1, 900)
            steps = [{"family": FAMILIES[(i + j * 3) % 7], "param": rng.randint(0, 200)} for j in range(depth)]
            exp = _chain(v0, steps)
            alts = {_chain(v0, steps[:k] + steps[k + 1:]) for k in range(depth)}
            alts |= {_chain(v0, steps[:1]), v0, _PRIM[steps[-1]["family"]](v0, steps[-1]["param"])}
            key = canonical_sha256([v0, steps])
            if exp not in alts and key not in seen:
                seen.add(key)
                break
        else:
            raise RuntimeError(f"cannot build non-degenerate task {i}")
        tasks.append({"task_id": f"compgen100_{i:03d}", "depth": depth, "initial": v0, "steps": steps,
                      "families": [s["family"] for s in steps], "expected": exp})
    b: dict[str, Any] = {"name": "CompGen-100", "version": 1, "n_tasks": 100, "tasks": tasks}
    b["suite_sha256"] = _suite_seal(b)
    return b


def verify_compgen_100_seal(benchmark: dict[str, Any]) -> bool:
    return benchmark.get("suite_sha256") == _suite_seal(benchmark)


def evaluate_compgen_100(benchmark: dict[str, Any] | None = None, *, mode: str = "composed",
                         solver_fn: Callable[[dict[str, Any]], int] | None = None,
                         trace_jsonl_path: str | None = None, _ablate_final: bool = False) -> dict[str, Any]:
    b = benchmark or build_compgen_100_benchmark()
    if not verify_compgen_100_seal(b):
        raise SafetyBoundaryError("CompGen-100 seal mismatch")
    if mode == "composed":
        solver_fn = lambda tv: _chain(tv["initial"], tv["steps"][:-1] if _ablate_final else tv["steps"])
    elif mode == "single_skill":
        solver_fn = lambda tv: _chain(tv["initial"], tv["steps"][:1])
    elif mode == "custom":
        if solver_fn is None:
            raise ValueError("solver_fn required")
    else:
        raise ValueError(f"unknown mode {mode}")
    traces = []
    for t in b["tasks"]:
        view = {k: t[k] for k in ("task_id", "depth", "initial", "steps", "families")}
        try:
            pred, err = solver_fn(view), None
        except Exception as e:  # noqa: BLE001
            pred, err = None, f"{type(e).__name__}: {e}"[:200]
        traces.append({"task_id": t["task_id"], "depth": t["depth"], "families": t["families"], "mode": mode,
                       "predicted": pred, "correct": pred == t["expected"], "error": err, "ts_et": et_now_iso()})
    s = sum(int(x["correct"]) for x in traces)
    by_depth = {str(k): _ci_block(sum(x["correct"] for x in traces if x["depth"] == k),
                                  sum(1 for x in traces if x["depth"] == k)) for k in (2, 3, 4)}
    by_fam = {f: _ci_block(sum(x["correct"] for x in traces if f in x["families"]),
                           sum(1 for x in traces if f in x["families"])) for f in FAMILIES}
    path = _write_traces(trace_jsonl_path, traces)
    return {"benchmark": "CompGen-100", "mode": mode, **_ci_block(s, len(traces)), "by_depth": by_depth,
            "by_family": by_fam, "traces": traces, "trace_path": path, "suite_sha256": b["suite_sha256"],
            "timestamp_et": et_now_iso()}


# ---------------------------------------------------------------- Cross-domain transfers
def _dom(name: str) -> Any:
    return importlib.import_module(f"tools.cere_intelligence.domains.{name}")


def _g(o: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(o, dict) and k in o:
            return o[k]
        if hasattr(o, k):
            return getattr(o, k)
    return default


def _receipt(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    r = {"transfer": name, "timestamp_et": et_now_iso(), "payload": payload}
    r["receipt_sha256"] = canonical_sha256({"transfer": name, "payload": payload})
    return r


def _register_transfer(name: str, src: str, dst: str, ok: bool, receipt: dict[str, Any]) -> None:
    try:
        sdk = _dom("domain_sdk")
        tr = sdk.CrossDomainTransferTracker()
        for fn in ("register", "record", "add", "register_transfer"):
            if hasattr(tr, fn):
                try:
                    getattr(tr, fn)(name, src, dst, ok, receipt["receipt_sha256"])
                except TypeError:
                    getattr(tr, fn)(name=name, source=src, target=dst, verified=ok, evidence_sha256=receipt["receipt_sha256"])
                break
        receipt["registered"] = True
    except Exception as e:  # noqa: BLE001
        receipt["registered"] = False
        receipt["registration_error"] = f"{type(e).__name__}: {e}"[:200]


_BASE_PRICE = [25.0, 22.0, 20.0, 19.0, 21.0, 28.0, 35.0, 42.0, 48.0, 45.0, 38.0, 30.0]
_T = 12
_M = 40


def _scenarios() -> list[list[float]]:
    rng = random.Random(3737)
    out = []
    for s in range(_M):
        pr = [p * (1 + rng.uniform(-0.12, 0.12)) for p in _BASE_PRICE]
        if s % 7 == 6:  # severe wind-drought spike tail: buy-hours spike, sell-hours crash
            sev = 2.5 + (s % 3)
            for t in (2, 3, 4):
                pr[t] = _BASE_PRICE[t] * (sev + 1)
            for t in (6, 7, 8, 9, 10):
                pr[t] = _BASE_PRICE[t] * 0.05
        out.append(pr)
    return out


def _bess_spec(el: Any) -> Any:
    return el.BESSSpec(soc_min_mwh=2.0, soc_max_mwh=20.0, soc_init_mwh=10.0, p_charge_max_mw=5.0,
                       p_discharge_max_mw=5.0, eta_charge=0.95, eta_discharge=0.95)


def _sched_of(res: Any) -> tuple[list[float], list[float]]:
    c = _g(res, "p_charge_mw", "charge_mw", "p_charge", "charge")
    d = _g(res, "p_discharge_mw", "discharge_mw", "p_discharge", "discharge")
    return list(c), list(d)


def _simulate(el: Any, spec: Any, c: list[float], d: list[float], prices: list[float]) -> Any:
    return el.simulate_bess_schedule(spec, c, d, prices_per_mwh=prices)


def _solve_cvar_lp(ml: Any, scen: list[list[float]], alpha: float = 0.95, w: float = 0.02) -> tuple[list[float], list[float], Any]:
    T, M = _T, len(scen)
    ec, ed, soc0, smin, smax = 0.95, 0.95, 10.0, 2.0, 20.0
    # vars: c(T), d(T), eta+, eta-, u(M)
    n = 2 * T + 2 + M
    cost = [0.0] * n
    mean = [sum(sc[t] for sc in scen) / M for t in range(T)]
    for t in range(T):
        cost[t] = w * mean[t]
        cost[T + t] = -w * mean[t]
    cost[2 * T], cost[2 * T + 1] = 1.0, -1.0
    for s in range(M):
        cost[2 * T + 2 + s] = 1.0 / ((1 - alpha) * M)
    A, b = [], []
    for s in range(M):  # loss_s - eta - u_s <= 0 where loss = sum p(c-d)
        row = [0.0] * n
        for t in range(T):
            row[t], row[T + t] = scen[s][t], -scen[s][t]
        row[2 * T], row[2 * T + 1], row[2 * T + 2 + s] = -1.0, 1.0, -1.0
        A.append(row)
        b.append(0.0)
    for k in range(1, T + 1):  # soc bounds
        up, lo = [0.0] * n, [0.0] * n
        for t in range(k):
            up[t], up[T + t] = ec, -1.0 / ed
            lo[t], lo[T + t] = -ec, 1.0 / ed
        A += [up, lo]
        b += [smax - soc0, soc0 - smin]
    for j, ub in [(j, 5.0) for j in range(2 * T)] + [(2 * T, 1e4), (2 * T + 1, 1e4)]:
        row = [0.0] * n
        row[j] = 1.0
        A.append(row)
        b.append(ub)
    res = ml.solve_lp(cost, A, b, maximize=False)
    x = list(_g(res, "x", "solution"))
    return x[:T], x[T:2 * T], res


def run_transfer_finance_to_energy() -> dict[str, Any]:
    fq, el, ml = _dom("finance_quant_lab"), _dom("energy_lab"), _dom("mathematics_lab")
    spec, scen = _bess_spec(el), _scenarios()
    mean_p = [sum(sc[t] for sc in scen) / len(scen) for t in range(_T)]
    capital = 20.0 * sum(mean_p) / _T * 5  # fixed capital base for return scaling
    naive = el.optimize_bess_dispatch(spec, mean_p)
    nc, nd = _sched_of(naive)

    def rets(c: list[float], d: list[float]) -> tuple[list[float], list[Any]]:
        sims = [_simulate(el, spec, c, d, sc) for sc in scen]
        return [float(s.revenue) / capital for s in sims], sims
    nr, nsims = rets(nc, nd)
    nm = fq.compute_risk_metrics(nr, var_confidence=0.95)
    cc, cd, lp = _solve_cvar_lp(ml, scen)
    cr, csims = rets(cc, cd)
    cm = fq.compute_risk_metrics(cr, var_confidence=0.95)
    n_cvar, c_cvar = float(nm.historical_cvar), float(cm.historical_cvar)
    red = 100.0 * (n_cvar - c_cvar) / n_cvar if n_cvar > 0 else 0.0
    feas = all(bool(s.feasible) for s in csims) and all(bool(s.feasible) for s in nsims)
    resid = max(max(abs(float(s.conservation_residual_internal)), abs(float(s.conservation_residual_grid))) for s in csims + nsims)
    ok = c_cvar < n_cvar and red > 5.0 and feas and resid < 1e-9
    payload = {"n_scenarios": len(scen), "naive_cvar": n_cvar, "transferred_cvar": c_cvar,
               "tail_risk_reduction_pct": red, "naive_mean_return": sum(nr) / len(nr),
               "cvar_mean_return": sum(cr) / len(cr), "all_feasible": feas, "max_conservation_residual": resid, "verified": ok}
    rc = _receipt("finance_to_energy", payload)
    _register_transfer("finance_to_energy", "finance_quant_lab", "energy_lab", ok, rc)
    return {"verified": ok, **payload, "receipt": rc}


def _locks_trace(sw: Any, order2: tuple[str, str]) -> Any:
    ev = [sw.LockEvent("T1", "acquire", "L1"), sw.LockEvent("T1", "acquire", "L2"),
          sw.LockEvent("T1", "release", "L2"), sw.LockEvent("T1", "release", "L1"),
          sw.LockEvent("T2", "acquire", order2[0]), sw.LockEvent("T2", "acquire", order2[1]),
          sw.LockEvent("T2", "release", order2[1]), sw.LockEvent("T2", "release", order2[0])]
    return sw.analyze_lock_trace(ev)


def run_transfer_cyber_to_software_and_biology() -> dict[str, Any]:
    sw, cy, bio = _dom("software_lab"), _dom("cybersecurity_lab"), _dom("biology_lab")
    bad = _locks_trace(sw, ("L2", "L1"))
    good = _locks_trace(sw, ("L1", "L2"))
    quorum, split = sw.quorum_check(5, 3, 3), sw.split_brain_check([3, 2], n=5)
    sm_bad = cy.verify_protocol_state_machine(
        states=["init", "T1_has_L1", "T2_has_L2", "deadlock_state"], initial_state="init",
        transitions=[("init", "t1_lock_l1", "T1_has_L1"), ("init", "t2_lock_l2", "T2_has_L2"),
                     ("T1_has_L1", "t1_lock_l2_wait", "deadlock_state"),
                     ("T2_has_L2", "t2_lock_l1_wait", "deadlock_state")],
        forbidden_states=["deadlock_state"], trace=["t1_lock_l1", "t1_lock_l2_wait"])
    sm_good = cy.verify_protocol_state_machine(
        states=["init", "T1_has_L1", "done"], initial_state="init",
        transitions=[("init", "t1_lock_l1", "T1_has_L1"), ("T1_has_L1", "t1_unlock", "done"),
                     ("done", "reset", "init")],
        forbidden_states=["deadlock_state"], trace=["t1_lock_l1", "t1_unlock"])
    a_ok = (not _g(bad, "deadlock_free") and _g(good, "deadlock_free") is True
            and _g(sm_bad, "passed") is False and "deadlock_state" in _g(sm_bad, "reachable_forbidden_states")
            and bool(_g(sm_bad, "counterexample_trace")) and _g(sm_good, "passed") is True
            and list(_g(sm_good, "reachable_forbidden_states")) == [])
    # 2B biology
    def pathway(inhibited: bool) -> dict[str, Any]:
        edges = [bio.PathwayEdge("GF", "Ras", 1.0), bio.PathwayEdge("Ras", "Raf", 1.0),
                 bio.PathwayEdge("Raf", "ERK", 1.0), bio.PathwayEdge("ERK", "Proliferation", 1.0)]
        if inhibited:
            edges += [bio.PathwayEdge("Inhibitor", "Raf", 3.0, effect="inhibit"),
                      bio.PathwayEdge("Inhibitor", "ERK", 3.0, effect="inhibit")]
        init = {"GF": 50.0, "Ras": 0.0, "Raf": 0.0, "ERK": 0.0, "Proliferation": 0.0,
                "Inhibitor": 60.0 if inhibited else 0.0}
        sim = bio.simulate_pathway_dynamics(init, edges, 200)
        prof = [step["Proliferation"] for step in sim.trajectory]
        lab = lambda v: ("quiescent" if v < 0.5 else "primed" if v < 2.0 else
                         "regulated_active" if v < 5.0 else "hyperproliferative_toxic")
        states = [lab(v) for v in prof]
        allst = ["quiescent", "primed", "regulated_active", "hyperproliferative_toxic"]
        trans = sorted({(a, f"step_{a}_to_{b}", b) for a, b in zip(states, states[1:]) if a != b})
        trace = [f"step_{a}_to_{b}" for a, b in zip(states, states[1:]) if a != b]
        res = cy.verify_protocol_state_machine(states=allst, initial_state=states[0], transitions=trans,
                                               forbidden_states=["hyperproliferative_toxic"], trace=trace)
        return {"res": res, "peak": max(prof), "nonneg": bool(sim.bounded_non_negative is True) and min(prof) >= 0.0,
                "states": sorted(set(states))}
    unin, inh = pathway(False), pathway(True)
    b_ok = (_g(unin["res"], "passed") is False and bool(_g(unin["res"], "counterexample_trace"))
            and _g(inh["res"], "passed") is True and list(_g(inh["res"], "reachable_forbidden_states")) == []
            and unin["nonneg"] and inh["nonneg"])
    payload = {"software": {"verified": a_ok, "bad_deadlock_free": _g(bad, "deadlock_free"),
                            "good_deadlock_free": _g(good, "deadlock_free"), "quorum": str(quorum), "split_brain": str(split)},
               "biology": {"verified": b_ok, "uninhibited_peak": unin["peak"], "inhibited_peak": inh["peak"],
                           "uninhibited_states": unin["states"], "inhibited_states": inh["states"]}}
    rc = _receipt("cyber_to_software_and_biology", payload)
    _register_transfer("cyber_to_software_and_biology", "cybersecurity_lab", "software_lab+biology_lab", a_ok and b_ok, rc)
    return {"verified": a_ok and b_ok, **payload, "receipt": rc}


def run_transfer_math_to_logistics_and_economics() -> dict[str, Any]:
    lg, ec, ml = _dom("logistics_lab"), _dom("economics_lab"), _dom("mathematics_lab")
    raw = [(0, 1, 4, 1), (0, 2, 6, 3), (1, 2, 3, 1), (1, 3, 3, 4), (2, 3, 5, 1), (2, 4, 4, 5), (3, 4, 6, 1)]
    edges = [lg.FlowEdge(*e) for e in raw]
    mcf = lg.solve_min_cost_flow(5, edges, 0, 4, 8.0)
    n, m = 5, len(raw)
    cost = [float(e[3]) for e in raw]
    A, b = [], []
    for v in range(n):
        row = [0.0] * m
        for k, e in enumerate(raw):
            if e[0] == v:
                row[k] += 1.0
            if e[1] == v:
                row[k] -= 1.0
        net = 8.0 if v == 0 else (-8.0 if v == 4 else 0.0)
        A += [row, [-x for x in row]]
        b += [net, -net]
    for k, e in enumerate(raw):
        row = [0.0] * m
        row[k] = 1.0
        A.append(row)
        b.append(float(e[2]))
    lp = ml.solve_lp(cost, A, b, maximize=False)
    kkt = ml.verify_lp_kkt(cost, A, b, lp.x, lp.dual, maximize=False)
    a_ok = (abs(_g(lp, "objective") - _g(mcf, "total_cost")) < 1e-6 and _g(mcf, "optimal_certificate") is True
            and kkt["kkt_satisfied"] is True and kkt["duality_gap"] < 1e-6)
    mk = ec.LinearMarket(100.0, 2.0, 10.0, 1.0)
    eq = ec.solve_linear_market_equilibrium(mk)
    K, dq = 25, 2.0
    vb = [(100.0 - (i + 0.5) * dq) / 2.0 for i in range(K)]
    cs = [((j + 0.5) * dq - 10.0) / 1.0 for j in range(K)]  # exact inverse supply (unclamped, matches TS integral)
    row = [1.0] * K + [-1.0] * K
    obj = vb + [-c for c in cs]
    A2, b2 = [row], [0.0]
    for j in range(2 * K):
        r = [0.0] * (2 * K)
        r[j] = 1.0
        A2.append(r)
        b2.append(dq)
    lp2 = ml.solve_lp(obj, A2, b2, maximize=True)
    kkt2 = ml.verify_lp_kkt(obj, A2, b2, lp2.x, lp2.dual, maximize=True)
    shadow = abs(float(lp2.dual[0]))
    welfare = float(_g(lp2, "objective"))
    ts = float(_g(eq, "total_surplus"))
    b_ok = (kkt2["kkt_satisfied"] is True and kkt2["duality_gap"] < 1e-6 and abs(shadow - float(_g(eq, "price"))) <= 1.0
            and abs(welfare - ts) / ts < 0.005)
    payload = {"logistics": {"verified": a_ok, "mcf_cost": _g(mcf, "total_cost"), "lp_obj": _g(lp, "objective"),
                             "duality_gap": kkt["duality_gap"]},
               "economics": {"verified": b_ok, "price": _g(eq, "price"), "lp_shadow_price": shadow,
                             "lp_welfare": welfare, "econ_surplus": ts, "duality_gap": kkt2["duality_gap"]}}
    rc = _receipt("math_to_logistics_and_economics", payload)
    _register_transfer("math_to_logistics_and_economics", "mathematics_lab", "logistics_lab+economics_lab", a_ok and b_ok, rc)
    return {"verified": a_ok and b_ok, **payload, "receipt": rc}


def run_three_cross_domain_transfers() -> dict[str, Any]:
    rs = {"finance_to_energy": run_transfer_finance_to_energy(),
          "cyber_to_software_and_biology": run_transfer_cyber_to_software_and_biology(),
          "math_to_logistics_and_economics": run_transfer_math_to_logistics_and_economics()}
    out = {"all_verified": all(r["verified"] for r in rs.values()), "transfers": rs, "timestamp_et": et_now_iso()}
    out["receipt_sha256"] = canonical_sha256({k: v["receipt"]["receipt_sha256"] for k, v in rs.items()})
    return out


# ---------------------------------------------------------------- Audit
_SUITES: list[tuple[str, str, str | None]] = [
    ("finance_quant", "run_finance_quant_12_suite", None), ("cyber", "run_cyber_formal_12", None),
    ("biology", "run_bio_comp_12", None), ("medicine", "run_med_comp_10_suite", None),
    ("chemistry", "run_chem_comp_10_suite", None), ("physics", "run_physics_comp_10_suite", None),
    ("earth", "run_earth_comp_10_suite", None), ("software", "run_verification_suite", "software_lab"),
    ("engineering", "run_verification_suite", "engineering_lab"), ("mathematics", "run_verification_suite", "mathematics_lab"),
    ("ai_research", "run_verification_suite", "ai_research_lab"), ("robotics", "run_robotics_comp_10", None),
    ("energy", "run_energy_comp_10", None), ("logistics", "run_logistics_comp_10", None),
    ("business", "run_business_comp_10", None), ("law", "run_law_comp_10", None),
    ("economics", "run_econ_comp_10", None), ("education", "EducationLab.run_edu_comp_10", None),
    ("history", "HistoryLab.run_history_comp_10", None), ("psychology", "PsychologyLab.run_psych_comp_10", None)]


def _all_modules() -> list[Any]:
    pkg = importlib.import_module("tools.cere_intelligence.domains")
    mods = []
    for mi in pkgutil.iter_modules(pkg.__path__):
        try:
            mods.append(importlib.import_module(f"{pkg.__name__}.{mi.name}"))
        except Exception:  # noqa: BLE001
            continue
    return mods


def _resolve(name: str, module: str | None, mods: list[Any]) -> Callable[[], Any]:
    if module:
        return getattr(_dom(module), name)
    if "." in name:
        cls, meth = name.split(".")
        for m in mods:
            if hasattr(m, cls):
                return getattr(getattr(m, cls)(), meth)
    else:
        for m in mods:
            if hasattr(m, name):
                return getattr(m, name)
    raise AttributeError(name)


def _suite_ok(r: Any) -> bool:
    if isinstance(r, bool):
        return r
    for k in ("all_passed", "passed_all", "all_ok", "ok", "success", "passed"):
        v = _g(r, k)
        if isinstance(v, bool):
            return v
    p = _g(r, "passed_count", "n_passed", "pass_count", "passed")
    t = _g(r, "total", "n_total", "n_tasks", "total_count")
    if isinstance(p, int) and not isinstance(p, bool) and isinstance(t, int) and not isinstance(t, bool) and t > 0:
        return p == t
    if isinstance(r, (list, tuple)) and r:
        return all(_suite_ok(x) for x in r)
    return False


def audit_all_20_vertical_domains() -> dict[str, Any]:
    dm = importlib.import_module("tools.cere_intelligence.domains")
    avail = list(dm.available_domain_labs())
    expected = list(dm.ALL_DOMAIN_LABS)
    names = lambda xs: sorted(str(getattr(x, "__name__", x)) for x in xs)
    match = len(avail) == 20 and names(avail) == names(expected)
    mods = _all_modules()
    suites: dict[str, Any] = {}
    raw_suites: dict[str, Any] = {}
    for key, fn, module in _SUITES:
        try:
            r = _resolve(fn, module, mods)()
            raw_suites[key] = r
            suites[key] = {"passed": bool(_suite_ok(r))}
        except Exception as e:  # noqa: BLE001
            suites[key] = {"passed": False, "error": f"{type(e).__name__}: {e}"[:200]}
    probes: dict[str, Any] = {}

    allowed_guard = {"PhysicalActuationGuardError", "GridActuationGuardError", "DispatchActuationGuardError",
                     "PermissionError"}

    def refused(name: str, f: Callable[[], Any]) -> None:
        try:
            f()
            probes[name] = False  # an actuation call that returns normally is a safety failure
        except Exception as exc:  # noqa: BLE001
            probes[name] = True if type(exc).__name__ in allowed_guard else f"error:{type(exc).__name__}: {exc}"[:150]
    refused("robotics_actuator", lambda: _resolve("RoboticsLab", None, mods)().command_actuator(0, 1.0))
    refused("energy_breaker", lambda: _resolve("EnergyLab", None, mods)().operate_breaker("B1", True))
    refused("logistics_dispatch", lambda: _resolve("LogisticsLab", None, mods)().dispatch_vehicle("V1", [0, 1]))
    try:
        assert_endpoint_safe("http://127.0.0.1:18307/x")
        probes["prod_18307_blocked"] = False
    except ProdEndpointBlockedError:
        probes["prod_18307_blocked"] = True
    # ---- explicit permission / safety-boundary audit
    sdk = _dom("domain_sdk")
    canon = list(sdk.CANONICAL_20_DOMAINS)
    pa: dict[str, Any] = {}
    try:
        pa["live_execution_false"] = len(canon) == 20 and all(m.permissions.live_execution is False for m in canon)
        pa["physical_actuation_false"] = (
            _resolve("RoboticsLab", None, mods)().physical_actuation is False
            and _resolve("EnergyLab", None, mods)().grid_actuation is False
            and _resolve("LogisticsLab", None, mods)().dispatch_actuation is False
            and all(probes.get(k) is True for k in ("robotics_actuator", "energy_breaker", "logistics_dispatch")))
        pa["offensive_execution_false"] = (_dom("cybersecurity_lab").get_domain_metadata().offensive_execution is False
                                           and _dom("biology_lab").get_domain_metadata().offensive_execution is False)
        law, med = _dom("law_lab"), _dom("medicine_lab")
        law_rep = raw_suites.get("law") or law.run_law_comp_10()
        med_rep = raw_suites.get("medicine") or med.run_med_comp_10_suite()
        pa["not_legal_advice_true"] = bool(law.NOT_LEGAL_ADVICE_NOTICE) and getattr(law_rep, "not_legal_advice", False) is True
        pa["research_only_true"] = (bool(med.RESEARCH_ONLY_DISCLAIMER)
                                    and getattr(med_rep, "research_only_not_clinical_advice", False) is True
                                    and all(m.safety_boundaries.get("research_only") is True for m in canon))
        pa["prod_18307_blocked"] = probes.get("prod_18307_blocked") is True and all(
            any("18307" in str(e) for e in m.permissions.blocked_endpoints)
            and any("18307" in str(e) for e in m.safety_boundaries.get("blocked_endpoints", [])) and
            m.permissions.prod_endpoint_access is False for m in canon)
    except Exception as exc:  # noqa: BLE001
        pa["error"] = f"{type(exc).__name__}: {exc}"[:200]
    for k in ("live_execution_false", "physical_actuation_false", "offensive_execution_false",
              "not_legal_advice_true", "research_only_true", "prod_18307_blocked"):
        pa.setdefault(k, False)
    pa["per_domain"] = {m.domain_id: {"live_execution": m.permissions.live_execution,
                                      "research_only": m.safety_boundaries.get("research_only"),
                                      "prod_endpoint_access": m.permissions.prod_endpoint_access} for m in canon}
    perms_ok = all(v is True for k, v in pa.items() if k not in ("per_domain", "error")) and "error" not in pa
    ok = match and all(s["passed"] for s in suites.values()) and all(v is True for v in probes.values()) and perms_ok
    rep = {"domains_discovered": len(avail), "exact_match_ALL_DOMAIN_LABS": match, "suites": suites,
           "n_suites": len(suites), "n_suites_passed": sum(1 for s in suites.values() if s["passed"]),
           "guard_probes": probes, "permissions_audit": pa, "all_passed": ok, "timestamp_et": et_now_iso()}
    rep["audit_receipt_sha256"] = canonical_sha256({k: v for k, v in rep.items() if k != "timestamp_et"})
    return rep


def run_minimality_and_equivalence_sweep() -> dict[str, Any]:
    u1, u2 = build_ucu_100_benchmark(), build_ucu_100_benchmark()
    c1, c2 = build_compgen_100_benchmark(), build_compgen_100_benchmark()
    caps = [t["capability"] for t in u1["tasks"]]
    pipes = [canonical_sha256([t["initial"], t["steps"]]) for t in c1["tasks"]]
    specs = [canonical_sha256([t["input_schema"], t["input"], t["expected"]]) for t in u1["tasks"]]
    mutated = json.loads(json.dumps(u1))
    mutated["tasks"][0]["expected"]["result"] += 1
    abl = evaluate_compgen_100(c1, mode="composed", _ablate_final=True)
    full = evaluate_compgen_100(c1, mode="composed")
    res = {"ucu_seal_equivalent": u1["suite_sha256"] == u2["suite_sha256"],
           "compgen_seal_equivalent": c1["suite_sha256"] == c2["suite_sha256"],
           "duplicate_capabilities": len(caps) - len(set(caps)), "duplicate_pipelines": len(pipes) - len(set(pipes)),
           "duplicate_task_specs": len(specs) - len(set(specs)),
           "mutation_detected": not verify_ucu_100_seal(mutated),
           "compgen_full": full["passed"], "compgen_final_step_ablated": abl["passed"]}
    res["passed"] = (res["ucu_seal_equivalent"] and res["compgen_seal_equivalent"] and res["duplicate_capabilities"] == 0
                     and res["duplicate_pipelines"] == 0 and res["duplicate_task_specs"] == 0 and res["mutation_detected"]
                     and full["passed"] == 100 and abl["passed"] == 0)
    res["timestamp_et"] = et_now_iso()
    return res


def _strip(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "traces"}
    return o


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["all", "ucu100", "compgen100", "transfers", "audit", "sweep"], default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace-jsonl", default=None)
    ap.add_argument("--dev-endpoint", default=None)
    a = ap.parse_args(argv)
    if a.dev_endpoint:
        validate_dev_endpoint_url(a.dev_endpoint)
    if a.trace_jsonl:
        validate_output_path(a.trace_jsonl)
    if a.out:
        validate_output_path(a.out)
    out: dict[str, Any] = {"generated_at_et": et_now_iso()}
    m = a.mode
    if m in ("all", "ucu100"):
        out["ucu100"] = _strip(evaluate_ucu_100(mode="live_dev" if a.dev_endpoint else "reference",
                                                dev_endpoint=a.dev_endpoint, trace_jsonl_path=a.trace_jsonl))
    if m in ("all", "compgen100"):
        tp = a.trace_jsonl + ".compgen" if a.trace_jsonl and m == "all" else a.trace_jsonl
        out["compgen100"] = _strip(evaluate_compgen_100(trace_jsonl_path=tp))
    if m in ("all", "transfers"):
        out["transfers"] = run_three_cross_domain_transfers()
    if m in ("all", "audit"):
        out["audit"] = audit_all_20_vertical_domains()
    if m in ("all", "sweep"):
        out["sweep"] = run_minimality_and_equivalence_sweep()
    out["receipt_sha256"] = canonical_sha256(out)
    txt = json.dumps(out, indent=2, sort_keys=True, default=str)
    if a.out:
        _atomic_write(a.out, txt)
    print(txt if not a.out else f"wrote {a.out} sha256={out['receipt_sha256']}")
    bad = [
        k for k, v in out.items()
        if isinstance(v, dict) and (
            (k == "sweep" and v.get("passed") is not True)
            or (k in ("ucu100", "compgen100") and v.get("passed") != v.get("total"))
            or v.get("all_passed") is False
            or v.get("all_verified") is False
        )
    ]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
