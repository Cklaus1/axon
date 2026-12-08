#!/usr/bin/env python3
"""Native C/LLVM-LTO hot-loop accelerator for `fusen_router.py` via `axon-polyglot`.

Accelerates pure-compute routing & classification kernels:
  - `parse_fusen_mode(model_id)`           (mode header/model-ID parser)
  - `classify_escalation_domain(prompt)`   (43-pattern systems/web domain classifier)
  - `score_complexity(prompt, has_tools, msg_count)` (routing complexity scorer)

Compilation & caching:
  - Primary C/LLVM-LTO backend: `axon-polyglot compile -O 3` (with `clang -O3 -march=native`
    and `gcc -O3 -march=native` fallbacks).
  - Also builds a zero-copy CPython C-API binding (`METH_O` over `PyUnicode_1BYTE_DATA`)
    wrapping the exact same C kernel so ASCII requests incur zero UTF-8 copy or `ctypes`
    marshaling overhead; non-ASCII strings automatically delegate to the exact Python
    regex oracle for 100% `WrongAcc == 0` Unicode equivalence.
  - Artifacts are SHA-256 keyed and atomically cached in `/var/lib/axon-forge/cache/polyglot/`.
  - Opt-out via `FUSEN_DISABLE_POLYGLOT_ACCEL=1` (or automatic silent Python fallback if
    no compiler is available).
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

AXON_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_POLYGLOT_BIN = AXON_ROOT / "target" / "release" / "axon-polyglot"
DEFAULT_CACHE_DIR = Path("/var/lib/axon-forge/cache/polyglot")

# Exact return tables matching `fusen_router.py`
_MODE_TABLE: tuple[str, ...] = (
    "auto",          # 0
    "fast",          # 1
    "max",           # 2
    "local",         # 3
    "decision",      # 4
    "plan",          # 5
    "gemini-pro",    # 6
    "gemini-flash",  # 7
)

_DOMAIN_TABLE: tuple[str, ...] = (
    "general",                    # 0
    "systems_security_compiler",  # 1
    "web_app_dev",                # 2
)

# ---------------------------------------------------------------------------
# Pure-Python reference implementations (exact oracle & safe fallback)
# ---------------------------------------------------------------------------

_FUSEN_MODE_RE = re.compile(
    r"^(?:claude-)?fusen(?:-(fast|max|local|decision|plan))?$",
    re.IGNORECASE,
)
_GEMINI_MODEL_RE = re.compile(
    r"^(?:claude-)?gemini(?:-(?:2\.5-)?(pro|flash))?$",
    re.IGNORECASE,
)
_DOMAIN_SYSTEMS_RE = re.compile(
    r"\b(?:compiler|llvm|rustc|axon|kernel|cuda|blackwell|sm120|nvfp4|security|exploit|vulnerability"
    r"|pentest|harness|micode|rsi|editswap|weightlab|loopgate|fusen|reverse[\s-]+engineering"
    r"|syscall|ebpf|assembly|wasm|avx2|avx512|avx512f|simd|evex|zmm|microkernel|rdna|gfx1151"
    r"|kfd|aql|cwsr|ssrf|injection|lto|raft|consensus|deadlock|cryptography|modular)\b",
    re.IGNORECASE,
)
_DOMAIN_WEB_RE = re.compile(
    r"\b(?:react|next\.?js|css|html|tailwind|vue|svelte|frontend|landing\s+page|express|fastapi|django"
    r"|crud|rest\s+api|dashboard|ui\s+component|typescript\s+app|sql\s+query)\b",
    re.IGNORECASE,
)


def parse_fusen_mode_py(model_id: str | None) -> str:
    """Exact pure-Python reference implementation of `fusen_router.parse_fusen_mode`."""
    s = (model_id or "").strip()
    mg = _GEMINI_MODEL_RE.match(s)
    if mg:
        tier = (mg.group(1) or "pro").lower()
        return f"gemini-{tier}"
    m = _FUSEN_MODE_RE.match(s)
    if not m:
        return "auto"
    return (m.group(1) or "auto").lower()


def classify_escalation_domain_py(prompt: str | None) -> str:
    """Exact pure-Python reference implementation of `fusen_router.classify_escalation_domain`."""
    text = prompt or ""
    if _DOMAIN_SYSTEMS_RE.search(text):
        return "systems_security_compiler"
    if _DOMAIN_WEB_RE.search(text):
        return "web_app_dev"
    return "general"


def score_complexity_py(
    prompt: str | None,
    has_tools: bool = False,
    msg_count: int = 1,
) -> float:
    """Pure-Python complexity score in `[0.0, 1.0]` matching the native C kernel bit-for-bit."""
    text = prompt or ""
    raw = text.encode("utf-8")
    n = len(raw)
    lines = 1
    code_markers = 0
    digits = 0
    for i, b in enumerate(raw):
        if b == 10:  # '\n'
            lines += 1
        elif b in (96, 123, 125, 59):  # '`', '{', '}', ';'
            code_markers += 1
        elif 48 <= b <= 57:
            digits += 1
    dom = classify_escalation_domain_py(text)
    dom_code = 1 if dom == "systems_security_compiler" else (2 if dom == "web_app_dev" else 0)
    score = 0.0
    score += min(0.35, n / 4000.0)
    score += min(0.20, code_markers / 40.0)
    score += min(0.10, (lines - 1) / 80.0)
    score += min(0.05, digits / 60.0)
    if dom_code == 1:
        score += 0.20
    elif dom_code == 2:
        score += 0.08
    if has_tools:
        score += 0.08
    if msg_count > 1:
        score += min(0.07, (msg_count - 1) * 0.015)
    if score > 1.0:
        score = 1.0
    return score


# ---------------------------------------------------------------------------
# Native C Kernel Source (compiled via `axon-polyglot` & CPython C-API)
# ---------------------------------------------------------------------------

_KERNEL_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>

/* Bit 0: ASCII \w ([A-Za-z0-9_])
 * Bit 1: ASCII \s / Python str.strip() whitespace (9..13, 28..32)
 */
static inline uint8_t ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32) : c;
}

static inline int is_ascii_word(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static inline int is_ascii_space(uint8_t c) {
    return c == ' ' || (c >= 9 && c <= 13) || (c >= 28 && c <= 31);
}

static inline int eq_ci(const uint8_t *p, const char *lit, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (ascii_lower(p[i]) != (uint8_t)lit[i]) {
            return 0;
        }
    }
    return 1;
}

/* Returns mode index 0..7 matching _MODE_TABLE:
 *   0=auto, 1=fast, 2=max, 3=local, 4=decision, 5=plan, 6=gemini-pro, 7=gemini-flash
 */
int32_t fusen_parse_mode_c(const uint8_t *s, size_t len) {
    if (!s || len == 0) {
        return 0;
    }
    size_t start = 0;
    size_t end = len;
    while (start < end && is_ascii_space(s[start])) {
        start++;
    }
    while (end > start && is_ascii_space(s[end - 1])) {
        end--;
    }
    const uint8_t *p = s + start;
    size_t n = end - start;
    if (n < 5) {
        return 0;
    }
    if (n >= 7 && eq_ci(p, "claude-", 7)) {
        p += 7;
        n -= 7;
    }
    if (n >= 6 && eq_ci(p, "gemini", 6)) {
        p += 6;
        n -= 6;
        if (n == 0) {
            return 6; /* gemini-pro */
        }
        if (p[0] != '-') {
            return 0;
        }
        p += 1;
        n -= 1;
        if (n >= 4 && p[0] == '2' && p[1] == '.' && p[2] == '5' && p[3] == '-') {
            p += 4;
            n -= 4;
        }
        if (n == 3 && eq_ci(p, "pro", 3)) {
            return 6;
        }
        if (n == 5 && eq_ci(p, "flash", 5)) {
            return 7;
        }
        return 0;
    }
    if (n >= 5 && eq_ci(p, "fusen", 5)) {
        p += 5;
        n -= 5;
        if (n == 0) {
            return 0;
        }
        if (p[0] != '-') {
            return 0;
        }
        p += 1;
        n -= 1;
        if (n == 4 && eq_ci(p, "fast", 4)) return 1;
        if (n == 3 && eq_ci(p, "max", 3)) return 2;
        if (n == 5 && eq_ci(p, "local", 5)) return 3;
        if (n == 8 && eq_ci(p, "decision", 8)) return 4;
        if (n == 4 && eq_ci(p, "plan", 4)) return 5;
        return 0;
    }
    return 0;
}

static inline int match_next_word_after_ws(
    const uint8_t *s, size_t len, size_t pos, int allow_hyphen,
    const char *word, size_t word_len
) {
    size_t p = pos;
    while (p < len && (is_ascii_space(s[p]) || (allow_hyphen && s[p] == '-'))) {
        p++;
    }
    if (p == pos || p + word_len > len) {
        return 0;
    }
    if (!eq_ci(s + p, word, word_len)) {
        return 0;
    }
    size_t end = p + word_len;
    return (end == len || !is_ascii_word(s[end]));
}

/* Single-pass O(N) ASCII word-boundary domain classifier.
 * Returns:
 *   0 = general
 *   1 = systems_security_compiler (wins ties, short-circuits immediately)
 *   2 = web_app_dev
 */
int32_t fusen_classify_domain_c(const uint8_t *s, size_t len) {
    if (!s || len < 2) {
        return 0;
    }
    int found_web = 0;
    size_t i = 0;

    while (i < len) {
        if (!is_ascii_word(s[i])) {
            i++;
            continue;
        }
        size_t wend = i + 1;
        while (wend < len && is_ascii_word(s[wend])) {
            wend++;
        }
        const uint8_t *w = s + i;
        size_t wlen = wend - i;
        uint8_t c0 = ascii_lower(w[0]);

        switch (c0) {
        case 'a':
            if (wlen == 4 && eq_ci(w, "axon", 4)) return 1;
            if (wlen == 8 && eq_ci(w, "assembly", 8)) return 1;
            if (wlen == 4 && eq_ci(w, "avx2", 4)) return 1;
            if (wlen == 6 && eq_ci(w, "avx512", 6)) return 1;
            if (wlen == 7 && eq_ci(w, "avx512f", 7)) return 1;
            if (wlen == 3 && eq_ci(w, "aql", 3)) return 1;
            break;
        case 'b':
            if (wlen == 9 && eq_ci(w, "blackwell", 9)) return 1;
            break;
        case 'c':
            if (wlen == 8 && eq_ci(w, "compiler", 8)) return 1;
            if (wlen == 4 && eq_ci(w, "cuda", 4)) return 1;
            if (wlen == 4 && eq_ci(w, "cwsr", 4)) return 1;
            if (wlen == 9 && eq_ci(w, "consensus", 9)) return 1;
            if (wlen == 12 && eq_ci(w, "cryptography", 12)) return 1;
            if (!found_web) {
                if (wlen == 3 && eq_ci(w, "css", 3)) found_web = 1;
                else if (wlen == 4 && eq_ci(w, "crud", 4)) found_web = 1;
            }
            break;
        case 'd':
            if (wlen == 8 && eq_ci(w, "deadlock", 8)) return 1;
            if (!found_web) {
                if (wlen == 6 && eq_ci(w, "django", 6)) found_web = 1;
                else if (wlen == 9 && eq_ci(w, "dashboard", 9)) found_web = 1;
            }
            break;
        case 'e':
            if (wlen == 7 && eq_ci(w, "exploit", 7)) return 1;
            if (wlen == 8 && eq_ci(w, "editswap", 8)) return 1;
            if (wlen == 4 && eq_ci(w, "ebpf", 4)) return 1;
            if (wlen == 4 && eq_ci(w, "evex", 4)) return 1;
            if (!found_web && wlen == 7 && eq_ci(w, "express", 7)) found_web = 1;
            break;
        case 'f':
            if (wlen == 5 && eq_ci(w, "fusen", 5)) return 1;
            if (!found_web) {
                if (wlen == 8 && eq_ci(w, "frontend", 8)) found_web = 1;
                else if (wlen == 7 && eq_ci(w, "fastapi", 7)) found_web = 1;
            }
            break;
        case 'g':
            if (wlen == 7 && eq_ci(w, "gfx1151", 7)) return 1;
            break;
        case 'h':
            if (wlen == 7 && eq_ci(w, "harness", 7)) return 1;
            if (!found_web && wlen == 4 && eq_ci(w, "html", 4)) found_web = 1;
            break;
        case 'i':
            if (wlen == 9 && eq_ci(w, "injection", 9)) return 1;
            break;
        case 'k':
            if (wlen == 6 && eq_ci(w, "kernel", 6)) return 1;
            if (wlen == 3 && eq_ci(w, "kfd", 3)) return 1;
            break;
        case 'l':
            if (wlen == 4 && eq_ci(w, "llvm", 4)) return 1;
            if (wlen == 8 && eq_ci(w, "loopgate", 8)) return 1;
            if (wlen == 3 && eq_ci(w, "lto", 3)) return 1;
            if (!found_web && wlen == 7 && eq_ci(w, "landing", 7)) {
                if (match_next_word_after_ws(s, len, wend, 0, "page", 4)) {
                    found_web = 1;
                }
            }
            break;
        case 'm':
            if (wlen == 6 && eq_ci(w, "micode", 6)) return 1;
            if (wlen == 11 && eq_ci(w, "microkernel", 11)) return 1;
            if (wlen == 7 && eq_ci(w, "modular", 7)) return 1;
            break;
        case 'n':
            if (wlen == 5 && eq_ci(w, "nvfp4", 5)) return 1;
            if (!found_web) {
                if (wlen == 6 && eq_ci(w, "nextjs", 6)) {
                    found_web = 1;
                } else if (wlen == 4 && eq_ci(w, "next", 4)) {
                    if (wend + 3 <= len && s[wend] == '.' &&
                        ascii_lower(s[wend + 1]) == 'j' &&
                        ascii_lower(s[wend + 2]) == 's' &&
                        (wend + 3 == len || !is_ascii_word(s[wend + 3]))) {
                        found_web = 1;
                    }
                }
            }
            break;
        case 'p':
            if (wlen == 7 && eq_ci(w, "pentest", 7)) return 1;
            break;
        case 'r':
            if (wlen == 5 && eq_ci(w, "rustc", 5)) return 1;
            if (wlen == 3 && eq_ci(w, "rsi", 3)) return 1;
            if (wlen == 4 && eq_ci(w, "rdna", 4)) return 1;
            if (wlen == 4 && eq_ci(w, "raft", 4)) return 1;
            if (wlen == 7 && eq_ci(w, "reverse", 7)) {
                if (match_next_word_after_ws(s, len, wend, 1, "engineering", 11)) {
                    return 1;
                }
            }
            if (!found_web) {
                if (wlen == 5 && eq_ci(w, "react", 5)) found_web = 1;
                else if (wlen == 4 && eq_ci(w, "rest", 4)) {
                    if (match_next_word_after_ws(s, len, wend, 0, "api", 3)) {
                        found_web = 1;
                    }
                }
            }
            break;
        case 's':
            if (wlen == 5 && eq_ci(w, "sm120", 5)) return 1;
            if (wlen == 8 && eq_ci(w, "security", 8)) return 1;
            if (wlen == 7 && eq_ci(w, "syscall", 7)) return 1;
            if (wlen == 4 && eq_ci(w, "simd", 4)) return 1;
            if (wlen == 4 && eq_ci(w, "ssrf", 4)) return 1;
            if (!found_web) {
                if (wlen == 6 && eq_ci(w, "svelte", 6)) found_web = 1;
                else if (wlen == 3 && eq_ci(w, "sql", 3)) {
                    if (match_next_word_after_ws(s, len, wend, 0, "query", 5)) {
                        found_web = 1;
                    }
                }
            }
            break;
        case 't':
            if (!found_web) {
                if (wlen == 8 && eq_ci(w, "tailwind", 8)) found_web = 1;
                else if (wlen == 10 && eq_ci(w, "typescript", 10)) {
                    if (match_next_word_after_ws(s, len, wend, 0, "app", 3)) {
                        found_web = 1;
                    }
                }
            }
            break;
        case 'u':
            if (!found_web && wlen == 2 && eq_ci(w, "ui", 2)) {
                if (match_next_word_after_ws(s, len, wend, 0, "component", 9)) {
                    found_web = 1;
                }
            }
            break;
        case 'v':
            if (wlen == 13 && eq_ci(w, "vulnerability", 13)) return 1;
            if (!found_web && wlen == 3 && eq_ci(w, "vue", 3)) found_web = 1;
            break;
        case 'w':
            if (wlen == 9 && eq_ci(w, "weightlab", 9)) return 1;
            if (wlen == 4 && eq_ci(w, "wasm", 4)) return 1;
            break;
        case 'z':
            if (wlen == 3 && eq_ci(w, "zmm", 3)) return 1;
            break;
        default:
            break;
        }

        i = wend;
    }

    return found_web ? 2 : 0;
}

double fusen_score_complexity_c(
    const uint8_t *s, size_t len, int32_t has_tools, int32_t msg_count
) {
    size_t lines = 1;
    size_t code_markers = 0;
    size_t digits = 0;
    if (s) {
        for (size_t i = 0; i < len; ++i) {
            uint8_t b = s[i];
            if (b == 10) {
                lines++;
            } else if (b == 96 || b == 123 || b == 125 || b == 59) {
                code_markers++;
            } else if (b >= 48 && b <= 57) {
                digits++;
            }
        }
    }
    int32_t dom_code = fusen_classify_domain_c(s, len);
    double score = 0.0;
    double c_len = (double)len / 4000.0;
    score += (c_len < 0.35) ? c_len : 0.35;
    double c_code = (double)code_markers / 40.0;
    score += (c_code < 0.20) ? c_code : 0.20;
    double c_lines = (double)(lines - 1) / 80.0;
    score += (c_lines < 0.10) ? c_lines : 0.10;
    double c_dig = (double)digits / 60.0;
    score += (c_dig < 0.05) ? c_dig : 0.05;
    if (dom_code == 1) {
        score += 0.20;
    } else if (dom_code == 2) {
        score += 0.08;
    }
    if (has_tools) {
        score += 0.08;
    }
    if (msg_count > 1) {
        double c_msg = (double)(msg_count - 1) * 0.015;
        score += (c_msg < 0.07) ? c_msg : 0.07;
    }
    if (score > 1.0) {
        score = 1.0;
    }
    return score;
}
"""

_PYEXT_WRAPPER_C_TEMPLATE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>

__KERNEL_C_SOURCE__

static PyObject *g_modes[8] = {NULL};
static PyObject *g_domains[3] = {NULL};
static PyObject *g_py_parse_fallback = NULL;
static PyObject *g_py_classify_fallback = NULL;
static PyObject *g_py_score_fallback = NULL;

static PyObject *py_set_fallbacks(PyObject *self, PyObject *args) {
    PyObject *f_parse = NULL;
    PyObject *f_classify = NULL;
    PyObject *f_score = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &f_parse, &f_classify, &f_score)) {
        return NULL;
    }
    Py_XINCREF(f_parse);
    Py_XDECREF(g_py_parse_fallback);
    g_py_parse_fallback = f_parse;

    Py_XINCREF(f_classify);
    Py_XDECREF(g_py_classify_fallback);
    g_py_classify_fallback = f_classify;

    Py_XINCREF(f_score);
    Py_XDECREF(g_py_score_fallback);
    g_py_score_fallback = f_score;

    Py_RETURN_NONE;
}

static PyObject *py_parse_fusen_mode(PyObject *self, PyObject *arg) {
    if (arg == Py_None) {
        return Py_NewRef(g_modes[0]);
    }
    if (PyUnicode_Check(arg)) {
        if (PyUnicode_IS_ASCII(arg)) {
            const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(arg);
            Py_ssize_t len = PyUnicode_GET_LENGTH(arg);
            int32_t code = fusen_parse_mode_c(data, (size_t)len);
            return Py_NewRef(g_modes[code]);
        }
    }
    if (g_py_parse_fallback) {
        return PyObject_CallOneArg(g_py_parse_fallback, arg);
    }
    return Py_NewRef(g_modes[0]);
}

static PyObject *py_classify_escalation_domain(PyObject *self, PyObject *arg) {
    if (arg == Py_None) {
        return Py_NewRef(g_domains[0]);
    }
    if (PyUnicode_Check(arg)) {
        if (PyUnicode_IS_ASCII(arg)) {
            const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(arg);
            Py_ssize_t len = PyUnicode_GET_LENGTH(arg);
            int32_t code = fusen_classify_domain_c(data, (size_t)len);
            return Py_NewRef(g_domains[code]);
        }
    }
    if (g_py_classify_fallback) {
        return PyObject_CallOneArg(g_py_classify_fallback, arg);
    }
    return Py_NewRef(g_domains[0]);
}

static PyObject *py_score_complexity(PyObject *self, PyObject *args) {
    PyObject *prompt = Py_None;
    int has_tools = 0;
    int msg_count = 1;
    if (!PyArg_ParseTuple(args, "O|pi", &prompt, &has_tools, &msg_count)) {
        return NULL;
    }
    if (prompt == Py_None) {
        double v = fusen_score_complexity_c(NULL, 0, has_tools ? 1 : 0, msg_count);
        return PyFloat_FromDouble(v);
    }
    if (PyUnicode_Check(prompt) && PyUnicode_IS_ASCII(prompt)) {
        const uint8_t *data = (const uint8_t *)PyUnicode_1BYTE_DATA(prompt);
        Py_ssize_t len = PyUnicode_GET_LENGTH(prompt);
        double v = fusen_score_complexity_c(data, (size_t)len, has_tools ? 1 : 0, msg_count);
        return PyFloat_FromDouble(v);
    }
    if (g_py_score_fallback) {
        return PyObject_CallFunction(g_py_score_fallback, "OOi", prompt, has_tools ? Py_True : Py_False, msg_count);
    }
    return PyFloat_FromDouble(0.0);
}

static PyMethodDef FusenAccelMethods[] = {
    {"set_fallbacks", py_set_fallbacks, METH_VARARGS, "Register exact Python fallbacks for non-ASCII inputs."},
    {"parse_fusen_mode", py_parse_fusen_mode, METH_O, "Fast native parse_fusen_mode."},
    {"classify_escalation_domain", py_classify_escalation_domain, METH_O, "Fast native classify_escalation_domain."},
    {"score_complexity", py_score_complexity, METH_VARARGS, "Fast native complexity scorer."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef fusen_accel_module = {
    PyModuleDef_HEAD_INIT,
    "__MOD_NAME__",
    "Axon Polyglot / LLVM-LTO native accelerator for fusen_router",
    -1,
    FusenAccelMethods
};

PyMODINIT_FUNC PyInit___MOD_NAME__(void) {
    static const char *mode_names[8] = {
        "auto", "fast", "max", "local", "decision", "plan", "gemini-pro", "gemini-flash"
    };
    static const char *domain_names[3] = {
        "general", "systems_security_compiler", "web_app_dev"
    };
    for (int i = 0; i < 8; ++i) {
        g_modes[i] = PyUnicode_InternFromString(mode_names[i]);
        if (!g_modes[i]) return NULL;
    }
    for (int i = 0; i < 3; ++i) {
        g_domains[i] = PyUnicode_InternFromString(domain_names[i]);
        if (!g_domains[i]) return NULL;
    }
    return PyModule_Create(&fusen_accel_module);
}
"""


# ---------------------------------------------------------------------------
# Compiler & SHA-256 Cache Manager
# ---------------------------------------------------------------------------

_INIT_LOCK = threading.Lock()


def _resolve_cache_dir(cache_dir: Path | str | None = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
    else:
        env_dir = os.environ.get("FUSEN_POLYGLOT_CACHE_DIR", "").strip()
        p = Path(env_dir) if env_dir else DEFAULT_CACHE_DIR
    try:
        p.mkdir(parents=True, exist_ok=True)
        probe = p / f".probe_{os.getpid()}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
        return p
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "axon_polyglot_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _find_polyglot_bin() -> str | None:
    env_bin = os.environ.get("AXON_POLYGLOT_BIN", "").strip()
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    if DEFAULT_POLYGLOT_BIN.is_file() and os.access(DEFAULT_POLYGLOT_BIN, os.X_OK):
        return str(DEFAULT_POLYGLOT_BIN)
    return shutil.which("axon-polyglot")


def _find_c_compiler() -> str | None:
    for cand in ("clang-21", "clang", "gcc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _kernel_sha256(extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(_KERNEL_C_SOURCE.encode("utf-8"))
    if extra:
        h.update(b"\n--EXTRA--\n")
        h.update(extra.encode("utf-8"))
    return h.hexdigest()


class FusenPolyglotAccel:
    """Manages SHA-256-cached native `.so` compilation and safe fallback dispatch."""

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        disable: bool | None = None,
        force_ctypes_only: bool = False,
    ) -> None:
        if disable is None:
            disable = os.environ.get("FUSEN_DISABLE_POLYGLOT_ACCEL", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        self.disabled = bool(disable)
        self.cache_dir = _resolve_cache_dir(cache_dir)
        self.kernel_sha = _kernel_sha256()
        self.polyglot_so_path: Path | None = None
        self.pyext_so_path: Path | None = None
        self.polyglot_cache_hit: bool = False
        self.pyext_cache_hit: bool = False
        self.compiler_used: str = "python_fallback"
        self.backend: str = "python_fallback"
        self.last_error: str | None = None

        self._cdll: ctypes.CDLL | None = None
        self._pyext: Any = None
        self._fn_parse_c: Any = None
        self._fn_classify_c: Any = None
        self._fn_score_c: Any = None

        # Public hot-path callables (bound directly to fastest verified backend)
        self.parse_fusen_mode: Callable[[str | None], str] = parse_fusen_mode_py
        self.classify_escalation_domain: Callable[[str | None], str] = classify_escalation_domain_py
        self.score_complexity: Callable[..., float] = score_complexity_py

        if not self.disabled:
            self._load_or_compile(force_ctypes_only=force_ctypes_only)

    def _compile_polyglot_cdll(self) -> tuple[Path | None, bool, str]:
        """Compile pure-C kernel `.so` via `axon-polyglot` (primary) or clang/gcc."""
        poly_bin = _find_polyglot_bin()
        cc_bin = _find_c_compiler()
        compiler_tag = "axon-polyglot" if poly_bin else (Path(cc_bin).name if cc_bin else "none")
        sha16 = _kernel_sha256(f"cdll:{compiler_tag}")[:16]
        so_path = self.cache_dir / f"fusen_polyglot_kernel_{sha16}.so"

        if so_path.is_file() and so_path.stat().st_size > 0:
            return so_path, True, compiler_tag

        with tempfile.TemporaryDirectory(prefix="fusen_polyglot_") as td:
            c_path = Path(td) / "fusen_kernel.c"
            c_path.write_text(_KERNEL_C_SOURCE, encoding="utf-8")
            tmp_so = self.cache_dir / f".fusen_polyglot_kernel_{sha16}.{os.getpid()}.tmp.so"
            try:
                if poly_bin:
                    work_dir = Path(td) / "work"
                    work_dir.mkdir(exist_ok=True)
                    res = subprocess.run(
                        [
                            poly_bin,
                            "compile",
                            str(c_path),
                            "-O",
                            "3",
                            "--work-dir",
                            str(work_dir),
                            "-o",
                            str(tmp_so),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if res.returncode == 0 and tmp_so.is_file():
                        os.replace(tmp_so, so_path)
                        return so_path, False, "axon-polyglot"
                    self.last_error = f"axon-polyglot failed ({res.returncode}): {res.stderr.strip()[:200]}"
                if cc_bin:
                    res = subprocess.run(
                        [
                            cc_bin,
                            "-O3",
                            "-march=native",
                            "-shared",
                            "-fPIC",
                            str(c_path),
                            "-o",
                            str(tmp_so),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if res.returncode == 0 and tmp_so.is_file():
                        os.replace(tmp_so, so_path)
                        return so_path, False, Path(cc_bin).name
                    self.last_error = f"{cc_bin} failed ({res.returncode}): {res.stderr.strip()[:200]}"
            except Exception as exc:
                self.last_error = f"cdll compile error: {exc}"
            finally:
                tmp_so.unlink(missing_ok=True)
        return None, False, "none"

    def _compile_pyext(self) -> tuple[Path | None, str | None, bool]:
        """Compile zero-copy CPython C-API extension wrapping the exact same C kernel."""
        cc_bin = _find_c_compiler()
        inc_dir = sysconfig.get_path("include")
        if not cc_bin or not inc_dir or not (Path(inc_dir) / "Python.h").is_file():
            return None, None, False

        py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        sha16 = _kernel_sha256(f"pyext:{py_tag}:{Path(cc_bin).name}:{_PYEXT_WRAPPER_C_TEMPLATE}")[:16]
        mod_name = f"_fusen_polyglot_ext_{py_tag}_{sha16}"
        so_path = self.cache_dir / f"{mod_name}.so"

        if so_path.is_file() and so_path.stat().st_size > 0:
            return so_path, mod_name, True

        src = (
            _PYEXT_WRAPPER_C_TEMPLATE
            .replace("__KERNEL_C_SOURCE__", _KERNEL_C_SOURCE)
            .replace("__MOD_NAME__", mod_name)
        )
        with tempfile.TemporaryDirectory(prefix="fusen_pyext_") as td:
            c_path = Path(td) / f"{mod_name}.c"
            c_path.write_text(src, encoding="utf-8")
            tmp_so = self.cache_dir / f".{mod_name}.{os.getpid()}.tmp.so"
            try:
                res = subprocess.run(
                    [
                        cc_bin,
                        "-O3",
                        "-march=native",
                        "-shared",
                        "-fPIC",
                        f"-I{inc_dir}",
                        str(c_path),
                        "-o",
                        str(tmp_so),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode == 0 and tmp_so.is_file():
                    os.replace(tmp_so, so_path)
                    return so_path, mod_name, False
            except Exception as exc:
                self.last_error = f"pyext compile error: {exc}"
            finally:
                tmp_so.unlink(missing_ok=True)
        return None, None, False

    def _load_or_compile(self, force_ctypes_only: bool = False) -> None:
        # 1. Always compile/load the `axon-polyglot` pure-C ABI `.so` for ctypes / LTO inspection
        cdll_path, cdll_hit, comp = self._compile_polyglot_cdll()
        if cdll_path is not None:
            try:
                lib = ctypes.CDLL(str(cdll_path))
                fn_parse = lib.fusen_parse_mode_c
                fn_parse.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
                fn_parse.restype = ctypes.c_int32

                fn_classify = lib.fusen_classify_domain_c
                fn_classify.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
                fn_classify.restype = ctypes.c_int32

                fn_score = lib.fusen_score_complexity_c
                fn_score.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32]
                fn_score.restype = ctypes.c_double

                self._cdll = lib
                self._fn_parse_c = fn_parse
                self._fn_classify_c = fn_classify
                self._fn_score_c = fn_score
                self.polyglot_so_path = cdll_path
                self.polyglot_cache_hit = cdll_hit
                self.compiler_used = comp
                self.backend = f"ctypes:{comp}"
                self.parse_fusen_mode = self.parse_fusen_mode_ctypes
                self.classify_escalation_domain = self.classify_escalation_domain_ctypes
                self.score_complexity = self.score_complexity_ctypes
            except Exception as exc:
                self.last_error = f"ctypes load failed: {exc}"

        # 2. Load zero-copy CPython C-API binding over the identical kernel if available
        if not force_ctypes_only:
            pyext_path, mod_name, pyext_hit = self._compile_pyext()
            if pyext_path is not None and mod_name is not None:
                try:
                    spec = importlib.util.spec_from_file_location(mod_name, str(pyext_path))
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        mod.set_fallbacks(
                            parse_fusen_mode_py,
                            classify_escalation_domain_py,
                            score_complexity_py,
                        )
                        self._pyext = mod
                        self.pyext_so_path = pyext_path
                        self.pyext_cache_hit = pyext_hit
                        self.backend = f"pyext+{self.compiler_used}"
                        self.parse_fusen_mode = mod.parse_fusen_mode
                        self.classify_escalation_domain = mod.classify_escalation_domain
                        self.score_complexity = mod.score_complexity
                except Exception as exc:
                    self.last_error = f"pyext load failed: {exc}"

    def parse_fusen_mode_ctypes(self, model_id: str | None) -> str:
        if not model_id:
            return "auto"
        if self._fn_parse_c is None or not isinstance(model_id, str) or not model_id.isascii():
            return parse_fusen_mode_py(model_id)
        raw = model_id.encode("ascii")
        code = self._fn_parse_c(raw, len(raw))
        return _MODE_TABLE[code]

    def classify_escalation_domain_ctypes(self, prompt: str | None) -> str:
        if not prompt:
            return "general"
        if self._fn_classify_c is None or not isinstance(prompt, str) or not prompt.isascii():
            return classify_escalation_domain_py(prompt)
        raw = prompt.encode("ascii")
        code = self._fn_classify_c(raw, len(raw))
        return _DOMAIN_TABLE[code]

    def score_complexity_ctypes(
        self,
        prompt: str | None,
        has_tools: bool = False,
        msg_count: int = 1,
    ) -> float:
        if self._fn_score_c is None:
            return score_complexity_py(prompt, has_tools, msg_count)
        if not prompt:
            return float(self._fn_score_c(b"", 0, 1 if has_tools else 0, int(msg_count)))
        if not isinstance(prompt, str) or not prompt.isascii():
            return score_complexity_py(prompt, has_tools, msg_count)
        raw = prompt.encode("ascii")
        return float(self._fn_score_c(raw, len(raw), 1 if has_tools else 0, int(msg_count)))

    def is_accelerated(self) -> bool:
        return self.backend != "python_fallback"

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": not self.disabled,
            "accelerated": self.is_accelerated(),
            "backend": self.backend,
            "compiler_used": self.compiler_used,
            "kernel_sha256": self.kernel_sha[:16],
            "cache_dir": str(self.cache_dir),
            "polyglot_so_path": str(self.polyglot_so_path) if self.polyglot_so_path else None,
            "polyglot_cache_hit": self.polyglot_cache_hit,
            "pyext_so_path": str(self.pyext_so_path) if self.pyext_so_path else None,
            "pyext_cache_hit": self.pyext_cache_hit,
            "last_error": self.last_error,
        }


_DEFAULT_ACCEL: FusenPolyglotAccel | None = None


def get_default_accel() -> FusenPolyglotAccel:
    global _DEFAULT_ACCEL
    if _DEFAULT_ACCEL is None:
        with _INIT_LOCK:
            if _DEFAULT_ACCEL is None:
                _DEFAULT_ACCEL = FusenPolyglotAccel()
    return _DEFAULT_ACCEL


def reset_default_accel() -> None:
    global _DEFAULT_ACCEL
    with _INIT_LOCK:
        _DEFAULT_ACCEL = None


# Module-level convenience bindings
_default = get_default_accel()
parse_fusen_mode = _default.parse_fusen_mode
classify_escalation_domain = _default.classify_escalation_domain
score_complexity = _default.score_complexity
