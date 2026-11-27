#!/usr/bin/env python3
"""SAUIR v11c code patch (additive). src/q2_suite.py, GF-CF: numpy's default SVD routine (LAPACK gesdd) failed to
converge on two of the 90 v11 data sets ("SVD did not converge"). When, and only when, that happens, the same
thin SVD is computed with the slower LAPACK gesvd routine (scipy.linalg.svd, lapack_driver="gesvd"); a note is
written to stderr. Every run in which gesdd converges is unchanged. Backup: src/q2_suite.py.bak_v11c (written once)."""
import shutil, sys
from pathlib import Path
p = Path("src/q2_suite.py"); bak = Path("src/q2_suite.py.bak_v11c")
if not bak.exists():
    shutil.copy2(p, bak)
s = p.read_text(encoding="utf-8")
if "gesvd" in s:
    print("q2_suite.py already patched for v11c"); sys.exit(0)
a = "    _, _, Vt = _np.linalg.svd(Xn, full_matrices=False)   # 稠密 SVD, 结果确定\n"
if s.count(a) != 1:
    sys.exit("q2_suite.py: GF-CF anchor not found exactly once; nothing changed")
b = '''    try:
        _, _, Vt = _np.linalg.svd(Xn, full_matrices=False)   # 稠密 SVD, 结果确定
    except _np.linalg.LinAlgError:
        # v11c: gesdd did not converge; the same thin SVD with the gesvd routine.
        import sys as _sys
        import scipy.linalg as _sl
        print("GF-CF: numpy SVD (gesdd) did not converge; using scipy gesvd", file=_sys.stderr, flush=True)
        _, _, Vt = _sl.svd(Xn, full_matrices=False, lapack_driver="gesvd")
'''
p.write_text(s.replace(a, b), encoding="utf-8")
print("patched q2_suite.py (GF-CF SVD fallback)")
