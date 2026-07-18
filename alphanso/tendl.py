"""Read TENDL alpha-sublibrary ENDF-6: MF3/MT4 sigma, MF33/MT4 covariance"""

import re
from pathlib import Path

import numpy as np

_FLOAT = re.compile(r"^([+-]?\d*\.?\d+)([+-]\d+)$")


def _f(field):
    s = field.strip()
    if not s:
        return 0.0
    m = _FLOAT.match(s)
    if m:
        return float(m.group(1) + "e" + m.group(2))
    return float(s)  # raises on garbage; no silent 0.0


def _fields(line):
    """Six 11-char data columns of an ENDF record."""
    return [line[i * 11 : (i + 1) * 11] for i in range(6)]


def _cont(line):
    """[C1, C2, L1, L2, N1, N2]"""
    c = _fields(line)
    return [_f(c[0]), _f(c[1]), int(c[2]), int(c[3]), int(c[4]), int(c[5])]


def _section(path, mf, mt):
    """
    Parses MF and MT section of TENDL file in path

    Parameters
    ----------
    path: Path
        path of tendl file
    mf: int
        endf file type (mf=33 is covariance)
    mt: int
        reaction channel (mt=16 is n,2n)

    Return
    ------
    out: List
        list of lines in that section, each line is element of list
    """
    out = []
    for line in open(path):
        # line has to be 75 characters long
        if len(line.rstrip("\n")) < 75:
            continue
        # only append if 70 to 72th character is MF and after is MT
        if int(line[70:72]) == mf and int(line[72:75]) == mt:
            out.append(line)
    if not out:
        raise ValueError(f"no MF={mf} MT={mt} in {path}")
    return out


def _list_vals(sec, i, nt):
    """Read NT floats from LIST body starting at line i. Returns (vals, next_i)."""
    vals = []
    n_lines = (nt + 5) // 6
    for line in sec[i : i + n_lines]:
        for c in _fields(line):
            if c.strip():
                vals.append(_f(c))
    if len(vals) < nt:
        raise ValueError(f"LIST short: got {len(vals)}, want {nt}")
    return vals[:nt], i + n_lines


def read_mf3_mt4(path):
    """Pointwise (alpha,n) cross section. Returns (E_eV, sigma_barns)."""
    sec = _section(path, 3, 4)
    qm, qi, _, lr, nr, np_ = _cont(sec[1])
    if nr != 1:
        raise NotImplementedError(f"NR={nr}; only single interpolation range handled")
    ints = [int(c) for c in _fields(sec[2]) if c.strip()]
    nbt, itp = ints[0], ints[1]
    if itp != 2:
        raise NotImplementedError(f"INT={itp}; only lin-lin (2) handled")
    if nbt != np_:
        raise ValueError(f"NBT={nbt} != NP={np_}")
    vals, _ = _list_vals(sec, 3, 2 * np_)
    E = np.array(vals[0::2])
    xs = np.array(vals[1::2])
    # Repeated energies are legal ENDF: they encode a step discontinuity.
    if np.any(np.diff(E) < 0):
        raise ValueError("MF3 energies decrease")
    return E, xs


def read_mf33_mt4(path):
    """
    Self-block relative covariance. Returns (Gcov_eV[NE], C_rel[NE-1, NE-1]).

    Parameters
    ----------
    path: Path
        path of tendl file

    Return
    ------
        mt4
    """
    sec = _section(path, 33, 4)
    # nl is how many subsections
    _, _, _, mtl, _, nl = _cont(sec[0])
    if mtl != 0:
        raise NotImplementedError(f"MTL={mtl}: lumped-channel redirect not handled")
    i = 1
    _, _, mat1, mt1, nc, ni = _cont(sec[i])
    i += 1
    if (mat1, mt1) != (0, 4):
        raise ValueError(
            f"first subsection MAT1={mat1} MT1={mt1}, expected self-block (0,4)"
        )
    if nc != 0:
        raise NotImplementedError(f"NC={nc}: NC-type subsections not handled")

    C = None
    Gcov = None
    for _ in range(ni):
        _, _, ls, lb, nt, ne = _cont(sec[i])
        i += 1
        vals, i = _list_vals(sec, i, nt)
        if lb == 5:
            if ls != 1:
                raise NotImplementedError(f"LB=5 with LS={ls}; only symmetric handled")
            Gcov = np.array(vals[:ne])
            tri = vals[ne:]
            n = ne - 1
            if len(tri) != n * (n + 1) // 2:
                raise ValueError(
                    f"LB=5 triangle has {len(tri)}, want {n * (n + 1) // 2}"
                )
            C = np.zeros((n, n))
            k = 0
            for r in range(n):
                for c in range(r, n):
                    C[r, c] = C[c, r] = tri[k]
                    k += 1
        elif lb == 8:
            E8 = np.array(vals[0::2])
            F8 = np.array(vals[1::2])
            if C is None:
                raise ValueError("LB=8 encountered before LB=5")
            # atol in eV: LB=5 writes 1e-5 where LB=8 writes 0.0 for the low edge.
            if not np.allclose(E8, Gcov, rtol=0.0, atol=1.0):
                raise ValueError("LB=8 mesh differs from LB=5 mesh")
            C[np.diag_indices_from(C)] += F8[: C.shape[0]]
        else:
            raise NotImplementedError(f"NI subsection LB={lb} not handled")
    if C is None:
        raise ValueError("no LB=5 subsection found")
    return Gcov, C


if __name__ == "__main__":
    # test for O-18
    o18_path = Path("~/Documents/tendl_data/alpha_s30/a-O018.tendl").expanduser()
    sec = _section(o18_path, 33, 4)
    cont = _cont(sec[0])
    print(read_mf33_mt4(o18_path))
