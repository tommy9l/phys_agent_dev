"""Analysis tools exposed to the LLM agent.

Each function wraps one step of the local pipeline (EvtGen generation,
fast sim + ntuple production, ntuple queries and plots). The @beta_tool
decorator turns the signature + docstring into a tool schema automatically.

All paths are confined to the repository (dec files under generation/dec/,
ntuples and outputs under data/ and plots/, read-only systematics tables
under systematics/, reference-paper PDFs and their Markdown conversions
under data/papers/), so the agent cannot touch anything else.
"""
from __future__ import annotations

import os
import re
import subprocess
import zlib
from pathlib import Path

import numpy as np

from anthropic import beta_tool

REPO = Path(__file__).resolve().parents[1]
DEC_DIR = REPO / "generation" / "dec"
DATA_DIR = REPO / "data"
PLOT_DIR = REPO / "plots"
NOTES_DIR = REPO / "notes"
SYST_DIR = REPO / "systematics"
PAPER_DIR = DATA_DIR / "papers"
GENERATE_BIN = REPO / "generation" / "bin" / "generate"
MAX_EVENTS = 2_000_000

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_PATH_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _safe_name(name: str, suffix: str) -> str:
    """Allow only plain file names (no directories) with the right suffix."""
    if not _NAME_RE.match(name) or "/" in name or not name.endswith(suffix):
        raise ValueError(f"invalid file name {name!r} (expected *{suffix})")
    return name


def _data_path(root_file: str) -> Path:
    """Resolve an ntuple name to a file under data/ (subdirectories such
    as data/kekcc/x.root are allowed; escaping data/ is not)."""
    if (not _PATH_RE.match(root_file) or ".." in root_file or "//" in root_file
            or root_file.startswith("/") or not root_file.endswith(".root")):
        raise ValueError(f"invalid ntuple path {root_file!r}")
    # normalize without following symlinks (data/kekcc may be a link)
    path = Path(os.path.normpath(DATA_DIR / root_file))
    if DATA_DIR not in path.parents:
        raise ValueError(f"{root_file!r} is outside data/")
    return path


_TREE_CACHE: dict = {}   # insertion-ordered: the oldest entries are closed first
_TREE_NAME: dict = {}
_TREE_CACHE_MAX = 64     # open files kept; official MC comes in thousands of files


def _tree(root_file: str):
    """The analysis TTree of a file: 'events' (this framework's producers),
    else 'ntuple' (basf2), else the only / first TTree in the file.

    Files are opened without uproot's per-file array cache (100 MB each by
    default, which exhausts memory over hundreds of files) and at most
    _TREE_CACHE_MAX stay open."""
    import uproot
    path = _data_path(root_file)
    key = str(path)
    if key in _TREE_CACHE:
        _TREE_CACHE[key] = _TREE_CACHE.pop(key)          # mark as recently used
        return _TREE_CACHE[key]
    f = uproot.open(str(path), array_cache=None)
    trees = [k.split(";")[0] for k, cls in f.classnames().items()
             if cls in ("TTree", "ROOT::RNTuple")]
    name = next((n for n in ("events", "ntuple") if n in trees),
                trees[0] if trees else None)
    if name is None:
        raise ValueError(f"{root_file}: no TTree found")
    while len(_TREE_CACHE) >= _TREE_CACHE_MAX:
        _TREE_CACHE.pop(next(iter(_TREE_CACHE)))   # freed when no longer referenced
    _TREE_CACHE[key] = f[name]
    _TREE_NAME[key] = name
    return _TREE_CACHE[key]


def _tree_name(root_file: str) -> str:
    _tree(root_file)
    return _TREE_NAME[str(_data_path(root_file))]


def _branches(root_file: str) -> list:
    return [k.split(";")[0] for k in _tree(root_file).keys()]


def _load(root_file: str, columns=None):
    """Read branches as numpy arrays; columns=None reads everything."""
    return _tree(root_file).arrays(columns, library="np")


def _load_for(root_file: str, *exprs: str):
    """Read only the branches named in the given expressions/variables
    (keeps 300-branch official ntuples fast and small in memory).

    Names of the form mva_<model> are not branches: they are the score of
    a classifier trained with train_mva, computed on the fly from its input
    branches, so every tool can cut on, scan, plot or count it."""
    have = set(_branches(root_file))
    names = set()
    for e in exprs:
        if e:
            names.update(_IDENT_RE.findall(e))
    mva = sorted(n for n in names if n.startswith(MVA_PREFIX) and n not in have)
    names -= set(mva)
    cols = sorted(names & have)
    missing = sorted(n for n in names & set(_known_free_symbols(exprs)) if n not in have)
    if missing:
        raise KeyError(f"{root_file}: unknown branch(es) {missing}; "
                       f"call inspect_ntuple to list the available ones")
    if not cols:  # e.g. selection "1 == 1": keep one column for the length
        cols = [_branches(root_file)[0]]
    out = _load(root_file, cols)
    for n in mva:
        out[n] = _mva_score(root_file, n[len(MVA_PREFIX):])
    return out


# ---------------------------------------------------------------------------
# Multivariate selection: XGBoost classifier tuned with Optuna (train_mva).
# The trained model lives in data/mva/<name>.json (+ <name>.meta.json); its
# score is available to every tool as the pseudo-branch mva_<name>.
# ---------------------------------------------------------------------------

MVA_PREFIX = "mva_"
_MVA_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
# never train on the fit/box variables, truth information or candidate ranks
_MVA_FORBIDDEN = re.compile(
    r"^(Mbc|deltaE|isSignal\w*|mc\w*|genMother\w*|genParticle\w*|true\w*|"
    r"\w*_mc\w*|\w*isSignal\w*|__\w+__|\w*_rank)$")
_MVA_CACHE: dict = {}


def _mva_dir() -> Path:
    return DATA_DIR / "mva"


def _mva_meta(name: str) -> dict:
    import json
    if not _MVA_NAME_RE.match(name):
        raise ValueError(f"invalid MVA name {name!r}")
    meta = _mva_dir() / f"{name}.meta.json"
    if not meta.is_file():
        raise KeyError(f"no trained classifier {name!r} (mva_{name}): "
                       f"run train_mva with output_name={name!r} first")
    return json.loads(meta.read_text())


def _mva_score(root_file: str, name: str) -> np.ndarray:
    """Classifier output (0 = background-like, 1 = signal-like) for every
    row of root_file, cached per file and model version."""
    import xgboost as xgb
    meta = _mva_meta(name)
    model = _mva_dir() / f"{name}.json"
    key = (str(_data_path(root_file)), name, model.stat().st_mtime_ns)
    if key not in _MVA_CACHE:
        feats = meta["features"]
        t = _load_for(root_file, *feats)
        X = np.column_stack([np.asarray(t[f], dtype=float) for f in feats])
        booster = xgb.Booster()
        booster.load_model(str(model))
        _MVA_CACHE[key] = booster.predict(xgb.DMatrix(X, feature_names=feats))
    return _MVA_CACHE[key]


def _weighted_auc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """Area under the weighted ROC curve (probability that a random signal
    candidate scores above a random background candidate)."""
    o = np.argsort(-s, kind="mergesort")
    y, w = y[o], w[o]
    tp = np.cumsum(w * (y == 1))
    fp = np.cumsum(w * (y == 0))
    if tp[-1] <= 0 or fp[-1] <= 0:
        return float("nan")
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def _known_free_symbols(exprs):
    """Identifiers in expressions that are not functions/keywords."""
    skip = {"abs", "log", "sqrt", "and", "or", "not", "True", "False", "None"}
    out = []
    for e in exprs:
        if e:
            out.extend(n for n in _IDENT_RE.findall(e) if n not in skip)
    return out


@beta_tool
def list_decay_modes() -> str:
    """List the available EvtGen decay files (one per decay mode) with the
    description from their first comment line."""
    lines = []
    for dec in sorted(DEC_DIR.glob("*.dec")):
        first = dec.read_text().lstrip().splitlines()[0].lstrip("# ").strip()
        lines.append(f"{dec.name}: {first}")
    return "\n".join(lines)


@beta_tool
def generate_mc(dec_file: str, n_events: int, output_name: str, seed: int) -> str:
    """Generate Upsilon(4S) -> B Bbar Monte Carlo events with EvtGen.

    Args:
        dec_file: decay-file name from list_decay_modes, e.g. "B0_Dsttaunu.dec".
        n_events: number of events (1 to 2,000,000; ~2000 events/s, ~6 KB/event).
        output_name: output HepMC file name, e.g. "signal_taunu.hepmc" (written to data/).
        seed: random seed, fixed for reproducibility.
    """
    dec = DEC_DIR / _safe_name(dec_file, ".dec")
    if not dec.exists():
        return f"error: {dec_file} not found — call list_decay_modes first"
    if not 1 <= n_events <= MAX_EVENTS:
        return f"error: n_events must be within [1, {MAX_EVENTS}]"
    out = DATA_DIR / _safe_name(output_name, ".hepmc")
    DATA_DIR.mkdir(exist_ok=True)
    proc = subprocess.run(
        [str(GENERATE_BIN), str(dec), str(n_events), str(out), str(seed),
         str(DEC_DIR / "tau_native.dec")],
        capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return f"generation failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    return proc.stdout.strip().splitlines()[-1]


@beta_tool
def make_ntuple(hepmc_file: str, output_name: str, mode_id: int, seed: int) -> str:
    """Run the fast detector simulation on a HepMC file and write a flat
    ROOT ntuple (one row per reconstructed D* + lepton candidate).

    Args:
        hepmc_file: input HepMC file name in data/, e.g. "signal_taunu.hepmc".
        output_name: output ROOT file name, e.g. "signal_taunu.root" (written to data/).
        mode_id: integer label stored in every row to identify this sample.
        seed: random seed for the detector smearing.
    """
    inp = DATA_DIR / _safe_name(hepmc_file, ".hepmc")
    if not inp.exists():
        return f"error: {hepmc_file} not found in data/"
    out = DATA_DIR / _safe_name(output_name, ".root")
    proc = subprocess.run(
        ["python", str(REPO / "fastsim" / "make_ntuple.py"),
         str(inp), str(out), str(mode_id), str(seed)],
        capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return f"ntuple production failed:\n{proc.stderr[-2000:]}"
    return proc.stdout.strip()


@beta_tool
def generate_continuum(n_events: int, output_name: str, seed: int) -> str:
    """Generate continuum e+e- -> qq (u,d,s,c) background with Pythia8,
    directly into a ROOT ntuple (same branches as make_ntuple). The
    printout reports the cross section needed for luminosity weighting.

    Args:
        n_events: number of events (1 to 2,000,000; ~7000 events/s).
        output_name: output ROOT file name, e.g. "continuum_0.root" (written to data/).
        seed: random seed, fixed for reproducibility.
    """
    if not 1 <= n_events <= MAX_EVENTS:
        return f"error: n_events must be within [1, {MAX_EVENTS}]"
    out = DATA_DIR / _safe_name(output_name, ".root")
    DATA_DIR.mkdir(exist_ok=True)
    proc = subprocess.run(
        ["python", str(REPO / "generation" / "generate_continuum.py"),
         str(n_events), str(out), str(seed)],
        capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        return f"continuum generation failed:\n{proc.stderr[-2000:]}"
    return "\n".join(proc.stdout.strip().splitlines()[-2:])


def _apply_cut(arrays: dict, selection: str) -> np.ndarray:
    """Evaluate a numpy boolean expression over the ntuple branches.

    The namespace contains only the branch arrays plus abs/log/sqrt —
    no builtins — so the agent can express cuts like
    "(abs(m_d0 - 1.8648) < 0.02) & (m2miss > 1.5)". An empty selection
    keeps every row.
    """
    if not selection.strip():
        n = len(next(iter(arrays.values()))) if arrays else 0
        return np.ones(n, dtype=bool)
    ns = {"abs": np.abs, "log": np.log, "sqrt": np.sqrt, "__builtins__": {}}
    ns.update(arrays)
    if not selection or not selection.strip():
        selection = "True"  # empty selection = all rows
    # ratios such as kaonID/(kaonID+pionID) divide by zero on some rows;
    # the warning machinery would need __import__, which the sandboxed
    # namespace deliberately lacks, so silence numpy here
    with np.errstate(divide="ignore", invalid="ignore"):
        mask = np.asarray(eval(selection, ns), dtype=bool)  # noqa: S307 — restricted namespace
    if mask.ndim == 0:  # a constant selection such as "1 == 1"
        n = len(next(iter(arrays.values()))) if arrays else 0
        mask = np.full(n, bool(mask))
    return mask


@beta_tool
def list_branches(root_file: str, pattern: str = "") -> str:
    """List the branch names of an ntuple (optionally only those containing
    a substring). Use this before writing selections for an ntuple whose
    branches you have not seen, e.g. the Belle II full-MC ntuples.

    Args:
        root_file: ROOT file under data/, e.g.
            "kekcc/B0_Kstll_neutral_mu_ntuple_1.root".
        pattern: case-insensitive substring filter, e.g. "PID"; empty
            lists every branch.
    """
    t = _tree(root_file)
    names = [n for n in t.keys() if pattern.lower() in n.lower()]
    return (f"{t.num_entries} entries, {len(names)} branches"
            + (f" matching {pattern!r}" if pattern else "") + ": "
            + ", ".join(names))


def _event_key(t: dict, root_file: str):
    """A per-row event identifier, unique within the file: built from
    (production, experiment, run, event) where those branches exist, so
    merged official MC (many experiments and runs, run numbers repeating
    across experiments) never mixes candidates of different events."""
    names = _branches(root_file)
    ev = "__event__" if "__event__" in names else ("event" if "event" in names else None)
    if ev is None:
        return None
    cols = [c for c in ("__production__", "__experiment__", "__run__") if c in names] + [ev]
    need = [c for c in cols if c not in t]
    if need:
        t.update(_load(root_file, need))
    if len(cols) == 1:
        return t[ev].astype(np.int64)
    ids = np.column_stack([np.asarray(t[c]).astype(np.int64) for c in cols])
    return np.unique(ids, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _best_per_event(t: dict, mask: np.ndarray, best_by: str, key) -> np.ndarray:
    """Restrict mask to one candidate per event: the one with the LOWEST
    value of the expression best_by among the candidates passing mask."""
    if not best_by or key is None:
        return mask
    ns = {"abs": np.abs, "log": np.log, "sqrt": np.sqrt, "__builtins__": {}}
    ns.update(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.asarray(eval(best_by, ns), dtype=float)  # noqa: S307 — restricted namespace
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return mask
    order = np.lexsort((score[idx], key[idx]))
    idx = idx[order]
    first = np.r_[True, key[idx][1:] != key[idx][:-1]]
    out = np.zeros_like(mask)
    out[idx[first]] = True
    return out


@beta_tool
def query_ntuple(root_file: str = "", selection: str = "",
                 group_by: str = "", best_by: str = "",
                 post_selection: str = "",
                 root_files: list[str] | None = None) -> str:
    """Count ntuple candidates passing a selection, optionally broken down
    by the values of one branch (e.g. a truth label, a lepton flavor,
    a candidate rank). Call inspect_ntuple first for an unfamiliar file.

    Args:
        root_file: ROOT file under data/ (subdirectories allowed), e.g.
            "signal_taunu.root" or "kekcc/B0_Kstll_neutral_mu_ntuple_1.root".
            May be omitted when root_files is given.
        selection: numpy boolean expression over branch names, e.g.
            "(abs(m_d0 - 1.8648) < 0.02) & (Mbc > 5.27)". Functions
            available: abs, log, sqrt. An empty selection keeps all rows.
            This framework's own ntuples carry: m2miss, e_tag_cm, m_tag,
            q2, m_d0, delta_m, r2, plep_star, true_mode (1 = D* tau nu,
            2 = D* l nu, 0 = other B, 3 = continuum), lep_true_pid,
            lep_flavor (11 = e, 13 = mu), mode_id; exclusive ones add
            m_visible, mbc, delta_e, m_ll; combinatorial ones add
            ll_true_src. Official basf2 ntuples use their own names
            (Mbc, deltaE, isSignal, mcErrors, B_rank, __event__, ...).
        group_by: optional branch name; the count is then also reported
            per value of that branch (up to 12 most frequent values).
            For this framework's ntuples true_mode is used when present.
        best_by: optional expression; when given, only ONE candidate per
            event is kept among those passing the selection — the one
            with the lowest value, e.g. "abs(deltaE)" (the published
            best-candidate choice). Events are identified by the
            __event__/__run__ (or event) branches.
        post_selection: optional expression applied AFTER the
            best-candidate choice (e.g. a signal box "(Mbc > 5.27) &
            (abs(deltaE) < 0.05)", or a truth flag), so the best candidate
            is chosen among all candidates passing `selection` first.
        root_files: optional list of files (e.g. the 5 copies of one
            sample) to query together; counts are summed over the files
            (events are distinct per file). Use this instead of one call
            per file.
    When the file has an event identifier the result also reports the
    number of distinct EVENTS passing (candidates can repeat per event).
    """
    files = list(root_files) if root_files else [root_file]
    if not files or not files[0]:
        return "error: give root_file or a non-empty root_files list"
    total = passed = events = 0
    have_key = True
    grouped: dict = {}
    for rf in files:
        t = _load_for(rf, selection, group_by or "", best_by or "",
                      post_selection or "",
                      "true_mode" if "true_mode" in _branches(rf) else "")
        mask = _apply_cut(t, selection)
        key = _event_key(t, rf)
        mask = _best_per_event(t, mask, best_by, key)
        if post_selection:
            mask = mask & _apply_cut(t, post_selection)
        total += len(mask)
        passed += int(mask.sum())
        if key is None:
            have_key = False
        else:
            events += len(np.unique(key[mask]))
        gkey = group_by or ("true_mode" if "true_mode" in t else "")
        if gkey and gkey in t:
            vals = t[gkey][mask]
            if vals.dtype.kind == "f":
                n_nan = int(np.isnan(vals).sum())
                if n_nan:  # report undefined values instead of dropping them
                    grouped["nan"] = grouped.get("nan", 0) + n_nan
                vals = vals[~np.isnan(vals)]
            u, c = np.unique(vals, return_counts=True)
            for v, n in zip(u, c):
                grouped[float(v)] = grouped.get(float(v), 0) + int(n)
    parts = [f"files: {len(files)}"] if len(files) > 1 else []
    parts += [f"total: {total}", f"pass: {passed}"]
    if have_key:
        parts.append(f"events passing: {events}")
    key = group_by or ("true_mode" if grouped and not group_by else "")
    if grouped:
        labels = ({1: "true D*taunu", 2: "true D*lnu", 0: "true other B",
                   3: "continuum"} if key == "true_mode" else {})
        for v, n in sorted(grouped.items(), key=lambda kv: -kv[1])[:12]:
            if v == "nan":
                parts.append(f"{key}=undefined (NaN): {n}")
            else:
                parts.append(f"{labels.get(int(v), f'{key}={v:g}')}: {n}")
    return ", ".join(parts)
    # (legacy single-file path below is unreachable)
    t = _load_for(root_file, selection, group_by or "", best_by or "",
                  post_selection or "",
                  "true_mode" if "true_mode" in _branches(root_file) else "")
    mask = _apply_cut(t, selection)
    key = _event_key(t, root_file)
    mask = _best_per_event(t, mask, best_by, key)
    if post_selection:
        mask = mask & _apply_cut(t, post_selection)
    parts = [f"total: {len(mask)}", f"pass: {int(mask.sum())}"]
    if key is not None:
        parts.append(f"events passing: {len(np.unique(key[mask]))}")
    key = group_by or ("true_mode" if "true_mode" in t else "")
    if key and key in t:
        vals = t[key][mask]
        vals = vals[~np.isnan(vals)] if vals.dtype.kind == "f" else vals
        labels = ({1: "true D*taunu", 2: "true D*lnu", 0: "true other B",
                   3: "continuum"} if key == "true_mode" else {})
        u, c = np.unique(vals, return_counts=True)
        order = np.argsort(-c)[:12]
        for i in order:
            v = u[i]
            name = labels.get(int(v), f"{key}={v:g}" if isinstance(v, float) else f"{key}={v}")
            parts.append(f"{name}: {int(c[i])}")
    return ", ".join(parts)


@beta_tool
def list_samples(pattern: str = "") -> str:
    """List the ntuple files available under data/ (recursively), grouped
    by sample: files that differ only by a trailing _N index are reported
    as one group with the file count and total entries. Use this first
    when you did not produce the ntuples yourself.

    Args:
        pattern: optional substring filter on the path, e.g. "kekcc".
    """
    groups: dict = {}
    found = []
    for dirpath, _dirs, files in os.walk(DATA_DIR, followlinks=True):
        found += [Path(dirpath) / f for f in files if f.endswith(".root")]
    for path in sorted(found):
        rel = str(path.relative_to(DATA_DIR))
        if pattern and pattern not in rel:
            continue
        stem = re.sub(r"_\d+\.root$", ".root", rel)
        try:
            n = _tree(rel).num_entries
        except Exception as exc:  # unreadable file: still list it
            n = -1
        g = groups.setdefault(stem, [0, 0, []])
        g[0] += 1
        g[1] += max(n, 0)
        g[2].append(rel)
    if not groups:
        return "no ntuples found"
    lines = ["sample group (files) : total entries : example file"]
    for stem, (nf, ne, files) in groups.items():
        lines.append(f"{stem} ({nf}) : {ne} : {files[0]}")
    # sample context files travel with the samples (data/<dir>/CONTEXT.md)
    dirs = sorted({str(Path(f).parent) for g in groups.values() for f in g[2]})
    for d in dirs:
        ctx = DATA_DIR / d / "CONTEXT.md"
        if ctx.exists():
            lines.append(f"\n--- sample context data/{d}/CONTEXT.md "
                         "(authoritative facts; do not guess what it "
                         "does not state) ---\n" + ctx.read_text().strip())
    return "\n".join(lines)


@beta_tool
def inspect_ntuple(root_file: str, pattern: str = "",
                   max_branches: int = 80) -> str:
    """Describe an ntuple you did not produce: its tree, entries, candidates
    per event, and branch names (filtered by a substring). Call this
    before writing selections for an unfamiliar file.

    Args:
        root_file: ROOT file under data/ (subdirectories allowed).
        pattern: optional substring to filter branch names, e.g. "Mbc",
            "mc", "ID", "roe".
        max_branches: cap on the number of branch names returned.
    """
    tree = _tree(root_file)
    names = _branches(root_file)
    sel = [n for n in names if pattern in n] if pattern else names
    lines = [f"tree '{_tree_name(root_file)}': {tree.num_entries} entries, "
             f"{len(names)} branches"]
    ev_keys = [k for k in ("__event__", "event") if k in names]
    if ev_keys and tree.num_entries:
        cols = [ev_keys[0]] + (["__run__"] if "__run__" in names else [])
        a = _load(root_file, cols)
        ev = a[ev_keys[0]].astype(np.int64)
        if "__run__" in a:
            ev = ev + a["__run__"].astype(np.int64) * 10**7
        n_ev = len(np.unique(ev))
        lines.append(f"unique events: {n_ev} -> {tree.num_entries / max(n_ev, 1):.2f} "
                     f"candidates per event on average")
    lines.append(f"branches{' matching ' + repr(pattern) if pattern else ''} "
                 f"({len(sel)}{', first ' + str(max_branches) if len(sel) > max_branches else ''}):")
    lines.append(", ".join(sel[:max_branches]))
    return "\n".join(lines)


@beta_tool
def plot_variable(root_files: list[str], variable: str, output_name: str,
                  selection: str = "1 == 1",
                  selections: list[str] | None = None,
                  labels: list[str] | None = None,
                  x_min: float = 0.0, x_max: float = 10.0, n_bins: int = 50) -> str:
    """Plot one ntuple variable for one or more samples (normalized overlay)
    and save it under plots/.

    Args:
        root_files: ROOT file names in data/, e.g. ["signal_taunu.root", "norm_lnu.root"].
        variable: branch name to plot, e.g. "m2miss".
        output_name: output PNG name, e.g. "m2miss_compare.png".
        selection: numpy boolean expression applied to every file.
        selections: optional per-curve selections (same length as root_files);
            overrides `selection` and allows overlaying different cuts on the
            SAME file, e.g. the two lepton flavors.
        labels: optional per-curve legend labels (same length as root_files).
        x_min: lower edge of the histogram.
        x_max: upper edge of the histogram.
        n_bins: number of bins.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if selections is not None and len(selections) != len(root_files):
        return "error: selections must have the same length as root_files"
    if labels is not None and len(labels) != len(root_files):
        return "error: labels must have the same length as root_files"
    PLOT_DIR.mkdir(exist_ok=True)
    bins = np.linspace(x_min, x_max, n_bins + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, rf in enumerate(root_files):
        cut = selections[i] if selections is not None else selection
        t = _load_for(rf, cut, variable)
        mask = _apply_cut(t, cut)
        label = labels[i] if labels is not None else rf.replace(".root", "")
        ax.hist(t[variable][mask], bins=bins, histtype="step", lw=2,
                density=True, label=label)
    ax.set_xlabel(variable)
    ax.set_ylabel("normalized entries")
    ax.legend()
    fig.tight_layout()
    out = PLOT_DIR / _safe_name(output_name, ".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return f"wrote {out.relative_to(REPO)}"


@beta_tool
def scan_cut(signal_file: str, background_files: list[str], variable: str,
             thresholds: list[float], direction: str = ">",
             base_selection: str = "1 == 1", best_by: str = "",
             count_events: bool = False, fom: str = "s_sqrt_sb",
             signal_weight: float = 1.0,
             background_weights: list[float] | None = None,
             sigma_b: float = 0.0, punzi_a: float = 3.0,
             fit_variable: str = "", fit_range: list[float] | None = None,
             n_bins: int = 20, plot_name: str = "",
             x_label: str = "") -> str:
    """Scan a one-dimensional cut and report S, B and a figure of merit at
    each threshold, so the best working point can be chosen (cut & count
    policy: optimize one variable at a time on top of a fixed base
    selection). S and B are expected yields when weights are given
    (raw MC counts otherwise — then the FoM depends on the MC sample
    sizes, say so). Figures of merit (see docs/recipes):
      s_sqrt_sb  S/sqrt(S+B): statistics only (BF measurement, benchmark S)
      syst       S/sqrt(S+B+(sigma_b*B)^2): with a relative background
                 systematic sigma_b (the default of the BF recipe)
      punzi      eff/(a/2+sqrt(B)), eff relative to the signal file before
                 any cut; independent of the assumed signal (searches)
      asimov     1/sigma_mu from an Asimov template fit of fit_variable
                 (background uncertainty = MC stat (+) sigma_b*B); the most
                 faithful and the slowest; single bin when fit_variable is
                 empty.
    S/sqrt(S+B) is always printed next to the chosen FoM so the note can
    state how the optimum moves.

    Args:
        signal_file: ROOT file under data/ treated as signal (S).
        background_files: ROOT files under data/ treated as background (B);
            several files of one sample are simply summed.
        variable: branch name to cut on, e.g. "m2miss".
        thresholds: cut values to test, e.g. [0.5, 1.0, 1.5, 2.0].
        direction: ">" keeps variable > threshold, "<" keeps variable < threshold.
        base_selection: numpy boolean expression applied before the scan.
        best_by: optional expression (e.g. "abs(deltaE)"): keep one
            candidate per event, the lowest, among those passing base
            selection AND the scanned cut.
        count_events: count distinct events instead of candidates.
        fom: "s_sqrt_sb" (default), "syst", "punzi" or "asimov".
        signal_weight: expected-yield weight of the signal file.
        background_weights: per-file weights of background_files (default 1).
        sigma_b: relative systematic uncertainty on B (syst, asimov).
        punzi_a: the a in eff/(a/2+sqrt(B)): 3 for a limit, 5 for discovery.
        fit_variable: for asimov, the branch to histogram, e.g. "Mbc".
        fit_range: for asimov, [lo, hi] of fit_variable.
        n_bins: for asimov, number of bins of fit_variable.
        plot_name: optional PNG under plots/ (e.g. "scan_mva_cs.png"): the
            figure of merit (and S/sqrt(S+B)) vs the threshold, with the best
            threshold marked, above S and B vs the threshold. Use it as the
            evidence figure for a scanned cut.
        x_label: x-axis label of that plot (mathtext allowed); default: the
            variable name.
    """
    if direction not in (">", "<"):
        return 'error: direction must be ">" or "<"'
    if fom not in ("s_sqrt_sb", "syst", "punzi", "asimov"):
        return "error: fom must be s_sqrt_sb, syst, punzi or asimov"
    if fom == "asimov" and fit_variable and not fit_range:
        return "error: asimov with fit_variable needs fit_range [lo, hi]"
    bw = list(background_weights or [1.0] * len(background_files))
    if len(bw) != len(background_files):
        return "error: background_weights must match background_files"
    extra = [fit_variable] if fit_variable else []
    sig = _load_for(signal_file, base_selection, variable, best_by or "", *extra)
    bkgs = [_load_for(b, base_selection, variable, best_by or "", *extra)
            for b in background_files]
    sig_base = _apply_cut(sig, base_selection)
    bkg_base = [_apply_cut(b, base_selection) for b in bkgs]
    sig_key = _event_key(sig, signal_file)
    bkg_keys = [_event_key(t, b) for t, b in zip(bkgs, background_files)]
    n_sig_total = (len(np.unique(sig_key)) if count_events and sig_key is not None
                   else len(sig[variable]))
    unit = "events" if count_events else "candidates"
    weighted = signal_weight != 1.0 or any(w != 1.0 for w in bw)
    head = (f"threshold  S  B  S/sqrt(S+B)"
            + (f"  {fom}" if fom != "s_sqrt_sb" else "")
            + f"   (base: {base_selection}; counting {unit}; "
            + ("expected yields" if weighted else
               "RAW MC counts, no weights — FoM depends on sample sizes")
            + (f"; sigma_b={sigma_b}" if fom in ("syst", "asimov") else "")
            + (f"; a={punzi_a}, eff relative to {n_sig_total} signal {unit}"
               if fom == "punzi" else "")
            + (f"; Asimov fit of {fit_variable or 'one bin'}" if fom == "asimov"
               else "") + ")")
    lines = [head]
    curve = []   # (threshold, S, B, S/sqrt(S+B), fom, raw S, raw B)
    for thr in thresholds:
        def keep_mask(t, base):
            var = t[variable]
            return base & (var > thr if direction == ">" else var < thr)

        def count(t, keep, key):
            if count_events and key is not None:
                return len(np.unique(key[keep]))
            return int(keep.sum())
        ks = _best_per_event(sig, keep_mask(sig, sig_base), best_by, sig_key)
        kb = [_best_per_event(t, keep_mask(t, m), best_by, k)
              for t, m, k in zip(bkgs, bkg_base, bkg_keys)]
        s_raw = count(sig, ks, sig_key)
        b_raw = [count(t, k, key) for t, k, key in zip(bkgs, kb, bkg_keys)]
        S = s_raw * signal_weight
        B = sum(n * w for n, w in zip(b_raw, bw))
        B_stat = np.sqrt(sum(n * w * w for n, w in zip(b_raw, bw)))
        base_fom = S / np.sqrt(S + B) if S + B > 0 else 0.0
        if fom == "syst":
            val = S / np.sqrt(S + B + (sigma_b * B) ** 2) if S + B > 0 else 0.0
        elif fom == "punzi":
            eff = s_raw / n_sig_total if n_sig_total else 0.0
            val = eff / (punzi_a / 2 + np.sqrt(B))
        elif fom == "asimov":
            if fit_variable:
                bins = np.linspace(fit_range[0], fit_range[1], n_bins + 1)
                Sh = np.histogram(sig[fit_variable][ks], bins)[0] * signal_weight
                Bh = np.zeros(n_bins)
                Bv = np.zeros(n_bins)
                for t, k, w in zip(bkgs, kb, bw):
                    h = np.histogram(t[fit_variable][k], bins)[0]
                    Bh += h * w
                    Bv += h * w * w
            else:
                Sh, Bh, Bv = (np.array([S]), np.array([B]),
                              np.array([B_stat ** 2]))
            sigma_mu = _asimov_sigma_mu(Sh, Bh, np.sqrt(Bv + (sigma_b * Bh) ** 2))
            val = 1.0 / sigma_mu if sigma_mu and np.isfinite(sigma_mu) else 0.0
        else:
            val = base_fom
        fmt = (lambda x: f"{x:.1f}") if weighted else (lambda x: f"{x:.0f}")
        line = (f"{variable} {direction} {thr}: S={fmt(S)} B={fmt(B)}"
                f" S/sqrt(S+B)={base_fom:.2f}")
        if fom != "s_sqrt_sb":
            line += f" {fom}={val:.3g}"
        if weighted:
            line += f" (raw S={s_raw}, raw B={sum(b_raw)})"
        lines.append(line)
        curve.append((thr, S, B, base_fom, val, s_raw, sum(b_raw)))
    if plot_name and curve:
        lines.append(_plot_scan(curve, variable, direction, fom, plot_name,
                                x_label or variable, weighted))
    return "\n".join(lines)


def _plot_scan(curve, variable, direction, fom, plot_name, x_label, weighted) -> str:
    """Figure of merit vs threshold (top) and S, B vs threshold (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = PLOT_DIR / _safe_name(plot_name, ".png")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    c = np.array([r[:5] for r in curve], dtype=float)
    o = np.argsort(c[:, 0])
    c = c[o]
    raw_b = np.array([r[6] for r in curve])[o]
    best = int(np.argmax(c[:, 4]))
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True,
                           gridspec_kw={"height_ratios": [1.2, 1]})
    ax[0].plot(c[:, 0], c[:, 4], "o-", color="#2C3E50", lw=2,
               label=fom if fom != "s_sqrt_sb" else "S/sqrt(S+B)")
    if fom != "s_sqrt_sb":
        ax[0].plot(c[:, 0], c[:, 3], "s--", color="#64748B", lw=1.2, label="S/sqrt(S+B)")
    ax[0].axvline(c[best, 0], color="#D62728", ls=":", lw=1.5,
                  label=f"best: {variable} {direction} {c[best, 0]:g}")
    ax[0].set_ylabel("figure of merit")
    ax[0].legend(fontsize=8)
    ax[1].plot(c[:, 0], c[:, 1], "o-", color="#024731", label="S (signal)")
    ax[1].plot(c[:, 0], c[:, 2], "o-", color="#64748B", label="B (background)")
    for x, y, n in zip(c[:, 0], c[:, 2], raw_b):
        if n < 10:
            ax[1].annotate(f"{n} raw", (x, y), fontsize=7, color="#D62728",
                           textcoords="offset points", xytext=(0, 5), ha="center")
    ax[1].set_yscale("log" if (c[:, 1:3] > 0).all() else "linear")
    ax[1].set_ylabel("expected yield" if weighted else "raw MC count")
    ax[1].set_xlabel(f"cut value: keep {x_label} {direction} x")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    rel = out.relative_to(REPO) if REPO in out.parents else out
    return f"wrote {rel} (best {fom}: {variable} {direction} {c[best, 0]:g})"


def _asimov_sigma_mu(S, B, unc) -> float:
    """Expected uncertainty on the signal strength mu from an Asimov fit
    (data = S + B) of one channel with per-bin background uncertainties."""
    import pyhf
    pyhf.set_backend("numpy", "minuit")
    floor = 1e-6
    S = np.maximum(np.asarray(S, float), 0.0)
    B = np.maximum(np.asarray(B, float), floor)
    unc = np.maximum(np.asarray(unc, float), floor)
    if S.sum() <= 0:
        return float("inf")
    model = pyhf.Model({"channels": [{"name": "c", "samples": [
        {"name": "signal", "data": S.tolist(),
         "modifiers": [{"name": "mu", "type": "normfactor", "data": None}]},
        {"name": "background", "data": B.tolist(),
         "modifiers": [{"name": "ub", "type": "shapesys",
                        "data": unc.tolist()}]}]}]}, poi_name="mu")
    data = np.concatenate([S + B, model.config.auxdata])
    r = np.asarray(pyhf.infer.mle.fit(data, model, return_uncertainties=True))
    return float(r[model.config.poi_index][1])


def _split_hash(key: np.ndarray) -> np.ndarray:
    """A deterministic pseudo-random integer per event, used to put every
    candidate of one event in the same train/test half and CV fold."""
    k = key.astype(np.uint64)
    return ((k * np.uint64(2654435761)) % np.uint64(2**32)) >> np.uint64(5)


@beta_tool
def train_mva(output_name: str, features: list[str],
              signal_files: list[str], background_files: list[str],
              signal_weights: list[float] | None = None,
              background_weights: list[float] | None = None,
              base_selection: str = "1 == 1",
              signal_selection: str = "isSignal == 1",
              background_selection: str = "",
              best_by: str = "", n_trials: int = 30,
              timeout_s: int = 600, seed: int = 1,
              max_depth_range: list[int] | None = None,
              max_rounds: int = 1000, train_fraction: float = 1.0) -> str:
    """Train a gradient-boosted decision tree (XGBoost) that separates
    signal from background, with its hyperparameters tuned by Optuna.
    This is the framework's replacement for the BDT of a published
    analysis: when a paper suppresses continuum or BB background with a
    BDT/MVA, train one here on the published input variables that exist in
    the ntuples instead of skipping that step or replacing it by single
    cuts on its inputs.

    The score is then available to every other tool as the pseudo-branch
    mva_<output_name> (0 = background-like, 1 = signal-like): choose the
    working point (the score cut) with scan_cut (variable="mva_<output_name>",
    plot_name for the figure-of-merit plot), draw it with plot_stacked,
    count with query_ntuple, exactly as for any cut. Selection Mode 1
    (follow the paper): take the score cut whose signal efficiency (or
    background rejection) matches the paper's quoted MVA working point.
    Mode 2 (optimize): take the scan_cut optimum of the recipe's figure of
    merit. Either way, report the signal efficiency and background rejection
    of the chosen cut next to the paper's.

    Method: candidates passing base_selection (signal files: also
    signal_selection) are split per EVENT into a training half and a test
    half. Optuna (TPE sampler, fixed seed, 30 trials, tree depth 2-4 by
    default) maximizes the weighted ROC AUC
    of a 3-fold cross-validation on the training half; the final model is
    trained on the whole training half and evaluated on the test half.
    Signal and background are weighted with the luminosity weights (so the
    background mix is physical) and the two classes are normalized to the
    same total. The report gives the chosen hyperparameters, train/test
    AUC and a Kolmogorov-Smirnov overtraining check, feature importances,
    working points (signal efficiency vs background rejection on the test
    half, with the raw background count behind each number), and the
    correlation of the score with Mbc and deltaE in background (the fit
    variables must not be sculpted). Plots: plots/<output_name>_mva.png.

    Rules: never use Mbc, deltaE, truth variables (isSignal, mc*) or
    candidate ranks as features (rejected). Train on the optimization
    copies only and quote final yields on independent copies; the
    systematic uncertainty of the MVA selection is the published one,
    marked as a placeholder (apply_systematics).

    Args:
        output_name: model name (letters, digits, underscore); the score
            becomes mva_<output_name>, the model data/mva/<output_name>.json.
        features: input branch names, e.g. the published BDT inputs that
            exist in the ntuples ("foxWolframR2", "thrust", ...).
        signal_files: ntuple files under data/ with the signal sample.
        background_files: ntuple files under data/ with the backgrounds the
            MVA targets (e.g. continuum and generic BB).
        signal_weights: per-file luminosity weights of signal_files.
        background_weights: per-file luminosity weights of background_files.
        base_selection: numpy boolean expression applied to every file
            first (e.g. the preselection plus the PID and K* cuts).
        signal_selection: extra selection for signal files only, by default
            the truth match "isSignal == 1".
        background_selection: extra selection for background files only,
            e.g. "isSignal != 1" to drop real signal decays from generic MC.
        best_by: optional expression (e.g. "abs(deltaE)"): train on one
            candidate per event, the lowest, among those passing the
            selection.
        n_trials: number of Optuna trials (each = one 3-fold CV). A tuning
            study on the K*ll grid MC converged within ~20 trials; 30 is
            the default.
        timeout_s: stop the search after this many seconds.
        seed: random seed (Optuna sampler and XGBoost).
        max_depth_range: [lo, hi] of the tree depth searched (default [2, 4]);
            deeper trees gave the same test AUC but more overtraining. The
            amount of training signal matters far more than the tuning.
        max_rounds: maximum boosting rounds per fit (early stopping after
            30 rounds without improvement).
        train_fraction: use only this fraction of the training-half events
            (for studies of how much MC is needed); the test half is kept.
    """
    import json
    import optuna
    import xgboost as xgb
    from scipy.stats import ks_2samp

    if not _MVA_NAME_RE.match(output_name):
        return "error: output_name may contain only letters, digits and _"
    if not features:
        return "error: give at least one feature"
    depth_lo, depth_hi = (max_depth_range or [2, 4])[:2]
    if not 1 <= depth_lo <= depth_hi <= 12:
        return "error: max_depth_range must be [lo, hi] with 1 <= lo <= hi <= 12"
    if not 0 < train_fraction <= 1:
        return "error: train_fraction must be in (0, 1]"
    import time
    t_start = time.time()
    bad = [f for f in features if _MVA_FORBIDDEN.match(f)]
    if bad:
        return (f"error: {bad} must not be MVA inputs (fit variables, truth "
                f"information or candidate ranks)")
    sw = list(signal_weights or [1.0] * len(signal_files))
    bw = list(background_weights or [1.0] * len(background_files))
    if len(sw) != len(signal_files) or len(bw) != len(background_files):
        return "error: weights must match the file lists"

    rows = {"X": [], "y": [], "w": [], "h": [], "mbc": [], "de": []}
    raw = {}
    for files, weights, label in ((signal_files, sw, 1), (background_files, bw, 0)):
        for rf, wt in zip(files, weights):
            names = set(_branches(rf))
            extra = [v for v in ("Mbc", "deltaE") if v in names]
            sel = base_selection
            extra_sel = signal_selection if label == 1 else background_selection
            if extra_sel.strip():
                sel = f"({base_selection}) & ({extra_sel})"
            t = _load_for(rf, sel, best_by or "", *features, *extra)
            key = _event_key(t, rf)
            m = _best_per_event(t, _apply_cut(t, sel), best_by, key)
            n = int(m.sum())
            raw[rf] = n
            if n == 0:
                continue
            rows["X"].append(np.column_stack(
                [np.asarray(t[f], dtype=float)[m] for f in features]))
            rows["y"].append(np.full(n, label))
            rows["w"].append(np.full(n, float(wt)))
            k = key[m] if key is not None else np.flatnonzero(m)
            # offset by the file so events of different files never collide
            rows["h"].append(_split_hash(k + np.int64(zlib.crc32(rf.encode()) % 10**6) * 10**12))
            for col, v in (("mbc", "Mbc"), ("de", "deltaE")):
                rows[col].append(np.asarray(t[v], float)[m] if v in t
                                 else np.full(n, np.nan))
    if not rows["X"]:
        return "error: no candidate passes the selection in any file"
    X = np.vstack(rows["X"])
    y = np.concatenate(rows["y"])
    w = np.concatenate(rows["w"])
    h = np.concatenate(rows["h"])
    mbc = np.concatenate(rows["mbc"])
    de = np.concatenate(rows["de"])
    n_sig, n_bkg = int((y == 1).sum()), int((y == 0).sum())
    if n_sig < 50 or n_bkg < 50:
        return (f"error: too few candidates to train (signal {n_sig}, "
                f"background {n_bkg} raw); loosen base_selection or add MC")

    test = (h % np.uint64(2)) == 1
    if train_fraction < 1:
        keep = test | (((h >> np.uint64(3)) % np.uint64(1000)) < int(1000 * train_fraction))
        X, y, w, h, mbc, de, test = X[keep], y[keep], w[keep], h[keep], mbc[keep], de[keep], test[keep]
    fold = ((h >> np.uint64(1)) % np.uint64(3)).astype(int)
    # class balance: both classes carry the same total weight
    wt = w.copy()
    for part in (test, ~test):
        for lab in (0, 1):
            sel = part & (y == lab)
            if wt[sel].sum() > 0:
                wt[sel] *= 1.0 / wt[sel].sum()
    wt *= len(y) / wt.sum()

    base_params = {"objective": "binary:logistic", "eval_metric": "auc",
                   "tree_method": "hist", "seed": seed, "nthread": 4}

    def params_of(trial):
        return {**base_params,
                "max_depth": trial.suggest_int("max_depth", depth_lo, depth_hi),
                "eta": trial.suggest_float("eta", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
                "lambda": trial.suggest_float("lambda", 1e-3, 10, log=True),
                "alpha": trial.suggest_float("alpha", 1e-3, 1, log=True)}

    tr = ~test
    best_rounds = {}

    def objective(trial):
        p = params_of(trial)
        aucs, rounds = [], []
        for k in range(3):
            fit = tr & (fold != k)
            val = tr & (fold == k)
            dfit = xgb.DMatrix(X[fit], label=y[fit], weight=wt[fit], feature_names=features)
            dval = xgb.DMatrix(X[val], label=y[val], weight=wt[val], feature_names=features)
            b = xgb.train(p, dfit, num_boost_round=max_rounds, evals=[(dval, "val")],
                          early_stopping_rounds=30, verbose_eval=False)
            rounds.append(b.best_iteration + 1)
            aucs.append(_weighted_auc(y[val], b.predict(
                dval, iteration_range=(0, b.best_iteration + 1)), wt[val]))
        best_rounds[trial.number] = int(np.median(rounds))
        return float(np.mean(aucs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    t_search = time.time()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)
    t_search = time.time() - t_search
    best = study.best_trial
    params = {**base_params, **{k: v for k, v in best.params.items()}}
    n_rounds = best_rounds[best.number]
    dtrain = xgb.DMatrix(X[tr], label=y[tr], weight=wt[tr], feature_names=features)
    booster = xgb.train(params, dtrain, num_boost_round=n_rounds)
    s = booster.predict(xgb.DMatrix(X, feature_names=features))

    auc_tr = _weighted_auc(y[tr], s[tr], wt[tr])
    auc_te = _weighted_auc(y[test], s[test], wt[test])
    ks_sig = ks_2samp(s[tr & (y == 1)], s[test & (y == 1)]).pvalue
    ks_bkg = ks_2samp(s[tr & (y == 0)], s[test & (y == 0)]).pvalue

    # working points on the test half (physical weights)
    st, yt, wtest = s[test], y[test], w[test]
    sig_s, sig_w = st[yt == 1], wtest[yt == 1]
    bkg_s, bkg_w = st[yt == 0], wtest[yt == 0]
    o = np.argsort(-sig_s)
    cum = np.cumsum(sig_w[o]) / sig_w.sum()
    wp_lines = ["target sig. eff | score cut | bkg. rejection | raw bkg left (test half)",
                "---|---|---|---"]
    for eff in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50):
        thr = float(sig_s[o][min(np.searchsorted(cum, eff), len(o) - 1)])
        keep = bkg_s >= thr
        rej = 1 - bkg_w[keep].sum() / bkg_w.sum()
        wp_lines.append(f"{eff:.0%} | {thr:.4f} | {rej:.2%} | {int(keep.sum())}")
    ob = np.sort(bkg_s)
    cb = np.cumsum(bkg_w[np.argsort(bkg_s)]) / bkg_w.sum()
    thr98 = float(ob[min(np.searchsorted(cb, 0.98), len(ob) - 1)])
    eff98 = sig_w[sig_s > thr98].sum() / sig_w.sum()

    gain = booster.get_score(importance_type="gain")
    tot = sum(gain.values()) or 1.0
    imp = sorted(((gain.get(f, 0.0) / tot, f) for f in features), reverse=True)

    corr = []
    bk = y == 0
    for lab, v in (("Mbc", mbc), ("deltaE", de)):
        ok = bk & np.isfinite(v)
        if ok.sum() > 10 and np.std(v[ok]) > 0:
            corr.append(f"{lab}: r = {np.corrcoef(s[ok], v[ok])[0, 1]:+.3f}")

    # plots: overtraining check and ROC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(0, 1, 41)
    for lab, col, name in ((1, "#024731", "signal"), (0, "#64748B", "background")):
        ax[0].hist(s[tr & (y == lab)], bins, weights=wt[tr & (y == lab)], density=True,
                   histtype="stepfilled", alpha=0.3, color=col, label=f"{name} (train)")
        hv, _ = np.histogram(s[test & (y == lab)], bins, weights=wt[test & (y == lab)],
                             density=True)
        ax[0].plot(0.5 * (bins[1:] + bins[:-1]), hv, "o", ms=3, color=col,
                   label=f"{name} (test)")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(f"mva_{output_name}")
    ax[0].set_ylabel("normalized")
    ax[0].set_title(f"KS p-value: signal {ks_sig:.2f}, background {ks_bkg:.2f}",
                    fontsize=10)
    ax[0].legend(fontsize=8)
    cs = np.cumsum(sig_w[o]) / sig_w.sum()
    bkg_above = np.array([bkg_w[bkg_s >= x].sum() for x in sig_s[o][::max(1, len(o) // 400)]])
    ax[1].plot(cs[::max(1, len(o) // 400)], 1 - bkg_above / bkg_w.sum(),
               color="#2C3E50", lw=2, label=f"test half, AUC = {auc_te:.3f}")
    ax[1].set_xlabel("signal efficiency")
    ax[1].set_ylabel("background rejection")
    ax[1].set_xlim(0, 1.01)
    ax[1].set_ylim(0, 1.01)
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    plot = PLOT_DIR / f"{output_name}_mva.png"
    fig.savefig(plot, dpi=150)
    plt.close(fig)

    out_dir = _mva_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_dir / f"{output_name}.json"))
    meta = {"features": list(features), "base_selection": base_selection,
            "signal_selection": signal_selection,
            "background_selection": background_selection, "best_by": best_by,
            "signal_files": dict(zip(signal_files, sw)),
            "background_files": dict(zip(background_files, bw)),
            "params": params, "n_rounds": n_rounds,
            "n_trials_run": len(study.trials), "cv_auc": float(best.value),
            "max_depth_range": [depth_lo, depth_hi], "max_rounds": max_rounds,
            "train_fraction": train_fraction,
            "n_train": {"signal": int((~test & (y == 1)).sum()),
                        "background": int((~test & (y == 0)).sum())},
            "n_test": {"signal": int((test & (y == 1)).sum()),
                       "background": int((test & (y == 0)).sum())},
            "time_s": {"total": time.time() - t_start, "search": t_search},
            "trials": [{"n": t.number, "auc": t.value,
                        "s": t.duration.total_seconds() if t.duration else None,
                        "rounds": best_rounds.get(t.number), "params": t.params}
                       for t in study.trials if t.value is not None],
            "auc_train": float(auc_tr), "auc_test": float(auc_te),
            "ks_p_signal": float(ks_sig), "ks_p_background": float(ks_bkg)}
    (out_dir / f"{output_name}.meta.json").write_text(json.dumps(meta, indent=1))
    for k in [k for k in _MVA_CACHE if k[1] == output_name]:
        del _MVA_CACHE[k]

    lines = [f"trained mva_{output_name}: XGBoost, {len(features)} features, "
             f"{n_sig} signal / {n_bkg} background raw candidates "
             f"(test half: {int((test & (y == 1)).sum())} / {int((test & (y == 0)).sum())})",
             f"raw candidates per file: " + ", ".join(f"{k}: {v}" for k, v in raw.items()),
             f"Optuna: {len(study.trials)} trials, best 3-fold CV AUC {best.value:.4f}; "
             f"hyperparameters: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float)
                                              else f"{k}={v}" for k, v in best.params.items())
             + f", rounds={n_rounds}",
             f"time: {time.time() - t_start:.0f} s total, search {t_search:.0f} s "
             f"({t_search / max(len(study.trials), 1):.1f} s per trial)",
             f"AUC train {auc_tr:.4f}, test {auc_te:.4f}; KS overtraining p-values: "
             f"signal {ks_sig:.3f}, background {ks_bkg:.3f}"
             + (" (p < 0.05: possible overtraining, simplify or add MC)"
                if min(ks_sig, ks_bkg) < 0.05 else ""),
             f"signal efficiency at 98% background rejection: {eff98:.1%}",
             "feature importance (gain): " + ", ".join(f"{f} {v:.1%}" for v, f in imp),
             "score correlation with the fit variables in background: "
             + ("; ".join(corr) if corr else "Mbc/deltaE not in the ntuples"),
             "", *wp_lines, "",
             f"model: {(out_dir / f'{output_name}.json').relative_to(REPO) if REPO in out_dir.parents else out_dir}; "
             f"plot: {plot.relative_to(REPO) if REPO in plot.parents else plot}",
             f"Use mva_{output_name} as a variable in scan_cut / plot_stacked / "
             f"query_ntuple selections to choose and show the working point. "
             f"Raw background counts below ~10 make a rejection number unreliable."]
    return "\n".join(lines)


@beta_tool
def read_references() -> str:
    """Read the curated summaries of the published reference analyses
    (variables, selections, control regions, note conventions). Call this
    at the PLAN stage, before designing any selection, and cite the papers
    it lists in your plan and note."""
    return (REPO / "docs" / "references.md").read_text()


@beta_tool
def read_recipe(name: str = "") -> str:
    """Read an analysis recipe (docs/recipes/<name>.md): the generalized
    strategy for one kind of measurement, with the seven specification
    fields and their defaults. Call with no name to get the index and
    the specification format, then with the recipe named in the task
    (or the one that fits the goal). Fill every field in your plan.

    Args:
        name: recipe name, e.g. "bf_measurement", "ratio_measurement",
            "search", "cutflow_reproduction"; empty for the index.
    """
    rdir = REPO / "docs" / "recipes"
    if name and not name.endswith(".md"):
        name += ".md"
    if name and not _NAME_RE.match(name):
        return f"error: invalid recipe name {name!r}"
    path = rdir / (name or "README.md")
    if not path.exists():
        names = sorted(p.stem for p in rdir.glob("*.md") if p.stem != "README")
        return f"error: no recipe '{name}'; available: {', '.join(names)}"
    return path.read_text()


@beta_tool
def read_selection(name: str) -> str:
    """Read a reference selection file (docs/selections/<name>.yaml) for
    selection Mode 1: the cuts in order, per-channel branch substitutions,
    the best-candidate rule, the signal box and, when known, the
    reference cutflow. Apply the cuts exactly as written.

    Args:
        name: file name, e.g. "kstll_reference_ntuple_plots.yaml".
    """
    if not name.endswith(".yaml"):
        name += ".yaml"
    if not _NAME_RE.match(name):
        return f"error: invalid selection file name {name!r}"
    path = REPO / "docs" / "selections" / name
    if not path.exists():
        avail = sorted(p.name for p in path.parent.glob("*.yaml"))
        return f"error: no selection file '{name}'; available: {', '.join(avail)}"
    return path.read_text()


@beta_tool
def read_note_template() -> str:
    """Read the analysis-note rules: the fixed section skeleton (modelled on
    a Belle II paper, plus the agent-specific provenance section) with the
    tables/figures each section must contain, the writing rules (register,
    quality bar, captions, materials header), and the typesetting rules for
    save_note_latex. Call this before writing the note; save_note and
    save_note_latex reject notes that deviate from it."""
    docs = REPO / "docs"
    return ((docs / "note_template.md").read_text() + "\n\n---\n\n"
            + (docs / "note_typesetting.md").read_text())


# --- reference papers (PDF -> Markdown via agent/paperlite) -----------------
# One folder for everything: drop <stem>.pdf into data/papers/; the first
# read converts it into data/papers/<stem>/ (<stem>.md, index.json and the
# figure/table/equation crops), and again whenever the PDF or the converter
# (agent/paperlite/*.py) is newer than that conversion. data/ is gitignored,
# so papers stay local.

PAPER_DEFAULT_BUDGET = 16_000       # default read: outline + results, ~6k tok
PAPER_CHAR_BUDGET = 40_000          # cap for any read_paper result, ~16k tok

# Section triage by heading text. Methodology and results are shown first;
# back matter is listed but never shown unless asked for by name.
_PAPER_SKIP_RE = re.compile(
    r"\b(contents|acknowledg\w*|author contributions?|data availability)\b",
    re.I)
_PAPER_BACK_RE = re.compile(
    r"\b(references|bibliography|appendi(x|ces)|supplement\w*)\b", re.I)
# The budget is filled tier by tier: 0 abstract/results/conclusions (and
# the title-page block, which holds the abstract in JHEP style), 1 the
# selection, signal, backgrounds, fit and systematics, 2 samples,
# simulation, method details and ML inputs/training.
_PAPER_TIER0_RE = re.compile(
    r"\b(abstract|results?|measurements?|conclusions?|summary|"
    r"collaboration)\b", re.I)
_PAPER_TIER1_RE = re.compile(
    r"\b(selection|reconstruct\w*|candidates?|signal|backgrounds?|"
    r"fit\w*|extraction|yields?|cut ?flow|systematic\w*|uncertaint\w*|"
    r"limits?)\b", re.I)
_PAPER_TIER2_RE = re.compile(
    r"\b(method\w*|analysis|strategy|procedures?|event|efficienc\w*|"
    r"calibrat\w*|corrections?|samples?|simulation|data ?sets?|data|control|"
    r"continuum|tag\w*|validation|inputs?|variables?|training|networks?|"
    r"performance|algorithms?|architecture|implementation|identification|"
    r"likelihood)\b", re.I)
# Letters (PRL style) have no section headings and an unheaded reference
# list that starts with "[1] Author ...".
_REF_LIST_START_RE = re.compile(r"^\[1\]\s+\S")
LETTER_BODY_MIN_CHARS = 4000
_MD_HEAD_RE = re.compile(r"^(#{1,6}) (.+)$")
_PAGE_MARK_RE = re.compile(r"^<!-- page (\d+) -->$")
# paperlite sometimes promotes a long numbered list item ("5. Single-variable,
# cut-based ...") to a heading; real numbered headings are short.
_LIST_ITEM_HEAD_RE = re.compile(r"^\d+\.\s+\S.{55,}$")


def _paper_pdf(name: str) -> Path:
    if not name.endswith(".pdf"):
        name += ".pdf"
    _safe_name(name, ".pdf")
    path = PAPER_DIR / name
    if not path.exists():
        avail = sorted(p.name for p in PAPER_DIR.glob("*.pdf"))
        raise FileNotFoundError(
            f"no paper '{name}' in data/papers/; available: "
            f"{', '.join(avail) or '(none — put the PDF in data/papers/)'}")
    return path


_PAPERLITE_SRC = Path(__file__).resolve().parent / "paperlite"


def _paper_converted(pdf: Path) -> Path:
    """Return data/papers/<stem>/, converting the PDF first if needed: the
    cache is valid only when both the Markdown and index.json exist and are
    newer than the PDF and than the converter's own source (a fix to
    agent/paperlite reconverts each paper on its next read; a conversion
    interrupted between the two writes, or a deleted index.json, also
    triggers a fresh conversion)."""
    out = PAPER_DIR / pdf.stem
    cached = [out / f"{pdf.stem}.md", out / "index.json"]
    stamp = max([pdf.stat().st_mtime]
                + [p.stat().st_mtime for p in _PAPERLITE_SRC.glob("*.py")])
    if not all(f.exists() and f.stat().st_mtime >= stamp for f in cached):
        try:
            import pymupdf
            from .paperlite import convert
        except ImportError:
            raise RuntimeError("read_paper needs PyMuPDF: "
                               "pip install 'pymupdf>=1.24'") from None
        pymupdf.TOOLS.mupdf_display_errors(False)
        convert(str(pdf), PAPER_DIR)
    return out


def _paper_sections(md_text: str) -> list[dict]:
    """Split the Markdown at every heading. Each chunk gets a class:
    'priority' with a tier (0: abstract/results/conclusions, 1: selection,
    signal, backgrounds, fit, systematics, 2: samples, simulation, method
    details), 'skip' (contents, acknowledgements), 'back'
    (references, appendices, supplemental material and everything after
    them) or 'other'. Subsections with no keyword of their own inherit
    their parent's class and tier. Text before the first heading is the
    abstract, or for a letter without headings the whole main text: both
    are tier 0. An unheaded "[1] ..." reference list starts back matter."""
    sections, cur, page = [], None, 1
    stack: list[tuple[int, str, int]] = []     # (level, class, tier) parents
    back = False

    def start(level, title, cls, tier, line):
        nonlocal cur
        cur = {"level": level, "title": title, "class": cls, "tier": tier,
               "page": page, "lines": [line]}
        sections.append(cur)

    for line in md_text.splitlines():
        if m := _PAGE_MARK_RE.match(line):
            page = int(m.group(1))
        h = _MD_HEAD_RE.match(line)
        if h and _LIST_ITEM_HEAD_RE.match(h.group(2).strip()):
            line, h = h.group(2).strip(), None  # keep it as body text
        if h and len(h.group(1)) > 1:          # level 1 is the paper title
            level, title = len(h.group(1)), h.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            if _PAPER_BACK_RE.search(title):
                back = True
            tier = -1
            if back:
                cls = "back"
            elif _PAPER_SKIP_RE.search(title):
                cls = "skip"
            elif _PAPER_TIER0_RE.search(title):
                cls, tier = "priority", 0
            elif _PAPER_TIER1_RE.search(title):
                cls, tier = "priority", 1
            elif _PAPER_TIER2_RE.search(title):
                cls, tier = "priority", 2
            elif stack:
                cls, tier = stack[-1][1], stack[-1][2]
            else:
                cls = "other"
            stack.append((level, cls, tier))
            start(level, title, cls, tier, line)
        elif not back and _REF_LIST_START_RE.match(line):
            back = True
            stack = [(2, "back", -1)]
            start(2, "References (unheaded list)", "back", -1, line)
        elif cur is None:
            if line.startswith("# "):
                continue                        # title, shown in the header
            start(2, "(front matter)", "priority", 0, line)
        else:
            cur["lines"].append(line)
    for s in sections:
        s["text"] = "\n".join(s["lines"]).strip()
        if s["title"] == "(front matter)":
            s["title"] = ("(main text, no section headings)"
                          if len(s["text"]) >= LETTER_BODY_MIN_CHARS
                          else "(front matter: abstract)")
    return sections


# Locator: where the paper states its selection. A pattern match over the
# converted text for "variable op value [unit]" and windows, plus tables
# and numbered equations about selection/variables. Stored in index.json
# under "locator" so later runs (and students) get it without re-scanning.
_NUM = r"(?:[−\-]\s?)?\d+(?:\.\d+)?(?!\.?\d)"
# GeV, GeV/c, GeV/c^{2}, GeV^{2}, GeV^{2}/c^{4}
_UNIT = (r"(?:\s*(?:GeV|MeV|keV|TeV)(?:\^\{\d\})?(?:\s*/\s*c(?:\^\{\d\})?)?"
         r"|\s*(?:rad|mrad|cm|mm|µm|ps|ns|%)|\s?°)?")
_OPER = r"(?:\|[^|\n]{1,40}\||[∆Δ]?[^\W\d_][^\s,;:()]*(?:\([^)\s]{1,12}\))?)"
_CMP = r"(?:<|>|≤|≥|⩽|⩾)"
_CUT_RES = [
    re.compile(rf"(?<![\w}}])({_NUM}{_UNIT}\s*{_CMP}\s*{_OPER}\s*{_CMP}\s*{_NUM}{_UNIT})"),
    re.compile(rf"(?<![\w}}|/])({_OPER}\s*{_CMP}\s*{_NUM}{_UNIT})"),
    re.compile(rf"(?<![\w}}|/])({_OPER}\s*∈\s*\[\s*{_NUM}\s*,\s*{_NUM}\s*\]{_UNIT})"),
]
_SEL_CAPTION_RE = re.compile(
    r"\b(selection|requirements?|criteria|cuts?|variables?|cutflow|"
    r"efficienc\w*|windows?|vetoe?s?)\b", re.I)
LOCATOR_VERSION = 4


def _looks_like_variable(v: str) -> bool:
    """R_{2}, M_{bc}, m(Kπ), |∆E|, E_{tag}^{CM}, Mbc yes; "B", "against" no."""
    if v.count("{") != v.count("}") or v.count("(") != v.count(")"):
        return False                            # "p⃗}": broken vector markup
    if re.search(r"[_^(|∆Δ]|[^\x00-\x7f]", v):
        return True
    return bool(re.fullmatch(r"(?=.*[A-Z])[A-Za-z]{2,4}\d*", v))


def _cut_variable(cut: str) -> str:
    s = re.sub(rf"^{_NUM}{_UNIT}\s*{_CMP}\s*", "", cut)
    return re.split(rf"\s*(?:{_CMP}|∈)", s, 1)[0].strip()


def _paper_locator(md_text: str, index: dict) -> dict:
    cuts: dict[str, dict] = {}
    by_section: dict[str, dict] = {}
    page, section, back = 1, "(front matter)", False
    for line in md_text.splitlines():
        if m := _PAGE_MARK_RE.match(line):
            page = int(m.group(1))
            continue
        h = _MD_HEAD_RE.match(line)
        if h and not _LIST_ITEM_HEAD_RE.match(h.group(2).strip()):
            section = ("(text before the first heading)" if len(h.group(1)) == 1
                       else h.group(2).strip())
            # skip reference lists only: supplemental material and
            # appendices after them often list variables and cuts
            back = bool(re.search(r"\b(references|bibliography)\b",
                                  section, re.I))
            continue
        if _REF_LIST_START_RE.match(line):
            back = True                         # unheaded reference list
        if back and not re.match(r"^\[\d+\]\s", line) and len(line) > 300:
            back = False                        # prose after the list ends it
        if back or line.startswith(("|", "```", "![")):
            continue                            # references, tables, images
        taken: list[tuple[int, int]] = []      # spans of two-sided windows
        for rx in _CUT_RES:
            for m in rx.finditer(line):
                a, b = m.span(1)
                if any(a < tb and ta < b for ta, tb in taken):
                    continue                    # one side of a window
                taken.append((a, b))
                cut = re.sub(r"\s+", " ", m.group(1)).strip()
                cut = re.sub(r"^([−\-]) (\d)", r"\1\2", cut)
                if not _looks_like_variable(_cut_variable(cut)):
                    continue                    # "38.1 > 0.75", "B > 0.0"
                c = cuts.setdefault(cut, {"cut": cut, "pages": [],
                                          "sections": []})
                if page not in c["pages"]:
                    c["pages"].append(page)
                if section not in c["sections"]:
                    c["sections"].append(section)
                s = by_section.setdefault(section, {"section": section,
                                                    "pages": [], "n": 0})
                s["n"] += 1
                if page not in s["pages"]:
                    s["pages"].append(page)
    variables = []
    for c in cuts.values():
        v = _cut_variable(c["cut"])
        if v not in variables:
            variables.append(v)
    tables = [{"label": r["label"], "page": r["page"], "file": r.get("file"),
               "caption": r.get("caption", "")[:160]}
              for r in index.get("tables") or []
              if _SEL_CAPTION_RE.search(r.get("caption", ""))]
    equations = [{"numbers": r.get("numbers"), "page": r["page"],
                  "file": r.get("file"), "text": r.get("text", "")[:160]}
                 for r in index.get("equations") or [] if r.get("numbers")]
    return {"version": LOCATOR_VERSION,
            "note": "pattern-matched from the converted text; verify "
                    "against the paper before using a value",
            "sections": sorted(by_section.values(), key=lambda s: -s["n"]),
            "cuts": list(cuts.values()), "variables": variables,
            "tables": tables, "equations": equations}


def _paper_index(out: Path, stem: str) -> dict:
    """index.json, with the locator added (and saved) if missing/outdated."""
    import json
    ix_path = out / "index.json"
    index = json.loads(ix_path.read_text(encoding="utf-8"))
    if (index.get("locator") or {}).get("version") != LOCATOR_VERSION:
        md_text = (out / f"{stem}.md").read_text(encoding="utf-8")
        index["locator"] = _paper_locator(md_text, index)
        ix_path.write_text(json.dumps(index, indent=1, ensure_ascii=False),
                           encoding="utf-8")
    return index


def _locator_text(loc: dict, max_cuts: int = 30) -> str:
    def pages(ps):
        ps = sorted(ps)
        return f"p{ps[0]}" if len(ps) == 1 else f"p{ps[0]}–{ps[-1]}" \
            if ps == list(range(ps[0], ps[-1] + 1)) else \
            "p" + ", ".join(map(str, ps))
    out = ["Where the selection is stated (pattern-matched; verify values "
           "in the paper):"]
    if loc["sections"]:
        out.append("- sections with the most requirements: " + "; ".join(
            f"{s['section']} ({s['n']} on {pages(s['pages'])})"
            for s in loc["sections"][:4]))
    if loc["variables"]:
        out.append("- variables cut on: " + ", ".join(loc["variables"][:25]))
    if loc["cuts"]:
        shown = loc["cuts"][:max_cuts]
        out.append("- requirements: " + "; ".join(
            f"{c['cut']} ({pages(c['pages'])})" for c in shown)
            + (f"; ... {len(loc['cuts']) - max_cuts} more in index.json"
               if len(loc["cuts"]) > max_cuts else ""))
    if loc["tables"]:
        out.append("- selection/variable tables: " + "; ".join(
            f"{t['label']} (p{t['page']})" for t in loc["tables"]))
    if loc["equations"]:
        out.append("- numbered equations (definitions): " + "; ".join(
            f"({', '.join(e['numbers'])}) p{e['page']}"
            for e in loc["equations"][:15]))
    if len(out) == 1:
        out.append("- no cut-like requirements found in the text")
    return "\n".join(out)


def _paper_header(index: dict, stem: str, sections: list[dict]) -> str:
    rel = f"data/papers/{stem}"
    out = [f"# {index.get('title') or stem}",
           f"source: {rel}.pdf, {index.get('pages', '?')} pages; Markdown "
           f"{rel}/{stem}.md; crops under {rel}/ (paths below are relative "
           f"to it)", "", "Sections ([shown] / [partly shown] / "
           "[method, ask by name] / [details, ask by name] / [ask by name] / "
           "[back matter] / [skipped]); read any of them with "
           "read_paper(name, section=\"A; B\") or pages=\"3-6\":"]
    for s in sections:
        out.append(f"{'  ' * max(s['level'] - 2, 0)}- {s['title']} "
                   f"(p{s['page']}, {len(s['text']):,} chars) "
                   f"[{s['status']}]")
    if index.get("locator"):
        out.append("\n" + _locator_text(index["locator"]))
    for kind in ("figures", "tables"):
        items = index.get(kind) or []
        if items:
            out.append(f"\n{kind.capitalize()}:")
            for r in items:
                cap = r.get("caption", "")
                cap = cap if len(cap) <= 90 else cap[:87] + "..."
                out.append(f"- {r['label']} (p{r['page']}, "
                           f"{r.get('file') or 'no crop'}): {cap}")
    return "\n".join(out)


def _page_range(pages: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*", pages)
    if not m:
        raise ValueError(f"invalid page range {pages!r} (use e.g. '5' or '3-6')")
    lo = int(m.group(1))
    return lo, int(m.group(2) or lo)


def _clip(text: str, budget: int, hint: str) -> str:
    if len(text) <= budget:
        return text
    return (text[:budget].rsplit("\n", 1)[0]
            + f"\n\n[... truncated at {budget:,} chars; {hint}]")


@beta_tool
def read_paper(name: str = "", section: str = "", pages: str = "") -> str:
    """Read a published paper (a PDF the student put in data/papers/) as
    Markdown. Use it at the PLAN stage to take the variables, selection
    windows, background treatment and systematics directly from the
    analysis you follow (read_references has only curated summaries).

    Call with no name to list the available papers. With only a name you
    get a short first view (~6k tokens): the outline, the figure/table
    list with crop paths, and the abstract, results and conclusions (a
    letter without section headings is shown as its main text, as far as
    it fits). The method sections (selection, signal, backgrounds, fit,
    systematics) are tagged [method, ask by name] and named in a ready
    "Next:" call; read only the ones you need.
    The outline also says where the selection is stated: the variables
    cut on, each requirement found in the text with its pages, and the
    selection/variable tables and numbered equations (pattern-matched, so
    confirm a value in the paper before using it; the full list is in
    data/papers/<stem>/index.json under "locator").
    Other sections (introduction, theory, detector, discussion) and back
    matter (references, appendices, supplemental material) are listed but
    not shown: ask for one
    with section="<heading text>", or for pages with pages="3-6".
    Numbered equations appear as image links; their text is in index.json.
    To look at a figure, table or equation crop, use view_figure.

    Args:
        name: PDF file name in data/papers/, with or without .pdf;
            empty to list the papers.
        section: case-insensitive part of a heading, e.g. "Appendix A";
            several separated by ";" ("III. EVENT; VI. SYST"). Returns
            each section with its subsections.
        pages: page or page range, e.g. "7" or "3-6".
    """
    import json
    if not name:
        pdfs = sorted(PAPER_DIR.glob("*.pdf"))
        if not pdfs:
            return ("no papers yet: the student must put the PDFs in "
                    "data/papers/ (e.g. the arXiv PDF of the analysis you "
                    "follow); use web_search meanwhile")
        lines = ["Papers in data/papers/:"]
        for p in pdfs:
            ix = PAPER_DIR / p.stem / "index.json"
            title = (json.loads(ix.read_text()).get("title", "")
                     if ix.exists() else "(not converted yet)")
            lines.append(f"- {p.name}: {title}")
        return "\n".join(lines)
    try:
        pdf = _paper_pdf(name)
        out = _paper_converted(pdf)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        return f"error: {e}"
    except Exception as e:                      # a PDF the converter chokes on
        return f"error: converting {name!r} failed: {type(e).__name__}: {e}"
    stem = pdf.stem
    md_text = (out / f"{stem}.md").read_text(encoding="utf-8")
    index = _paper_index(out, stem)
    sections = _paper_sections(md_text)

    if pages:
        try:
            lo, hi = _page_range(pages)
        except ValueError as e:
            return f"error: {e}"
        keep, page = [], 1
        for line in md_text.splitlines():
            if m := _PAGE_MARK_RE.match(line):
                page = int(m.group(1))
            if lo <= page <= hi:
                keep.append(line)
        if not keep:
            return f"error: no pages {pages} (paper has {index.get('pages')})"
        return _clip(f"# {index.get('title') or stem}, pages {pages}\n\n"
                     + "\n".join(keep), PAPER_CHAR_BUDGET,
                     "ask for a narrower page range")

    if section:
        parts, notes, done = [], [], set()
        for want in [w.strip() for w in section.split(";") if w.strip()]:
            hits = [i for i, s in enumerate(sections)
                    if want.lower() in s["title"].lower()]
            if not hits:
                notes.append(f"no heading contains {want!r}")
                continue
            i = hits[0]
            if i in done:
                continue
            body = [sections[i]["text"]]
            done.add(i)
            for j in range(i + 1, len(sections)):   # its subsections
                if sections[j]["level"] <= sections[i]["level"]:
                    break
                body.append(sections[j]["text"])
                done.add(j)
            parts.append("\n\n".join(body))
            if len(hits) > 1:
                notes.append(f"other headings matching {want!r}: "
                             + "; ".join(sections[j]["title"]
                                         for j in hits[1:]))
        if not parts:
            return ("error: " + "; ".join(notes) + ". Headings: "
                    + "; ".join(s["title"] for s in sections))
        return (_clip("\n\n".join(parts), PAPER_CHAR_BUDGET,
                      "ask for fewer sections or a page range")
                + "".join(f"\n\n[{n}]" for n in notes))

    base = {"other": "ask by name", "back": "back matter", "skip": "skipped"}
    later = {1: "method, ask by name", 2: "details, ask by name"}
    for s in sections:                          # longest tag: upper bound
        s["status"] = base.get(s["class"]) or later.get(s["tier"],
                                                         "partly shown")
    nxt = _next_read_hint(sections)
    budget = (PAPER_DEFAULT_BUDGET - len(_paper_header(index, stem, sections))
              - len(nxt) - 8)
    body: dict[int, str] = {}
    # within tier 0: abstract first, then summary/conclusion, then the
    # detailed results (output stays in document order)
    def rank(s):
        if re.search(r"abstract|collaboration|front matter|main text",
                     s["title"], re.I):
            return 0
        return 1 if re.search(r"conclusion|summary", s["title"], re.I) else 2
    todo = sorted((i for i, s in enumerate(sections)
                   if s["class"] == "priority" and s["tier"] == 0),
                  key=lambda i: rank(sections[i]))
    for i in todo:                              # whole sections first
        s = sections[i]
        if len(s["text"]) + 2 <= budget:
            body[i], s["status"] = s["text"], "shown"
            budget -= len(s["text"]) + 2
    for i in todo:                              # then the start of the rest
        s = sections[i]
        if i in body:
            continue
        if budget >= 1500:                      # show the start, say where
            note = (f"\n\n[... section continues: read_paper(name, "
                    f"section={s['title'][:60]!r}) or pages=...]")
            head = s["text"][:budget - len(note) - 2]
            head = head.rsplit("\n\n", 1)[0] if "\n\n" in head else head
            body[i], s["status"] = head + note, "partly shown"
            budget -= len(body[i]) + 2
        else:
            s["status"] = "over budget"
    header = _paper_header(index, stem, sections)
    return (header + nxt + "\n\n---\n\n"
            + "\n\n".join(body[i] for i in sorted(body)))


def _next_read_hint(sections: list[dict]) -> str:
    """Ready-made section= calls for the tier-1 and tier-2 sections, naming
    a parent once instead of each of its subsections."""
    covered: set[int] = set()                   # read along with a parent

    def keys(tier):
        out = []
        for i, s in enumerate(sections):
            if i in covered or s["class"] != "priority" or s["tier"] != tier:
                continue
            out.append(s["title"][:60])
            for j in range(i + 1, len(sections)):
                if sections[j]["level"] <= s["level"]:
                    break
                covered.add(j)
        return "; ".join(out[:6])
    lines = []
    if k := keys(1):
        lines.append("Next (selection, signal, backgrounds, fit, "
                     f"systematics): read_paper(name, section={k!r})")
    if k := keys(2):
        lines.append("Details (samples, simulation, method, inputs, "
                     f"training): read_paper(name, section={k!r})")
    return "\n\n" + "\n".join(lines) if lines else ""


FIGURE_MAX_PX = 1568                # API downsizes anything larger anyway
_CROP_PATH_RE = re.compile(r"^(images|tables|equations)/[A-Za-z0-9_.-]+\.png$")
_FIG_REF_RE = re.compile(
    r"^(?P<kind>fig(?:ure)?|tab(?:le)?|eq(?:uation)?|eqn)\.?\s*"
    r"\(?\s*(?P<num>[A-Z]?\d+(?:\.\d+)?[a-z]?|[IVX]+)\s*\)?$", re.I)


def _find_crop(index: dict, figure: str) -> tuple[str, str, list]:
    """Map 'Figure 3' / 'Table II' / 'Eq. (7)' / 'images/fig_3_p5.png' to
    (crop path, caption, other matching labels)."""
    figure = figure.strip()
    if _CROP_PATH_RE.match(figure):
        for kind in ("figures", "tables", "equations"):
            for r in index.get(kind) or []:
                if r.get("file") == figure:
                    return figure, r.get("caption") or r.get("text", ""), []
        return figure, "", []
    m = _FIG_REF_RE.match(figure)
    if not m:
        raise ValueError(f"cannot parse {figure!r}; use e.g. 'Figure 3', "
                         "'Table 2', 'Equation 7' or a crop path from "
                         "read_paper such as 'images/fig_3_p5.png'")
    kind, num = m.group("kind").lower(), m.group("num")
    if kind.startswith("eq"):
        hits = [r for r in index.get("equations") or []
                if num in (r.get("numbers") or [])]
        label = f"Equation ({num})"
        hits = [(r["file"], f"{label}: {r.get('text', '')}") for r in hits]
    else:
        key, word = (("figures", "Figure") if kind.startswith("fig")
                     else ("tables", "Table"))
        label = f"{word} {num}"
        hits = [(r.get("file"), r.get("caption", ""))
                for r in index.get(key) or []
                if r.get("label", "").lower() == label.lower()]
    if not hits:
        raise LookupError(f"no {label} in this paper (see the figure/table "
                          "list from read_paper)")
    if hits[0][0] is None:
        raise LookupError(f"{label} has no crop (the converter could not "
                          "locate it); read the page with read_paper(pages=)")
    return hits[0][0], hits[0][1], [h[0] for h in hits[1:] if h[0]]


@beta_tool
def view_figure(name: str, figure: str):
    """Look at one figure, table or numbered equation of a paper in
    data/papers/ as an image (the crop that read_paper lists). Use it when
    the text is not enough: reading a published distribution or fit,
    checking a table the Markdown rendered badly, or an equation whose
    text is garbled. An equation costs ~0.1k input tokens, a figure or
    table ~0.5-3k, and each stays in the conversation, so look only at
    what you need, one at a time.

    Args:
        name: PDF file name in data/papers/, with or without .pdf.
        figure: "Figure 3", "Table 2", "Equation 7" (also "Fig. 3",
            "Table II", "Eq. (7)"), or a crop path from read_paper such
            as "images/fig_3_p5.png".
    """
    import base64
    try:
        pdf = _paper_pdf(name)
        out = _paper_converted(pdf)
        index = _paper_index(out, pdf.stem)
        rel, caption, others = _find_crop(index, figure)
    except (ValueError, FileNotFoundError, LookupError, RuntimeError) as e:
        return f"error: {e}"
    path = out / rel
    if not path.exists():
        return (f"error: crop {rel} is missing (converted with --no-images?); "
                f"reconvert: python -m agent.paperlite data/papers/{pdf.name}")
    import pymupdf
    pix = pymupdf.Pixmap(str(path))
    if max(pix.width, pix.height) > FIGURE_MAX_PX:
        s = FIGURE_MAX_PX / max(pix.width, pix.height)
        pix = pymupdf.Pixmap(pix, max(1, round(pix.width * s)),
                             max(1, round(pix.height * s)), None)
    png = pix.tobytes("png")
    note = (f"data/papers/{pdf.stem}/{rel} ({pix.width}x{pix.height} px)"
            + (f"\n{caption}" if caption else "")
            + (f"\n[also matching: {', '.join(others)}]" if others else ""))
    return [{"type": "text", "text": note},
            {"type": "image", "source": {
                "type": "base64", "media_type": "image/png",
                "data": base64.b64encode(png).decode("ascii")}}]


_NOTE_SECTIONS = [
    ("introduction", "1 Introduction"),
    ("detector", "2 Detector model and samples"),
    ("selection", "3 Event selection and reconstruction"),
    ("background", "4 Background estimation and suppression"),
    ("yield", "5 Signal yield extraction"),
    ("systematic", "6 Efficiency corrections and systematic uncertainties"),
    ("results", "7 Results and summary"),
    ("discussion", "8 Discussion"),
    ("provenance", "9 Analysis provenance"),
    ("references", "10 References"),
]
_NEEDS_TABLE_OR_FIGURE = {"detector", "selection", "background", "yield",
                          "systematic", "results"}


_JARGON_PATTERNS = [
    (r"`[^`\n]+`", "code span"),
    (r"(?<!\()\b[\w./-]+\.(root|py|dec|json|txt|tex|md)\b", "file name"),
    (r"\b(data|plots|notes|docs|fastsim|generation|analysis)/[\w./-]*",
     "path"),
    (r"\b(query_ntuple|scan_cut|plot_stacked|plot_variable|fit_templates|"
     r"inspect_ntuple|list_samples|list_branches|make_ntuple|generate_mc|"
     r"generate_continuum|apply_systematics|save_note|read_references|"
     r"read_note_template|best_by|post_selection|group_by|split_by|"
     r"root_files|isSignal|mcErrors|__event__|__run__)\b", "tool/branch name"),
]


def _check_note_register(content: str, heads: list, lines: list) -> list:
    """Technical identifiers in the paper-register part (Abstract and
    sections 1-8). Image embeds are exempt (their link target is a path)."""
    stop = [i for i, l in heads if "provenance" in l.lower()]
    end = stop[0] if stop else len(lines)
    body = "\n".join(lines[:end])
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)   # image embeds
    body = re.sub(r"^#.*$", "", body, flags=re.M)             # headers
    hits = []
    for pat, kind in _JARGON_PATTERNS:
        for m in re.finditer(pat, body):
            tok = m.group(0)
            if tok not in [h[1] for h in hits]:
                hits.append((kind, tok))
    if not hits:
        return []
    shown = ", ".join(f"{t} ({k})" for k, t in hits[:8])
    more = f" and {len(hits) - 8} more" if len(hits) > 8 else ""
    return [f"sections 1-8 must be in paper register (physics names only; "
            f"branch/file/tool names belong in section 9 Analysis "
            f"provenance) but contain: {shown}{more}"]


def _check_table_captions(lines: list) -> list:
    """Every Markdown table must have a 'Table N.' caption line immediately
    above it (table captions go above, figure captions below)."""
    bad = []
    for i, l in enumerate(lines):
        if not (l.startswith("|") and i + 1 < len(lines)
                and re.match(r"^\|\s*:?-", lines[i + 1])):
            continue                      # not a table header row
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        if j < 0 or not re.match(r"^\**\s*Table\s+\d+", lines[j].strip(),
                                 re.I):
            bad.append(i + 1)
    if not bad:
        return []
    return [f"table(s) starting at line(s) {bad[:6]} have no '**Table N.** "
            "...' caption line immediately above them (table captions go "
            "above the table, figure captions below the figure)"]


def _check_note_structure(content: str) -> list:
    """Problems with the note's structure (empty list = conforms)."""
    problems = []
    lines = content.splitlines()
    heads = [(i, l) for i, l in enumerate(lines) if l.startswith("## ")]
    problems += _check_note_register(content, heads, lines)
    problems += _check_table_captions(lines)
    if not re.search(r"^##\s*Abstract", content, re.M):
        problems.append("missing '## Abstract' before section 1")
    pos = []
    for key, title in _NOTE_SECTIONS:
        hit = [i for i, l in heads if key in l.lower()]
        if not hit:
            problems.append(f"missing section '## {title}'")
            pos.append(None)
        else:
            pos.append(hit[0])
    found = [p for p in pos if p is not None]
    if found != sorted(found):
        problems.append("sections are not in the template order")
    for (key, title), start in zip(_NOTE_SECTIONS, pos):
        if start is None or key not in _NEEDS_TABLE_OR_FIGURE:
            continue
        end = min([i for i, _ in heads if i > start] + [len(lines)])
        body = "\n".join(lines[start:end])
        has_table = re.search(r"^\|.*\|\s*$", body, re.M) is not None
        has_fig = "![" in body
        if not (has_table or has_fig):
            problems.append(f"section '{title}' has neither a table nor a figure")
    return problems


@beta_tool
def read_note(name: str) -> str:
    """Read back a previously saved analysis note from notes/, e.g. to
    amend it with a new section before saving it again.

    Args:
        name: file name, e.g. "dsttaunu_note_agent.md".
    """
    path = NOTES_DIR / _safe_name(name, ".md")
    if not path.exists():
        return f"error: notes/{name} does not exist"
    return path.read_text()


@beta_tool
def save_note(name: str, content: str) -> str:
    """Save the final analysis note as a Markdown file under notes/
    (kept out of git). Call this once, as the last step of an analysis,
    with the full note following docs/note_template.md (read it with
    read_note_template): Abstract, then the ten fixed sections 1
    Introduction ... 10 References, sections 2-7 each containing at
    least one table or figure. Non-conforming notes are rejected.

    Args:
        name: file name, e.g. "dsttaunu_bf_note.md".
        content: the complete note in Markdown. Reference plots by their
            paths under plots/ and put every number in a table.
    """
    problems = _check_note_structure(content)
    if problems:
        return ("note REJECTED — it does not follow docs/note_template.md "
                "(call read_note_template): " + "; ".join(problems)
                + ". Fix the structure and call save_note again.")
    NOTES_DIR.mkdir(exist_ok=True)
    out = NOTES_DIR / _safe_name(name, ".md")
    # web_search results carry <cite index="..."> markup; it must not leak
    # into the note (keep the quoted text, drop the tags)
    content = re.sub(r"\(?<?cite index=\"[^\"]*\">", "", content)
    content = content.replace("</cite>", "")
    out.write_text(content)
    return f"wrote notes/{out.name} ({len(content)} chars)"




BRANCH_LABELS = {
    "m_visible": r"$m(K\pi)$ [GeV]",
    "mbc": r"$M_{\mathrm{bc}}$ [GeV]",
    "delta_e": r"$\Delta E$ [GeV]",
    "m_ll": r"$m(\ell\ell)$ [GeV]",
    "m_d0": r"$m(K\pi)$ [GeV]",
    "delta_m": r"$\Delta m$ [GeV]",
    "r2": r"$R_2$",
    "e_tag_cm": r"$E_{\mathrm{tag}}^{\mathrm{CM}}$ [GeV]",
    "m2miss": r"$m^2_{\mathrm{miss}}$ [GeV$^2$]",
    "q2": r"$q^2$ [GeV$^2$]",
    "p_lep_cm": r"$p^{*}_{\ell}$ [GeV]",
}


@beta_tool
def plot_stacked(root_files: list[str], weights: list[float], variable: str,
                 output_name: str, selection: str = "1 == 1",
                 x_min: float = 0.0, x_max: float = 10.0, n_bins: int = 40,
                 cut_lines: list[float] | None = None,
                 sample_labels: list[str] | None = None,
                 x_label: str = "", log_y: bool = False,
                 split_by: str = "",
                 split_labels: list[str] | None = None,
                 best_by: str = "", post_selection: str = "") -> str:
    """Publication-style stacked histogram of one variable with optional
    vertical cut lines. Use this for the note figures: preselection
    windows, discriminating variables, control regions. The stack is
    split, in order of preference: by the values of `split_by` (any
    branch, e.g. isSignal or a truth code); else by this framework's
    true_mode x lepton truth when present; else one component per input
    sample (files sharing a sample_label are merged).

    Args:
        root_files: ntuple files in data/ forming the dataset.
        weights: per-file luminosity weights (same length as root_files).
        variable: branch to plot.
        output_name: output PNG under plots/.
        selection: numpy boolean expression applied first.
        x_min: lower histogram edge.
        x_max: upper histogram edge.
        n_bins: number of bins.
        cut_lines: optional x positions for dashed cut indicators.
        sample_labels: legend labels for the per-file stacks (no-truth
            ntuples only; same length/order as root_files; matplotlib
            mathtext allowed). Default: the file names.
        x_label: x-axis label (mathtext allowed); common branches get a
            physics label with units automatically.
        log_y: log y scale — use it whenever components differ by orders
            of magnitude, so the small ones stay visible.
        split_by: optional branch name to split the stack by its values
            (e.g. "isSignal"); values are pooled across all files.
        split_labels: optional legend labels for split_by values, as
            "value=label" strings, e.g. ["1=signal", "0=background"].
        best_by: optional expression (e.g. "abs(deltaE)"): keep one
            candidate per event, the lowest, among those passing the
            selection.
        post_selection: optional expression applied after the
            best-candidate choice (e.g. a signal box).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if len(weights) != len(root_files):
        return "error: weights must match root_files"
    if sample_labels and len(sample_labels) != len(root_files):
        return "error: sample_labels must match root_files"
    comps = {0: ("other $B$ decays", "#bdbdbd"),
             2: (r"$B \to D^{*}\ell\nu$", "#64b5f6"),
             3: (r"continuum $q\bar q$", "#c9a227"),
             None: ("fake lepton", "#8d6e63"),
             1: (r"signal", "crimson")}
    file_colors = ["#bdbdbd", "#64b5f6", "#c9a227", "#8d6e63", "crimson",
                   "#7e57c2", "#26a69a", "#ef6c00"]
    bins = np.linspace(x_min, x_max, n_bins + 1)
    vals, ws, labs, cols = [], [], [], []
    have_truth = (not split_by) and all("true_mode" in _branches(rf)
                                        for rf in root_files)
    if split_by:
        lab_map = {}
        for item in (split_labels or []):
            k, _, v = item.partition("=")
            lab_map[float(k)] = v
        pooled: dict = {}
        for rf, wt in zip(root_files, weights):
            t = _load_for(rf, selection, variable, split_by, best_by or "", post_selection or "")
            m = _best_per_event(t, _apply_cut(t, selection), best_by, _event_key(t, rf))
            if post_selection:
                m = m & _apply_cut(t, post_selection)
            keyv = t[split_by][m]
            for val in np.unique(keyv[~np.isnan(keyv)] if keyv.dtype.kind == "f" else keyv):
                sel = m.copy()
                sel[m] = keyv == val
                g = pooled.setdefault(float(val), [0.0, [], []])
                g[0] += float(sel.sum() * wt)
                g[1].append(t[variable][sel])
                g[2].append(np.full(int(sel.sum()), wt))
        ordered = sorted(pooled.items(), reverse=True, key=lambda kv: kv[1][0])
        for i, (val, (_, v, w)) in enumerate(ordered[:8]):
            vals.append(np.concatenate(v))
            ws.append(np.concatenate(w))
            labs.append(lab_map.get(val, f"{split_by} = {val:g}"))
            cols.append(file_colors[i % len(file_colors)])
    elif have_truth:
        for mode, (lab, col) in comps.items():
            v, w = [], []
            for rf, wt in zip(root_files, weights):
                t = _load_for(rf, selection, variable, "true_mode", "lep_true_pid", best_by or "", post_selection or "")
                m = _best_per_event(t, _apply_cut(t, selection), best_by, _event_key(t, rf))
                if post_selection:
                    m = m & _apply_cut(t, post_selection)
                lep_ok = np.isin(np.abs(t.get("lep_true_pid",
                                              t["true_mode"] * 0 + 13)),
                                 (11, 13))
                if mode is None:
                    m = m & ~lep_ok
                else:
                    m = m & (t["true_mode"] == mode) & lep_ok
                v.append(t[variable][m])
                w.append(np.full(int(m.sum()), wt))
            if v and sum(len(x) for x in v):
                vals.append(np.concatenate(v))
                ws.append(np.concatenate(w))
                labs.append(lab)
                cols.append(col)
    else:
        # no true_mode branch (exclusive ntuples): the truth label is the
        # sample itself, so stack one component per input file, largest
        # yield at the bottom, labeled by the file name
        groups = {}  # label -> [yield, values, weights] (files merged)
        for i, (rf, wt) in enumerate(zip(root_files, weights)):
            t = _load_for(rf, selection, variable, best_by or "", post_selection or "")
            m = _best_per_event(t, _apply_cut(t, selection), best_by, _event_key(t, rf))
            if post_selection:
                m = m & _apply_cut(t, post_selection)
            lab = sample_labels[i] if sample_labels else Path(rf).stem
            g = groups.setdefault(lab, [0.0, [], []])
            g[0] += float(m.sum() * wt)
            g[1].append(t[variable][m])
            g[2].append(np.full(int(m.sum()), wt))
        ordered = sorted(groups.items(), reverse=True, key=lambda kv: kv[1][0])
        for i, (lab, (_, v, w)) in enumerate(ordered):
            v = np.concatenate(v)
            if len(v):
                vals.append(v)
                ws.append(np.concatenate(w))
                labs.append(lab)
                cols.append(file_colors[i % len(file_colors)])
    PLOT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    if vals:
        ax.hist(vals, bins=bins, weights=ws, stacked=True,
                color=cols, label=labs)
    for x in (cut_lines or []):
        ax.axvline(x, color="k", ls="--", lw=1.2)
    ax.set_xlabel(x_label or BRANCH_LABELS.get(variable, variable))
    ax.set_ylabel("candidates / bin (weighted)")
    if log_y:
        ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = PLOT_DIR / _safe_name(output_name, ".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return f"wrote plots/{out.name}"


@beta_tool
def fit_templates(data_files: list[str], weights: list[float], variable: str,
                  signal_selection: str, output_name: str,
                  selection: str = "1 == 1",
                  x_min: float = -2.0, x_max: float = 10.0, n_bins: int = 24,
                  split_by_flavor: bool = True,
                  bkg_syst: float = 0.10,
                  lumi_projection: bool = False,
                  dataset_lumi_invab: float = 0.000906,
                  channels: list[str] | None = None,
                  best_by: str = "", post_selection: str = "") -> str:
    """Generic binned maximum-likelihood template fit (pyhf + MINUIT) of
    mu x S + B in one variable. S is the truth-labeled signal component of
    the dataset (signal_selection), B is everything else; per-bin background
    uncertainties are MC statistics (+) bkg_syst x B. With
    split_by_flavor, the electron and muon channels are fit simultaneously
    sharing mu (the practice of the published analyses). Returns mu with
    its uncertainty, per-channel standalone fits, and writes the post-fit
    plot. Multiply mu by the generator-truth BF to quote a branching
    fraction.

    Args:
        data_files: ntuple files in data/ forming the dataset.
        weights: per-file luminosity weights (same length as data_files).
        variable: branch to histogram, e.g. "m2miss".
        signal_selection: truth expression defining S, e.g.
            "(true_mode==1) & (abs(lep_true_pid)==13)"; for exclusive
            ntuples without true_mode, use the sample label instead,
            e.g. "mode_id == 1".
        output_name: post-fit PNG name under plots/.
        selection: preselection applied to everything.
        x_min: histogram lower edge.
        x_max: histogram upper edge.
        n_bins: number of bins.
        split_by_flavor: simultaneous e/mu channels sharing mu, using
            the lep_flavor branch of this framework's ntuples (ignored
            when the files have no such branch).
        channels: generic alternative: a list of "name=selection"
            strings defining the simultaneous channels, e.g.
            ["e=e1_B0_E > 0", "mu=mu1_B0_E > 0"] or
            ["ee=lep_flavor == 11", "mumu=lep_flavor == 13"]; each file
            contributes to a channel only where the branches exist.
        best_by: optional expression (e.g. "abs(deltaE)"): keep one
            candidate per event, the lowest, among those passing the
            selection (and the channel selection), before histogramming.
        post_selection: optional expression applied after the
            best-candidate choice.
        bkg_syst: relative background normalization uncertainty per bin.
        lumi_projection: also compute the statistical-only Asimov expected
            precision at 0.1, 0.36, 1, 5 and 50 ab^-1 (background shapes
            treated as known) and save a projection plot.
        dataset_lumi_invab: integrated luminosity of the dataset in ab^-1.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyhf
    if len(weights) != len(data_files):
        return "error: weights must match data_files"
    bins = np.linspace(x_min, x_max, n_bins + 1)
    floor = 1e-3

    def build(chan_sel):
        S = np.zeros(n_bins); B = np.zeros(n_bins)
        Bv = np.zeros(n_bins); D = np.zeros(n_bins)
        for rf, wt in zip(data_files, weights):
            if chan_sel:
                needed = set(_known_free_symbols([chan_sel]))
                if not needed <= set(_branches(rf)):
                    continue  # this file has no such channel
            t = _load_for(rf, selection, signal_selection, variable, chan_sel or "", best_by or "", post_selection or "")
            m = _apply_cut(t, selection)
            if chan_sel:
                m = m & _apply_cut(t, chan_sel)
            m = _best_per_event(t, m, best_by, _event_key(t, rf))
            if post_selection:
                m = m & _apply_cut(t, post_selection)
            is_sig = m & _apply_cut(t, signal_selection)
            S += wt * np.histogram(t[variable][is_sig], bins=bins)[0]
            hb = np.histogram(t[variable][m & ~is_sig], bins=bins)[0]
            B += wt * hb
            Bv += wt * wt * hb
            D += wt * np.histogram(t[variable][m], bins=bins)[0]
        B = np.maximum(B, floor)
        unc = np.maximum(np.sqrt(Bv + (bkg_syst * B) ** 2), floor)
        return S, B, unc, D

    def spec(name, S, B, unc):
        return {"name": name, "samples": [
            {"name": "signal", "data": S.tolist(), "modifiers":
             [{"name": "mu", "type": "normfactor", "data": None}]},
            {"name": "background", "data": B.tolist(), "modifiers":
             [{"name": f"ub_{name}", "type": "shapesys",
               "data": unc.tolist()}]}]}

    pyhf.set_backend("numpy", "minuit")
    if channels:
        chans = [(c.partition("=")[2].strip(), c.partition("=")[0].strip())
                 for c in channels]
    elif split_by_flavor and all("lep_flavor" in _branches(rf)
                                 for rf in data_files):
        chans = [("lep_flavor == 11", "e"), ("lep_flavor == 13", "mu")]
    else:
        chans = [(None, "all")]
    parts = {n: build(f) for f, n in chans}
    model = pyhf.Model({"channels": [spec(n, S, B, u)
                                     for n, (S, B, u, D) in parts.items()]},
                       poi_name="mu")
    data = np.concatenate([parts[c][3] for c in model.config.channels]
                          + [model.config.auxdata])
    r = np.asarray(pyhf.infer.mle.fit(data, model, return_uncertainties=True))
    mu, err = r[model.config.poi_index]
    lines = [f"simultaneous fit: mu = {mu:.3f} +- {err:.3f} "
             f"(multiply by the generator-truth BF for the measured BF)"]
    for n, (S, B, u, D) in parts.items():
        m1 = pyhf.Model({"channels": [spec(n + "_solo", S, B, u)]},
                        poi_name="mu")
        r1 = np.asarray(pyhf.infer.mle.fit(
            np.concatenate([D, m1.config.auxdata]), m1,
            return_uncertainties=True))
        lines.append(f"  {n}-only: mu = {r1[m1.config.poi_index][0]:.3f} "
                     f"+- {r1[m1.config.poi_index][1]:.3f}")
    centers = 0.5 * (bins[:-1] + bins[1:])
    width = np.diff(bins)
    fig, axes = plt.subplots(1, len(parts), figsize=(5.6 * len(parts), 4.2),
                             squeeze=False)
    for ax, (n, (S, B, u, D)) in zip(axes[0], parts.items()):
        ax.bar(centers, B, width=width, color="#bdbdbd", label="background")
        ax.bar(centers, mu * S, width=width, bottom=B, color="crimson",
               label=rf"$\mu\times$signal")
        ax.errorbar(centers, D, yerr=np.sqrt(np.maximum(D, 1)), fmt="ko",
                    ms=3, lw=1, label="data")
        ax.set_xlabel(variable)
        ax.set_title(n, fontsize=10)
        ax.set_yscale("log")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    PLOT_DIR.mkdir(exist_ok=True)
    out = PLOT_DIR / _safe_name(output_name, ".png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    lines.append(f"post-fit plot: plots/{out.name}")

    if lumi_projection:
        lumis = np.array([0.1, 0.36, 1.0, 5.0, 50.0])
        S0 = np.concatenate([parts[c][0] for c in model.config.channels])
        B0 = np.concatenate([parts[c][1] for c in model.config.channels])
        rels = []
        for L in lumis:
            k = L / dataset_lumi_invab
            Bk = np.maximum(k * B0, floor)
            mk = pyhf.simplemodels.uncorrelated_background(
                signal=(k * S0).tolist(), bkg=Bk.tolist(),
                bkg_uncertainty=np.maximum(1e-3 * Bk, floor).tolist())
            asimov = np.asarray(mk.expected_data(
                pyhf.tensorlib.astensor([1.0] * (1 + len(B0)))))
            rk = np.asarray(pyhf.infer.mle.fit(asimov, mk,
                                               return_uncertainties=True))
            rels.append(float(rk[mk.config.poi_index][1]))
        lines.append("statistical-only Asimov projection "
                     "(background shape treated as known):")
        for L, r in zip(lumis, rels):
            lines.append(f"  L = {L:g} /ab: expected rel. precision "
                         f"= {r*100:.1f}%")
        figp, axp = plt.subplots(figsize=(5.8, 4.0))
        axp.loglog(lumis, np.array(rels) * 100, "o-", color="#5c7fb8")
        axp.axvline(dataset_lumi_invab, color="gray", ls=":", lw=1)
        axp.set_xlabel(r"integrated luminosity [ab$^{-1}$]")
        axp.set_ylabel(r"expected $\delta\mu/\mu$ [%]")
        axp.grid(alpha=0.3, which="both")
        figp.tight_layout()
        proj = PLOT_DIR / ("projection_" + _safe_name(output_name, ".png"))
        figp.savefig(proj, dpi=150)
        plt.close(figp)
        lines.append(f"projection plot: plots/{proj.name}")
    return "\n".join(lines)


@beta_tool
def save_note_latex(name: str, content: str) -> str:
    """Save the final TYPESET version of an approved note as LaTeX and
    compile it to PDF (xelatex, two passes). Call this only AFTER the
    Markdown note has been accepted by save_note. The content must be a
    complete, compilable .tex document (documentclass article; use
    booktabs tables, numbered figure floats with descriptive captions,
    \tableofcontents, the abstract, and the title block with the
    public-materials disclaimer; figures are available under ../plots/).
    Every table must fit the text width (\\small/\\footnotesize, short
    labels, resizebox or tabularx for wide ones); overfull boxes are
    reported back. Table captions go ABOVE the tabular, figure captions
    BELOW the graphic; floats without a caption are rejected.
    On compile errors the error lines are returned so you can fix the
    LaTeX and call again.

    Args:
        name: file name, e.g. "dsttaunu_note.tex".
        content: the complete LaTeX source.
    """
    caps = _check_latex_captions(content)
    if caps:
        return ("LaTeX REJECTED — fix the floats and call again: "
                + "; ".join(caps))
    NOTES_DIR.mkdir(exist_ok=True)
    out = NOTES_DIR / _safe_name(name, ".tex")
    out.write_text(content)
    for _ in range(2):
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", out.name],
            capture_output=True, text=True, timeout=300, cwd=NOTES_DIR)
    if proc.returncode != 0:
        errs = [l for l in proc.stdout.splitlines() if l.startswith("!")]
        return ("compile FAILED — fix the LaTeX and call again:\n"
                + "\n".join(errs[:10]))
    msg = f"wrote notes/{out.name} and compiled notes/{out.stem}.pdf"
    wide = _overfull_boxes(NOTES_DIR / f"{out.stem}.log")
    if wide:
        msg += (f"\nWARNING: {len(wide)} overfull line(s)/table(s) wider than "
                "the text block: " + "; ".join(wide[:6]) + ". Make the "
                "tables fit (\\small or \\footnotesize, shorter row labels "
                "with abbreviations defined in the caption, "
                "\\resizebox{\\textwidth}{!}{...} or tabularx for wide "
                "ones, p{} columns for long text) and call save_note_latex "
                "again once; if the warning persists after that, accept it.")
    return msg


def _check_latex_captions(tex: str) -> list:
    """Table captions must precede the tabular, figure captions must follow
    the graphic, and every float needs a caption."""
    problems = []
    for kind, inner, where, shown in (
            ("table", r"\\begin\{tabular", "BEFORE", "\\begin{tabular}"),
            ("figure", r"\\includegraphics", "AFTER", "\\includegraphics")):
        envs = re.findall(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}"
                          % (kind, kind), tex, re.S)
        missing, wrong = [], []
        for n, env in enumerate(envs, 1):
            c = env.find("\\caption")
            m = re.search(inner, env)
            if c < 0:
                missing.append(n)
            elif m and ((c > m.start()) if where == "BEFORE"
                        else (c < m.start())):
                wrong.append(n)
        if missing:
            problems.append(f"{kind}(s) {missing} have no \\caption")
        if wrong:
            problems.append(f"{kind}(s) {wrong}: \\caption must come {where} "
                            f"{shown} ({kind} captions go "
                            f"{'above' if where == 'BEFORE' else 'below'})")
    return problems


def _overfull_boxes(log_path, min_pt: float = 10.0) -> list:
    """'Overfull \\hbox (Npt too wide)' entries wider than min_pt."""
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return []
    out = []
    for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*",
                         text):
        if float(m.group(1)) >= min_pt:
            where = re.search(r"lines? ([\d-]+)", m.group(0))
            out.append(f"{float(m.group(1)):.0f}pt at lines "
                       f"{where.group(1) if where else '?'}")
    return out


def _systematics_table(table: str) -> dict:
    import json
    return json.loads((SYST_DIR / _safe_name(table, ".json")).read_text())


@beta_tool
def apply_systematics(table: str, mode: str, value: float, stat: float,
                      evaluated: dict[str, float] | None = None) -> str:
    """Attach systematic uncertainties to a result, from a published
    systematics table (systematics/*.json) plus any sources you evaluated
    yourself on MC. Returns the result with stat and syst uncertainties and
    a Markdown breakdown table (with the origin of every entry) to put in
    the note. Sources are combined in quadrature; tracking is 0.3% per
    charged track added linearly, as in the published analysis.

    Args:
        table: table file in systematics/, e.g. "belle2_kstll_2206.05946.json".
        mode: decay-mode key in that table (an unknown key lists the valid ones).
        value: central value of the result, e.g. a branching fraction.
        stat: its statistical uncertainty, in the same units.
        evaluated: optional relative uncertainties in percent that you
            evaluated yourself on MC, keyed by source id (e.g.
            {"pdf_shape": 0.7}). Allowed only for sources marked
            mc_evaluable in the table; they replace the published values.
    """
    from math import sqrt
    data = _systematics_table(table)
    modes, sources = data["modes"], data["sources"]
    if mode not in modes:
        return (f"error: unknown mode {mode!r}; valid modes: "
                + ", ".join(modes))
    evaluated = evaluated or {}
    bad = [k for k in evaluated
           if not sources.get(k, {}).get("mc_evaluable")]
    if bad:
        ok = [k for k, s in sources.items() if s.get("mc_evaluable")]
        return (f"error: {bad} cannot be replaced by an MC evaluation; "
                f"mc_evaluable sources are {ok}")
    m = modes[mode]
    rows, up2, dn2 = [], 0.0, 0.0
    for sid in m["sources"]:
        s = sources[sid]
        if "per_track" in s:
            up = dn = s["per_track"] * m["n_tracks"]
            origin = (f"published ({s['per_track']}% x {m['n_tracks']} "
                      "tracks, linear)")
        elif sid in evaluated:
            up = dn = float(evaluated[sid])
            origin = "evaluated on MC (this analysis)"
        else:
            up, dn = s["up"], s.get("down", s["up"])
            origin = "published" + (" — placeholder" if s.get("placeholder")
                                    else "")
        up2, dn2 = up2 + up * up, dn2 + dn * dn
        rows.append(f"| {s['label']} | +{up:.2g} | -{dn:.2g} | {origin} |")
    tot_up, tot_dn = sqrt(up2), sqrt(dn2)
    lines = [
        f"{mode}: {value:.4g} ± {stat:.2g} (stat) "
        f"+{value * tot_up / 100:.2g} -{value * tot_dn / 100:.2g} (syst)",
        f"total syst: +{tot_up:.2g}% / -{tot_dn:.2g}% "
        f"(source: {data['citation']})",
        "",
        "| Source | + (%) | - (%) | Origin |",
        "|---|---|---|---|",
        *rows,
        f"| **Total** | +{tot_up:.2g} | -{tot_dn:.2g} | quadrature |",
    ]
    placeholders = [sources[sid]["label"] for sid in m["sources"]
                    if sources[sid].get("placeholder") and sid not in evaluated]
    if placeholders:
        lines.append("")
        lines.append("Placeholders (published values for a different "
                     "selection; state this in the note): "
                     + ", ".join(placeholders))
    return "\n".join(lines)


ANALYSIS_TOOLS = [read_references, read_paper, view_figure, read_recipe,
                  read_selection, read_note_template, list_samples,
                  inspect_ntuple, list_branches, list_decay_modes, generate_mc,
                  generate_continuum, make_ntuple, query_ntuple,
                  plot_variable, plot_stacked, scan_cut, train_mva, fit_templates,
                  apply_systematics, read_note, save_note, save_note_latex]
