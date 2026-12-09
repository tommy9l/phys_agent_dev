"""Offline tests: no API calls, no MC generation. Run with
`python -m pytest tests/` (or `python tests/test_offline.py`)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import runner, tools  # noqa: E402

TABLE = "belle2_kstll_2206.05946.json"


def _call(tool, **kw):
    return tool.call(kw)


def test_systematics_kst0_mumu_total():
    out = _call(tools.apply_systematics, table=TABLE, mode="B0_Kst0_Kpi_mumu",
                value=1.19e-6, stat=0.31e-6)
    # quadrature of the published entries for this mode (upper ends):
    up = np.sqrt(0.4**2 + 2.5**2 + 1.9**2 + 1.2**2 + 1.7**2 + 0.5**2
                 + 1.0**2 + 1.0**2 + 1.2**2 + 2.9**2)
    dn = np.sqrt(0.4**2 + 2.5**2 + 0.8**2 + 1.2**2 + 1.7**2 + 0.5**2
                 + 1.0**2 + 1.0**2 + 1.2**2 + 2.9**2)
    assert f"+{up:.2g}%" in out and f"-{dn:.2g}%" in out, out
    assert "Tracking | +1.2" in out          # 0.3% x 4 tracks
    assert "MVA selection" in out and "placeholder" in out.lower()


def test_systematics_tracking_rule_and_modes():
    out = _call(tools.apply_systematics, table=TABLE, mode="Bp_Kstp_KSpi_ee",
                value=1.0, stat=0.1)
    assert "Tracking | +1.5" in out          # 5 tracks incl. K_S daughters
    assert "K_S identification" in out and "Electron identification" in out
    assert "Kaon identification" not in out
    out = _call(tools.apply_systematics, table=TABLE, mode="nope",
                value=1.0, stat=0.1)
    assert out.startswith("error: unknown mode")


def test_systematics_mc_evaluated_override():
    out = _call(tools.apply_systematics, table=TABLE, mode="B0_Kst0_Kpi_ee",
                value=1.0, stat=0.1, evaluated={"pdf_shape": 0.3})
    assert "evaluated on MC" in out
    bad = _call(tools.apply_systematics, table=TABLE, mode="B0_Kst0_Kpi_ee",
                value=1.0, stat=0.1, evaluated={"n_bb": 0.1})
    assert bad.startswith("error:")          # global entries stay published


def test_tree_autodetect_subdir_and_empty_selection():
    import uproot
    with tempfile.TemporaryDirectory() as d:
        old = tools.DATA_DIR
        tools.DATA_DIR = Path(d)
        try:
            (Path(d) / "kekcc").mkdir()
            with uproot.recreate(Path(d) / "kekcc" / "b2.root") as f:
                f["ntuple"] = {"Mbc": np.array([5.27, 5.21, 5.28]),
                               "B_rank": np.array([1, 2, 1])}
            out = _call(tools.query_ntuple, root_file="kekcc/b2.root")
            assert "total: 3" in out and "pass: 3" in out, out
            out = _call(tools.query_ntuple, root_file="kekcc/b2.root",
                        selection="(Mbc > 5.26) & (B_rank == 1)")
            assert "pass: 2" in out, out
            assert "Mbc" in _call(tools.list_branches,
                                  root_file="kekcc/b2.root")
            for bad in ("../x.root", "/etc/x.root", "kekcc//b2.root",
                        "kekcc/b2.txt"):
                try:
                    tools._data_path(bad)
                except ValueError:
                    continue
                raise AssertionError(f"accepted {bad!r}")
        finally:
            tools.DATA_DIR = old


def test_usage_cost_counts_cache_and_reviewer():
    u = runner.Usage()
    u.add("claude-sonnet-5", SimpleNamespace(
        input_tokens=1_000_000, output_tokens=100_000,
        cache_creation_input_tokens=1_000_000,
        cache_read_input_tokens=10_000_000, server_tool_use=None))
    u.add("claude-sonnet-5", SimpleNamespace(   # a reviewer call
        input_tokens=0, output_tokens=0, cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        server_tool_use=SimpleNamespace(web_search_requests=2)))
    # 1M x $2 + 1M x $2.5 (write) + 10M x $0.20 (read) + 0.1M x $10 + 2 x $0.01
    assert abs(u.cost() - (2 + 2.5 + 2 + 1 + 0.02)) < 1e-9
    assert "2 calls" in u.report(5)


def test_note_structure_check():
    from agent.tools import _check_note_structure, _NOTE_SECTIONS
    def note(drop=None, swap=False):
        titles = [t for _, t in _NOTE_SECTIONS]
        if swap:
            titles[7], titles[8] = titles[8], titles[7]
        out = "## Abstract\nx\n"
        for t in titles:
            out += f"## {t}\n\n"
            out += "text\n\n" if t == drop else "**Table 1.** t\n\n| a |\n|---|\n| 1 |\n\n"
        return out
    assert _check_note_structure(note()) == []
    bad = _check_note_structure(note(drop="3 Event selection and reconstruction"))
    assert bad and "neither a table nor a figure" in bad[0], bad
    assert "not in the template order" in _check_note_structure(note(swap=True))[0]
    assert any("Abstract" in p for p in _check_note_structure("## 1 Introduction\n"))


def test_runner_note_tool_enforces_template():
    from agent.runner import make_note_tool
    tool = make_note_tool("human", client=None, model="x")
    r = tool.call({"name": "zz_test.md", "content": "## 1 Introduction\nx\n"})
    assert "REJECTED" in r and "Abstract" in r, r


def test_note_register_and_overfull():
    from agent.tools import _check_note_structure, _overfull_boxes
    import tempfile, pathlib
    secs = ["1 Introduction", "2 Detector model and samples",
            "3 Event selection and reconstruction",
            "4 Background estimation and suppression",
            "5 Signal yield extraction",
            "6 Efficiency corrections and systematic uncertainties",
            "7 Results and summary", "8 Discussion"]
    body = "".join(f"## {t}\n\n**Table 1.** t\n\n| a |\n|---|\n| 1 |\n\n" for t in secs)
    tail = "## 9 Analysis provenance\n`query_ntuple` on data/kekcc/a.root, isSignal\n\n## 10 References\n1. x\n"
    ok = "## Abstract\nB0 -> K*0 e+e- signal MC, M_bc.\n" + body + tail
    assert _check_note_structure(ok) == []
    bad = ok.replace("| 1 |", "| `Kstr_M` from kekcc/B0_x_1.root via query_ntuple |", 1)
    probs = _check_note_structure(bad)
    assert len(probs) == 1 and "paper register" in probs[0] and "`Kstr_M`" in probs[0], probs
    # an image embed's path is not jargon
    assert _check_note_structure(ok.replace("| 1 |", "| 1 |\n\n![M_bc after cuts](plots/mbc.png)", 1)) == []
    log = pathlib.Path(tempfile.mkdtemp()) / "x.log"
    log.write_text("Overfull \\hbox (53.9pt too wide) in alignment at lines 93--110\n"
                   "Overfull \\hbox (2.0pt too wide) in paragraph at lines 5--6\n")
    assert _overfull_boxes(log) == ["54pt at lines 93--110"], _overfull_boxes(log)


def test_recipe_and_selection_tools():
    from agent.tools import read_recipe, read_selection
    assert "seven fields" in read_recipe.call({"name": ""}).lower() or "specification" in read_recipe.call({"name": ""})
    assert "Figure of merit" in read_recipe.call({"name": "bf_measurement"})
    assert read_recipe.call({"name": "nope"}).startswith("error")
    assert read_recipe.call({"name": "../x"}).startswith("error")
    sel = read_selection.call({"name": "kstll_reference_ntuple_plots"})
    assert "best_candidate" in sel and "reference_cutflow_percent" in sel
    assert read_selection.call({"name": "nope"}).startswith("error")


def test_scan_cut_figures_of_merit():
    from agent.tools import scan_cut
    common = dict(signal_file="signal_taunu.root",
                  background_files=["norm_lnu.root", "bkg_dststlnu.root"],
                  variable="m2miss", thresholds=[1.5],
                  base_selection="abs(m_d0 - 1.8648) < 0.02")
    base = scan_cut.call(common)
    assert "RAW MC counts" in base and "S/sqrt(S+B)=" in base
    w = scan_cut.call({**common, "fom": "syst", "sigma_b": 0.2,
                       "signal_weight": 0.1, "background_weights": [2.0, 1.0]})
    assert "expected yields" in w and "syst=" in w and "S=220.3" in w, w
    assert "punzi=" in scan_cut.call({**common, "fom": "punzi"})
    a = scan_cut.call({**common, "fom": "asimov", "fit_variable": "m2miss",
                       "fit_range": [-1, 8], "n_bins": 10})
    assert "asimov=" in a and "Asimov fit of m2miss" in a, a
    assert scan_cut.call({**common, "fom": "bogus"}).startswith("error")
    assert scan_cut.call({**common, "fom": "asimov", "fit_variable": "Mbc"}).startswith("error")


def test_reference_selection_resolves_per_channel():
    import yaml
    from agent.tools import REPO
    d = yaml.safe_load((REPO / "docs/selections/kstll_reference_ntuple_plots.yaml").read_text())
    assert d["truth_match"].startswith("("), "truth_match must be parenthesized"
    for ch, sub in d["channels"].items():
        for c in d["cuts"]:
            e = c["expr"]
            if isinstance(e, dict):
                e = e.get(sub["LEP"]) or e.get(sub["B"])
            assert e, (ch, c["name"])
            e.format(**sub)                      # all placeholders resolve
    pion = next(c for c in d["cuts"] if c["name"] == "pion ID")["expr"]
    assert "decayModeID" not in pion["B0"] and "decayModeID" in pion["B"]


def test_caption_placement_checks():
    from agent.tools import _check_latex_captions, _check_table_captions
    good = ("\\begin{table}\\caption{x}\\begin{tabular}{l}a\\end{tabular}\\end{table}"
            "\\begin{figure}\\includegraphics{a.png}\\caption{y}\\end{figure}")
    assert _check_latex_captions(good) == []
    bad = ("\\begin{table}\\begin{tabular}{l}a\\end{tabular}\\caption{x}\\end{table}"
           "\\begin{figure}\\caption{y}\\includegraphics{a.png}\\end{figure}"
           "\\begin{figure}\\includegraphics{b.png}\\end{figure}")
    probs = _check_latex_captions(bad)
    assert any("table" in p and "BEFORE" in p for p in probs), probs
    assert any("figure" in p and "AFTER" in p for p in probs), probs
    assert any("no \\caption" in p for p in probs), probs
    ok_md = ["**Table 1.** Samples.", "", "| a | b |", "|---|---|", "| 1 | 2 |"]
    assert _check_table_captions(ok_md) == []
    bad_md = ["Some text.", "", "| a | b |", "|---|---|", "| 1 | 2 |"]
    assert "caption line" in _check_table_captions(bad_md)[0]



def test_read_paper_triage_and_guards():
    """read_paper converts a PDF from the papers folder on first use, shows
    methodology/results, lists but hides intro/discussion/appendix, and
    rejects paths outside the folder. Uses an analysis note from docs/notes/
    as the 'paper'; skipped when PyMuPDF is not installed."""
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        print("  (skipped: pymupdf not installed)")
        return
    import shutil
    repo = Path(__file__).resolve().parents[1]
    src = repo / "docs" / "notes" / "dsttaunu_note_agent.pdf"
    with tempfile.TemporaryDirectory() as d:
        old = tools.PAPER_DIR
        tools.PAPER_DIR = Path(d)
        try:
            assert "no papers yet" in _call(tools.read_paper)
            shutil.copy(src, Path(d) / "note.pdf")
            assert "note.pdf: (not converted yet)" in _call(tools.read_paper)

            out = _call(tools.read_paper, name="note")
            assert (Path(d) / "note" / "index.json").exists()
            assert len(out) <= tools.PAPER_DEFAULT_BUDGET   # short first view
            assert "3 Event selection (p3" in out and "[shown]" in out
            assert "1 Introduction" in out and "[ask by name]" in out
            assert "Appendix: Referee comments" in out
            assert "[back matter]" in out
            body = out.split("\n---\n", 1)[1]
            assert "## 5.1 Cut-and-count" in body         # results shown
            assert "## 3.1 Preselection" not in body      # method on request
            assert "## 5.2 Template fit" not in body      # a fit is method
            assert "[method, ask by name]" in out
            assert "section='3 Event selection; 4 Background" in out  # Next
            both = _call(tools.read_paper, name="note",
                         section="3 Event selection; 4 Background")
            assert "### 3.1 Preselection" in both          # with subsections
            assert "## 4 Background estimation" in both
            assert "## 1 Introduction" not in body        # intro held back
            assert "Appendix" not in body                 # appendix held back
            assert "images/fig_1_p3.png" in out           # crop paths listed

            # locator: where the selection is stated, cached in index.json
            assert "Where the selection is stated" in out
            assert "R_{2} < 0.4 (p1, 4, 5" in out
            assert "|∆m − 0.1454| < 0.0025 GeV (p4)" in out
            import json
            ix_path = Path(d) / "note" / "index.json"
            loc = json.loads(ix_path.read_text())["locator"]
            assert loc["version"] == tools.LOCATOR_VERSION
            assert "E_{tag}^{CM}" in loc["variables"]
            assert "B" not in loc["variables"]           # "S/√(S+B) > 0"
            assert not any(c["cut"].startswith("1 <") for c in loc["cuts"])
            # a missing index.json triggers a reconversion, not a crash
            ix_path.unlink()
            assert _call(tools.read_paper, name="note").startswith("# ")
            assert ix_path.exists()
            # a converter newer than the conversion (agent/paperlite changed)
            # reconverts on the next read; an unchanged one does not
            import os
            import time
            md_path = Path(d) / "note" / "note.md"
            fake_src = Path(d) / "paperlite_src"
            fake_src.mkdir()
            (fake_src / "tablekit.py").write_text("")
            later = time.time() + 60
            os.utime(fake_src / "tablekit.py", (later, later))
            before = md_path.stat().st_mtime_ns
            real_src, tools._PAPERLITE_SRC = tools._PAPERLITE_SRC, fake_src
            try:
                _call(tools.read_paper, name="note")
            finally:
                tools._PAPERLITE_SRC = real_src
            assert md_path.stat().st_mtime_ns > before, "not reconverted"
            before = md_path.stat().st_mtime_ns
            _call(tools.read_paper, name="note")
            assert md_path.stat().st_mtime_ns == before, "reconverted needlessly"

            sec = _call(tools.read_paper, name="note", section="appendix")
            assert sec.startswith("## Appendix") and "### Verdict" in sec
            pg = _call(tools.read_paper, name="note.pdf", pages="2-3")
            assert "<!-- page 2 -->" in pg and "<!-- page 4 -->" not in pg

            for bad in ("../x", "/etc/passwd", "a/b"):
                assert _call(tools.read_paper, name=bad).startswith("error")
            assert "available: note.pdf" in _call(tools.read_paper, name="no")
            assert _call(tools.read_paper, name="note",
                         pages="x").startswith("error")
            assert "Headings:" in _call(tools.read_paper, name="note",
                                        section="no such heading")

            # view_figure: caption + PNG block, by label or crop path
            res = _call(tools.view_figure, name="note", figure="Fig. 3")
            assert [b["type"] for b in res] == ["text", "image"]
            assert "images/fig_3_p5.png" in res[0]["text"]
            assert "Fox–Wolfram" in res[0]["text"]
            import base64
            png = base64.b64decode(res[1]["source"]["data"])
            assert png[:8] == b"\x89PNG\r\n\x1a\n"
            res = _call(tools.view_figure, name="note",
                        figure="tables/table_2_p4.png")
            assert "Table 2" in res[0]["text"]
            for bad in ("Figure 99", "Eq. (7)", "../../x.png", "blah"):
                assert _call(tools.view_figure, name="note",
                             figure=bad).startswith("error"), bad
            assert "no crop" in _call(tools.view_figure, name="note",
                                      figure="Figure 7")
            # oversized crops are downscaled before sending
            import pymupdf
            crop = Path(d) / "note" / "images" / "fig_3_p5.png"
            big = pymupdf.Pixmap(pymupdf.Pixmap(str(crop)), 3000, 2000, None)
            big.save(str(crop))
            res = _call(tools.view_figure, name="note", figure="Figure 3")
            assert "(1568x1045 px)" in res[0]["text"]
        finally:
            tools.PAPER_DIR = old


def test_paper_sections_letters_and_tiers():
    """Section triage on synthetic Markdown (no PDF needed): a PRL-style
    letter without headings is main text, an unheaded "[1] ..." list starts
    back matter, results/selection/samples land in tiers 0/1/2, and the
    locator reads windows with units on both bounds."""
    body = "We select events with 17° < θ < 150° and |dz| < 2 cm. " * 90
    letter = ("# A letter\n\n<!-- page 1 -->\n\n" + body + "\n\n"
              "<!-- page 7 -->\n\n[1] A. Author, Phys. Rev. D 1, 1 (2000).\n\n"
              "[2] B. Author, JHEP 01, 1 (2001).\n\n"
              "## I. LIST OF BDT INPUT VARIABLES\n\nThe inputs are ...")
    secs = tools._paper_sections(letter)
    assert [(s["title"], s["class"]) for s in secs] == [
        ("(main text, no section headings)", "priority"),
        ("References (unheaded list)", "back"),
        ("I. LIST OF BDT INPUT VARIABLES", "back")]
    loc = tools._paper_locator(letter, {})
    cuts = [c["cut"] for c in loc["cuts"]]
    assert cuts == ["17° < θ < 150°", "|dz| < 2 cm"], cuts

    paper = ("# T\n\nAbstract text.\n\n## I. INTRODUCTION\n\nx\n\n"
             "## II. SIMULATED SAMPLES\n\nx\n\n## III. EVENT SELECTION\n\n"
             "x\n\n### A. Tag-side calibration\n\nx\n\n### B. Muon ID\n\nx"
             "\n\n## IV. RESULTS\n\nx\n\n### A. 2HDM interpretation\n\nx"
             "\n\n## Acknowledgements\n\nx\n\n## Appendix A: More\n\nx")
    got = {s["title"]: (s["class"], s["tier"])
           for s in tools._paper_sections(paper)}
    assert got == {
        "(front matter: abstract)": ("priority", 0),
        "I. INTRODUCTION": ("other", -1),
        "II. SIMULATED SAMPLES": ("priority", 2),
        "III. EVENT SELECTION": ("priority", 1),
        "A. Tag-side calibration": ("priority", 2),
        "B. Muon ID": ("priority", 1),             # inherits its parent
        "IV. RESULTS": ("priority", 0),
        "A. 2HDM interpretation": ("priority", 0),
        "Acknowledgements": ("skip", -1),
        "Appendix A: More": ("back", -1)}, got


def test_paper_title_page_and_locator_patterns():
    """Cases from papers outside the three fetched test PDFs, on synthetic
    Markdown: a JHEP title page whose abstract sits under the collaboration
    heading, a contents page, ML method and instrumentation 'Performance'
    sections (offered under Details), an appendix; the ∈ [a, b] and ratio
    cut forms, one window stated on two pages, units like GeV^{2}/c^{4}; and
    a paper without any cut."""
    md = ("# Observation of e+e- → π+π−Υ(1D)\n\n<!-- page 1 -->\n\n"
          "## The Belle II Collaboration\n\nAbstract: The bottomonium spectrum ...\n\n"
          "## Contents\n\n1 Introduction 1\n\n3 Event Selection 8\n\n"
          "## 1 Introduction\n\nx\n\n<!-- page 8 -->\n\n"
          "## 3 Event Selection and Background Study\n\n"
          "Photon pairs with M(γγ) ∈ [0.511, 0.576] GeV/c^{2} are kept, and the "
          "vertex fit must satisfy χ^{2}/N_{DOF} < 25. We require "
          "0.467 < M(π^{+}π^{−}) < 0.529 GeV/c^{2} and E_{extra} < 1.0 GeV, "
          "in 1.5 GeV^{2}/c^{4} < M_{miss}^{2} < 6.0 GeV^{2}/c^{4}.\n\n"
          "## 6. Deep Neural Network\n\nx\n\n### 6.1. Input variables\n\nx\n\n"
          "## 7. Particle-Identification Performance\n\nx\n\n<!-- page 12 -->\n\n"
          "## Appendix E: Upper Limits\n\n"
          "The window 0.467 < M(π^{+}π^{−}) < 0.529 GeV/c^{2} is used again.\n")
    got = {s["title"]: (s["class"], s["tier"]) for s in tools._paper_sections(md)}
    assert got["The Belle II Collaboration"] == ("priority", 0), got
    assert got["Contents"] == ("skip", -1), got
    assert got["3 Event Selection and Background Study"] == ("priority", 1), got
    assert got["6. Deep Neural Network"] == ("priority", 2), got     # ML method -> Details
    assert got["6.1. Input variables"] == ("priority", 2), got
    assert got["7. Particle-Identification Performance"] == ("priority", 2), got
    assert got["Appendix E: Upper Limits"] == ("back", -1), got
    text = tools._locator_text(tools._paper_locator(md, {}))
    for cut in ("M(γγ) ∈ [0.511, 0.576] GeV/c^{2} (p8)", "χ^{2}/N_{DOF} < 25 (p8)",
                "0.467 < M(π^{+}π^{−}) < 0.529 GeV/c^{2} (p8, 12)",
                "E_{extra} < 1.0 GeV (p8)",
                "1.5 GeV^{2}/c^{4} < M_{miss}^{2} < 6.0 GeV^{2}/c^{4} (p8)"):
        assert cut in text, (cut, text)
    none = tools._paper_locator("# T\n\n## 2 Readout\n\nThe firmware sends "
                                "waveforms to the PCs.\n", {})
    assert "no cut-like requirements found" in tools._locator_text(none)


def test_note_rules_come_from_the_template_tool():
    """The note/LaTeX rules live in docs/ and reach the agent through
    read_note_template, not the always-loaded system prompt."""
    text = _call(tools.read_note_template)
    for needle in ("Quality bar", "INTERNAL — Belle II official samples",
                   "Typesetting rules", "\\resizebox", "numbered 1–10",
                   "every section from 2 to 7"):
        assert needle in text, needle
    assert "booktabs" not in runner.SYSTEM_PROMPT
    assert "read_note_template" in runner.SYSTEM_PROMPT
    assert len(runner.SYSTEM_PROMPT) < 5000
    # The per-cut evidence is made while running, not when writing the note.
    execute = runner.SYSTEM_PROMPT.split("2. EXECUTE")[1].split("3. REPORT")[0]
    for needle in ("every cut", "scan_cut", "plot_stacked", "cut_lines"):
        assert needle in execute, needle

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")


def test_train_mva_and_score_pseudo_branch():
    """train_mva trains, saves and reports; its score is usable as
    mva_<name> in the other tools; forbidden inputs are rejected."""
    import uproot
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as d:
        old_data, old_plot = tools.DATA_DIR, tools.PLOT_DIR
        tools.DATA_DIR, tools.PLOT_DIR = Path(d), Path(d) / "plots"
        try:
            for name, mu in (("sig", 0.25), ("bkg", 0.45)):
                n = 3000
                with uproot.recreate(Path(d) / f"{name}.root") as f:
                    f["ntuple"] = {
                        "foxWolframR2": rng.normal(mu, 0.1, n),
                        "thrust": rng.normal(0.8 if name == "sig" else 0.9, 0.05, n),
                        "Mbc": rng.uniform(5.2, 5.29, n),
                        "deltaE": rng.uniform(-0.1, 0.1, n),
                        "isSignal": np.full(n, 1.0 if name == "sig" else 0.0),
                        "__event__": np.arange(n), "__run__": np.zeros(n)}
            common = dict(output_name="t", signal_files=["sig.root"],
                          background_files=["bkg.root"], n_trials=3,
                          timeout_s=60)
            bad = _call(tools.train_mva, features=["Mbc", "thrust"], **common)
            assert bad.startswith("error") and "Mbc" in bad, bad
            out = _call(tools.train_mva, features=["foxWolframR2", "thrust"],
                        signal_weights=[0.1], background_weights=[10.0], **common)
            assert "trained mva_t" in out and "AUC train" in out, out
            assert "KS overtraining" in out and "98% background rejection" in out
            assert (Path(d) / "mva" / "t.json").is_file()
            assert (Path(d) / "plots" / "t_mva.png").is_file()
            q = _call(tools.query_ntuple, root_file="sig.root",
                      selection="mva_t > 0.5")
            assert "pass:" in q, q
            s = _call(tools.scan_cut, signal_file="sig.root",
                      background_files=["bkg.root"], variable="mva_t",
                      thresholds=[0.2, 0.8])
            assert "mva_t > 0.8" in s, s
            missing = None
            try:
                _call(tools.query_ntuple, root_file="sig.root",
                      selection="mva_nope > 0.5")
            except KeyError as e:
                missing = str(e)
            assert missing and "train_mva" in missing
        finally:
            tools.DATA_DIR, tools.PLOT_DIR = old_data, old_plot


def test_event_key_separates_experiments():
    """Merged official MC repeats (run, event) across experiments: the
    event key must still separate them for best-candidate selection."""
    import uproot
    with tempfile.TemporaryDirectory() as d:
        old = tools.DATA_DIR
        tools.DATA_DIR = Path(d)
        try:
            with uproot.recreate(Path(d) / "m.root") as f:
                f["ntuple"] = {"__experiment__": np.array([12, 12, 14, 14]),
                               "__run__": np.array([100, 100, 100, 100]),
                               "__event__": np.array([7, 7, 7, 7]),
                               "deltaE": np.array([0.01, 0.02, 0.03, 0.04])}
            out = _call(tools.query_ntuple, root_file="m.root",
                        best_by="abs(deltaE)")
            assert "pass: 2" in out, out   # one candidate per experiment
        finally:
            tools.DATA_DIR = old


def test_scan_cut_plot():
    """scan_cut writes the figure-of-merit plot and prints raw counts."""
    import uproot
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as d:
        old_data, old_plot = tools.DATA_DIR, tools.PLOT_DIR
        tools.DATA_DIR, tools.PLOT_DIR = Path(d), Path(d) / "plots"
        try:
            for name, mu in (("s", 0.2), ("b", 0.5)):
                with uproot.recreate(Path(d) / f"{name}.root") as f:
                    f["ntuple"] = {"x": rng.normal(mu, 0.15, 2000)}
            out = _call(tools.scan_cut, signal_file="s.root", background_files=["b.root"],
                        variable="x", thresholds=[0.2, 0.3, 0.4, 0.5], direction="<",
                        signal_weight=0.1, background_weights=[2.0], fom="syst",
                        sigma_b=0.1, plot_name="scan_x.png")
            assert "raw S=" in out and "wrote" in out, out
            assert (Path(d) / "plots" / "scan_x.png").is_file()
        finally:
            tools.DATA_DIR, tools.PLOT_DIR = old_data, old_plot
