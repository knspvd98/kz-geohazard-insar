"""Unit tests for manuscript macro, citation, and hygiene verifier."""

import json
import verify_manuscript_numbers as vm


def test_parse_and_verify_hygiene(tmp_path):
    paper = tmp_path / "paper"
    gen = paper / "generated"
    gen.mkdir(parents=True)
    (paper / "refs.bib").write_text("@article{xie2022, title={Sardoba}}\n")
    (gen / "macros.tex").write_text("\\newcommand{\\SsixNComplete}{33}\n")
    (gen / "macros_manifest.json").write_text(json.dumps({"SsixNComplete": "33"}))
    (paper / "main.tex").write_text(
        "\\section{Intro}\\label{sec:intro} See Section~\\ref{sec:intro} and \\cite{xie2022}. "
        "Sample size: \\SsixNComplete.\n"
    )
    (tmp_path / "README.md").write_text("# KZ-GeoInSAR\n\nPlain summary.\n")
    assert vm.verify_all(tmp_path) == []


def test_catches_banned_phrase_and_missing_cite(tmp_path):
    paper = tmp_path / "paper"
    (paper / "generated").mkdir(parents=True)
    (paper / "refs.bib").write_text("")
    (paper / "generated" / "macros.tex").write_text("")
    (paper / "main.tex").write_text("We delve into \\cite{missing2025} TODO.\n")
    errs = vm.verify_all(tmp_path)
    assert any("delve" in e for e in errs)
    assert any("TODO" in e for e in errs)
    assert any("missing2025" in e for e in errs)
