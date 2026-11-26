"""Phase 6 table helper: typeset minus signs, keep ranges, shrink wide tables, record captions."""

from analysis.thesis import tex_table


def test_tex_table_minus_signs_ranges_and_caption(tmp_path):
    caps = {}
    tex_table(tmp_path / "t.tex", "Cap", "tab:t", "lr", ["A", "B"], [["x", "-0.5 [-1.0, +0.2]"], "MIDRULE"],
              "rounds 2--50", caps)
    text = (tmp_path / "t.tex").read_text()
    assert "$-$0.5 [$-$1.0, +0.2]" in text and "rounds 2--50" in text
    assert "\\resizebox" in text and text.count("\\midrule") == 2
    assert caps == {"tables/t.tex": "Cap"}
