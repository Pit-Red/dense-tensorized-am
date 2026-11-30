"""Manuscript style: nothing opens a window, figures save as PDF and PNG."""

from src.analysis.figures import apply_paper_style, plt, save_figure


def test_backend_is_headless():
    """The macOS default backend blocks; Agg must be forced at import."""
    import matplotlib
    assert matplotlib.get_backend().lower() == "agg"


def test_apply_paper_style_is_idempotent():
    apply_paper_style()
    first = dict(__import__("matplotlib").rcParams)
    apply_paper_style()
    assert dict(__import__("matplotlib").rcParams) == first


def test_save_figure_writes_pdf_and_png(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    paths = save_figure(fig, "style_test", directory=str(tmp_path))
    plt.close(fig)
    assert sorted(p.rsplit(".", 1)[1] for p in paths) == ["pdf", "png"]
    for path in paths:
        assert (tmp_path / path.rsplit("/", 1)[1]).stat().st_size > 0
