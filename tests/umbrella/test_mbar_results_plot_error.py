"""write_pmf records a failed pmf.png in mbar_results.yaml, not only in the returned summary."""
import numpy as np
import pytest
import yaml

from af_path.umbrella.mbar_analysis import write_pmf

ARC = np.array([0.0, 1.0, 2.0])
F_K = np.array([0.0, 2.0, 1.0])
DF_K = np.array([0.0, 0.1, 0.2])


def test_plot_error_is_written_to_the_yaml(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    def boom(*a, **kw):
        raise RuntimeError("no display")
    monkeypatch.setattr(plt, "subplots", boom)

    summary = write_pmf(ARC, F_K, DF_K, tmp_path, extra_meta={"case": "c1"})
    on_disk = yaml.safe_load((tmp_path / "mbar_results.yaml").read_text())
    assert summary["plot_error"] == "no display"
    assert on_disk["plot_error"] == "no display"
    assert on_disk["case"] == "c1"
    assert not (tmp_path / "pmf.png").exists()
    assert on_disk["deltaG_kcal_per_mol"] == pytest.approx(summary["deltaG_kcal_per_mol"])


def test_successful_plot_leaves_no_plot_error(tmp_path):
    summary = write_pmf(ARC, F_K, DF_K, tmp_path)
    on_disk = yaml.safe_load((tmp_path / "mbar_results.yaml").read_text())
    assert "plot_error" not in summary and "plot_error" not in on_disk
    assert (tmp_path / "pmf.png").is_file() and (tmp_path / "pmf.csv").is_file()
    assert on_disk["n_states"] == 3 and on_disk["barrier_image_idx"] == 1
