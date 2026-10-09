import matplotlib

# Backend non-interaktif harus dipilih sebelum `roots` (dan pyplot) diimpor
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_show(monkeypatch):
    """Ganti plt.show() dengan no-op dan tutup semua figure setelah tiap test."""
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")
