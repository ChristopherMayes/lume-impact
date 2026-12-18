import pytest

from impact.wakefields import check_wakefield_dz_names, wakefield_dz_for


def test_wakefield_dz_lookup() -> None:
    assert wakefield_dz_for(None, "P1") is None
    assert wakefield_dz_for(1e-6, "P1") == 1e-6
    assert wakefield_dz_for({"P1": 2e-6}, "P1") == 2e-6
    assert wakefield_dz_for({"P1": 2e-6}, "P2") is None

    check_wakefield_dz_names({"P1": 2e-6}, {"P1", "P2"})
    with pytest.raises(ValueError, match="P9"):
        check_wakefield_dz_names({"P9": 2e-6}, {"P1", "P2"})
