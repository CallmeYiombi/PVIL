import numpy as np
import pytest

from pvil.data.ecfp import ecfp_log1p
from pvil.data.intensity import plate_quantile_to_u8


def test_plate_quantile_bounds_and_clip():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 60000, size=(20, 2, 8, 8)).astype(np.uint16)
    x[:, 1] //= 100
    y, lo, hi = plate_quantile_to_u8(x, (1.0, 99.0))
    for c in range(2):
        assert lo[c] == pytest.approx(np.percentile(x[:, c], 1.0))
        assert hi[c] == pytest.approx(np.percentile(x[:, c], 99.0))
        assert (y[:, c][x[:, c] <= lo[c]] == 0).all() and (y[:, c][x[:, c] >= hi[c]] == 255).all()
    assert y.dtype == np.uint8 and y[:, 1].max() == 255


def test_plate_quantile_constant_channel():
    x = np.full((3, 1, 4, 4), 7, np.uint16)
    y, lo, hi = plate_quantile_to_u8(x)
    assert hi[0] == lo[0] + 1 and (y == 0).all()


def test_ecfp_counts_and_chirality():
    e = ecfp_log1p("CCO")
    assert e.shape == (2048,) and e.dtype == np.float32
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    cnt = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetCountFingerprintAsNumPy(
        Chem.MolFromSmiles("CCO"))
    assert np.allclose(e, np.log1p(cnt))
    r, s = ecfp_log1p("C[C@H](N)C(=O)O"), ecfp_log1p("C[C@@H](N)C(=O)O")
    assert not np.array_equal(r, s)
    r0, s0 = (ecfp_log1p(m, chirality=False) for m in ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"))
    assert np.array_equal(r0, s0)
