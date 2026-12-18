from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from anndata.tests.helpers import assert_equal

import mudata as md


@pytest.mark.parametrize("roundtrip", (False, True))
def test_merge(mdata_nouniqueobs: md.MuData, filepath_h5mu: str | Path, roundtrip: bool):
    mdata1, mdata2 = mdata_nouniqueobs[:15, :].copy(), mdata_nouniqueobs[15:, :].copy()
    mdata_ = md.concat([mdata1, mdata2])
    if roundtrip:
        mdata_.write_h5mu(filepath_h5mu)
        mdata_ = md.read_h5mu(filepath_h5mu)
    assert list(mdata_.mod.keys()) == ["mod1", "mod2"]
    for m in mdata_.mod:
        assert mdata_.mod[m].shape == mdata_nouniqueobs.mod[m].shape
    assert np.array_equal(mdata_.mod["mod1"].X, mdata_nouniqueobs.mod["mod1"].X)  # ty: ignore[invalid-argument-type]
    assert np.array_equal(mdata_.mod["mod2"].X, mdata_nouniqueobs.mod["mod2"].X)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("join", ("inner", "outer"))
@pytest.mark.parametrize("merge", (None, "same"))
def test_concat_preserves_input_modality_masks(
    mdata_nouniqueobs: md.MuData, join: Literal["inner", "outer"], merge: Literal["same"] | None
):
    mdata1, mdata2 = mdata_nouniqueobs[:15, :].copy(), mdata_nouniqueobs[15:, :].copy()
    mdata1.varm["shared"] = np.ones((mdata1.n_vars, 2))
    mdata2.varm["shared"] = np.ones((mdata2.n_vars, 2))

    orig_obsm = [m.obsm.copy() for m in (mdata1, mdata2)]  # ty: ignore[missing-attribute]
    orig_varm = [m.varm.copy() for m in (mdata1, mdata2)]  # ty: ignore[missing-attribute]

    concatenated = md.concat([mdata1, mdata2], join=join, merge=merge)

    for m, exp_obsm, exp_varm in zip((mdata1, mdata2), orig_obsm, orig_varm, strict=True):
        assert_equal(dict(m.obsm), exp_obsm, exact=True)
        assert_equal(dict(m.varm), exp_varm, exact=True)

    assert set(concatenated.mod.keys()) <= set(concatenated.obsm.keys())
    assert set(concatenated.mod.keys()) <= set(concatenated.varm.keys())
    if merge == "same":
        assert "shared" in concatenated.varm
        assert concatenated.varm["shared"].shape == (concatenated.n_vars, 2)
