from pathlib import Path
from typing import Literal

import numpy as np
import pytest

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
    assert np.array_equal(mdata_.mod["mod1"].X, mdata_nouniqueobs.mod["mod1"].X)  # type:ignore[arg-type]
    assert np.array_equal(mdata_.mod["mod2"].X, mdata_nouniqueobs.mod["mod2"].X)  # type:ignore[arg-type]


@pytest.mark.parametrize("join", ("inner", "outer"))
@pytest.mark.parametrize("merge", (None, "same"))
def test_concat_preserves_input_modality_masks(
    mdata_nouniqueobs: md.MuData, join: Literal["inner", "outer"], merge: Literal["same"] | None
):
    mdata1, mdata2 = mdata_nouniqueobs[:15, :].copy(), mdata_nouniqueobs[15:, :].copy()
    assert isinstance(mdata1, md.MuData)
    assert isinstance(mdata2, md.MuData)
    mdata1.varm["shared"] = np.ones((mdata1.n_vars, 2))
    mdata2.varm["shared"] = np.ones((mdata2.n_vars, 2))

    orig_obsm = [{k: np.asarray(v).copy() for k, v in m.obsm.items()} for m in (mdata1, mdata2)]
    orig_varm = [{k: np.asarray(v).copy() for k, v in m.varm.items()} for m in (mdata1, mdata2)]

    concatenated = md.concat([mdata1, mdata2], join=join, merge=merge)

    for m, exp_obsm, exp_varm in zip((mdata1, mdata2), orig_obsm, orig_varm, strict=True):
        assert set(m.obsm.keys()) == set(exp_obsm.keys())
        assert set(m.varm.keys()) == set(exp_varm.keys())
        for k in exp_obsm:
            assert np.array_equal(np.asarray(m.obsm[k]), exp_obsm[k])
        for k in exp_varm:
            assert np.array_equal(np.asarray(m.varm[k]), exp_varm[k])

    assert set(concatenated.mod.keys()) <= set(concatenated.obsm.keys())
    assert set(concatenated.mod.keys()) <= set(concatenated.varm.keys())
    if merge == "same":
        assert "shared" in concatenated.varm
        assert concatenated.varm["shared"].shape == (concatenated.n_vars, 2)
