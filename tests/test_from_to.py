import numpy as np
import pytest
from anndata import AnnData

from mudata import MuData, to_mudata


@pytest.mark.filterwarnings("ignore:Only some AnnData objects have `.raw` attribute")
def test_to_anndata_simple(mdata: MuData):
    adata = mdata.to_anndata()
    assert isinstance(adata, AnnData)
    assert adata.shape == mdata.shape
    assert "arange" in adata.obs.columns
    assert np.array_equal(adata.obs["arange"][mdata.obs_names], np.arange(mdata.n_obs))


@pytest.mark.filterwarnings("ignore:Only some AnnData objects have `.raw` attribute")
def test_to_mudata_simple(mdata: MuData):
    adata = mdata.to_anndata()
    mdata_from_adata = to_mudata(adata, axis=0, by="feature_type")
    assert isinstance(mdata_from_adata, MuData)
    assert mdata_from_adata.shape == adata.shape
    assert mdata_from_adata.shape == mdata.shape


def test_from_anndata(rng: np.random.Generator):
    adata = AnnData(np.arange(0, 300, 0.1).reshape(-1, 30))
    adata.var["feature_types"] = rng.choice(["mod1", "mod2", "mod3"], size=adata.n_vars)
    mdata = MuData(adata)
    assert mdata.n_mod == 3
    assert sorted(mdata.mod.keys()) == ["mod1", "mod2", "mod3"]
    for m, mod in mdata.mod.items():
        assert (mod.var_names == adata.var_names[adata.var["feature_types"] == m]).all()  # type: ignore[index]
