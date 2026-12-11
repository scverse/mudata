from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad
import fsspec
import h5py
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata.io import write_elem
from anndata.tests.helpers import assert_equal
from scipy.sparse import issparse

import mudata as md

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture
def filepath_h5ad(tmp_path: Path) -> Path:
    return tmp_path / "test.h5ad"


def test_initial_order(mdata: md.MuData):
    mods = list(mdata.mod.keys())
    assert len(mods) == 2
    assert mods == ["mod2", "mod1"]


@pytest.mark.parametrize(
    ("write_func", "read_func", "open_func", "filepath"),
    (("write", "read_h5mu", h5py.File, "filepath_h5mu"), ("write_zarr", "read_zarr", zarr.open, "filepath_zarr")),
)
@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
def test_write_read_basic(
    mdata: md.MuData,
    write_func: str,
    read_func: str,
    open_func: Callable[..., h5py.File | zarr.Group],
    filepath: str,
    request: pytest.FixtureRequest,
):
    filepath = request.getfixturevalue(filepath)

    getattr(mdata, write_func)(filepath)
    mdata_ = getattr(md, read_func)(filepath)
    assert_equal(mdata, mdata_, exact=True)

    # Test implementation (storage) as well
    f = open_func(filepath, mode="r")
    assert "mod-order" in f["mod"].attrs
    assert list(f["mod"].attrs["mod-order"]) == ["mod2", "mod1"]  # type: ignore[arg-type]


def test_set_filename(mdata: md.MuData, filepath_h5mu: str | Path):
    mdata.filename = filepath_h5mu
    assert mdata.isbacked
    assert mdata.filename == filepath_h5mu
    for mod in mdata.mod.values():
        assert mod.isbacked


def test_write_read_zarr_adata(mdata: md.MuData, filepath_zarr: str | Path):
    adata = mdata["mod1"]
    md.write_zarr(filepath_zarr, adata)
    adata_ = ad.read_zarr(filepath_zarr)
    assert_equal(adata, adata_, exact=True)


@pytest.mark.parametrize(
    ("write_func", "read_func", "filepath"),
    (("write", "read_h5mu", "filepath_h5mu"), ("write_zarr", "read_zarr", "filepath_zarr")),
)
def test_write_read_mod_obs_colname(
    mdata: md.MuData, write_func: str, read_func: str, filepath: str, request: pytest.FixtureRequest
):
    filepath = request.getfixturevalue(filepath)

    mdata.obs["column"] = 0
    mdata.obs["mod1:column"] = 1
    mdata["mod1"].obs["column"] = 2
    getattr(mdata, write_func)(filepath)
    mdata_ = getattr(md, read_func)(filepath)
    assert_equal(mdata, mdata_, exact=True)


def test_h5mu_backed(mdata: md.MuData, filepath_h5mu: str | Path, filepath2_h5mu: str | Path):
    mdata.write(filepath_h5mu)
    mdata_ = md.read_h5mu(filepath_h5mu, backed="r")
    assert_equal(mdata, mdata_, exact=True)

    # When backed, the matrix is read-only
    with pytest.raises(OSError):
        mdata_.mod["mod1"].X[10, 5] = 0  # type: ignore[index]

    mdata_.filename = filepath2_h5mu
    assert mdata_.isbacked
    assert mdata_.filename == filepath2_h5mu


def test_h5mu_backed_to_memory(mdata: md.MuData, filepath_h5mu: str | Path):
    mdata.write(filepath_h5mu)
    mdata_ = md.read_h5mu(filepath_h5mu, backed="r")
    mdata_.filename = None
    assert not mdata_.isbacked

    assert_equal(mdata, mdata_, exact=True)
    for modname in mdata.mod:
        assert isinstance(mdata_.mod[modname].X, np.ndarray) or issparse(mdata_.mod[modname].X)


@pytest.mark.filterwarnings("ignore:.+Use write_h5mu:FutureWarning")
def test_write_read_h5ad(mdata: md.MuData, filepath_h5mu: str | Path):
    adata = mdata["mod1"]
    ad.io.write_h5ad(filepath_h5mu, adata)
    with pytest.raises(ValueError, match="has to contain .mod"):
        md.write_h5ad(filepath_h5mu, "mod1", mdata)

    md.write_h5mu(filepath_h5mu, mdata)
    adata.obs["foo"] = 42
    md.write_h5ad(filepath_h5mu, "mod1", mdata)
    adata_ = md.read_h5ad(filepath_h5mu, "mod1")
    assert_equal(adata, adata_, exact=True)

    adata_backed = md.read_h5ad(filepath_h5mu, "mod1", backed="r+")
    assert adata_backed.isbacked
    assert_equal(adata, adata_backed, exact=True)


@pytest.mark.filterwarnings("ignore:.+Use write_h5mu:FutureWarning")
def test_write_read(mdata: md.MuData, tmp_path: Path, filepath_h5mu: Path, filepath_h5ad: Path):
    with pytest.raises(ValueError, match="only save MuData"):
        md.write(str(filepath_h5mu) + ".h5ad", mdata)
    with pytest.raises(ValueError, match="MuData object can be saved"):
        md.write(filepath_h5mu, mdata["mod1"])

    md.write(filepath_h5mu, mdata)
    mdata_ = md.read(filepath_h5mu)
    assert_equal(mdata, mdata_, exact=True)

    adata = mdata["mod1"]
    with pytest.raises(ValueError, match="If a single modality is to be written"):
        md.write(str(filepath_h5mu) + "foo", adata)
    with pytest.raises(ValueError, match="If a single modality is to be read"):
        md.read(str(filepath_h5mu) + "foo")

    adata.obs["foo"] = 42
    md.write(filepath_h5mu / "mod1", adata)
    adata_ = md.read(filepath_h5mu / "mod1")
    assert_equal(adata, adata_, exact=True)

    adata.obs["bar"] = 1337
    md.write(filepath_h5mu / "mod" / "mod1", adata)
    adata_ = md.read(filepath_h5mu / "mod" / "mod1")
    assert_equal(adata, adata_, exact=True)

    with pytest.raises(ValueError, match="cannot contain slashes"):
        md.write(filepath_h5mu / "foo" / "bar", adata)
    with pytest.raises(ValueError, match="cannot contain slashes"):
        md.read(filepath_h5mu / "foo" / "bar")

    with pytest.raises(ValueError, match="objects are accepted"):
        md.write(tmp_path / "foo", "bar")  # type: ignore[arg-type]

    md.write(filepath_h5ad, adata)
    adata_ = md.read(filepath_h5ad)
    assert_equal(adata, adata_, exact=True)


def test_fsspec(mdata: md.MuData, filepath_h5mu: str | Path, filepath_h5ad: str | Path):
    mdata.write(filepath_h5mu)

    f = fsspec.open(filepath_h5mu)
    f.open()
    mdata_ = md.read(f)
    f.close()
    assert_equal(mdata, mdata_, exact=True)

    with f as ff:
        mdata_ = md.read_h5mu(ff)
    assert_equal(mdata, mdata_, exact=True)

    adata = mdata["mod1"]
    adata.write(filepath_h5ad)
    f = fsspec.open(filepath_h5ad)
    f.open()
    adata_ = md.read(f)
    f.close()
    assert_equal(adata, adata_, exact=True)


def test_validate(mdata: md.MuData, filepath_h5mu: str | Path):
    adata = mdata["mod1"]
    adata.write(filepath_h5mu)
    with pytest.warns(UserWarning, match="not created by muon/mudata"), contextlib.suppress(Exception):
        md.read_h5mu(filepath_h5mu)

    with open(filepath_h5mu, "w") as f:
        f.write("foo")
    with pytest.raises(ValueError, match="not an HDF5 file"):
        md.read_h5mu(filepath_h5mu)


@pytest.mark.parametrize(
    ("write_func", "read_func", "open_func", "filepath"),
    (("write_h5mu", "read_h5mu", h5py.File, "filepath_h5mu"), ("write_zarr", "read_zarr", zarr.open, "filepath_zarr")),
)
def test_write_read_x_none(
    write_func: str,
    read_func: str,
    open_func: Callable[..., h5py.File | zarr.Group],
    filepath: str,
    request: pytest.FixtureRequest,
):
    path = request.getfixturevalue(filepath)
    obs = pd.DataFrame(index=["c0", "c1", "c2"])
    mdata = md.MuData(
        {
            "m1": ad.AnnData(X=None, obs=obs.copy(), var=pd.DataFrame(index=["a0", "a1"])),
            "m2": ad.AnnData(
                X=np.arange(6, dtype=np.float32).reshape(3, 2), obs=obs.copy(), var=pd.DataFrame(index=["b0", "b1"])
            ),
        }
    )

    getattr(mdata, write_func)(path)

    f = open_func(path, mode="r")
    with f if isinstance(f, h5py.File) else contextlib.nullcontext():
        mod = f["mod"]
        assert isinstance(mod, h5py.Group | zarr.Group)
        m1 = mod["m1"]
        m2 = mod["m2"]
        assert isinstance(m1, h5py.Group | zarr.Group)
        assert isinstance(m2, h5py.Group | zarr.Group)
        assert "X" not in m1
        assert "X" in m2

    mdata_ = getattr(md, read_func)(path)
    assert mdata_["m1"].X is None
    assert_equal(mdata, mdata_, exact=True)


def test_h5mu_backed_x_none(filepath_h5mu: Path, filepath2_h5mu: Path):
    obs = pd.DataFrame(index=["c0", "c1", "c2"])
    mdata = md.MuData(
        {
            "m1": ad.AnnData(X=None, obs=obs.copy(), var=pd.DataFrame(index=["a0", "a1"])),
            "m2": ad.AnnData(
                X=np.arange(6, dtype=np.float32).reshape(3, 2), obs=obs.copy(), var=pd.DataFrame(index=["b0", "b1"])
            ),
        }
    )
    mdata.write_h5mu(filepath_h5mu)

    mdata_backed = md.read_h5mu(filepath_h5mu, backed="r")
    try:
        assert "X" not in mdata_backed["m1"].file
        assert "X" in mdata_backed["m2"].file

        mdata_backed.write_h5mu(filepath2_h5mu)
        with h5py.File(filepath2_h5mu, "r") as f:
            assert "X" not in f["mod"]["m1"]
            assert "X" in f["mod"]["m2"]

        mdata_backed.filename = None
        assert not mdata_backed.isbacked
        assert mdata_backed["m1"].X is None
        assert_equal(mdata, mdata_backed, exact=True)
    finally:
        mdata_backed.file.close()


def test_read_legacy_null_x(filepath_h5mu: Path, filepath_zarr: Path):
    obs = pd.DataFrame(index=["c0", "c1"])
    mdata = md.MuData({"m1": ad.AnnData(X=None, obs=obs.copy(), var=pd.DataFrame(index=["a0", "a1"]))})
    mdata.write_h5mu(filepath_h5mu)
    mdata.write_zarr(filepath_zarr)

    with h5py.File(filepath_h5mu, "r+") as f:
        write_elem(f["mod"]["m1"], "X", None)
    g = zarr.open_group(filepath_zarr, mode="r+")
    mod_zarr = g["mod"]
    assert isinstance(mod_zarr, zarr.Group)
    m1_zarr = mod_zarr["m1"]
    assert isinstance(m1_zarr, zarr.Group)
    write_elem(m1_zarr, "X", None)

    mdata_h5 = md.read_h5mu(filepath_h5mu)
    assert mdata_h5["m1"].X is None
    assert_equal(mdata, mdata_h5, exact=True)

    mdata_zarr = md.read_zarr(filepath_zarr)
    assert mdata_zarr["m1"].X is None
    assert_equal(mdata, mdata_zarr, exact=True)
