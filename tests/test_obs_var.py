from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import mudata as md


@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
@pytest.mark.parametrize("pull_on_update", (False, True))
def test_obs_global_columns(mdata: md.MuData, pull_on_update: bool, filepath_h5mu: str | Path):
    mdata.obs = mdata.obs.drop(columns=mdata.obs.columns)
    for m, mod in mdata.mod.items():
        mod.obs = mod.obs.drop(columns=mod.obs.columns)  # type: ignore[union-attr]
        mod.obs["demo"] = m
    mdata.obs["demo"] = "global"
    if pull_on_update:
        with md.settings.override(pull_on_update=pull_on_update):
            del mdata._obshash  # type: ignore[attr-defined]
            mdata.update()
    if mdata.axis == 0 and pull_on_update:
        assert mdata.obs.columns.to_list() == ["demo"] + [f"{m}:demo" for m in mdata.mod.keys()]
    else:
        assert mdata.obs.columns.to_list() == ["demo"]
    mdata.write(filepath_h5mu)
    mdata_ = md.read(filepath_h5mu)
    assert (mdata_.obs.columns == mdata.obs.columns.values).all()


@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
def test_set_obs_names(mdata: md.MuData):  # https://github.com/scverse/mudata/issues/112
    names = {m: mod.obs_names for m, mod in mdata.mod.items()}
    mdata.obs_names = mdata.obs_names
    for m, mod in mdata.mod.items():
        assert np.all(mod.obs_names == names[m])

    with pytest.raises(ValueError, match="length of provided obs_names"):
        mdata.obs_names = ["a", "b", "c"]

    with pytest.raises(ValueError, match="length of provided annotation"):
        mdata.obs = pd.DataFrame()


@pytest.mark.filterwarnings("ignore:.*obs_vector.*deprecated:FutureWarning")
def test_obs_vector(mdata: md.MuData):
    assert (mdata.obs["arange"] == mdata.obs_vector("arange")).all()
    with pytest.raises(KeyError, match="There is no key foo in MuData"):
        mdata.obs_vector("foo")


def test_obsmap_writeable(mdata: md.MuData):
    mdata.obsmap["test_writeable"] = np.arange(mdata.n_obs, dtype=np.uint32)


@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
@pytest.mark.parametrize("pull_on_update", (False, True))
def test_var_global_columns(mdata: md.MuData, pull_on_update, filepath_h5mu: str | Path):
    mdata.var = mdata.var.drop(columns=mdata.var.columns)
    for m, mod in mdata.mod.items():
        mod.var = mod.var.drop(columns=mod.var.columns)  # type: ignore[union-attr]
        mod.var["demo"] = m
    mdata.var["global"] = "global_var"
    if pull_on_update:
        with md.settings.override(pull_on_update=pull_on_update):
            del mdata._varhash  # type: ignore[attr-defined]
            mdata.update()
    if not pull_on_update:
        assert mdata.var.columns.to_list() == ["global"]
    elif mdata.axis == 0:
        assert mdata.var.columns.to_list() == ["global", "demo"]
    else:
        assert mdata.var.columns.to_list() == ["global"] + [f"{m}:demo" for m in mdata.mod.keys()]
    del mdata.var["global"]
    with md.settings.override(pull_on_update=pull_on_update):
        mdata.update()
    if not pull_on_update:
        assert mdata.var.shape[1] == 0
    elif mdata.axis == 0:
        assert mdata.var.columns.to_list() == ["demo"]
    else:
        assert mdata.var.columns.to_list() == [f"{m}:demo" for m in mdata.mod.keys()]
    mdata.write(filepath_h5mu)
    mdata_ = md.read(filepath_h5mu)
    assert list(mdata_.var.columns.values) == list(mdata.var.columns.values)


@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
def test_set_var_names(mdata: md.MuData):  # https://github.com/scverse/mudata/issues/112
    names = {m: mod.var_names for m, mod in mdata.mod.items()}
    mdata.var_names = mdata.var_names
    for m, mod in mdata.mod.items():
        assert np.all(mod.var_names == names[m])

    with pytest.raises(ValueError, match="length of provided var_names"):
        mdata.var_names = ["a", "b", "c"]
    with pytest.raises(ValueError, match="length of provided annotation"):
        mdata.var = pd.DataFrame()


@pytest.mark.filterwarnings("ignore:.*var_vector.*deprecated:FutureWarning")
def test_var_vector(rng: np.random.Generator, mdata: md.MuData):
    mdata.var["test"] = rng.uniform(size=mdata.n_vars)
    assert (mdata.var["test"] == mdata.var_vector("test")).all()
    with pytest.raises(KeyError, match="There is no key foo in MuData"):
        mdata.var_vector("foo")
    with pytest.raises(KeyError, match="There is no key assert-boolean-1 in MuData .var but there is one in"):
        mdata.var_vector("assert-boolean-1")


def test_varmap_writeable(mdata: md.MuData):
    mdata.varmap["test_writeable"] = np.arange(mdata.n_vars, dtype=np.uint32)


@pytest.mark.parametrize("mdata", (0, 1), indirect=True)
def test_names_make_unique(mdata: md.MuData):
    attr = "obs" if mdata.axis == 0 else "var"
    oattr = "var" if mdata.axis == 0 else "obs"
    namesattr = f"{oattr}_names"
    namesfun = getattr(mdata, f"{oattr}_names_make_unique")

    mods = list(mdata.mod.keys())
    names = getattr(mdata.mod[mods[0]], namesattr)
    nameslist = names.to_list()
    nameslist[1] = nameslist[0]
    setattr(mdata.mod[mods[0]], namesattr, pd.Index(nameslist, name=names.name))
    namesfun()
    assert mdata.shape[1 - mdata.axis] == sum(mod.shape[1 - mdata.axis] for mod in mdata.mod.values())
    assert getattr(mdata, namesattr).is_unique
    assert getattr(mdata.mod[mods[0]], namesattr).name == names.name

    modality_index_names = {}
    for m in mods[:2]:
        names = getattr(mdata.mod[m], namesattr)
        nameslist = names.to_list()
        nameslist[1] = nameslist[0] = "testname"
        setattr(mdata.mod[m], namesattr, pd.Index(nameslist, name=names.name))
        modality_index_names[m] = names.name
    with pytest.warns(UserWarning, match="Modality names will be prepended"):
        namesfun()
    assert mdata.shape[1 - mdata.axis] == sum(mod.shape[1 - mdata.axis] for mod in mdata.mod.values())
    assert getattr(mdata, namesattr).is_unique
    for m, mod in mdata.mod.items():
        assert getattr(mod, namesattr).is_unique
        assert (getattr(mod, namesattr).str[: len(m) + 1] == f"{m}:").all()
        assert getattr(mod, namesattr).name == modality_index_names[m]

    with pytest.raises(TypeError, match="axis="):
        getattr(mdata, f"{attr}_names_make_unique")()


@pytest.mark.parametrize("axis", (0, 1))
def test_names_make_unique_preserves_reordered_alignment(axis: Literal[0, 1]):
    oattr = "var" if axis == 0 else "obs"
    namesattr = f"{oattr}_names"
    mapattr = f"{oattr}map"
    mattr = f"{oattr}m"
    shared = pd.DataFrame(index=["s0", "s1", "s2"])

    def _make_ad(names: list[str]) -> AnnData:
        if axis == 0:
            return AnnData(np.zeros((3, len(names))), obs=shared.copy(), var=pd.DataFrame(index=names))
        return AnnData(np.zeros((len(names), 3)), obs=pd.DataFrame(index=names), var=shared.copy())

    mdata = md.MuData({"m1": _make_ad(["a0", "a1", "a2"]), "m2": _make_ad(["b0", "b1"])}, axis=axis)
    getattr(mdata, oattr)["label"] = ["m1_0", "m1_1", "m1_2", "m2_0", "m2_1"]
    getattr(mdata, mattr)["embed"] = np.arange(5).reshape(5, 1)

    # Rename m1 with an internal duplicate and update() so renamed rows move to the end
    setattr(mdata["m1"], namesattr, ["x0", "x0", "x2"])
    with pytest.warns(UserWarning, match="not unique"):
        mdata.update()
    assert getattr(mdata, namesattr).tolist() == ["b0", "b1", "x0", "x0", "x2"]

    getattr(mdata, f"{oattr}_names_make_unique")()

    assert getattr(mdata, namesattr).tolist() == ["b0", "b1", "x0", "x0-1", "x2"]
    assert getattr(mdata, mapattr)["m1"].tolist() == [0, 0, 1, 2, 3]
    assert getattr(mdata, mapattr)["m2"].tolist() == [1, 2, 0, 0, 0]
    assert getattr(mdata, oattr)["label"].tolist()[:2] == ["m2_0", "m2_1"]
    assert getattr(mdata, mattr)["embed"][:2, 0].tolist() == [3, 4]
    for m, mod in mdata.mod.items():
        modmap = getattr(mdata, mapattr)[m]
        mask = modmap > 0
        assert (getattr(mdata, namesattr)[mask] == getattr(mod, namesattr)[modmap[mask] - 1]).all()

    # Cross-modality duplicate while still in reordered state
    setattr(mdata["m1"], namesattr, ["x0", "dup", "x2"])
    setattr(mdata["m2"], namesattr, ["b0", "dup"])
    with pytest.warns(UserWarning, match="Modality names will be prepended"):
        getattr(mdata, f"{oattr}_names_make_unique")()
    assert getattr(mdata, namesattr).tolist() == ["m2:b0", "m2:dup", "m1:x0", "m1:dup", "m1:x2"]
    for m, mod in mdata.mod.items():
        modmap = getattr(mdata, mapattr)[m]
        mask = modmap > 0
        assert (getattr(mdata, namesattr)[mask] == getattr(mod, namesattr)[modmap[mask] - 1]).all()


@pytest.mark.parametrize("axis", (0, 1))
def test_names_make_unique_on_reordered_view(axis: Literal[0, 1]):
    oattr = "var" if axis == 0 else "obs"
    namesattr = f"{oattr}_names"
    mapattr = f"{oattr}map"
    shared = pd.DataFrame(index=["s0", "s1", "s2"])

    def _make_ad(names: list[str]) -> AnnData:
        if axis == 0:
            return AnnData(np.zeros((3, len(names))), obs=shared.copy(), var=pd.DataFrame(index=names))
        return AnnData(np.zeros((len(names), 3)), obs=pd.DataFrame(index=names), var=shared.copy())

    with pytest.warns(UserWarning, match="not unique"):
        mdata = md.MuData({"m1": _make_ad(["a0", "a0", "a2"]), "m2": _make_ad(["b0", "b1"])}, axis=axis)
    getattr(mdata, oattr)["g"] = ["g0", "g1", "g2", "g3", "g4"]
    getattr(mdata, oattr).index.name = "my_index"

    order = [4, 2, 0, 3, 1]
    view = mdata[:, order] if axis == 0 else mdata[order, :]
    assert view.is_view

    with pytest.warns(UserWarning, match="not unique"):
        getattr(view, f"{oattr}_names_make_unique")()

    assert not view.is_view
    assert getattr(view, namesattr).tolist() == ["b1", "a2", "a0", "b0", "a0-1"]
    assert getattr(view, namesattr).name == "my_index"
    assert getattr(view, oattr)["g"].tolist() == ["g4", "g2", "g0", "g3", "g1"]
    for m, mod in view.mod.items():
        modmap = getattr(view, mapattr)[m]
        mask = modmap > 0
        assert (getattr(view, namesattr)[mask] == getattr(mod, namesattr)[modmap[mask] - 1]).all()
    # Parent MuData must remain untouched
    assert not getattr(mdata["m1"], namesattr).is_unique


def test_names_make_unique_non_bijective_map_fallback():
    obs = pd.DataFrame(index=["c0", "c1"])
    mdata = md.MuData(
        {
            "m1": AnnData(np.zeros((2, 2)), obs=obs.copy(), var=pd.DataFrame(index=["a0", "a1"])),
            "m2": AnnData(np.zeros((2, 2)), obs=obs.copy(), var=pd.DataFrame(index=["b0", "b1"])),
        }
    )
    mdata["m1"].var_names = ["a0", "a0"]
    mdata.varmap.clear()
    mdata.var_names_make_unique()
    assert mdata.var_names.is_unique
    assert set(mdata.var_names) == {"a0", "a0-1", "b0", "b1"}
    for m, mod in mdata.mod.items():
        modmap = mdata.varmap[m]
        mask = modmap > 0
        assert (mdata.var_names[mask] == mod.var_names[modmap[mask] - 1]).all()
