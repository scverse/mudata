from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata.tests.helpers import assert_equal

import mudata as md
from mudata.tests import mudata_axis_properties


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
@pytest.mark.parametrize("pull_on_update", (False, True))
def test_obs_global_columns(mdata: md.MuData, pull_on_update: bool, filepath_h5mu: str | Path):
    mdata.obs = mdata.obs.drop(columns=mdata.obs.columns)
    for m, mod in mdata.mod.items():
        mod.obs = mod.obs.drop(columns=mod.obs.columns)  # ty: ignore[missing-union-attribute]
        mod.obs["demo"] = m
    mdata.obs["demo"] = "global"
    if pull_on_update:
        with md.settings.override(pull_on_update=pull_on_update):
            del mdata._obshash  # ty: ignore[missing-attribute]
            mdata.update()
    if mdata.axis in (0, -1) and pull_on_update:
        assert mdata.obs.columns.to_list() == ["demo"] + [f"{m}:demo" for m in mdata.mod.keys()]
    else:
        assert mdata.obs.columns.to_list() == ["demo"]
    mdata.write(filepath_h5mu)
    mdata_ = md.read(filepath_h5mu)
    assert (mdata_.obs.columns == mdata.obs.columns.values).all()


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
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
    assert (mdata.obs["arange"] == mdata.obs_vector("arange")).all()  # ty: ignore[deprecated]
    with pytest.raises(KeyError, match="There is no key foo in MuData"):
        mdata.obs_vector("foo")  # ty: ignore[deprecated]


def test_obsmap_writeable(mdata: md.MuData):
    mdata.obsmap["test_writeable"] = np.arange(mdata.n_obs, dtype=np.uint32)


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
@pytest.mark.parametrize("pull_on_update", (False, True))
def test_var_global_columns(mdata: md.MuData, pull_on_update, filepath_h5mu: str | Path):
    mdata.var = mdata.var.drop(columns=mdata.var.columns)
    for m, mod in mdata.mod.items():
        mod.var = mod.var.drop(columns=mod.var.columns)  # ty: ignore[missing-union-attribute]
        mod.var["demo"] = m
    mdata.var["global"] = "global_var"
    if pull_on_update:
        with md.settings.override(pull_on_update=pull_on_update):
            del mdata._varhash  # ty: ignore[missing-attribute]
            mdata.update()
    if not pull_on_update:
        assert mdata.var.columns.to_list() == ["global"]
    elif mdata.axis in (0, -2):
        assert mdata.var.columns.to_list() == ["global", "demo"]
    else:
        assert mdata.var.columns.to_list() == ["global"] + [f"{m}:demo" for m in mdata.mod.keys()]
    del mdata.var["global"]
    with md.settings.override(pull_on_update=pull_on_update):
        mdata.update()
    if not pull_on_update:
        assert mdata.var.shape[1] == 0
    elif mdata.axis in (0, -2):
        assert mdata.var.columns.to_list() == ["demo"]
    else:
        assert mdata.var.columns.to_list() == [f"{m}:demo" for m in mdata.mod.keys()]
    mdata.write(filepath_h5mu)
    mdata_ = md.read(filepath_h5mu)
    assert list(mdata_.var.columns.values) == list(mdata.var.columns.values)


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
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
    assert (mdata.var["test"] == mdata.var_vector("test")).all()  # ty: ignore[deprecated]
    with pytest.raises(KeyError, match="There is no key foo in MuData"):
        mdata.var_vector("foo")  # ty: ignore[deprecated]
    with pytest.raises(KeyError, match="There is no key assert-boolean-1 in MuData .var but there is one in"):
        mdata.var_vector("assert-boolean-1")  # ty: ignore[deprecated]


def test_varmap_writeable(mdata: md.MuData):
    mdata.varmap["test_writeable"] = np.arange(mdata.n_vars, dtype=np.uint32)


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
def test_names_make_unique(mdata: md.MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    mods = list(mdata.mod.keys())

    for attr in stacked:
        with subtests.test("stacked", attr=attr.attr):
            namesfun = getattr(mdata, f"{attr.names}_make_unique")
            names = getattr(mdata.mod[mods[0]], attr.names)
            nameslist = names.to_list()
            nameslist[1] = nameslist[0]
            setattr(mdata.mod[mods[0]], attr.names, pd.Index(nameslist, name=names.name))
            namesfun()
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())
            assert getattr(mdata, attr.names).is_unique
            assert getattr(mdata.mod[mods[0]], attr.names).name == names.name

            modality_index_names = {}
            for m in mods[:2]:
                names = getattr(mdata.mod[m], attr.names)
                nameslist = names.to_list()
                nameslist[1] = nameslist[0] = "testname"
                setattr(mdata.mod[m], attr.names, pd.Index(nameslist, name=names.name))
                modality_index_names[m] = names.name
            with pytest.warns(UserWarning, match="Modality names will be prepended"):
                namesfun()
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())
            assert getattr(mdata, attr.names).is_unique
            for m, mod in mdata.mod.items():
                assert getattr(mod, attr.names).is_unique
                assert (getattr(mod, attr.names).str[: len(m) + 1] == f"{m}:").all()
                assert getattr(mod, attr.names).name == modality_index_names[m]

    for attr in shared:
        with subtests.test("shared", attr=attr.attr):
            with pytest.raises(TypeError, match="non-shared axes"):
                getattr(mdata, f"{attr.names}_make_unique")()


@pytest.mark.parametrize("mdata", (-2, -1, 0, 1), indirect=True)
def test_names_make_unique_update_renamed(mdata: md.MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)

    for attr in stacked:
        with subtests.test(attr=attr.attr):
            namesfun = getattr(mdata, f"{attr.names}_make_unique")

            setattr(mdata["mod2"], attr.names, [f"test_renamed{i}" for i in range(mdata["mod2"].shape[attr.axis])])
            mdata.update()
            old_names = getattr(mdata, attr.names)
            namesfun()
            assert_equal(old_names, getattr(mdata, attr.names), exact=True)
