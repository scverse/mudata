from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import reduce
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csc_array, csr_array

from mudata import MuData
from mudata.tests import Axis, MuDataAxisAttributes, mudata_axis_properties

pytestmark = [
    pytest.mark.filterwarnings(r"ignore:(obs|var)_names.*not unique"),
    pytest.mark.filterwarnings(r"ignore:Duplicated (obs|var)_names should not be present in different modalities"),
    pytest.mark.filterwarnings(r"ignore:Behavior is not defined with axis=-1"),
]


@pytest.fixture(params=(-1, 0, 1))
def axis(request: pytest.FixtureRequest) -> Axis:
    return request.param


@pytest.fixture(params=("unique", "duplicated", "extreme_duplicated"))
def mod(request: pytest.FixtureRequest) -> Literal["unique", "duplicated", "extreme_duplicated"]:
    return request.param


@pytest.fixture(params=("intersecting",))
def across(request: pytest.FixtureRequest) -> Literal["intersecting"]:
    return request.param


@pytest.fixture(params=("joint", "disjoint"))
def n(request: pytest.FixtureRequest) -> Literal["joint", "disjoint"]:
    return request.param


@pytest.fixture
def modalities(
    rng: np.random.Generator,
    n: Literal["joint", "disjoint"],
    across: Literal["intersecting"],
    mod: Literal["unique", "duplicated", "extreme_duplicated"],
) -> dict[str, AnnData]:
    n_mod = 3
    mods = {}
    for i in range(n_mod):
        i1 = i + 1
        m = f"mod{i1}"
        mods[m] = AnnData(X=rng.normal(size=3000 * i1).reshape(-1, 10 * i1))
        mods[m].obs["mod"] = m
        mods[m].var["mod"] = m
        mods[m].obs["min_count"] = mods[m].X.min(axis=1)

    if n == "disjoint":
        mod2_which_obs = rng.choice(mods["mod1"].obs_names, size=mods["mod1"].n_obs // 2, replace=False)
        mod2_which_var = rng.choice(mods["mod1"].var_names, size=mods["mod1"].n_vars // 2, replace=False)
        mods["mod1"] = mods["mod1"][mod2_which_obs, mod2_which_var].copy()

    if across != "intersecting":
        raise NotImplementedError("Tests for non-intersecting obs_names are not implemented")

    if mod == "duplicated":
        obsnames2 = mods["mod2"].obs_names.to_numpy(copy=True)
        obsnames3 = mods["mod3"].obs_names.to_numpy(copy=True)
        varnames2 = mods["mod2"].var_names.to_numpy(copy=True)
        varnames3 = mods["mod3"].var_names.to_numpy(copy=True)
        obsnames2[0] = obsnames2[1] = obsnames3[1] = "testobs"
        varnames2[0] = varnames2[1] = varnames3[1] = "testvar"
        mods["mod2"].obs_names = obsnames2
        mods["mod3"].obs_names = obsnames3
        mods["mod2"].var_names = varnames2
        mods["mod3"].var_names = varnames3
    elif mod == "extreme_duplicated":  # integer overflow: https://github.com/scverse/mudata/issues/107
        obsnames2 = mods["mod2"].obs_names.to_numpy(copy=True)
        varnames2 = mods["mod2"].var_names.to_numpy(copy=True)
        obsnames2[:-1] = obsnames2[0] = "testobs"
        varnames2[:-1] = varnames2[0] = "testvar"
        mods["mod2"].obs_names = obsnames2
        mods["mod2"].var_names = varnames2

    return mods


def add_mdata_global_columns(md: MuData, rng: np.random.Generator) -> MuData:
    md.obs["batch"] = rng.choice(["a", "b", "c"], size=md.shape[0])
    md.var["batch"] = rng.choice(["d", "e", "f"], size=md.shape[1])

    md.obs["dtype-int"] = np.arange(md.shape[0])
    md.var["dtype-int"] = np.arange(md.shape[1])

    md.obs["dtype-float"] = np.linspace(0, 1, md.shape[0], dtype=np.float32)
    md.var["dtype-float"] = np.linspace(0, 1, md.shape[1], dtype=np.float32)

    md.obs["dtype-bool"] = rng.choice(1, md.shape[0]).astype(bool)
    md.var["dtype-bool"] = rng.choice(1, md.shape[1]).astype(bool)

    md.obs["dtype-categorical"] = pd.Categorical(rng.choice(["a", "b", "c"], size=md.shape[0]))
    md.var["dtype-categorical"] = pd.Categorical(rng.choice(["a", "b", "c"], size=md.shape[1]))

    md.obsm["test"] = rng.normal(size=(md.n_obs, 2))
    md.varm["test"] = rng.normal(size=(md.n_vars, 2))

    md.obsm["test-int"] = rng.poisson(size=(md.n_obs, 2))
    md.varm["test-int"] = rng.poisson(size=(md.n_vars, 2))

    md.obsm["test_df"] = pd.DataFrame(rng.normal(size=(md.n_obs, 2)), columns=["col1", "col2"], index=md.obs_names)
    md.varm["test_df"] = pd.DataFrame(rng.normal(size=(md.n_vars, 2)), columns=["col1", "col2"], index=md.var_names)

    md.obsp["dense"] = rng.poisson(size=(md.n_obs, md.n_obs))
    md.varp["dense"] = rng.poisson(size=(md.n_vars, md.n_vars))
    md.obsp["sparse"] = csr_array(rng.poisson(size=(md.n_obs, md.n_obs)))
    md.varp["sparse"] = csc_array(rng.poisson(size=(md.n_vars, md.n_vars)))

    md.obsp["sparse-float"] = csr_array(rng.poisson(size=(md.n_obs, md.n_obs)), dtype=np.float32)
    md.varp["sparse-float"] = csc_array(rng.poisson(size=(md.n_vars, md.n_vars)), dtype=np.float32)

    return md


@pytest.fixture
def mdata(rng: np.random.Generator, modalities: Mapping[str, AnnData], axis: Axis):
    md = MuData(modalities, axis=axis)
    md.obs.index.name = "obs_idx"
    md.var.index.name = "var_idx"

    return add_mdata_global_columns(md, rng)


def get_attrm_values(
    mdata: MuData,
    attr: MuDataAxisAttributes,
    key: str,
    names: Sequence[str] | pd.Index[str] | np.ndarray[tuple[int], np.dtype[np.str_]],
):
    attrm = getattr(mdata, attr.attrm)
    index = getattr(mdata, attr.names)
    return np.concatenate([np.atleast_1d(attrm[key][np.nonzero(index == name)[0]]) for name in names])


def assert_dtypes(df: pd.DataFrame):
    assert pd.api.types.is_integer_dtype(df["dtype-int"])
    assert pd.api.types.is_float_dtype(df["dtype-float"])
    assert pd.api.types.is_bool_dtype(df["dtype-bool"])
    assert isinstance(df["dtype-categorical"].array, pd.Categorical)
    assert pd.api.types.is_string_dtype(df["batch"]) or df["batch"].dtype == object


def test_update_simple(mdata: MuData, subtests: pytest.Subtests):
    """
    Update should work when
    - obs_names are the same across modalities,
    - var_names are unique to each modality
    """
    shared, stacked = mudata_axis_properties(mdata.axis)

    for mod in mdata.mod.keys():
        assert mdata.obsmap[mod].dtype.kind == "u"
        assert mdata.varmap[mod].dtype.kind == "u"
        assert mod in mdata
    with pytest.raises(TypeError):
        1 in mdata  # ty: ignore[unsupported-operator] # noqa: B015

    # names along non-axis are concatenated
    for attr in stacked:
        with subtests.test("stacked", attr=attr.attr):
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())
            assert (
                getattr(mdata, attr.names)
                == reduce(lambda x, y: x.append(y), (getattr(mod, attr.names) for mod in mdata.mod.values()))
            ).all()

    # names along axis are unioned
    for attr in shared:
        with subtests.test("shared", attr=attr.attr):
            axisnames = reduce(
                lambda x, y: x.union(y, sort=False), (getattr(mod, attr.names) for mod in mdata.mod.values())
            )
            assert mdata.shape[attr.axis] == axisnames.shape[0]
            assert (getattr(mdata, attr.names).sort_values() == axisnames.sort_values()).all()

            # guards against Pandas scrambling the order. This was the case for pandas < 1.4.0 when using pd.concat with an outer join on a MultiIndex.
            # reprex:
            #
            # import numpy as np
            # import pandas as pd
            # df1 = pd.DataFrame({"a": np.repeat(np.arange(5), 2), "b": np.tile(np.asarray([0, 1]), 5), "c": np.arange(10)}).set_index("a").set_index("b", append=True)
            # df2 = pd.DataFrame({"a": np.repeat(np.arange(10), 2), "b": np.tile(np.asarray([0, 1]), 10), "d": np.arange(20)}).set_index("a").set_index("b", append=True)
            # df1 = df1.iloc[::-1, :]
            # df = pd.concat((kdf1, df2), axis=1, join="outer", sort=False)
            assert (
                getattr(mdata, attr.names)[: mdata["mod1"].shape[attr.axis]] == getattr(mdata["mod1"], attr.names)
            ).all()

    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"


def test_update_simple_empty_modalities(modalities: Mapping[str, AnnData]):
    for mod in modalities.values():
        mod.obs = pd.DataFrame(index=mod.obs_names)
        mod.var = pd.DataFrame(index=mod.var_names)
    mdata = MuData(modalities)

    mdata.obs.index.name = "obs_idx"
    mdata.var.index.name = "var_idx"

    old_obsnames = mdata.obs_names
    old_varnames = mdata.var_names

    mdata.obs["test"] = True
    del mdata._obshash  # ty: ignore[missing-attribute]
    del mdata._varhash  # ty: ignore[missing-attribute]
    mdata.update()  # https://github.com/scverse/mudata/issues/145

    assert (old_obsnames == mdata.obs_names).all()
    assert (old_varnames == mdata.var_names).all()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"


def test_update_add_modality(
    rng: np.random.Generator, modalities: Mapping[str, AnnData], axis: Axis, subtests: pytest.Subtests
):
    modnames = list(modalities.keys())
    mdata = add_mdata_global_columns(
        MuData({modname: modalities[modname] for modname in modnames[:-2]}, axis=axis), rng
    )
    shared, stacked = mudata_axis_properties(mdata.axis)

    mdata.obs.index.name = "obs_idx"
    mdata.var.index.name = "var_idx"

    for i in (-2, -1):
        old_attrnames = tuple(getattr(mdata, attr.names) for attr in shared)
        old_oattrnames = tuple(getattr(mdata, attr.names) for attr in stacked)
        for o_attrnames, attr in zip(old_attrnames, shared, strict=True):
            with subtests.test("shared", attr=attr.attr):
                some_obs_names = mdata.obs_names[:2]
                mdata.obsm["test"] = rng.normal(size=(mdata.n_obs, 1))
                true_obsm_values = get_attrm_values(mdata, MuDataAxisAttributes(0), "test", some_obs_names)

                mdata.mod[modnames[i]] = modalities[modnames[i]]
                mdata.update()
                assert mdata.obs.index.name == "obs_idx"
                assert mdata.var.index.name == "var_idx"

                for mod in mdata.mod.keys():
                    assert mdata.obsmap[mod].dtype.kind == "u"
                    assert mdata.varmap[mod].dtype.kind == "u"

                assert_dtypes(mdata.obs)
                assert_dtypes(mdata.var)

                test_obsm_values = get_attrm_values(mdata, MuDataAxisAttributes(0), "test", some_obs_names)
                if axis == 1:
                    assert np.isnan(mdata.obsm["test"]).sum() == modalities[modnames[i]].n_obs  # ty: ignore[no-matching-overload]
                    assert np.all(np.isnan(mdata.obsm["test"][-modalities[modnames[i]].n_obs :]))  # ty: ignore[no-matching-overload]
                    assert np.all(~np.isnan(mdata.obsm["test"][: -modalities[modnames[i]].n_obs]))  # ty: ignore[no-matching-overload]
                    assert (
                        test_obsm_values[~np.isnan(test_obsm_values)].reshape(-1) == true_obsm_values.reshape(-1)
                    ).all()
                else:
                    assert (test_obsm_values == true_obsm_values).all()

                attrnames = getattr(mdata, attr.names)
                assert (attrnames[: o_attrnames.size] == o_attrnames).all()
                assert (attrnames == o_attrnames.union(getattr(modalities[modnames[i]], attr.names), sort=False)).all()

        for o_attrnames, attr in zip(old_oattrnames, stacked, strict=True):
            with subtests.test("stacked", attr=attr.attr):
                attrnames = getattr(mdata, attr.names)
                assert (attrnames[: o_attrnames.size] == o_attrnames).all()
                assert (attrnames == o_attrnames.append(getattr(modalities[modnames[i]], attr.names))).all()


def test_update_delete_modality(mdata: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    modnames = list(mdata.mod.keys())

    fullbatches = [], []
    fulltestm = [], []
    keptmasks = [], []
    for batches, testm, masks, attrs in zip(fullbatches, fulltestm, keptmasks, (shared, stacked), strict=True):
        for attr in attrs:
            batches.append(getattr(mdata, attr.attr)["batch"])
            testm.append(getattr(mdata, attr.attrm)["test"])
            keptmask = (getattr(mdata, attr.map)[modnames[1]] > 0) | (getattr(mdata, attr.map)[modnames[2]] > 0)
            masks.append(keptmask)

    del mdata.mod[modnames[0]]
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    for mod in mdata.mod.keys():
        assert mdata.obsmap[mod].dtype.kind == "u"
        assert mdata.varmap[mod].dtype.kind == "u"

    assert_dtypes(mdata.obs)
    assert_dtypes(mdata.var)

    for attr in stacked:
        with subtests.test("stacked", attr=attr.attr):
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())

    for batches, testms, masks, attrs in zip(fullbatches, fulltestm, keptmasks, (shared, stacked), strict=True):
        for batch, testm, mask, attr in zip(batches, testms, masks, attrs, strict=True):
            with subtests.test(attr=attr.attr):
                assert (getattr(mdata, attr.attr)["batch"] == batch[mask]).all()
                assert (getattr(mdata, attr.attrm)["test"] == testm[mask, :]).all()

    fullbatches = [], []
    fulltestm = [], []
    keptmasks = [], []
    for batches, testm, masks, attrs in zip(fullbatches, fulltestm, keptmasks, (shared, stacked), strict=True):
        for attr in attrs:
            batches.append(getattr(mdata, attr.attr)["batch"])
            testm.append(getattr(mdata, attr.attrm)["test"])
            keptmask = getattr(mdata, attr.map)[modnames[1]] > 0
            masks.append(keptmask)

    del mdata.mod[modnames[2]]
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    for attr in stacked:
        with subtests.test("stacked", attr=attr.attr):
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())

    for batches, testms, masks, attrs in zip(fullbatches, fulltestm, keptmasks, (shared, stacked), strict=True):
        for batch, testm, mask, attr in zip(batches, testms, masks, attrs, strict=True):
            with subtests.test(attr=attr.attr):
                assert (getattr(mdata, attr.attr)["batch"] == batch[mask]).all()
                assert (getattr(mdata, attr.attrm)["test"] == testm[mask, :]).all()


def test_update_intersecting(
    rng: np.random.Generator, modalities: Mapping[str, AnnData], axis: Axis, subtests: pytest.Subtests
):
    """
    Update should work when
    - obs_names are the same across modalities,
    - there are intersecting var_names,
        which are unique in each modality
    """
    shared, stacked = mudata_axis_properties(axis)
    for m, mod in modalities.items():
        for attr in stacked:
            setattr(
                mod,
                attr.names,
                [f"{m}_{attr.attr}{j}" if j != 0 else f"{attr.attr}_{j}" for j in range(mod.shape[attr.axis])],
            )

    mdata = add_mdata_global_columns(MuData(modalities, axis=axis), rng)

    for m in mdata.mod.keys():
        assert mdata.obsmap[m].dtype.kind == "u"
        assert mdata.varmap[m].dtype.kind == "u"

    assert_dtypes(mdata.obs)
    assert_dtypes(mdata.var)

    # names along non-axis are concatenated
    for attr in stacked:
        with subtests.test("stacked", attr=attr):
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in modalities.values())
            assert (
                getattr(mdata, attr.names)
                == reduce(lambda x, y: x.append(y), (getattr(mod, attr.names) for mod in modalities.values()))
            ).all()

    # names along axis are unioned
    for attr in shared:
        with subtests.test("shared", attr=attr):
            axisnames = reduce(
                lambda x, y: x.union(y, sort=False), (getattr(mod, attr.names) for mod in modalities.values())
            )
            assert mdata.shape[attr.axis] == axisnames.shape[0]
            assert (getattr(mdata, attr.names) == axisnames).all()

    mdata.obs.index.name = "obs_idx"
    mdata.var.index.name = "var_idx"
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"


def test_update_intersecting_after_filtering(mdata, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    orig_shape = mdata.shape

    for mod in mdata.mod.values():
        for attr in stacked:
            setattr(mod, attr.names, [f"{attr.attr}{j}" for j in range(mod.shape[attr.axis])])
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    subset = [None, None]
    for attr in shared:
        subset[attr.axis] = slice(None)
    for attr in stacked:
        subset[attr.axis] = slice(5)
    mdata.mod["mod1"] = mdata["mod1"][tuple(subset)].copy()

    for attr in stacked:
        getattr(mdata.mod["mod1"], attr.attr)["true"] = True
        getattr(mdata.mod["mod2"], attr.attr)["false"] = False
        getattr(mdata.mod["mod3"], attr.attr)["false"] = False

        assert mdata["mod1"].shape[attr.axis] == 5

    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    for attr in shared:
        with subtests.test("shared", attr=attr.attr):
            assert mdata.shape[attr.axis] == orig_shape[attr.axis]
    for attr in stacked:
        with subtests.test("stacked", attr=attr.attr):
            assert mdata.shape[attr.axis] == sum(mod.shape[attr.axis] for mod in mdata.mod.values())
            getattr(mdata, f"pull_{attr.attr}")(prefix_unique=False, join_nonunique=True)
            assert getattr(mdata, attr.attr)["true"].sum() == 5
            assert (~getattr(mdata, attr.attr)["false"]).sum() == (
                ~getattr(mdata.mod["mod2"], attr.attr)["false"]
            ).sum() + (~getattr(mdata.mod["mod3"], attr.attr)["false"]).sum()


def test_update_after_filter_obs_adata(mdata: MuData):
    """
    Check for https://github.com/scverse/muon/issues/44
    """
    # Replicate in-place filtering in muon:
    # mu.pp.filter_obs(mdata['mod1'], 'min_count', lambda x: (x < -2))
    old_obsnames = mdata.obs_names
    old_varnames = mdata.var_names

    filtermask = mdata["mod3"].obs["min_count"] < -2
    fullfiltermask = mdata.obsmap["mod3"].copy() > 0
    fullfiltermask[fullfiltermask] = filtermask
    keptmask = (mdata.obsmap["mod1"] > 0) | (mdata.obsmap["mod2"] > 0) | fullfiltermask

    some_obs_names = mdata[keptmask, :].obs_names.values[:2]
    true_obsm_values = get_attrm_values(mdata[keptmask], MuDataAxisAttributes(0), "test", some_obs_names)

    mdata.mod["mod3"] = mdata["mod3"][mdata["mod3"].obs["min_count"] < -2].copy()
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    for mod in mdata.mod.keys():
        assert mdata.obsmap[mod].dtype.kind == "u"
        assert mdata.varmap[mod].dtype.kind == "u"

    assert_dtypes(mdata.obs)
    assert_dtypes(mdata.var)

    assert mdata.obs["batch"].isna().sum() == 0

    assert (mdata.var_names == old_varnames).all()
    if mdata.axis in (0, -1):
        # check if the order is preserved
        assert (mdata.obs_names == old_obsnames[old_obsnames.isin(mdata.obs_names)]).all()

    test_obsm_values = get_attrm_values(mdata, MuDataAxisAttributes(0), "test", some_obs_names)
    assert (true_obsm_values == test_obsm_values).all()


def test_update_after_obs_reordered(mdata: MuData):
    """
    Update should work if obs are reordered.
    """
    some_obs_names = mdata.obs_names.values[:2]

    true_obsm_values = get_attrm_values(mdata, MuDataAxisAttributes(0), "test", some_obs_names)

    mdata.mod["mod1"] = mdata["mod1"][::-1].copy()
    mdata.update()
    assert mdata.obs.index.name == "obs_idx"
    assert mdata.var.index.name == "var_idx"

    for mod in mdata.mod.keys():
        assert mdata.obsmap[mod].dtype.kind == "u"
        assert mdata.varmap[mod].dtype.kind == "u"

    assert_dtypes(mdata.obs)
    assert_dtypes(mdata.var)

    test_obsm_values = get_attrm_values(mdata, MuDataAxisAttributes(0), "test", some_obs_names)

    assert (true_obsm_values == test_obsm_values).all()
