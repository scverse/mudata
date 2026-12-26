from collections.abc import Generator
from contextlib import nullcontext
from itertools import chain
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from mudata import MuData
from mudata.tests import Axis, MuDataAxisAttributes, mudata_axis_properties


@pytest.fixture(autouse=True)
def _pandas_cow() -> Generator[None]:
    """Make sure that we test pandas 3’s copy-on-write behavior."""
    with pd.option_context("mode.copy_on_write", True) if pd.__version__ < "3" else nullcontext():
        yield


@pytest.fixture(params=(-2, -1, 0, 1))
def axis(request) -> Axis:
    return request.param


@pytest.fixture(params=("joint", "disjoint"))
def n(request) -> Literal["joint", "disjoint"]:
    return request.param


@pytest.fixture(params=(True, False))
def unique(request: pytest.FixtureRequest) -> bool:
    return request.param


@pytest.fixture
def mdata(rng: np.random.Generator, axis: Axis, n: Literal["joint", "disjoint"], unique: bool) -> MuData:
    shared, stacked = mudata_axis_properties(axis)
    n_mod = 3
    mods = {}
    for i in range(n_mod):
        i1 = i + 1
        m = f"mod{i1}"
        mods[m] = AnnData(X=rng.normal(size=1000 * i1).reshape(-1, 10 * i1))
        mods[m].obs["mod"] = m
        mods[m].var["mod"] = m
        mods[m].obs["assert-bool"] = True
        mods[m].obs[f"assert-boolean-{m}"] = False
        mods[m].var["assert-bool"] = True
        mods[m].var[f"assert-boolean-{m}"] = False
        mods[m].obs["min_count"] = mods[m].X.min(axis=1)

        if unique:
            for attr in shared:
                setattr(mods[m], attr.names, [f"{m}_{attr.attr}{j}" for j in range(mods[m].shape[attr.axis])])

        # common column
        for attr in chain(shared, stacked):
            df = getattr(mods[m], attr.attr)
            df["common_col"] = rng.integers(0, int(1e6), size=mods[m].shape[attr.axis])

            df["dtype-int-common"] = np.arange(mods[m].shape[attr.axis])
            df["dtype-float-common"] = np.linspace(0, 1, mods[m].shape[attr.axis], dtype=np.float32)
            df["dtype-bool-common"] = rng.choice(1, mods[m].shape[attr.axis]).astype(bool)
            df["dtype-string-common"] = rng.choice(["a", "b", "c"], size=mods[m].shape[attr.axis])

            if i != 0:
                # non-unique column missing from mod1
                df["nonunique_col"] = np.arange(mods[m].shape[attr.axis])
                df["dtype-int-nonunique"] = np.arange(mods[m].shape[attr.axis])
                df["dtype-float-nonunique"] = np.linspace(0, 1, mods[m].shape[attr.axis], dtype=np.float32)
                df["dtype-bool-nonunique"] = rng.choice(1, mods[m].shape[attr.axis]).astype(bool)
                df["dtype-string-nonunique"] = rng.choice(["a", "b", "c"], size=mods[m].shape[attr.axis])
            else:
                # mod1-specific column
                df["unique_col"] = True
                df["dtype-int-unique"] = np.arange(mods[m].shape[attr.axis])
                df["dtype-float-unique"] = np.linspace(0, 1, mods[m].shape[attr.axis], dtype=np.float32)
                df["dtype-bool-unique"] = rng.choice(1, mods[m].shape[attr.axis]).astype(bool)
                df["dtype-string-unique"] = rng.choice(["a", "b", "c"], size=mods[m].shape[attr.axis])

    if n == "disjoint":
        for attr in shared:
            mod2_which = rng.choice(
                getattr(mods["mod2"], attr.names), size=mods["mod2"].shape[attr.axis] // 2, replace=False
            )
            idx = (mod2_which, slice(None)) if attr.axis == 0 else (slice(None), mod2_which)
            mods["mod2"] = mods["mod2"][idx].copy()

    with (
        pytest.warns(UserWarning, match=r"(obs|var)_names are not unique") if axis >= 0 or axis == -2 else nullcontext()
    ):
        return MuData(mods, axis=axis)


@pytest.fixture
def mdata_for_push(rng: np.random.Generator, mdata: MuData) -> MuData:
    for axis, attr in enumerate(("obs", "var")):
        df = getattr(mdata, attr)

        df["dtype-int-pushed"] = np.arange(mdata.shape[axis])
        df["dtype-float-pushed"] = np.linspace(0, 1, mdata.shape[axis], dtype=np.float32)
        df["dtype-bool-pushed"] = rng.choice(1, mdata.shape[axis]).astype(bool)
        df["dtype-string-pushed"] = rng.choice(["a", "b", "c"], size=mdata.shape[axis])
        df["mod2:mod2_dtype-int-pushed"] = np.arange(mdata.shape[axis])
        df["mod2:mod2_dtype-float-pushed"] = np.linspace(0, 1, mdata.shape[axis], dtype=np.float32)
        df["mod2:mod2_dtype-bool-pushed"] = rng.choice(1, mdata.shape[axis]).astype(bool)
        df["mod2:mod2_dtype-string-pushed"] = rng.choice(["a", "b", "c"], size=mdata.shape[axis])

    return mdata


def pull_func(mdata: MuData, attr: MuDataAxisAttributes, *args, **kwargs) -> pd.DataFrame:
    getattr(mdata, f"pull_{attr.attr}")(*args, **kwargs)
    return getattr(mdata, attr.attr)


def push_func(mdata: MuData, attr: MuDataAxisAttributes, *args, **kwargs) -> pd.DataFrame:
    getattr(mdata, f"push_{attr.attr}")(*args, **kwargs)
    return getattr(mdata, attr.attr)


def assert_dtypes(df: pd.DataFrame, suffix: str, prefix: str = ""):
    assert pd.api.types.is_integer_dtype(df[f"{prefix}dtype-int-{suffix}"])
    assert pd.api.types.is_float_dtype(df[f"{prefix}dtype-float-{suffix}"])
    assert pd.api.types.is_bool_dtype(df[f"{prefix}dtype-bool-{suffix}"])
    assert (
        pd.api.types.is_string_dtype(df[f"{prefix}dtype-string-{suffix}"])
        or df[f"{prefix}dtype-string-{suffix}"].dtype == object
    )


def test_raises_on_view(mdata: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            getattr(mdata, attr.attr)["foo"] = 42
            view = mdata[:42]

            with pytest.raises(ValueError, match=f"Cannot pull {attr.attr} columns on a view"):
                pull_func(view, attr, "common-col")

            with pytest.raises(ValueError, match=f"Cannot push {attr.attr} columns on a view"):
                push_func(view, attr, "foo")


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_simple(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, drop=drop)
            assert "mod" in df.columns
            assert "common_col" in df.columns
            assert "assert-bool" in df.columns
            assert df["assert-bool"].dtype == bool
            for dtype in ("int", "float", "bool", "string"):
                assert f"dtype-{dtype}-common" in df.columns

                assert f"dtype-{dtype}-nonunique" not in df.columns
                assert f"dtype-{dtype}-unique" not in df.columns
            assert_dtypes(df, "common")

            for m, mod in mdata.mod.items():
                assert f"{m}:assert-boolean-{m}" in df.columns
                assert df[f"{m}:assert-boolean-{m}"].dtype == "boolean"
                # Annotations are correct
                assert all(df.loc[getattr(mdata, attr.map)[m] > 0, "mod"] == m)

                mdf = getattr(mod, attr.attr)
                if drop:
                    assert "mod" not in mdf.columns
                    assert "common_col" not in mdf.columns
                else:
                    assert "mod" in mdf.columns
                    assert "common_col" in mdf.columns
                    assert all(mdf["mod"] == m)
                for dtype in ("int", "float", "bool", "string"):
                    if drop:
                        assert f"dtype-{dtype}-common" not in mdf.columns
                    else:
                        assert f"dtype-{dtype}-common" in mdf.columns


def test_pull_oattr_onlydrop(mdata: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, only_drop=True)
            assert "mod" not in df.columns
            assert "common_col" not in df.columns
            assert "assert-bool" not in df.columns
            assert "assert-boolean" not in df.columns
            for dtype in ("int", "float", "bool", "string"):
                assert f"dtype-{dtype}-common" not in df.columns
                assert f"dtype-{dtype}-nonunique" not in df.columns
                assert f"dtype-{dtype}-unique" not in df.columns

            for m, mod in mdata.mod.items():
                assert f"{m}:assert-boolean-{m}" not in df.columns
                mdf = getattr(mod, attr.attr)
                assert "mod" not in mdf.columns
                assert "common_col" not in mdf.columns

                for dtype in ("int", "float", "bool", "string"):
                    assert f"dtype-{dtype}-common" not in mdf.columns
                    assert f"dtype-{dtype}-nonunique" not in mdf.columns
                    assert f"dtype-{dtype}-unique" not in mdf.columns


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_common(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, columns=["common_col"], drop=drop)
            assert "common_col" in df.columns
            assert (~pd.isnull(df.common_col)).sum() == mdata.shape[attr.axis]

            if drop:
                for mod in mdata.mod.values():
                    assert "common_col" not in getattr(mod, attr.attr).columns


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_common_mods(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, columns=["common_col"], mods="mod2", drop=drop)
            assert "mod2:common_col" in df.columns
            assert (~pd.isnull(df["mod2:common_col"])).sum() == mdata["mod2"].shape[attr.axis]

            for modname, mod in mdata.mod.items():
                if drop and modname == "mod2":
                    assert "common_col" not in getattr(mod, attr.attr).columns
                else:
                    assert "common_col" in getattr(mod, attr.attr).columns

            with pytest.raises(ValueError, match="All mods should be present"):
                pull_func(mdata, attr, columns=["common_col"], mods="foo", drop=drop)


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_nounique(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, common=True, nonunique=True, unique=False, drop=drop)
            assert "mod1:unique_col" not in df.columns
            assert "common_col" in df.columns
            assert "nonunique_col" not in df.columns

            assert_dtypes(df, "common")
            assert_dtypes(df, "nonunique", "mod2:")
            assert_dtypes(df, "nonunique", "mod3:")

            for modname, mod in mdata.mod.items():
                mdf = getattr(mod, attr.attr)
                if drop:
                    assert "common_col" not in mdf.columns
                    assert "nonunique_col" not in mdf.columns
                else:
                    assert "common_col" in mdf.columns
                    if modname != "mod1":
                        assert "nonunique_col" in mdf.columns


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_unique(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, common=False, nonunique=False, unique=True, drop=drop)
            assert "mod1:unique_col" in df.columns
            assert len(df.columns) == 8
            assert_dtypes(df, "unique", "mod1:")

            if drop:
                assert "unique_col" not in getattr(mdata["mod1"], attr.attr)


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_nocommon_nounique(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, common=False, unique=False, drop=drop)
            assert "nonunique_col" not in df.columns
            assert len(df.columns) == (mdata.n_mod - 1) * 5
            assert_dtypes(df, "nonunique", "mod2:")
            assert_dtypes(df, "nonunique", "mod3:")

            for modname, mod in mdata.mod.items():
                mdf = getattr(mod, attr.attr)
                if drop:
                    assert "nonunique_col" not in mdf.columns
                else:
                    if modname != "mod1":
                        assert "nonunique_col" in mdf.columns


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_nocommon_nounique_join(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, common=False, unique=False, join_nonunique=True, drop=drop)
            assert "nonunique_col" in df.columns
            assert len(df.columns) == 5
            assert_dtypes(df, "nonunique")

            for modname, mod in mdata.mod.items():
                mdf = getattr(mod, attr.attr)
                if drop:
                    assert "nonunique_col" not in mdf.columns
                else:
                    if modname != "mod1":
                        assert "nonunique_col" in mdf.columns


@pytest.mark.parametrize("drop", (True, False))
def test_pull_oattr_unique_noprefix(mdata: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in stacked:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr, common=False, nonunique=False, unique=True, prefix_unique=False, drop=drop)
            assert "mod1:unique_col" not in df.columns
            assert "unique_col" in df.columns
            assert len(df.columns) == 8
            assert_dtypes(df, "unique")

            if drop:
                assert "unique_col" not in getattr(mdata["mod1"], attr.attr).columns
            else:
                assert "unique_col" in getattr(mdata["mod1"], attr.attr).columns


def test_pull_attr_simple(mdata: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata.axis)
    for attr in shared:
        with subtests.test(attr=attr.attr):
            df = pull_func(mdata, attr)

            # pulling should work
            for m, mod in mdata.mod.items():
                assert f"{m}:mod" in df.columns
                assert f"{m}:common_col" in df.columns

                for dtype in ("int", "float", "bool", "string"):
                    assert f"{m}:dtype-{dtype}-common" in df.columns

                assert_dtypes(df, "common", f"{m}:")

                modmap = getattr(mdata, attr.map)[m]
                mask = modmap > 0
                assert (
                    df[f"{m}:common_col"][mask].to_numpy()
                    == getattr(mod, attr.attr)["common_col"].to_numpy()[modmap[mask] - 1]
                ).all()

            # join_common shouldn't work
            with pytest.raises(ValueError, match=f"shared {attr.names}"):
                pull_func(mdata, attr, join_common=True)

            # join_nonunique shouldn't work
            with pytest.raises(ValueError, match=f"shared {attr.names}"):
                pull_func(mdata, attr, join_nonunique=True)


def test_push_simple(mdata_for_push: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr)
            for modname, mod in mdata_for_push.mod.items():
                mdf = getattr(mod, attr.attr)
                assert_dtypes(mdf, "pushed")

                map = getattr(mdata_for_push, attr.map)[modname]
                mask = map > 0
                assert (
                    getattr(mdata_for_push, attr.attr)["dtype-int-pushed"][mask]
                    == mdf["dtype-int-pushed"].iloc[map[mask] - 1]
                ).all()

            assert_dtypes(getattr(mdata_for_push["mod2"], attr.attr), "pushed", "mod2_")
            map = getattr(mdata_for_push, attr.map)["mod2"]
            mask = map > 0
            assert (
                df["mod2:mod2_dtype-int-pushed"][mask]
                == getattr(mdata_for_push["mod2"], attr.attr)["mod2_dtype-int-pushed"].iloc[map[mask] - 1]
            ).all()

            df = push_func(mdata_for_push, attr, drop=True)
            assert df.shape[1] == 0


@pytest.mark.parametrize("drop", (True, False))
def test_push_columns(mdata_for_push: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr, columns=["dtype-int-pushed", "mod2:mod2_dtype-bool-pushed"], drop=drop)
            for mod in mdata_for_push.mod.values():
                mdf = getattr(mod, attr.attr)
                assert "dtype-int-pushed" in mdf.columns
            assert "mod2_dtype-bool-pushed" in getattr(mdata_for_push.mod["mod2"], attr.attr).columns
            if drop:
                assert "dtype-int-pushed" not in df.columns
                assert "mod2:mod2_dtype-bool-pushed" not in df.columns

            push_func(mdata_for_push, attr, columns=["mod2:mod2_dtype-bool-pushed"], mods=["mod2"], drop=drop)
            for modname, mod in mdata_for_push.mod.items():
                mdf = getattr(mod, attr.attr)
                if modname == "mod2":
                    assert "mod2_dtype-bool-pushed" in mdf.columns
                else:
                    assert "mod2_dtype-bool-pushed" not in mdf.columns
            if drop:
                assert "mod2:mod2_dtype-bool-pushed" not in mdf.columns

            with pytest.raises(ValueError, match="All mods should be present"):
                push_func(mdata_for_push, attr, columns=["dtype-int-pushed"], mods=["foo"])


@pytest.mark.parametrize("drop", (True, False))
def test_push_mods(mdata_for_push: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr, mods="mod2", drop=drop)
            for dtype in ("int", "float", "bool", "string"):
                for modname, mod in mdata_for_push.mod.items():
                    mdf = getattr(mod, attr.attr)
                    if modname == "mod2":
                        assert f"dtype-{dtype}-pushed" in mdf.columns
                        assert f"mod2_dtype-{dtype}-pushed" in mdf.columns
                    else:
                        assert f"mod2_dtype-{dtype}-pushed" not in mdf.columns
                if drop:
                    assert f"dtype-{dtype}-pushed" not in df.columns
                    assert f"mod2:mod2_dtype-{dtype}-pushed" not in df.columns


@pytest.mark.parametrize("drop", (True, False))
def test_push_nocommon(mdata_for_push: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr, common=False, drop=drop)
            for dtype in ("int", "float", "bool", "string"):
                for modname, mod in mdata_for_push.mod.items():
                    mdf = getattr(mod, attr.attr)
                    assert f"dtype-{dtype}-pushed" not in mdf.columns
                    if modname == "mod2":
                        assert f"mod2_dtype-{dtype}-pushed" in mdf.columns
                    else:
                        assert f"mod2_dtype-{dtype}-pushed" not in mdf.columns
                if drop:
                    assert f"dtype-{dtype}-pushed" in df.columns
                    assert f"mod2:mod2_dtype-{dtype}-pushed" not in df.columns


@pytest.mark.parametrize("drop", (True, False))
def test_push_noprefix(mdata_for_push: MuData, drop: bool, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr, prefixed=False, drop=drop)
            for dtype in ("int", "float", "bool", "string"):
                for mod in mdata_for_push.mod.values():
                    mdf = getattr(mod, attr.attr)
                    assert f"dtype-{dtype}-pushed" in mdf.columns
                    assert f"mod2_dtype-{dtype}-pushed" not in mdf.columns
                if drop:
                    assert f"dtype-{dtype}-pushed" not in df.columns


def test_push_drop(mdata_for_push: MuData, subtests: pytest.Subtests):
    shared, stacked = mudata_axis_properties(mdata_for_push.axis)
    for attr in chain(shared, stacked):
        with subtests.test(attr=attr.attr):
            df = push_func(mdata_for_push, attr, only_drop=True)
            assert df.shape[1] == 0

            for mod in mdata_for_push.mod.values():
                mdf = getattr(mod, attr.attr)
                for dtype in ("int", "float", "bool", "string"):
                    assert f"dtype-{dtype}-pushed" not in mdf.columns
                    assert f"mod2_dtype-{dtype}-pushed" not in mdf.columns
