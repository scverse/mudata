import json
import os
from collections.abc import Callable
from dataclasses import fields
from importlib import metadata, resources
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import anndata as ad
import jsonschema
import numpy as np
import pytest
import referencing
from anndata.tests.helpers import assert_equal
from packaging.version import Version

import mudata as md

if (anndata_version := Version(metadata.version("anndata"))) < Version("0.13"):
    pytest.skip("anndata version too old, no accessor support", allow_module_level=True)

from mudata.acc import A


@pytest.fixture
def mdata_augmented(mdata: md.MuData, rng: np.random.Generator):
    for mod in mdata.mod.values():
        if "obs_2" not in mod.obs_names:
            obs_names = mod.obs_names.to_list()
            obs_names[5] = "obs_2"
            mod.obs_names = obs_names
    mdata = md.MuData(mdata.mod)

    mdata.uns["test_ad"] = mdata["mod2"].copy()
    mdata["mod2"].uns["test_ad"] = mdata["mod1"].copy()
    mdata["mod1"].layers["counts"] = rng.poisson(1, size=mdata["mod1"].shape)  # ty: ignore[invalid-assignment]
    mdata["mod2"].varm["test"] = rng.normal(size=(mdata["mod2"].n_vars, 3))
    mdata["mod2"].obsp["test"] = rng.normal(size=(mdata["mod2"].n_obs, mdata["mod2"].n_obs))

    return mdata


@pytest.fixture(scope="session")
def mudata_json_schema():
    schema = json.loads(resources.files(md).joinpath("acc/acc-schema-v1.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    return schema


@pytest.fixture(scope="session")
def anndata_schema_registry():
    anndata_schema_url = "https://github.com/scverse/anndata/raw/refs/{}/src/anndata/acc/acc-schema-v1.json"
    try:
        with urlopen(
            anndata_schema_url.format("heads/main" if anndata_version.is_prerelease else "tags/" + str(anndata_version))
        ) as response:
            anndata_schema = json.load(response)
    except HTTPError as e:
        if e.code == 429 and "CI" in os.environ:
            e.close()
            pytest.skip("running in CI and hitting server rate limit.")
        else:
            raise
    schema = referencing.Resource.from_contents(anndata_schema)
    return referencing.Registry().with_resource("https://anndata.scverse.org/page/acc-schema-v1.json", schema)


def test_anndata_accessors(mdata: md.MuData):
    assert ad.acc.A.obs["arange"] in mdata
    assert (mdata[ad.acc.A.obs["arange"]] == mdata.obs["arange"]).all()  # ty: ignore[missing-union-attribute]
    assert mdata[ad.acc.A.obs] is mdata.obs
    with pytest.raises(KeyError, match="test"):
        mdata[ad.acc.A.var["test"]]
    with pytest.raises(KeyError, match="there is one in"):
        mdata[ad.acc.A.var["assert-bool"]]
    with pytest.raises(IndexError, match="not a path to an array"):
        mdata[ad.acc.A.varm]


PATHS = [
    (A.mod["mod1"], lambda md: md.mod["mod1"]),
    (A["mod1"], lambda md: md["mod1"]),
    (A.mod["mod1"].var, lambda md: md.mod["mod1"].var),
    (A.mod["mod1"].var["assert-bool"], lambda md: md.mod["mod1"].var["assert-bool"].array),
    (A.mod["mod1"].X, lambda md: md.mod["mod1"].X),
    (A.mod["mod1"].X["obs_2", :], lambda md: md.mod["mod1"]["obs_2", :].X.squeeze()),
    (A.mod["mod1"].X[:, "mod1_var_1"], lambda md: md.mod["mod1"][:, "mod1_var_1"].X.squeeze()),
    (A["mod1"].layers, lambda md: md["mod1"].layers),
    (A["mod1"].layers["counts"], lambda md: md["mod1"].layers["counts"]),
    (A["mod1"].layers["counts"]["obs_2", :], lambda md: md["mod1"]["obs_2", :].layers["counts"].squeeze()),
    (A["mod2"].varm, lambda md: md["mod2"].varm),
    (A["mod2"].varm["test"], lambda md: md["mod2"].varm["test"]),
    (A["mod2"].obsp, lambda md: md["mod2"].obsp),
    (A["mod2"].obsp["test"], lambda md: md["mod2"].obsp["test"]),
    (A["mod2"].obsp["test"][:, "obs_2"], lambda md: md["mod2"].obsp["test"][:, md["mod2"].obs_names.get_loc("obs_2")]),
    (A.obsmap, lambda md: md.obsmap),
    (A.varmap, lambda md: md.varmap),
    (A.obsmap["mod1"], lambda md: md.obsmap["mod1"]),
    (A.varmap["mod2"], lambda md: md.varmap["mod2"]),
]

if anndata_version >= Version("0.14dev0"):
    PATHS.extend(
        [  # ty: ignore[invalid-argument-type]
            (A.uns["test_ad"], lambda md: md.uns["test_ad"]),
            (A.uns["test_ad"].AD, lambda md: md.uns["test_ad"]),
            (A.mod["mod2"].uns["test_ad"], lambda md: md.mod["mod2"].uns["test_ad"]),
            (A.mod["mod2"].uns["test_ad"].AD, lambda md: md.mod["mod2"].uns["test_ad"]),
        ]
    )


REPR_PATHS = [(A.mod["rna"], "A.mod['rna']"), (A.mod["rna"].X[:, "g"], "A.mod['rna'].X[:, 'g']")]
if anndata_version >= Version("0.14dev0"):
    REPR_PATHS.extend(
        [
            (A.mod["rna"].obsm["df"].DF["c"], "A.mod['rna'].obsm['df'].DF['c']"),
            (A.mod["rna"].uns["a"].AD.obs["x"], "A.mod['rna'].uns['a'].AD.obs['x']"),
        ]
    )


@pytest.mark.parametrize(("acc", "expected"), REPR_PATHS)
def test_repr(acc, expected: str):
    assert repr(acc) == expected
    assert eval(expected) == acc
    assert A.from_json(A.to_json(acc)) == acc


@pytest.mark.parametrize("acc", [path[0] for path in PATHS])
def test_in(mdata_augmented: md.MuData, acc):
    assert acc in mdata_augmented


@pytest.mark.parametrize(
    "acc",
    [
        A.mod["mod3"],
        A["mod3"],
        A.mod["mod3"].var,
        A.mod["mod1"].var["does_not_exist"],
        A.mod["mod3"].X,
        A.mod["mod3"].X["obs_2", :],
        A.mod["mod3"].X[:, "mod1_var_1"],
        A["mod2"].layers,
        A["mod1"].layers["does_not_exist"],
        A["mod1"].layers["does_not_exist"]["obs_2", :],
        A["mod1"].obsp,
        A["mod2"].obsp["does_not_exist"],
        A["mod2"].obsp["does_not_exist"][:, "obs_3"],
        A.obsmap["mod3"],
        A.varmap["mod3"],
    ],
)
def test_not_in(mdata: md.MuData, acc):
    assert acc not in mdata


@pytest.mark.parametrize(
    "acc_expected", [path for path in PATHS if isinstance(path[0], ad.acc.AdRef | ad.acc.RefAcc | md.acc.ModAcc)]
)
def test_get(mdata_augmented: md.MuData, acc_expected: tuple[ad.acc.AdRef | ad.acc.RefAcc, Callable[[md.MuData], Any]]):
    acc, expected = acc_expected

    val = mdata_augmented[acc]
    expected = expected(mdata_augmented)
    assert_equal(val, expected, exact=True)


def test_no_data():
    with pytest.raises(AttributeError):
        A.X  # noqa: B018
    with pytest.raises(AttributeError):
        A.layers  # noqa: B018

    for field in fields(A):
        assert field.name not in ("X", "layers")


def test_resolve():
    assert A.resolve("mod.rna.X[:, ACT1]") == A.mod["rna"].X[:, "ACT1"]
    assert A.resolve("obsmap.rna") == A.obsmap["rna"]

    with pytest.raises(ValueError, match="Unknown accessor"):
        A.resolve("rna.X[:, :]")

    with pytest.raises(ValueError, match="empty modality"):
        A.resolve("mod..X[:, :]")

    with pytest.raises(ValueError, match="period-separated"):
        A.resolve("abcd")

    with pytest.raises(ValueError, match="Unknown accessor"):
        A.resolve("layers.counts")


@pytest.mark.parametrize("vec", [None, True])
def test_resolve_vec_true(vec):
    assert A.resolve("mod.rna.X[:, ACT1]", vec=vec) == A.mod["rna"].X[:, "ACT1"]
    assert A.resolve("mod.rna.X[:, :]", vec=vec) == A.mod["rna"].X[:, :]
    assert A.resolve("obsm.test.2", vec=vec) == A.obsm["test"][2]


@pytest.mark.parametrize("vec", [None, False])
def test_resolve_vec_false(vec):
    assert A.resolve("mod.rna.X", vec=vec) == A.mod["rna"].X
    assert A.resolve("obsm.test") == A.obsm["test"]


def test_resolve_vec_mismatch():
    with pytest.raises(ValueError, match="refers to a whole container"):
        A.resolve("mod.rna.X", vec=True)
        A.resolve("mod.rna.X[:, :]", vec=True)
        A.resolve("obsm.test", vec=True)
    with pytest.raises(ValueError, match="refers to a vector"):
        A.resolve("mod.rna.X", vec=False)
        A.resolve("mod.rna.X[:, ACT1]", vec=False)
        A.resolve("mod.rna.X[:, :]", vec=False)
        A.resolve("obsm.test.2", vec=False)


@pytest.mark.parametrize(
    "acc", [path[0] for path in PATHS if not isinstance(path[0], ad.acc.MetaAcc | ad.acc.MapAcc | md.acc.ModMapAcc)]
)
def test_to_from_json(mudata_json_schema, anndata_schema_registry, acc):
    serialized = A.to_json(acc)
    jsonschema.validate(serialized, mudata_json_schema, registry=anndata_schema_registry)

    if anndata_version >= Version("0.14dev0"):
        if isinstance(acc, md.acc.AdRef) and isinstance(acc.acc, md.acc.ModMapAcc):
            assert serialized[0] == f"{acc.acc.dim}map"
            assert serialized[1] == acc.idx
        elif isinstance(acc, md.acc.AdRef):
            assert serialized[0] == "mod"
            assert serialized[1] == acc.acc.scope.mod
            assert ad.acc.A.from_json(serialized[2]) == md.acc._anndata_014._split_mod(acc)[1]  # ty: ignore[invalid-argument-type]
        elif isinstance(acc.scope, md.acc.ModItemAcc):
            assert serialized[0] == "mod"
            assert serialized[1] == (acc.mod if isinstance(acc, md.acc.ModAcc) else acc.scope.mod)
    else:
        if isinstance(acc, md.acc.AdRef) and isinstance(acc.acc, md.acc.ModMapAcc):
            assert serialized[0] == f"{acc.acc.dim}map"
            assert serialized[1] == acc.idx
        elif isinstance(acc, md.acc.AdRef):
            assert serialized[0] == "mod"
            assert serialized[1] == acc.acc.mod
            assert serialized[2] == ad.acc.A.to_json(acc)
        else:
            assert serialized[0] == "mod"
            assert serialized[1] == acc.mod

    assert A.from_json(serialized) == acc


@pytest.mark.parametrize(
    "acc",
    [path[0] for path in PATHS if isinstance(path[0], ad.acc.AdRef) and not isinstance(path[0].acc, md.acc.ModMapAcc)],
)
def test_to_from_json_mod(mudata_json_schema, anndata_schema_registry, acc):
    modA = A.mod["foobar"]

    serialized = modA.to_json(acc)
    jsonschema.validate(serialized, mudata_json_schema, registry=anndata_schema_registry)
    assert serialized[0] == "mod"
    assert serialized[1] == "foobar"
    assert serialized[2] == A.to_json(acc)[2]

    if anndata_version >= Version("0.14dev0"):
        assert A.from_json(serialized).acc.scope.mod == "foobar"  # ty: ignore[missing-attribute, missing-union-attribute]
    else:
        assert A.from_json(serialized).acc.mod == "foobar"  # ty: ignore[missing-attribute, missing-union-attribute]


@pytest.mark.skipif(anndata_version < Version("0.14dev0"), reason="anndata too old")
@pytest.mark.parametrize(
    "acc",
    [
        path
        for path, _ in PATHS
        if isinstance(path, ad.acc.AdRef | ad.acc.RefAcc)
        and not isinstance(path, ad.acc.MetaAcc | md.acc.ModMapAcc | getattr(ad.acc, "ItemAcc", None))
        and not (isinstance(path, ad.acc.AdRef) and isinstance(path.acc, md.acc.ModMapAcc))
    ],
)
def test_set(mdata_augmented: md.MuData, acc: ad.acc.AdRef | ad.acc.RefAcc, rng: np.random.Generator):
    size: tuple[int, int] | int
    scope = (acc.acc if isinstance(acc, ad.acc.AdRef) else acc).scope
    data = mdata_augmented if scope is None else scope.get(mdata_augmented)
    assert isinstance(data, ad.AnnData | md.MuData)
    if isinstance(acc, ad.acc.AdRef):
        size = data.n_obs if next(iter(acc.dims)) == "obs" else data.n_vars
    else:
        if isinstance(acc, ad.acc.LayerAcc):
            size = (data.n_obs, data.n_vars)
        elif isinstance(acc, ad.acc.MultiAcc | ad.acc.GraphAcc):
            size = data.n_obs if acc.dim == "obs" else data.n_vars
            size = (size, size)
    value: np.ndarray | dict[str, np.ndarray] = rng.poisson(size=size)

    if isinstance(acc, ad.acc.MapAcc):
        value = {"test": value}

    mdata_augmented[acc] = value
    assert (mdata_augmented[acc] == value).all()  # ty: ignore[missing-union-attribute]


@pytest.mark.skipif(anndata_version < Version("0.14dev0"), reason="anndata too old")
def test_set_nested(mdata_augmented: md.MuData, subtests: pytest.Subtests):
    mod1 = mdata_augmented["mod1"].copy()
    mod2 = mdata_augmented["mod2"].copy()
    adata = mod1.copy()
    adata.obs["test1"] = 42

    with subtests.test("setting modality"):
        mdata_augmented[A.mod["mod3"]] = adata
        assert mdata_augmented.mod.keys() == {"mod1", "mod2", "mod3"}
        assert_equal(mdata_augmented["mod3"], adata, exact=True)
        assert_equal(mdata_augmented["mod1"], mod1, exact=True)
        assert_equal(mdata_augmented["mod2"], mod2, exact=True)
    with subtests.test("setting global uns"):
        mdata_augmented[A.uns["test2"]] = mod1
        mdata_augmented[A.uns["test3"].AD] = mod1
        assert_equal(mdata_augmented.uns["test2"], mod1, exact=True)
        assert_equal(mdata_augmented.uns["test3"], mod1, exact=True)
    with subtests.test("setting modality uns"):
        mdata_augmented[A.mod["mod3"].uns["test2"]] = mod1
        mdata_augmented[A.mod["mod3"].uns["test3"].AD] = mod1
        assert_equal(mdata_augmented.mod["mod3"].uns["test2"], mod1, exact=True)
        assert_equal(mdata_augmented.mod["mod3"].uns["test3"], mod1, exact=True)


@pytest.mark.skipif(anndata_version < Version("0.14dev0"), reason="anndata too old")
@pytest.mark.parametrize(
    "acc",
    [
        path
        for path, _ in PATHS
        if isinstance(path, md.acc.ModMapAcc)
        or isinstance(path, ad.acc.AdRef)
        and isinstance(path.acc, md.acc.ModMapAcc)
    ],
)
def test_set_modmap_raises(mdata_augmented: md.MuData, acc: ad.acc.AdRef | ad.acc.RefAcc):
    with pytest.raises(NotImplementedError):
        mdata_augmented[acc] = np.arange(10)


@pytest.mark.skipif(anndata_version < Version("0.14dev0"), reason="anndata too old")
def test_set_unsupported(mdata: md.MuData):
    with pytest.raises(IndexError, match="Cannot index with"):
        mdata[A.obsm] = 1  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError, match="Unknown index"):
        mdata[1] = 1  # ty: ignore[invalid-assignment]
