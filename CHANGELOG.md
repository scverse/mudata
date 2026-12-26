# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.1.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [0.4.3] (Unreleased)

### Added

- `MuData` objects now have an `axis=-2` mode. In this mode, neither observations nor variables are shared.

### Changed

- Subsetting a MuData object should be a bit faster.

### Fixed

- Writing a `MuData` object to disk no longer creates an empty scalar on disk for a modality's `.X` attributes that are `None`.
- Calling `obs_names_make_unique()` / `var_names_make_unique()` after renaming some `.obs` / `.vars` of a modality and `update()`ing
  no longer sets the global `obs_names` / `var_names` in the wrong order.

## [0.4.2]

### Added

- `axis` arguments throughout mudata now accept semantic identifiers: Instead of `axis=0` you can write `axis="obs"` and similarly for other `axis` values.
- `treedata.TreeData` modalities now keep their trees when written to and read from `.h5mu` and Zarr, by calling `treedata.io.write_tree_elems` and `treedata.io.read_tree_elems` (requires a treedata version that provides them).
  The modality group stays a valid AnnData group and gets an `encoding-subtype = "treedata"` attribute. Previously such modalities were read back as plain AnnData without their trees.
- `io.write_h5mu` and `io.write_zarr` now have a `use` argument to only write part of the object to disk. This feature requires anndata >= 0.14.

### Deprecated

- `io.write_h5ad` and `io.write` in favor of `io.write_h5mu` / `io.write_zarr` with the new `use` argument.

### Changed

- The docs use the shared scverse theme from `scverse-doc` and its sidebar layout: Getting started, Guides, Reference and Project, with a new citation page.

### Fixed

- `mudata.concat()` no longer modifies the `.obsm` and `.varm` attributes of the input `MuData` objects.
- Compatibility with AnnData 0.14.

## [0.4.1]

### Fixed

- `update()` now preserves the index name of the global `obs_names` and `var_names`.

## [0.4.0]

### Added

- MuData accessors. These are similar to and build on [AnnData accessors](https://anndata.scverse.org/page/accessors.html), but add an additional
  level for modalities.

### Changed

- `update()` no longer automatically pulls obs/var columns from individual modalities by default. Set `mudata.set_options(pull_on_update=true)`
  to restore the old behavior. Use `pull_obs/pull_var` and `push_obs/push_var` for more flexibility.
- The settings API has changed. Use e.g. `mudata.settings.pull_on_update = True` instead of `mudata.set_options(pull_on_update=True)` and use
  `mudata.settings.override` as context manager for local settings overrides.

### Fixed

- `read_zarr()` now correctly restores the `axis` attribute.

## [0.3.10]

### Fixed

- More complete support for AnnData 0.13 accessors.

## [0.3.9]

### Fixed

- `obs_names_make_unique` and `var_names_make_unique` now preserve the `.obs.index.name` / `.var.index.name` of each modality and of the MuData object.
- Compatibility with AnnData 0.13.

## [0.3.8]

### Fixed

- `obs_vector` and `var_vector` once again return Pandas Series objects when appropriate. This fixes
  applying `sc.pl.umap` on a MuData object.
- `update` with `pull_on_update != None` works again when run on a MuData object where all modalities have empty `.obs` / `.var` but the global
  `.obs` or `.var` is not empty.

## [0.3.7]

### Fixed

- MuData objects with modalities containing `.raw` attributes can once again be read from disk.

## [0.3.6]

### Fixed

- `.obsmap` and `.varmap` are once again writeable.

## [0.3.5]

### Fixed

- `zarr` is once again an optional dependency.

## [0.3.4]

### Added

- `mudata.register_mudata_namespace()` functionality for adding custom functionality to `MuData` objects.

### Fixed

- `update()`, `push_obs()`, `push_var()`, `pull_obs()`, and `pull_var()` now try harder to preserve the dtype of the dataframe columns.

### Deprecated

- `MuData.mod_names`, `MuData.obs_keys`, `MuData.var_keys`, `MuData.obsm_keys`, `MuData.varm_keys`, `MuData.uns_keys`, `MuData.obs_vector`, `MuData.var_vector`.
  Their analogs in AnnData will be deprecated in AnnData 0.13.

## [0.3.3]

### Fixed

- Fixed an [issue](https://github.com/scverse/mudata/issues/103) in `update()` with duplicate obs_names and dataframes in obsm.
- Fixed an [issue](https://github.com/scverse/mudata/issues/109) with column ordering in `push_obs()`.
- Fixed an [issue](https://github.com/scverse/mudata/issues/107) in `update()` when there are more than 255 duplicates of an obs_name or var_name.
- Fixed an [issue](https://github.com/scverse/mudata/issues/112) where setting global `obs_names` or `var_names` would reorder modality-specific names.
- Pandas 3 compatibility.

## [0.3.2]

### Fixed

- Fixed an [issue](https://github.com/scverse/mudata/issues/99) in `update()`.

## [0.3.1]

### Fixed

- compatibility with anndata 0.10.9.

## [0.3.0]

### Added

- Pull/push interface for annotations: `pull_obs()`, `pull_var()`, `push_obs()`, `push_var()`.
- Conversion functions: `to_anndata()`, `to_mudata()`.
- Concatenation of MuData objects.
- `MuData.mod_names` attribute.
- Pretty-printing for `MuData.mod`.
- `fsspec` support for readers.

### Fixed

- Improved performance and behavior of `update()`.
  For compatibility reasons, this release keeps the old behaviour of pulling annotations on read/update as default.
- `read_zarr()` now supports `mod-order`.
- Correct handling of the `uns` attribute by views.

### Note

If you want to adopt the new update behaviour, set `mudata.set_options(pull_on_update=False)`.
This will be the default behaviour in the next release.
With it, the annotations will not be copied from the modalities on `update()` implicitly.

To copy the annotations explicitly, you will need to use `pull_obs()` and/or `pull_var()`.

## [0.2.4]

### Changed

- Requires anndata 0.10.8 or newer.

### Fixed

- Compatibility with numpy 2.0.
- Compatibility with anndata 0.11.

## [0.2.3]

### Fixed

- Fixes and improvements for backed objects, views, nested MuData objects, I/O and HTML representation.
- Pandas 2.0 compatibility.

## [0.2.2]

### Fixed

- `Path` objects now work in `mudata.read()`.

## [0.2.1]

### Added

- `MuData.__len__`.
  This should make it easier to build MuData into workflows that operate on data containers with length.
  In practice using `n_obs` should be preferred.

### Changed

- Default `dict` has replaced `OrderedDict`, e.g. in the `uns` slot, to improve compatibility with new serialisation versions.
  As of Python 3.6, dictionaries are insertion-ordered.

### Fixed

- Improvements and optimizations to `update()`.

## [0.2.0]

### Added

- [new axes interface](https://github.com/scverse/mudata/blob/master/docs/source/notebooks/axes.ipynb) that allows to use MuData objects as containers with different shared dimensions.

### Changed

- new I/O serialisation of [AnnData v0.8](https://anndata.scverse.org/page/release-notes/index.html#th-march-2022).

### Fixed

- Updating a MuData object with `MuData.update()` is even faster in many use cases.

## [0.1.2]

### Changed

- Improved documentation, including a new page describing the sharp bits.

### Fixed

- Updating a MuData object with `update()` is now much faster.

## [0.1.1]

- Various stability and bug fixes.

## [0.1.0]

Initial `mudata` release with `MuData`, previously a part of the `muon` framework.

[0.4.3]: https://github.com/scverse/mudata/releases/tag/v0.4.3
[0.4.2]: https://github.com/scverse/mudata/releases/tag/v0.4.2
[0.4.1]: https://github.com/scverse/mudata/releases/tag/v0.4.1
[0.4.0]: https://github.com/scverse/mudata/releases/tag/v0.4.0
[0.3.10]: https://github.com/scverse/mudata/releases/tag/v0.3.10
[0.3.9]: https://github.com/scverse/mudata/releases/tag/v0.3.9
[0.3.8]: https://github.com/scverse/mudata/releases/tag/v0.3.8
[0.3.7]: https://github.com/scverse/mudata/releases/tag/v0.3.7
[0.3.6]: https://github.com/scverse/mudata/releases/tag/v0.3.6
[0.3.5]: https://github.com/scverse/mudata/releases/tag/v0.3.5
[0.3.4]: https://github.com/scverse/mudata/releases/tag/v0.3.4
[0.3.3]: https://github.com/scverse/mudata/releases/tag/v0.3.3
[0.3.2]: https://github.com/scverse/mudata/releases/tag/v0.3.2
[0.3.1]: https://github.com/scverse/mudata/releases/tag/v0.3.1
[0.3.0]: https://github.com/scverse/mudata/releases/tag/v0.3.0
[0.2.4]: https://github.com/scverse/mudata/releases/tag/v0.2.4
[0.2.3]: https://github.com/scverse/mudata/releases/tag/v0.2.3
[0.2.2]: https://github.com/scverse/mudata/releases/tag/v0.2.2
[0.2.1]: https://github.com/scverse/mudata/releases/tag/v0.2.1
[0.2.0]: https://github.com/scverse/mudata/releases/tag/v0.2.0
[0.1.2]: https://github.com/scverse/mudata/releases/tag/v0.1.2
[0.1.1]: https://github.com/scverse/mudata/releases/tag/v0.1.1
[0.1.0]: https://github.com/scverse/mudata/releases/tag/v0.1.0
