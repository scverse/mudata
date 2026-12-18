from os import PathLike
from pathlib import Path
from typing import Literal, cast

import anndata as ad
import h5py
from anndata._core.file_backing import AnnDataFileManager as _AnnDataFileManager


# AnnDataFileManager takes a weakref to the passed object, so None, object(), and other buildints don't work
# using a surrogate instead of an empty AnnData skips all the AnnData init logic, which is useful in
# performance-critical contexts
class _AnnDataSurrogate:
    pass


class MuDataFileManager(_AnnDataFileManager):
    def __init__(self, file_name: str | PathLike | None = None, filemode: Literal["r", "r+"] | None = None):
        self._counter = 0
        self._children: set[AnnDataFileManager] = set()
        if file_name is not None:
            file_name = Path(file_name)
        super().__init__(_AnnDataSurrogate(), file_name, filemode)  # ty: ignore[invalid-argument-type]

    def open(
        self, file_name: str | PathLike | None = None, filemode: Literal["r", "r+"] | None = None, add_ref=False
    ) -> bool:
        if self.is_open and (
            file_name is None and filemode is None or file_name == self.filename and filemode == self._filemode
        ):
            if add_ref:
                self._counter += 1
            return False

        if self.is_open:
            self._file.close()  # ty: ignore[missing-union-attribute]

        if file_name is not None:
            self.filename = file_name
        if filemode is not None:
            self._filemode = filemode
        if self.filename is None:
            raise ValueError("Cannot open backing file if backing not initialized")
        self._file = h5py.File(self.filename, self._filemode)
        self._counter = int(add_ref)
        for child in self._children:
            child._set_file()
        return True

    def close(self) -> None:
        for child in self._children:
            child.close()

    def _close(self) -> None:
        if self._counter > 0:
            self._counter -= 1
        if self._counter == 0 and self.is_open:
            self._file.close()  # ty: ignore[missing-union-attribute]

    def _to_memory_mode(self) -> None:
        if self.is_open:
            for m in self._children:
                m._to_memory_mode()
            self._file.close()  # ty: ignore[missing-union-attribute]
            self._file = None
            self.filename = None

    @property
    def is_open(self) -> bool:
        return (self._file is not None) and bool(self._file.id)


class AnnDataFileManager(_AnnDataFileManager):
    def __init__(self, adata: ad.AnnData, mod: str, parent: MuDataFileManager):
        self._parent = parent
        self._mod = mod
        parent._children.add(self)
        super().__init__(adata)

        if parent.is_open:
            self._set_file()

    def open(self, file_name: PathLike | str | None = None, filemode: Literal["r", "r+"] | None = None) -> None:
        if not self._parent.open(file_name, filemode, add_ref=True):
            self._set_file()

    def _set_file(self) -> None:
        if self._parent.is_open:
            self._file = cast(h5py.File, self._parent._file)["mod"][self._mod]

    @property
    def filename(self) -> Path | None:
        return self._parent.filename

    @filename.setter
    def filename(self, fname: PathLike | str | None) -> None:
        pass  # the setter is needed because it's used in ad._core.file_backing.AnnDataFileManager.__init__

    def close(self) -> None:
        self._parent._close()

    def _to_memory_mode(self) -> None:
        X = self._adata.X[()]
        if self._adata.raw is not None:
            self._adata.raw._X = self._adata.raw.X[()]
        self.close()
        self.filename = None
        if hasattr(self._adata, "_X"):  # anndata < 0.13
            self._adata._X = X
        else:
            self._adata.X = X  # anndata >= 0.13

    @property
    def is_open(self) -> bool:
        return self._parent.is_open
