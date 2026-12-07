# Natural Language Toolkit: shared pytest fixtures for the pathsec sandbox tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Shared fixtures for the ``nltk.pathsec`` sandbox test suites.

Many security tests need the same setup: enforce pathsec against a single
throwaway data root, then either write inside it (which must succeed) or aim at a
path outside it (which must be refused). These fixtures centralize that setup so
each test file no longer repeats it.

``pytest`` discovers a ``conftest.py`` automatically, so any test module under
``nltk/test/unit`` can request these fixtures by name without importing anything.
"""

import os
import pathlib
import shutil
import tempfile
from collections import namedtuple

import pytest

import nltk.data
from nltk import pathsec


def make_home_dir(prefix):
    """A fresh directory under the real ``$HOME``. The caller removes it.

    Deliberately NOT a temp dir: on macOS (and Windows) the per-user temp dir is
    private and is itself an allowed pathsec root, so an attack target staged
    there would be (correctly) permitted and the test would not exercise the
    guard. ``$HOME`` behaves the same on every platform.
    """
    return tempfile.mkdtemp(prefix=prefix, dir=os.path.expanduser("~"))


def _make_outside_dir():
    """A fresh directory under the real ``$HOME`` that is guaranteed OUTSIDE
    every allowed pathsec root (see :func:`make_home_dir` for why not a temp
    dir)."""
    return pathlib.Path(make_home_dir(".nltk_sandbox_outside_"))


def _enforce_single_root(monkeypatch):
    """Turn ENFORCE on, restrict the allowed roots to one fresh data root, and
    invalidate the cached roots. Returns the data-root path. monkeypatch restores
    every mutated global at teardown."""
    # realpath folds an 8.3 short component (a Windows runner's profile under
    # RUNNER~1) to its long form, so an in-root path clears the short-name guard.
    data_root = os.path.realpath(make_home_dir(".nltk_sandbox_root_"))
    monkeypatch.setattr(pathsec, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", [data_root])
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None, raising=False)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None, raising=False)
    # staging_tempdir() memoises a process-global scratch dir; clear it so a dir
    # an earlier test allocated under the ambient root does not leak in, and it
    # is re-allocated under this enforced single root.
    monkeypatch.setattr(nltk.data, "_STAGING_TEMPDIR", None, raising=False)
    return data_root


@pytest.fixture
def sandbox(monkeypatch):
    """Enforce pathsec against a single throwaway data root and yield a fresh
    directory that is OUTSIDE every allowed root, which any patched file sink
    must refuse to read from / write to. The allowed data root and the outside
    dir are removed, and the working directory and every mutated pathsec global
    are restored, at teardown.
    """
    saved_cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield outside
    finally:
        os.chdir(saved_cwd)
        shutil.rmtree(outside, ignore_errors=True)
        # data_root also holds any staging dirs make_staging_dir created under it.
        shutil.rmtree(data_root, ignore_errors=True)


@pytest.fixture
def restricted_sandbox(monkeypatch):
    """Enforce pathsec against a single throwaway data root and yield that root
    (a path string). A write inside it succeeds; a caller-supplied path outside
    it must be refused. Use :func:`_make_outside_dir` (or the ``sandbox``
    fixture) for an out-of-root target.
    """
    data_root = _enforce_single_root(monkeypatch)
    try:
        yield data_root
    finally:
        shutil.rmtree(data_root, ignore_errors=True)


# A namedtuple so a test can either unpack ``root, outside = pathsec_sandbox`` or
# read ``pathsec_sandbox.root`` / ``.outside``.
PathsecSandbox = namedtuple("PathsecSandbox", ["root", "outside"])


@pytest.fixture
def pathsec_sandbox(monkeypatch):
    """Enforce pathsec against a single throwaway data root and yield BOTH the
    trusted ``root`` (a ``pathlib.Path``; writes inside it succeed) and an
    out-of-sandbox ``outside`` dir (a ``pathlib.Path`` that must be refused), for
    a test that needs both at once. Use ``sandbox`` / ``restricted_sandbox`` when
    only one is needed. The result unpacks as ``root, outside`` too.
    """
    saved_cwd = os.getcwd()
    data_root = _enforce_single_root(monkeypatch)
    outside = _make_outside_dir()
    try:
        yield PathsecSandbox(root=pathlib.Path(data_root), outside=outside)
    finally:
        os.chdir(saved_cwd)
        shutil.rmtree(outside, ignore_errors=True)
        shutil.rmtree(data_root, ignore_errors=True)
