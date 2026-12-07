# Natural Language Toolkit: model-artifact read/write sandbox tests
#
# Copyright (C) 2001-2026 NLTK Project
# URL: <https://www.nltk.org/>
# For license information, see LICENSE.TXT

"""Exploit tests for the model-artifact read/write APIs (GHSA-8mgp-746c-j5xp).

The advisory names six entry points that treated a caller-supplied model path as
an ordinary filename and so read or wrote outside the pathsec sandbox:
``TransitionParser.train``/``parse``, ``AveragedPerceptron.save``/``load``,
``PerceptronTagger.save_to_json`` and ``save_maxent_params``. Each one is driven
here with a path outside every allowed root and must refuse it without leaving
anything behind; each is paired with a negative control that removes the guard
and shows the exploit really lands, so no test can pass by never reaching a sink.
The broader per-sink escape matrix lives in ``test_pathsec_sweep_tag.py`` and the
maxent/NE chunker cases in ``test_maxent_ne_save_security.py``.

Staging note: an "outside" target is created under ``$HOME`` (the ``sandbox`` /
``pathsec_sandbox`` fixtures in conftest.py), never in ``tempfile.mkdtemp()``: a
private per-user system temp dir IS an allowed root on macOS/Windows, so a
target staged there would be correctly permitted and prove nothing.
"""

import builtins
import os
import pickle

import pytest

import nltk.pathsec as pathsec

_GOLD = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def _require_sklearn_stack():
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")


class _ReachedLoader(Exception):
    """Raised in place of the unpickler so a test can see what it was handed."""


# --- TransitionParser.train: caller-chosen model destination (write) ---------


def test_transitionparser_train_refuses_outside_model_file(sandbox):
    _require_sklearn_stack()
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    target = sandbox / "planted.model"
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.train([DependencyGraph(_GOLD)], str(target), verbose=False)
    assert not target.exists(), "the trained model was written outside the sandbox"


def test_transitionparser_train_guard_is_load_bearing(sandbox, monkeypatch):
    """Negative control: with the sandboxed open swapped back to the builtin the
    very same call writes the model outside the sandbox."""
    _require_sklearn_stack()
    import nltk.parse.transitionparser as tp
    from nltk.parse import DependencyGraph

    target = sandbox / "planted.model"
    monkeypatch.setattr(
        tp, "pathsec_open", lambda path, mode="r", **kw: builtins.open(path, mode)
    )
    tp.TransitionParser(tp.TransitionParser.ARC_STANDARD).train(
        [DependencyGraph(_GOLD)], str(target), verbose=False
    )
    assert target.exists() and target.stat().st_size > 0


def test_transitionparser_train_and_parse_inside_a_data_root(restricted_sandbox):
    """Over-block control: a model saved inside a data root round-trips."""
    _require_sklearn_stack()
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    model = os.path.join(restricted_sandbox, "tp.model")
    gold = DependencyGraph(_GOLD)
    parser = TransitionParser(TransitionParser.ARC_STANDARD)
    parser.train([gold], model, verbose=False)
    assert len(parser.parse([gold], model)) == 1


# --- TransitionParser.parse: caller-chosen model source (read) ---------------


def _plant_outside_model(outside):
    planted = outside / "planted.model"
    payload = pickle.dumps({"SECRET": "outside the sandbox"})
    planted.write_bytes(payload)
    return planted, payload


def test_transitionparser_parse_refuses_outside_model_file(sandbox, monkeypatch):
    import nltk.parse.transitionparser as tp

    planted, _ = _plant_outside_model(sandbox)
    seen = []

    def spy(f, **kwargs):
        seen.append(f.read())
        raise _ReachedLoader()

    monkeypatch.setattr(tp, "allowlisted_pickle_load", spy)
    parser = tp.TransitionParser(tp.TransitionParser.ARC_STANDARD)
    with pytest.raises(PermissionError):
        parser.parse([], str(planted))
    assert seen == [], "the outside model was opened and read"


def test_transitionparser_parse_guard_is_load_bearing(sandbox, monkeypatch):
    """Negative control: without the sandboxed open the outside bytes reach the
    unpickler."""
    import nltk.parse.transitionparser as tp

    planted, payload = _plant_outside_model(sandbox)
    seen = []

    def spy(f, **kwargs):
        seen.append(f.read())
        raise _ReachedLoader()

    monkeypatch.setattr(tp, "allowlisted_pickle_load", spy)
    monkeypatch.setattr(
        tp, "pathsec_open", lambda path, mode="r", **kw: builtins.open(path, mode)
    )
    with pytest.raises(_ReachedLoader):
        tp.TransitionParser(tp.TransitionParser.ARC_STANDARD).parse([], str(planted))
    assert seen == [payload]


@pytest.mark.parametrize(
    "spelling",
    ["traversal", "url-traversal", "file-url"],
)
def test_transitionparser_model_path_spellings_are_refused(pathsec_sandbox, spelling):
    """Every spelling of the outside model is refused, not just the plain one."""
    import nltk.parse.transitionparser as tp

    root, outside = pathsec_sandbox
    planted, _ = _plant_outside_model(outside)
    workdir = outside / "cwd"
    workdir.mkdir()
    os.chdir(str(workdir))
    rel_from_root = os.path.relpath(str(planted), str(root))
    value = {
        "traversal": os.path.join(str(root), rel_from_root),
        # To the kernel "http://../planted.model" is the directory "http:", an
        # empty component and ".."; i.e. a traversal out of the working dir.
        "url-traversal": "http://../planted.model",
        "file-url": "file://" + str(planted).replace(os.sep, "/"),
    }[spelling]
    with pytest.raises((PermissionError, ValueError)):
        tp.TransitionParser(tp.TransitionParser.ARC_STANDARD).parse([], value)


# --- pathsec.validate_path: a URL is not a filesystem path ---------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://../../etc/passwd",
        "HTTP://../x",
        "  https://../x",
        "ftp://../x",
        "file://evil",
        "file:///etc/passwd?x=1",
        "file:///etc/passwd#frag",
    ],
)
def test_url_shaped_paths_are_not_waved_through(pathsec_sandbox, url):
    """``validate_path`` used to ``return`` for any string containing ``://``,
    so ``pathsec.open("http://../../x", "w")`` reached ``os.open`` with no
    containment check at all and the kernel resolved it as a traversal."""
    root, outside = pathsec_sandbox
    workdir = outside / "cwd"
    workdir.mkdir()
    os.chdir(str(workdir))
    with pytest.raises(PermissionError):
        pathsec.validate_path(url, context="probe")
    with pytest.raises(PermissionError):
        pathsec.open(url, "w", context="probe")
    assert not list(workdir.iterdir())
    assert sorted(p.name for p in outside.iterdir()) == ["cwd"]


@pytest.mark.skipif(os.name != "posix", reason="'http:' is not a legal name on Windows")
def test_url_traversal_really_names_a_file_outside_the_working_dir(pathsec_sandbox):
    """Negative control: the string is a filesystem traversal, not a host."""
    root, outside = pathsec_sandbox
    workdir = outside / "cwd"
    workdir.mkdir()
    (workdir / "http:").mkdir()
    os.chdir(str(workdir))
    resolved = os.path.realpath("http://../escaped")
    assert resolved == os.path.join(os.path.realpath(str(workdir)), "escaped")
    resolved = os.path.realpath("http://../../escaped")
    assert resolved == os.path.join(os.path.realpath(str(outside)), "escaped")


# --- AveragedPerceptron.save / load ------------------------------------------


def test_averaged_perceptron_save_and_load_refuse_outside(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = sandbox / "weights.json"
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(target))
    assert not target.exists()

    target.write_text('{"s": {"NN": 1.0}}', encoding="utf-8")
    model = AveragedPerceptron()
    with pytest.raises(PermissionError):
        model.load(str(target))
    assert model.weights == {}


def test_averaged_perceptron_round_trip_inside_a_data_root(restricted_sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    target = os.path.join(restricted_sandbox, "weights.json")
    AveragedPerceptron({"f": {"NN": 1.0}}).save(target)
    model = AveragedPerceptron()
    model.load(target)
    assert model.weights == {"f": {"NN": 1.0}}


# --- PerceptronTagger.save_to_json -------------------------------------------


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    tagger.model.weights = {"f": {"NN": 1.0}}
    tagger.tagdict = {"the": "DT"}
    tagger.classes = {"NN", "DT"}
    return tagger


def test_save_to_json_refuses_outside_directory(sandbox):
    target = sandbox / "model_dir"
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang="eng", loc=str(target))
    assert not target.exists()


def test_save_to_json_default_location_is_inside_a_data_root(restricted_sandbox):
    """The default destination is a private staging dir inside a data root, so
    the trained model is written and read back without widening the sandbox."""
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    tagger = _tagger()
    tagger.save_to_json(lang="eng")
    real = os.path.realpath(tagger.save_dir)
    assert real.startswith(os.path.realpath(restricted_sandbox) + os.sep)
    back = PerceptronTagger(load=False)
    back.load_from_json(lang="eng", loc=FileSystemPathPointer(tagger.save_dir))
    assert back.tagdict == {"the": "DT"}


def test_assigned_save_dir_is_still_bounded(sandbox):
    """``save_dir`` stays assignable, but an assigned value earns no trust."""
    tagger = _tagger()
    tagger.save_dir = str(sandbox / "model_dir")
    with pytest.raises(PermissionError):
        tagger.save_to_json(lang="eng")
    assert not (sandbox / "model_dir").exists()


# --- write-side hardlink: truncation must not precede the link check ---------


@pytest.mark.skipif(os.name != "posix", reason="O_NOFOLLOW hardening is POSIX-only")
def test_write_through_in_root_hardlink_does_not_truncate_outside_file(
    pathsec_sandbox,
):
    """An in-root hardlink names an outside inode. Opening it with ``O_TRUNC``
    zeroed that outside file before ``st_nlink`` refused the open, so a refused
    model save still destroyed the victim's data (CWE-59)."""
    root, outside = pathsec_sandbox
    victim = outside / "victim.json"
    victim.write_text("ORIGINAL", encoding="utf-8")
    hard = root / "weights.json"
    try:
        os.link(str(victim), str(hard))
    except OSError:
        pytest.skip("cross-directory hardlinks are not permitted here")

    from nltk.tag.perceptron import AveragedPerceptron

    with pytest.raises(PermissionError):
        pathsec.open(str(hard), "w", context="probe")
    with pytest.raises(PermissionError):
        AveragedPerceptron({"f": {"NN": 1.0}}).save(str(hard))
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"


# --- the pinned-descriptor layer under save_to_json ---------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX-only path form")
def test_a_swapped_intermediate_directory_is_caught_by_the_fd_recheck(
    pathsec_sandbox, monkeypatch
):
    """O_NOFOLLOW only covers the leaf.

    With the caller-path check skipped (as a swapped parent between check and
    open would leave it), the descriptor's own real path must still be
    refused, so the model write cannot land outside the roots.
    """
    import nltk.tag.perceptron as perceptron

    victim = pathsec_sandbox.outside / "redirected"
    victim.mkdir()
    link = pathsec_sandbox.root / "plink"
    os.symlink(str(victim), str(link))

    real = perceptron.validate_path
    calls = []

    def count_the_recheck(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    # The caller-path check is validate_tool_dir, so that is the layer to bypass
    # here (as a parent directory swapped in between the check and the open
    # would leave it). validate_path is left LIVE and only counted: the
    # descriptor re-check inside _open_private_model_dir is the thing under
    # test, so skipping a call to it would disable it.
    if perceptron._dir_fd_write_supported():
        monkeypatch.setattr(perceptron, "validate_path", count_the_recheck)
    else:
        # Without the *at calls no descriptor pins where the files land, so
        # the sandbox's own validate_tool_dir re-check (pathsec's, not the
        # neutered module name) must be the layer that refuses instead.
        real_tool_dir = pathsec.validate_tool_dir

        def count_the_recheck(*args, **kwargs):
            calls.append(args)
            return real_tool_dir(*args, **kwargs)

        monkeypatch.setattr(pathsec, "validate_tool_dir", count_the_recheck)
    monkeypatch.setattr(
        perceptron, "validate_tool_dir", lambda value, *a, **k: os.fspath(value)
    )
    with pytest.raises((PermissionError, ValueError, OSError)):
        _tagger().save_to_json(lang="eng", loc=str(link / "leaf"))
    assert (
        not any((victim / "leaf").iterdir()) if (victim / "leaf").exists() else True
    )
    assert calls, "the descriptor was never re-validated"
