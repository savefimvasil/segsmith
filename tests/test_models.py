"""Model loading without any model: device choice, precision, and what a failed download turns into."""
import os
import subprocess
import sys

import pytest

from segsmith import models
from segsmith.models import AccessError, ModelError, _load_error, half_dtype, pick_device


def test_default_repos_are_the_official_ones():
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEGSMITH_")}
    code = "from segsmith import models as m; print(m.SAM3_REPO, m.ONEFORMER_REPO, m.MOGE_REPO)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.stdout.split() == ["facebook/sam3", "shi-labs/oneformer_ade20k_swin_tiny", "Ruicheng/moge-2-vitb-normal"]
    env["SEGSMITH_SAM3_MODEL"] = "/models/sam3"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert r.stdout.split()[0] == "/models/sam3"


def test_pick_device():
    torch = pytest.importorskip("torch")
    assert pick_device("auto") in ("cuda", "mps", "cpu")
    assert pick_device("cpu") == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(SystemExit, match="no CUDA GPU"):
            pick_device("cuda")
    if not torch.backends.mps.is_available():
        with pytest.raises(SystemExit, match="MPS"):
            pick_device("mps")


def test_half_precision_only_on_a_gpu():
    torch = pytest.importorskip("torch")
    assert half_dtype("cuda", True) == torch.float16 and half_dtype("mps", True) == torch.float16
    assert half_dtype("cpu", True) == torch.float32
    assert half_dtype("cuda", False) == torch.float32


class GatedRepoError(Exception):
    pass


class LocalEntryNotFoundError(Exception):
    pass


def test_gated_download_explains_how_to_get_access():
    for e in (GatedRepoError("Access to model facebook/sam3 is restricted"), OSError("401 Client Error: Unauthorized"),
              OSError("You are trying to access a gated repo.")):
        err = _load_error("SAM 3", "facebook/sam3", "--sam3-model", e)
        assert isinstance(err, AccessError) and isinstance(err, ModelError)
        text = str(err)
        assert "huggingface.co/facebook/sam3" in text and "hf auth login" in text and "segsmith check" in text


def test_no_connection_says_so():
    e = LocalEntryNotFoundError("Cannot find the requested files in the disk cache and outgoing traffic has been disabled")
    for name, repo, opt in (("SAM 3", "facebook/sam3", "--sam3-model"), ("OneFormer", "shi-labs/x", "--oneformer-model"),
                            ("MoGe-2", "Ruicheng/x", "--moge-model")):
        err = _load_error(name, repo, opt, e)
        assert isinstance(err, ModelError) and not isinstance(err, AccessError)
        assert repo in str(err) and opt in str(err) and "internet connection" in str(err)
    wrapped = OSError("We couldn't connect to 'https://huggingface.co' to load the files")
    assert isinstance(_load_error("OneFormer", "shi-labs/x", "--oneformer-model", wrapped), ModelError)


def test_nothing_cached_and_nothing_fetched_is_explained(monkeypatch):
    """What transformers really raises offline with an empty cache: a generic OSError without a cause."""
    e = OSError("Can't load image processor for 'facebook/sam3'. If you were trying to load it from "
                "'https://huggingface.co/models', make sure you don't have a local directory with the same name.")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    err = _load_error("SAM 3", "facebook/sam3", "--sam3-model", e)
    assert isinstance(err, ModelError) and not isinstance(err, AccessError)
    text = str(err)
    assert "internet connection" in text and "--sam3-model" in text and "HF_HUB_OFFLINE" not in text
    assert "gated" in text and "hf auth login" in text              # for SAM 3 the gate is the other usual reason
    assert "gated" not in str(_load_error("OneFormer", "shi-labs/x", "--oneformer-model", e))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert "HF_HUB_OFFLINE" in str(_load_error("SAM 3", "facebook/sam3", "--sam3-model", e))


def test_a_model_folder_that_does_not_exist_is_named(tmp_path):
    e = OSError("Can't load image processor for '/nowhere/sam3'.")
    for repo in (str(tmp_path / "missing"), "./weights/sam3", "~/models/sam3", "C:\\models\\sam3"):
        err = _load_error("SAM 3", repo, "--sam3-model", e)
        assert isinstance(err, ModelError) and "not a folder" in str(err) and repo in str(err)
        assert "internet" not in str(err)
    assert models.local_or_repo("~/models/sam3") == os.path.expanduser("~/models/sam3")
    assert models.local_or_repo("facebook/sam3") == "facebook/sam3"


def test_other_errors_and_local_folders_pass_through(tmp_path):
    e = RuntimeError("size mismatch for backbone.weight")
    assert _load_error("SAM 3", "facebook/sam3", "--sam3-model", e) is e
    gated = OSError("403 Forbidden: gated")
    assert _load_error("SAM 3", str(tmp_path), "--sam3-model", gated) is gated      # a local folder: not an access problem
    assert _load_error("OneFormer", "shi-labs/x", "--oneformer-model", gated) is gated   # only SAM 3 is gated


def test_old_transformers_is_named(monkeypatch):
    transformers = pytest.importorskip("transformers")
    with pytest.raises(ModelError, match="too old"):
        models._transformers("Sam3ModelThatDoesNotExist")
    assert models._transformers("AutoConfig") == [transformers.AutoConfig]


def test_sam3_load_failure_becomes_access_error(monkeypatch):
    pytest.importorskip("torch")

    class Proc:
        @classmethod
        def from_pretrained(cls, repo, **kw):
            raise GatedRepoError("Cannot access gated repo for url https://huggingface.co/facebook/sam3 (401)")

    monkeypatch.setattr(models, "_transformers", lambda *names: [Proc, Proc])
    with pytest.raises(AccessError):
        models.Sam3("cpu", "facebook/sam3")
    with pytest.raises(AccessError):
        models.Sam3("cpu", "facebook/sam3", half=True)
