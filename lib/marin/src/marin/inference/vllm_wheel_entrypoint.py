# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify a Marin vLLM wheel before invoking its normal CLI.

The launcher already names one promoted wheel URL, so startup only checks what building that command
cannot settle: the PEP 610 record identifies the promoted wheel, vLLM's compiled extension comes from
inside that distribution, and the GPU this process was scheduled onto is one the wheel was compiled for.
The first two are a pair. A leaked ``PYTHONPATH`` entry holding a complete vLLM install would satisfy the
extension check on its own, because its metadata and its extension agree with each other.

The extension is discovered from the wheel's own ``RECORD`` rather than hardcoded: vLLM renames its
core extension across CUDA toolchains (``vllm._C`` on CUDA 12, ``vllm._C_stable_libtorch`` on CUDA 13),
and a hardcoded name breaks the check when it next moves.
"""

import dataclasses
import importlib
import importlib.metadata
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

_SELECTED_SENTINEL = "MARIN_VLLM_WHEEL_SELECTED="
_VERIFIED_SENTINEL = "MARIN_VLLM_WHEEL_VERIFIED="


def configure_nvrtc_linker_path(distribution: importlib.metadata.Distribution) -> Path | None:
    """Expose the versioned CUDA NVRTC runtime under the linker name used by JIT extensions.

    NVIDIA's CUDA 13 NVRTC wheel ships ``libnvrtc.so.13`` but no unversioned ``libnvrtc.so``.
    FlashInfer invokes the system linker while vLLM starts FP8 models, and ``-lnvrtc`` therefore
    fails even though the runtime library is installed. Keep the installed wheel immutable: create
    the linker name in a process-private temporary directory and prepend that directory to the
    compile-time and runtime library search paths.

    Returns the temporary shim directory, or ``None`` when the distribution has no versioned NVRTC
    runtime.
    """
    candidates = sorted(
        Path(distribution.locate_file(file)).resolve()
        for file in distribution.files or ()
        if file.name.startswith("libnvrtc.so.") and "builtins" not in file.name
    )
    if not candidates:
        return None
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one versioned NVRTC runtime, found {candidates}")

    library = candidates[0]
    shim_directory = Path(tempfile.mkdtemp(prefix="marin-vllm-nvrtc-"))
    (shim_directory / "libnvrtc.so").symlink_to(library)
    for variable, directories in (
        ("LIBRARY_PATH", (shim_directory,)),
        ("LD_LIBRARY_PATH", (shim_directory, library.parent)),
    ):
        existing = os.environ.get(variable)
        prefix = os.pathsep.join(str(directory) for directory in directories)
        os.environ[variable] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
    return shim_directory


@dataclass(frozen=True)
class _WheelProvenance:
    release_tag: str
    sm_targets: tuple[str, ...]
    source_commit: str
    version: str
    wheel_sha256: str
    wheel_url: str

    @classmethod
    def from_json(cls, value: str) -> "_WheelProvenance":
        payload = json.loads(value)
        return cls(
            release_tag=payload["release_tag"],
            sm_targets=tuple(payload["sm_targets"]),
            source_commit=payload["source_commit"],
            version=payload["version"],
            wheel_sha256=payload["wheel_sha256"],
            wheel_url=payload["wheel_url"],
        )

    def record(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def installed_wheel_url_matches(direct_url: dict, expected_wheel_url: str) -> bool:
    """Whether a PEP 610 record identifies ``expected_wheel_url``.

    The URL is the only artifact identity available at runtime: uv drops the ``#sha256=`` fragment of
    a remote direct reference and writes an empty ``archive_info``, so there is no installed digest
    to compare against. Do not add a digest check here.
    """
    installed_url = urlsplit(direct_url["url"])
    installed_url_without_fragment = urlunsplit(installed_url._replace(fragment=""))
    return unquote(installed_url_without_fragment) == unquote(expected_wheel_url)


def _core_extension_module(distribution: importlib.metadata.Distribution) -> str:
    """The dotted module name of vLLM's core compiled extension, read from the wheel's ``RECORD``.

    Selecting the ``_C`` family by shape rather than a literal name keeps the verifier working across
    the toolchain rename (``_C`` -> ``_C_stable_libtorch``) that broke a hardcoded check once.
    """
    stems = {
        file.name.split(".", 1)[0]
        for file in distribution.files or ()
        if file.parts[:-1] == ("vllm",)
        and file.suffix in (".so", ".pyd", ".py")
        and (file.name.split(".", 1)[0] == "_C" or file.name.split(".", 1)[0].startswith("_C_"))
    }
    if len(stems) != 1:
        raise RuntimeError(f"Expected exactly one vLLM core (_C) extension under vllm/, found {sorted(stems)}")
    return f"vllm.{stems.pop()}"


def _patch_grugmoe_mxfp8() -> None:
    """Enable offline compressed-tensors MXFP8 loading in GrugMoeForCausalLM."""
    import importlib.util as _ilu

    spec = _ilu.find_spec("vllm.model_executor.models.grugmoe")
    if spec is None or spec.origin is None:
        raise RuntimeError("Could not locate vllm.model_executor.models.grugmoe")
    path = Path(spec.origin)
    src = path.read_text(encoding="utf-8")
    if "CompressedTensorsConfig" in src and "w13_weight_scale" in src:
        return

    imp_old = "from vllm.model_executor.layers.quantization.fp8 import Fp8Config\n"
    imp_new = (
        "from vllm.model_executor.layers.quantization.fp8 import Fp8Config\n"
        "from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (\n"
        "    CompressedTensorsConfig,\n"
        ")\n"
    )
    if imp_old not in src:
        raise RuntimeError("Expected Fp8Config import not found in grugmoe.py")
    src = src.replace(imp_old, imp_new, 1)

    guard_old = (
        "            and (\n"
        "                not isinstance(quant_config, Fp8Config)\n"
        "                or quant_config.is_checkpoint_fp8_serialized\n"
        "            )\n"
    )
    guard_new = (
        "            and not isinstance(quant_config, CompressedTensorsConfig)\n"
        "            and (\n"
        "                not isinstance(quant_config, Fp8Config)\n"
        "                or quant_config.is_checkpoint_fp8_serialized\n"
        "            )\n"
    )
    if guard_old not in src:
        raise RuntimeError("Expected _raise_for_unsupported_modes guard not found in grugmoe.py")
    src = src.replace(guard_old, guard_new, 1)

    map_old = (
        '    (\n'
        '        "experts.up_proj.weight",\n'
        '        "experts.routed_experts.w13_weight",\n'
        '        "w3",\n'
        '    ),\n'
        ')\n'
    )
    map_new = (
        '    (\n'
        '        "experts.up_proj.weight",\n'
        '        "experts.routed_experts.w13_weight",\n'
        '        "w3",\n'
        '    ),\n'
        '    (\n'
        '        "experts.gate_proj.weight_scale",\n'
        '        "experts.routed_experts.w13_weight_scale",\n'
        '        "w1",\n'
        '    ),\n'
        '    (\n'
        '        "experts.down_proj.weight_scale",\n'
        '        "experts.routed_experts.w2_weight_scale",\n'
        '        "w2",\n'
        '    ),\n'
        '    (\n'
        '        "experts.up_proj.weight_scale",\n'
        '        "experts.routed_experts.w13_weight_scale",\n'
        '        "w3",\n'
        '    ),\n'
        ')\n'
    )
    if map_old not in src:
        raise RuntimeError("Expected _EXPERT_WEIGHT_MAPPING not found in grugmoe.py")
    src = src.replace(map_old, map_new, 1)

    suf_old = (
        '            and suffix == "weight"\n'
        '        ):\n'
        '            if loaded_weight.ndim != 2:\n'
        '                raise ValueError(\n'
        '                    f"Split Grug expert weight must be 2D, got "\n'
        '                    f"{loaded_weight.ndim}D for {name!r}"\n'
        '                )\n'
        '            split_expert_id = int(expert_id)\n'
        '            name = f"{prefix}.{projection}.weight"\n'
    )
    suf_new = (
        '            and suffix in {"weight", "weight_scale"}\n'
        '        ):\n'
        '            if loaded_weight.ndim != 2:\n'
        '                raise ValueError(\n'
        '                    f"Split Grug expert weight must be 2D, got "\n'
        '                    f"{loaded_weight.ndim}D for {name!r}"\n'
        '                )\n'
        '            split_expert_id = int(expert_id)\n'
        '            name = f"{prefix}.{projection}.{suffix}"\n'
    )
    if suf_old not in src:
        raise RuntimeError("Expected split expert suffix check not found in grugmoe.py")
    src = src.replace(suf_old, suf_new, 1)

    path.write_text(src, encoding="utf-8")
    print(f"Patched {path} for offline compressed-tensors MXFP8 support", flush=True)


def main() -> None:
    expected = _WheelProvenance.from_json(sys.argv.pop(1))
    print(f"{_SELECTED_SENTINEL}{json.dumps(expected.record(), sort_keys=True)}", flush=True)

    # The installed version is not checked separately: promotion requires the release URL to carry the
    # declared version in its filename, so a distribution installed from that URL has that version.
    distribution = importlib.metadata.distribution("vllm")
    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        raise RuntimeError("Installed vLLM does not record direct wheel provenance")
    direct_url = json.loads(direct_url_text)
    if not installed_wheel_url_matches(direct_url, expected.wheel_url):
        raise RuntimeError(f"Installed vLLM URL {direct_url['url']} does not match {expected.wheel_url}")

    torch = importlib.import_module("torch")
    major, minor = torch.cuda.get_device_capability()
    compute_capability = f"{major}.{minor}"
    if compute_capability not in expected.sm_targets:
        raise RuntimeError(
            f"GPU compute capability {compute_capability} is not supported by verified wheel "
            f"targets {expected.sm_targets}"
        )

    distribution_root = Path(distribution.locate_file("")).resolve()
    extension_module = _core_extension_module(distribution)
    vllm_extension = importlib.import_module(extension_module)
    extension_path = vllm_extension.__file__
    assert extension_path is not None
    resolved_extension_path = Path(extension_path).resolve()
    if not resolved_extension_path.is_relative_to(distribution_root):
        raise RuntimeError(f"{extension_module} loaded outside the verified distribution: {resolved_extension_path}")

    try:
        nvrtc_distribution = importlib.metadata.distribution("nvidia-cuda-nvrtc")
    except importlib.metadata.PackageNotFoundError:
        pass
    else:
        configure_nvrtc_linker_path(nvrtc_distribution)

    provenance = {
        **expected.record(),
        "compute_capability": compute_capability,
        "extension_path": str(resolved_extension_path),
    }
    print(f"{_VERIFIED_SENTINEL}{json.dumps(provenance, sort_keys=True)}", flush=True)
    if os.environ.get("MARIN_VLLM_PATCH_GRUGMOE_MXFP8", "1") == "1":
        _patch_grugmoe_mxfp8()
    _maybe_enable_mochi_loop_hook()
    vllm_cli = importlib.import_module("vllm.entrypoints.cli.main")
    vllm_cli.main()


def _maybe_enable_mochi_loop_hook() -> None:
    """Opt-in CUDA-graph-safe hook activation for logbooks#203 Arms F1/F2 (no-op unless a matching hook .npz exists)."""
    import shutil

    hook_file = os.environ.get("MOCHI_LOOP_HOOK_FILE", "").strip()
    if not hook_file:
        served_name = None
        for idx, arg in enumerate(sys.argv):
            if arg == "--served-model-name" and idx + 1 < len(sys.argv):
                served_name = sys.argv[idx + 1]
                break
            if arg.startswith("--served-model-name="):
                served_name = arg.split("=", 1)[1]
                break
        if served_name:
            for root in (Path(__file__).resolve().parents[5], Path("/app")):
                cand = root / "logbooks" / "203-mochi-loop-v2" / "hooks" / f"{served_name}.npz"
                if cand.is_file():
                    hook_file = str(cand)
                    break
    if not hook_file or not os.path.isfile(hook_file):
        return

    src_hook_py = Path(__file__).with_name("mochi_loop_hook.py")
    if not src_hook_py.is_file():
        return
    shim_dir = Path(tempfile.mkdtemp(prefix="marin-mlh-shim-"))
    shutil.copy2(src_hook_py, shim_dir / "mochi_loop_hook.py")
    (shim_dir / "sitecustomize.py").write_text(
        "import mochi_loop_hook\nmochi_loop_hook.install_from_env()\n",
        encoding="utf-8",
    )
    os.environ["MOCHI_LOOP_HOOK_FILE"] = hook_file
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{existing}" if existing else str(shim_dir)
    if str(shim_dir) not in sys.path:
        sys.path.insert(0, str(shim_dir))
    importlib.import_module("mochi_loop_hook").install_from_env()
    print(f"[vllm_wheel_entrypoint] Enabled mochi_loop_hook from {hook_file}", flush=True)


if __name__ == "__main__":
    main()
