"""Apply the published rank-two edit to an existing Qwen4 Hybrid MLX checkpoint."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import mlx.core as mx
import numpy as np

EDIT_SHA256 = "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"
PARTS = ("weight", "scales", "biases")


class Tensor:
    def __init__(self, path, header_size, metadata):
        self.path = path
        start, end = metadata["data_offsets"]
        self.offset = header_size + start
        self.shape = tuple(metadata["shape"])
        self.dtype = metadata["dtype"]
        self.experts = self.shape[0] if len(self.shape) == 3 else 1
        self.stride = (end - start) // self.experts
        size = {"BF16": 2, "U32": 4}[self.dtype]
        if end - start != int(np.prod(self.shape)) * size or header_size + end > path.stat().st_size:
            raise ValueError(f"Invalid tensor range in {path}")

    def read(self, expert):
        with self.path.open("rb") as f:
            data = os.pread(f.fileno(), self.stride, self.offset + expert * self.stride)
        dtype = "<u2" if self.dtype == "BF16" else "<u4"
        array = mx.array(np.frombuffer(data, dtype=dtype).reshape(self.shape[-2:]))
        return array.view(mx.bfloat16) if self.dtype == "BF16" else array

    def write(self, directory, expert, data):
        if len(data) != self.stride:
            raise ValueError("Requantized tensor changed size")
        with (directory / self.path.name).open("r+b") as f:
            offset = self.offset + expert * self.stride
            if os.pwrite(f.fileno(), data, offset) != len(data):
                raise OSError("Incomplete tensor write")


def targets(source, edit):
    if hashlib.sha256(edit.read_bytes()).hexdigest() != EDIT_SHA256:
        raise ValueError("Unexpected edit.safetensors SHA-256")
    edits = mx.load(str(edit))
    config = json.loads((source / "config.json").read_bytes())["quantization"]
    index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = {}
    for shard in set(index.values()):
        if Path(shard).name != shard:
            raise ValueError(f"Expected a flat Hybrid shard name: {shard}")
        with (source / shard).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            headers[shard] = (8 + size, json.loads(f.read(size)))

    result = []
    for name in sorted(k[:-2] for k in edits if k.endswith(".B")):
        key = (name.removesuffix(".weight").replace("model.language_model.", "language_model.model.")
               .replace(".experts.", ".switch_mlp."))
        basis, strength = edits[name + ".B"], edits[name + ".s"].item()
        options = config[key]
        tensors = []
        for suffix in PARTS:
            part = f"{key}.{suffix}"
            shard = index[part]
            size, metadata = headers[shard]
            tensors.append(Tensor(source / shard, size, metadata[part]))
        weight, scales, biases = tensors
        if not (basis.shape == (2048, 2) and strength == 1.5
                and options["mode"] == "affine" and options["group_size"] == 64
                and options["bits"] in (5, 8) and len(weight.shape) in (2, 3)
                and weight.dtype == "U32" and scales.dtype == biases.dtype == "BF16"
                and scales.shape == biases.shape and weight.shape[:-1] == scales.shape[:-1]
                and weight.shape[-2] == basis.shape[0]
                and weight.shape[-1] * 32 == scales.shape[-1] * options["group_size"] * options["bits"]):
            raise ValueError(f"Incompatible Hybrid tensor layout: {key}")
        result.append((key, basis, strength, options, tensors))
    if len(result) != 78 or len(edits) != 156:
        raise ValueError("Expected one basis and strength for each of 78 modules")
    return result


def edit_matrix(target, expert):
    _, basis, strength, options, parts = target
    packed, scales, biases = (part.read(expert) for part in parts)
    original = mx.dequantize(packed, scales, biases, dtype=mx.float32, **options)
    edited = original - strength * (basis @ (basis.T @ original))
    weight, scales, biases = mx.quantize(edited, **options)
    arrays = (weight, scales.astype(mx.bfloat16).view(mx.uint16), biases.astype(mx.bfloat16).view(mx.uint16))
    return tuple(np.asarray(array).tobytes() for array in arrays)


def convert(source, edit, output):
    mx.set_default_device(mx.cpu)
    plan = targets(source, edit)
    if output is None:
        # Exercise the numeric path for one matrix of each distinct projector type.
        checked = set()
        for target in plan:
            kind = tuple(target[0].split(".")[-2:])
            if kind not in checked:
                blocks = edit_matrix(target, 0)
                if any(len(data) != part.stride for data, part in zip(blocks, target[-1])):
                    raise ValueError(f"Unexpected repacked size: {target[0]}")
                checked.add(kind)
        print(f"Verified {len(plan)} target layouts and requantized {len(checked)} sample matrices")
        return

    if os.path.lexists(output) or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new output directory outside the input directory")
    files = [p for p in source.iterdir() if not p.name.startswith(".")]
    if any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Use the flat, merged Hybrid weights directory as input")
    same_volume = source.stat().st_dev == output.parent.stat().st_dev
    changed = sum(part.stride * part.experts for target in plan for part in target[-1])
    required = changed if same_volume else sum(p.stat().st_size for p in files)
    if shutil.disk_usage(output.parent).free < required + 128 * 1024**2:
        raise OSError(f"Insufficient free space for {required:,} bytes of model data")

    # Only edit verified original shards. An edited copy has the same tensor layout.
    hashes = json.loads((Path(__file__).resolve().parent / "sources/merged-sha256.json").read_text())
    for path in sorted({part.path for target in plan for part in target[-1]}):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[path.name]:
                raise ValueError(f"Expected the original Hybrid shard: {path.name}")

    libc = ctypes.CDLL(None, use_errno=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".hybrid-edit-") as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        for path in files:
            dst = stage / path.name
            if same_volume:
                if libc.clonefile(os.fsencode(path), os.fsencode(dst), 0):
                    raise OSError(ctypes.get_errno(), "APFS clonefile failed", str(path))
            else:
                shutil.copyfile(path, dst)
        for target in plan:
            name, parts = target[0], target[-1]
            print(f"Editing {name}", flush=True)
            for expert in range(parts[0].experts):
                for part, data in zip(parts, edit_matrix(target, expert)):
                    part.write(stage, expert, data)
        # Darwin RENAME_EXCL also protects against another writer finishing first.
        if libc.renamex_np(os.fsencode(stage), os.fsencode(output), 4):
            raise OSError(ctypes.get_errno(), "Could not publish new copy", str(output))
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("weights"), help="original merged weights")
    parser.add_argument("--edit", type=Path, required=True, help="pinned OpenUncensored edit.safetensors")
    parser.add_argument("--output", type=Path, help="new directory; omit for a read-only layout and numeric check")
    args = parser.parse_args()
    convert(args.model.expanduser().resolve(), args.edit.expanduser().resolve(),
            args.output.expanduser().absolute() if args.output else None)
