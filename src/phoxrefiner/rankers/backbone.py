"""Prepare a user-supplied copy of the reference RXNFP model without editing it."""

from hashlib import sha256
from io import BytesIO

EXPECTED = {
    "config.json": "024d89cb6056e146e066ebbcd9d565d6968d53e82953570a8b110b26495d7d4b",
    "vocab.txt": "399868a653e85549ce150af4a1f6cd2776240c6a3d951ced2120565f00f027fd",
    "pytorch_model.bin": "50a6ed263d33ae759affa82c1e85554cc5ea9f56145f5c7fb39b6c25d4356437",
    "model.safetensors": "222181c973cc69d179748ca13bd267bddea2db4bc8ff15b81e58453459297e5c",
}


def verify(filename, content):
    if sha256(content).hexdigest() != EXPECTED[filename]:
        raise ValueError(
            f"Reference RXNFP checksum mismatch for {filename}. Check the model variant and file integrity."
        )
    return content


def prepare(source, dest):
    def load(name):
        data = (source / name).read_bytes()
        if name in ("config.json", "vocab.txt"):
            data = data.replace(b"\r\n", b"\n")
        return verify(name, data)

    files = {key: load(key) for key in ("config.json", "vocab.txt")}
    target = "model.safetensors"
    if (source / target).is_file():
        files[target] = load(target)
    else:
        import torch
        from safetensors.torch import save

        # Decode only the byte-verified reference state dict. Cloning breaks
        # tensor aliases so both embedding and prediction keys can be serialized.
        state = torch.load(
            BytesIO(load("pytorch_model.bin")), map_location="cpu", weights_only=True
        )
        output = save({key: value.contiguous().clone() for key, value in state.items()})
        files[target] = verify(target, output)
    dest.mkdir(parents=True, exist_ok=False)
    for key, contents in files.items():
        with (dest / key).open("xb") as stream:
            stream.write(contents)
