#!/usr/bin/env python3
"""
Convert a NeMo MagpieTTS checkpoint (decoder) to GGUF format for llama.cpp.

Usage — .nemo archive or unpacked directory:
    python convert_nemo_magpietts_to_gguf.py \
        --model-dir /path/to/model.nemo \
        --out-file  magpietts_dec.gguf

Usage — raw hparams + PyTorch Lightning checkpoint:
    python convert_nemo_magpietts_to_gguf.py \
        --hparams /path/to/hparams.yaml \
        --ckpt    /path/to/last.ckpt \
        --out-file magpietts_dec.gguf \
        [--dtype f16]

--model-dir accepts:
  - A .nemo file (tar archive with model_config.yaml + model_weights.ckpt)
  - A directory containing model_config.yaml + model_weights.ckpt

--hparams / --ckpt accepts:
  - hparams.yaml: PyTorch Lightning / NeMo training hparams (model config at top-level
    or under a 'cfg:' or 'model:' key)
  - *.ckpt: PyTorch Lightning checkpoint; weights are taken from 'state_dict' and
    any leading 'model.' prefix is stripped to match NeMo's naming convention.

Only the decoder sub-model is exported.  The encoder is *not* included because
the llama.cpp runtime feeds pre-computed encoder embeddings into the decoder via
the cross-attention "embd_enc" input slot (following the same pattern as T5).
"""

import argparse
import os
import sys
import struct
import yaml
import json
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Minimal GGUF writer (keeps this script self-contained)
# ---------------------------------------------------------------------------

GGUF_MAGIC       = 0x46554747  # "GGUF"
GGUF_VERSION     = 3
GGML_TYPE_F32    = 0
GGML_TYPE_F16    = 1

GGUFValueType = {
    "uint8":   0,  "int8":    1,  "uint16":  2,  "int16":   3,
    "uint32":  4,  "int32":   5,  "float32": 6,  "bool":    7,
    "string":  8,  "array":   9,  "uint64": 10,  "int64":  11,
    "float64": 12,
}


def _encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_kv(key: str, val) -> bytes:
    key_bytes = _encode_str(key)
    if isinstance(val, bool):
        return key_bytes + struct.pack("<I", GGUFValueType["bool"]) + struct.pack("<?", val)
    elif isinstance(val, int):
        return key_bytes + struct.pack("<I", GGUFValueType["uint32"]) + struct.pack("<I", val)
    elif isinstance(val, float):
        return key_bytes + struct.pack("<I", GGUFValueType["float32"]) + struct.pack("<f", val)
    elif isinstance(val, str):
        return key_bytes + struct.pack("<I", GGUFValueType["string"]) + _encode_str(val)
    else:
        raise TypeError(f"Unsupported KV type: {type(val)}")


class GGUFWriter:
    """Minimal GGUF writer."""

    def __init__(self, path: str, arch: str):
        self.path = path
        self.arch = arch
        self.kv_data   = b""
        self.n_kv      = 0
        self.tensors   = []   # list of (name, np.ndarray, is_embedding)

        self._add_kv("general.architecture", arch)
        self._add_kv("general.type", "model")

    def _add_kv(self, key: str, val):
        self.kv_data += _encode_kv(key, val)
        self.n_kv += 1

    def add_uint32(self, key: str, val: int):    self._add_kv(key, int(val))
    def add_float32(self, key: str, val: float): self._add_kv(key, float(val))
    def add_string(self, key: str, val: str):    self._add_kv(key, val)

    def add_tensor(self, name: str, data: np.ndarray, is_embedding: bool = False):
        self.tensors.append((name, data, is_embedding))

    def write(self):
        tensor_meta = b""
        tensor_data = b""

        offset = 0
        for name, data, is_embedding in self.tensors:
            # GGML/GGUF tensor layout convention (same for weights AND embedding tables):
            #
            # For a 2D numpy array of shape (a, b):
            #   - Store the bytes as-is (C-contiguous, no transpose).
            #   - Write GGUF shape reversed: ne[0]=b (innermost), ne[1]=a.
            #
            # Why: GGML element [i0, i1] is at byte offset i1*ne[0]*4 + i0*4.
            # With C-contiguous storage of shape (a, b), data[row, col] is at
            # byte offset row*b*4 + col*4.  Setting ne[0]=b and ne[1]=a gives
            # GGML[col, row] = data[row, col], so ggml_mul_mat(W, x) computes
            # W @ x correctly when W is stored as its original (out, in) numpy array.
            # The same reversed-shape convention makes ggml_get_rows correct for
            # embedding tables stored as (n_items, n_embd).
            #
            # This matches the convention used by gguf-py/gguf/gguf_writer.py
            # (line 268: shape[n_dims - 1 - j]).
            if data.ndim == 2:
                data_c = np.ascontiguousarray(data)
                gguf_shape = list(reversed(data_c.shape))
            else:
                data_c = np.ascontiguousarray(data)
                gguf_shape = list(data_c.shape)

            n_dims = data_c.ndim
            name_bytes = name.encode("utf-8")

            # GGUF tensor info layout: name(str), n_dims(u32), ne[](u64), type(u32), offset(u64)
            meta  = struct.pack("<Q", len(name_bytes))  # name length as uint64
            meta += name_bytes
            meta += struct.pack("<I", n_dims)
            for d in gguf_shape:
                meta += struct.pack("<Q", d)
            dtype = GGML_TYPE_F16 if data_c.dtype == np.float16 else GGML_TYPE_F32
            meta += struct.pack("<I", dtype)
            meta += struct.pack("<Q", offset)
            tensor_meta += meta

            raw = data_c.tobytes()
            # align to 32 bytes
            pad = (32 - (offset + len(raw)) % 32) % 32
            tensor_data += raw + b"\x00" * pad
            offset += len(raw) + pad

        with open(self.path, "wb") as f:
            f.write(struct.pack("<I", GGUF_MAGIC))
            f.write(struct.pack("<I", GGUF_VERSION))
            f.write(struct.pack("<Q", len(self.tensors)))
            f.write(struct.pack("<Q", self.n_kv))
            f.write(self.kv_data)
            f.write(tensor_meta)
            # align tensor data start
            pos = f.tell()
            pad = (32 - pos % 32) % 32
            f.write(b"\x00" * pad)
            f.write(tensor_data)

        print(f"Wrote {len(self.tensors)} tensors to {self.path}")


# ---------------------------------------------------------------------------
# Weight name mapping  (NeMo → GGUF)
# ---------------------------------------------------------------------------

# Architecture constants matching defaults in magpietts-dec.cpp
ARCH_NAME     = "magpietts-dec"
D_MODEL       = 768
SA_N_HEADS    = 12
SA_D_HEAD     = D_MODEL // SA_N_HEADS   # 64
XA_N_HEADS    = 1
XA_D_HEAD     = 128
N_ENC_LAYERS  = 6
N_DEC_LAYERS  = 12
D_FFN         = 3072
MAX_CTX       = 4096   # max_length_causal_mask


def _open_nemo_tar(model_dir: Path):
    """Return an open tarfile for the .nemo archive (uncompressed or gz).
    model_dir may be a directory containing a .nemo file, or a .nemo file itself."""
    import tarfile
    if model_dir.suffix == ".nemo" and model_dir.is_file():
        nemo_path = model_dir
    else:
        nemo_files = list(model_dir.glob("*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo file found in {model_dir}")
        nemo_path = nemo_files[0]
    # .nemo files may be uncompressed tar or gzipped tar
    try:
        return tarfile.open(nemo_path, "r:gz")
    except tarfile.ReadError:
        return tarfile.open(nemo_path, "r:")


def load_config(model_dir: Path) -> dict:
    """Load model_config.yaml from a directory or .nemo archive."""
    cfg_path = model_dir / "model_config.yaml"
    if not cfg_path.exists():
        with _open_nemo_tar(model_dir) as tar:
            member_name = next(
                m.name for m in tar.getmembers()
                if m.name.endswith("model_config.yaml")
            )
            return yaml.safe_load(tar.extractfile(member_name).read())
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def load_config_from_hparams(hparams_path: Path) -> dict:
    """
    Load model config from a PyTorch Lightning hparams.yaml.

    PL saves the full trainer config; the model part may be at top-level or
    nested under 'cfg:' or 'model:'.  We normalise to the same shape that
    load_config() returns (i.e. a dict whose top-level keys include 'model'
    or the model fields directly).
    """
    with open(hparams_path) as f:
        raw = yaml.safe_load(f)
    # Unwrap common nesting patterns
    if "cfg" in raw:
        raw = raw["cfg"]
    # raw is now either the full model config or has a 'model' sub-key —
    # either way it matches what load_config() returns.
    return raw


def load_weights(model_dir: Path) -> dict:
    """Load model_weights.ckpt from a directory or .nemo archive."""
    ckpt_path = model_dir / "model_weights.ckpt"
    if ckpt_path.exists():
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)

    import tempfile
    with _open_nemo_tar(model_dir) as tar:
        member_name = next(
            m.name for m in tar.getmembers()
            if m.name.endswith("model_weights.ckpt")
        )
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tmp:
            tmp.write(tar.extractfile(member_name).read())
            tmp_path = tmp.name
    weights = torch.load(tmp_path, map_location="cpu", weights_only=False)
    os.unlink(tmp_path)
    return weights


def load_weights_from_ckpt(ckpt_path: Path) -> dict:
    """
    Load weights from a PyTorch Lightning .ckpt file.

    PL checkpoints store weights under the 'state_dict' key and prefix every
    parameter name with 'model.' (the LightningModule attribute name).  Strip
    that prefix so the names match NeMo's model_weights.ckpt convention.
    """
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw)   # fall back to the dict itself if no wrapper

    # Strip the leading 'model.' added by LightningModule
    stripped = {}
    for k, v in sd.items():
        new_key = k[len("model."):] if k.startswith("model.") else k
        stripped[new_key] = v

    print(f"Loaded {len(stripped)} tensors from {ckpt_path.name} "
          f"(epoch={raw.get('epoch', '?')}, step={raw.get('global_step', '?')})")
    return stripped


def to_numpy(t: torch.Tensor, dtype_str: str) -> np.ndarray:
    t = t.float()
    if dtype_str == "f16":
        return t.numpy().astype(np.float16)
    return t.numpy().astype(np.float32)


def convert(cfg: dict, weights: dict, out_file: str, dtype_str: str = "f32"):

    # ------------------------------------------------------------------ config
    model_cfg  = cfg.get("model", cfg)   # top-level or under "model:"
    dec_cfg    = model_cfg.get("decoder", {})
    enc_cfg    = model_cfg.get("encoder", {})

    d_model    = int(model_cfg.get("embedding_dim", D_MODEL))
    n_dec      = int(dec_cfg.get("n_layers",   N_DEC_LAYERS))
    n_enc      = int(enc_cfg.get("n_layers",   N_ENC_LAYERS))
    d_ffn      = int(dec_cfg.get("d_ffn",      D_FFN))
    sa_n_heads = int(dec_cfg.get("sa_n_heads", SA_N_HEADS))
    xa_n_heads = int(dec_cfg.get("xa_n_heads", XA_N_HEADS))
    xa_d_head  = int(dec_cfg.get("xa_d_head",  XA_D_HEAD))
    max_ctx    = int(dec_cfg.get("max_length_causal_mask", MAX_CTX))

    # vocab size: derive from the actual embedding tables present in the checkpoint
    # so we don't rely on codec_size being correct in the config.
    num_codebooks = 0
    while f"audio_embeddings.{num_codebooks}.weight" in weights:
        num_codebooks += 1
    if num_codebooks == 0:
        # fallback: no audio_embeddings → single tok_embd
        num_codebooks = 1
    # tokens_per_book = rows in one embedding table (may differ from config)
    embd0_key = "audio_embeddings.0.weight"
    if embd0_key in weights:
        tokens_per_book = weights[embd0_key].shape[0]
    else:
        tokens_per_book = int(model_cfg.get("codec_size", 1024)) + 8
    fsf    = int(model_cfg.get("frame_stacking_factor", 1))
    n_vocab = tokens_per_book * num_codebooks * fsf

    norm_eps = float(dec_cfg.get("layer_norm_eps", 1e-5))

    print(f"Model config: d_model={d_model}, n_dec={n_dec}, n_enc={n_enc}")
    print(f"  FFN d={d_ffn}, SA heads={sa_n_heads}, XA heads={xa_n_heads}×{xa_d_head}d")
    print(f"  vocab={n_vocab} ({num_codebooks}×{tokens_per_book}×{fsf}), max_ctx={max_ctx}")

    # ------------------------------------------------------------------ writer
    gguf = GGUFWriter(out_file, ARCH_NAME)

    # MagpieTTS uses audio codec tokens, not text — signal "no text vocab"
    gguf.add_string("tokenizer.ggml.model", "no_vocab")
    gguf.add_uint32(f"{ARCH_NAME}.vocab_size",               n_vocab)
    gguf.add_uint32(f"{ARCH_NAME}.context_length",           max_ctx)
    gguf.add_uint32(f"{ARCH_NAME}.embedding_length",         d_model)
    gguf.add_uint32(f"{ARCH_NAME}.block_count",              n_dec)   # dec_n_layer = n_layer here
    gguf.add_uint32(f"{ARCH_NAME}.feed_forward_length",      d_ffn)
    gguf.add_uint32(f"{ARCH_NAME}.attention.head_count",     sa_n_heads)
    gguf.add_uint32(f"{ARCH_NAME}.attention.head_count_kv",  sa_n_heads)
    gguf.add_float32(f"{ARCH_NAME}.attention.layer_norm_epsilon", norm_eps)
    gguf.add_uint32(f"{ARCH_NAME}.cross_attention.head_count", xa_n_heads)
    gguf.add_uint32(f"{ARCH_NAME}.cross_attention.key_length",  xa_d_head)

    # ------------------------------------------------------------------ tensors
    def add(gguf_name: str, key: str):
        if key not in weights:
            print(f"  WARNING: tensor '{key}' not found, skipping")
            return
        arr = to_numpy(weights[key], dtype_str)
        gguf.add_tensor(gguf_name, arr)
        print(f"  {gguf_name:60s}  {arr.shape}  {arr.dtype}")

    # token embeddings  (audio_embeddings or tok_embd)
    # NeMo has num_codebooks separate embedding tables; at each decode step
    # the 8 token IDs are each looked up in their respective table and the
    # results are averaged to produce one hidden vector.
    #
    # We concatenate all tables into a single GGUF tensor so the GGML graph
    # can still use a single ggml_get_rows lookup — BUT the input token IDs
    # must be pre-offset by the caller: codebook c, local token t → ID = c*tokens_per_book + t.
    # The GGML graph builder averages by doing num_codebooks separate ggml_get_rows
    # calls on this table with appropriate offsets, then summing and scaling.
    if embd0_key in weights:
        parts = [weights[f"audio_embeddings.{c}.weight"].float()
                 for c in range(num_codebooks)]
        embd = torch.cat(parts, dim=0)  # (n_vocab, d_model)
        gguf.add_tensor("token_embd.weight", to_numpy(embd, dtype_str), is_embedding=True)
        print(f"  token_embd.weight  {list(embd.shape)}  (concat of {num_codebooks} tables, {tokens_per_book} tokens each)")
        # store the per-codebook table size so the runtime knows the offset stride
        gguf.add_uint32(f"{ARCH_NAME}.audio_codebook_size",  tokens_per_book)
        gguf.add_uint32(f"{ARCH_NAME}.num_audio_codebooks",  num_codebooks)
    else:
        arr = to_numpy(weights["decoder.tok_embd.weight"], dtype_str)
        gguf.add_tensor("token_embd.weight", arr, is_embedding=True)
        print(f"  token_embd.weight  {arr.shape}")

    # positional embeddings  (decoder.position_embeddings.weight)
    pos_key = "decoder.position_embeddings.weight"
    if pos_key in weights:
        # NeMo stores as (max_ctx, d_model); is_embedding=True stores rows per item
        # so ggml_get_rows(pos_embd, [pos]) returns the correct 768-dim vector.
        pos_w = weights[pos_key].float()
        gguf.add_tensor("position_embd.weight", to_numpy(pos_w, dtype_str), is_embedding=True)
        print(f"  position_embd.weight  {list(pos_w.shape)}")

    # output norm
    add("dec.output_norm.weight", "decoder.norm_out.weight")

    # output projection: NeMo uses "final_proj" (nn.Linear with bias)
    for out_key in ("final_proj.weight", "output_proj.weight"):
        if out_key in weights:
            add("output.weight", out_key)
            break
    for bias_key in ("final_proj.bias", "output_proj.bias"):
        if bias_key in weights:
            add("output.bias", bias_key)
            break

    # per-layer decoder weights
    for i in range(n_dec):
        pfx = f"decoder.layers.{i}"

        # ---- self-attention ----
        add(f"dec.blk.{i}.attn_norm.weight",  f"{pfx}.norm_self.weight")

        # qkv_net is a combined [3*n_heads*d_head, d_model] weight; split into Q/K/V
        qkv_key = f"{pfx}.self_attention.qkv_net.weight"
        if qkv_key in weights:
            qkv = weights[qkv_key].float()   # (3*n_heads*d_head, d_model)
            chunk = d_model  # = n_heads * d_head
            q_w = qkv[:chunk]
            k_w = qkv[chunk:2*chunk]
            v_w = qkv[2*chunk:]
            gguf.add_tensor(f"dec.blk.{i}.attn_q.weight", to_numpy(q_w, dtype_str))
            gguf.add_tensor(f"dec.blk.{i}.attn_k.weight", to_numpy(k_w, dtype_str))
            gguf.add_tensor(f"dec.blk.{i}.attn_v.weight", to_numpy(v_w, dtype_str))
        add(f"dec.blk.{i}.attn_o.weight",     f"{pfx}.self_attention.o_net.weight")

        # ---- cross-attention ----
        add(f"dec.blk.{i}.cross_attn_norm.weight",     f"{pfx}.norm_xattn_query.weight")
        add(f"dec.blk.{i}.cross_attn_mem_norm.weight", f"{pfx}.norm_xattn_memory.weight")
        add(f"dec.blk.{i}.cross_attn_q.weight",        f"{pfx}.cross_attention.q_net.weight")

        # kv_net is combined [2*xa_n_heads*xa_d_head, d_memory]; split into K/V
        kv_key = f"{pfx}.cross_attention.kv_net.weight"
        if kv_key in weights:
            kv = weights[kv_key].float()
            chunk = xa_n_heads * xa_d_head
            k_w = kv[:chunk]
            v_w = kv[chunk:]
            gguf.add_tensor(f"dec.blk.{i}.cross_attn_k.weight", to_numpy(k_w, dtype_str))
            gguf.add_tensor(f"dec.blk.{i}.cross_attn_v.weight", to_numpy(v_w, dtype_str))
        add(f"dec.blk.{i}.cross_attn_o.weight", f"{pfx}.cross_attention.o_net.weight")

        # ---- FFN (PositionwiseConvFF with kernel_size=1) ----
        add(f"dec.blk.{i}.ffn_norm.weight",   f"{pfx}.norm_pos_ff.weight")
        # proj.conv.weight shape in NeMo: (d_ffn, d_model, 1)  → squeeze last dim
        proj_key = f"{pfx}.pos_ff.proj.conv.weight"
        if proj_key in weights:
            w = weights[proj_key].float().squeeze(-1)  # (d_ffn, d_model)
            gguf.add_tensor(f"dec.blk.{i}.ffn_up.weight",   to_numpy(w, dtype_str))
            print(f"  dec.blk.{i}.ffn_up.weight  {w.shape}")
        onet_key = f"{pfx}.pos_ff.o_net.conv.weight"
        if onet_key in weights:
            w = weights[onet_key].float().squeeze(-1)  # (d_model, d_ffn)
            gguf.add_tensor(f"dec.blk.{i}.ffn_down.weight", to_numpy(w, dtype_str))
            print(f"  dec.blk.{i}.ffn_down.weight  {w.shape}")

    gguf.write()


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--model-dir",
        help=".nemo archive or directory containing model_config.yaml + model_weights.ckpt",
    )
    src.add_argument(
        "--hparams",
        help="hparams.yaml from a PyTorch Lightning / NeMo training run",
    )

    parser.add_argument(
        "--ckpt",
        help="PyTorch Lightning .ckpt file (required when --hparams is used)",
    )
    parser.add_argument("--out-file", required=True, help="Output GGUF file path")
    parser.add_argument(
        "--dtype", choices=["f32", "f16"], default="f32",
        help="Data type for tensors (default: f32)",
    )
    args = parser.parse_args()

    if args.hparams and not args.ckpt:
        parser.error("--ckpt is required when --hparams is used")

    if args.model_dir:
        model_dir = Path(args.model_dir)
        cfg     = load_config(model_dir)
        weights = load_weights(model_dir)
    else:
        cfg     = load_config_from_hparams(Path(args.hparams))
        weights = load_weights_from_ckpt(Path(args.ckpt))

    convert(cfg, weights, args.out_file, args.dtype)


if __name__ == "__main__":
    main()
