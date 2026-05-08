"""
Python ctypes wrapper for the MagpieTTS GGML decoder.

Loads a MagpieTTS GGUF model via libllama.so and exposes a simple Python API
for encoder-decoder inference — no subprocess, no temp files.

Usage:
    from magpietts_decoder import MagpieTTSDecoder
    import numpy as np

    dec = MagpieTTSDecoder("/tmp/magpietts_dec_v3.gguf", n_gpu_layers=0, n_threads=4)
    dec.set_encoder(enc_embeddings)          # float32 array (enc_len, n_embd)
    logits = dec.decode(dec_embedding, pos)  # float32 array (1, n_embd) → (n_vocab,)
    dec.reset_kv_cache()
    dec.close()
"""

import ctypes
import ctypes.util
import os
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Locate libllama.so
# ---------------------------------------------------------------------------

_DEFAULT_LIB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "build", "bin", "libllama.so",
)


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    path = lib_path or _DEFAULT_LIB
    if not os.path.exists(path):
        found = ctypes.util.find_library("llama")
        if found:
            path = found
        else:
            raise FileNotFoundError(
                f"libllama.so not found at {path}. "
                "Pass lib_path= or build llama.cpp first."
            )
    return ctypes.CDLL(path)


# ---------------------------------------------------------------------------
# ctypes struct definitions (must match llama.h exactly)
# ---------------------------------------------------------------------------

c_int32  = ctypes.c_int32
c_uint32 = ctypes.c_uint32
c_int8   = ctypes.c_int8
c_float  = ctypes.c_float
c_bool   = ctypes.c_bool
c_void_p = ctypes.c_void_p
c_int    = ctypes.c_int        # enums are 4-byte ints on Linux x86-64
c_size_t = ctypes.c_size_t


class LlamaModelTensorBuftOverride(ctypes.Structure):
    """Matches struct llama_model_tensor_buft_override in llama.h.
    Array must be terminated by a sentinel entry with pattern=NULL."""
    _fields_ = [
        ("pattern", ctypes.c_char_p),  # glob/substring matched against tensor name
        ("buft",    c_void_p),         # ggml_backend_buffer_type_t (opaque pointer)
    ]


class LlamaModelParams(ctypes.Structure):
    """Matches struct llama_model_params in llama.h."""
    _fields_ = [
        ("devices",                    c_void_p),   # ggml_backend_dev_t*
        ("tensor_buft_overrides",      c_void_p),   # llama_model_tensor_buft_override*
        ("n_gpu_layers",               c_int32),
        ("split_mode",                 c_int),      # enum llama_split_mode
        ("main_gpu",                   c_int32),
        ("tensor_split",               c_void_p),   # const float*
        ("progress_callback",          c_void_p),   # function pointer
        ("progress_callback_user_data",c_void_p),
        ("kv_overrides",               c_void_p),   # llama_model_kv_override*
        # booleans kept together
        ("vocab_only",     c_bool),
        ("use_mmap",       c_bool),
        ("use_direct_io",  c_bool),
        ("use_mlock",      c_bool),
        ("check_tensors",  c_bool),
        ("use_extra_bufts",c_bool),
        ("no_host",        c_bool),
        ("no_alloc",       c_bool),
    ]


class LlamaContextParams(ctypes.Structure):
    """Matches struct llama_context_params in llama.h."""
    _fields_ = [
        ("n_ctx",             c_uint32),
        ("n_batch",           c_uint32),
        ("n_ubatch",          c_uint32),
        ("n_seq_max",         c_uint32),
        ("n_threads",         c_int32),
        ("n_threads_batch",   c_int32),
        # enums
        ("rope_scaling_type", c_int),
        ("pooling_type",      c_int),
        ("attention_type",    c_int),
        ("flash_attn_type",   c_int),
        # floats
        ("rope_freq_base",    c_float),
        ("rope_freq_scale",   c_float),
        ("yarn_ext_factor",   c_float),
        ("yarn_attn_factor",  c_float),
        ("yarn_beta_fast",    c_float),
        ("yarn_beta_slow",    c_float),
        ("yarn_orig_ctx",     c_uint32),
        ("defrag_thold",      c_float),
        # callbacks
        ("cb_eval",           c_void_p),
        ("cb_eval_user_data", c_void_p),
        # KV cache element types (enum ggml_type)
        ("type_k",            c_int),
        ("type_v",            c_int),
        # abort callback
        ("abort_callback",      c_void_p),
        ("abort_callback_data", c_void_p),
        # booleans at end
        ("embeddings",   c_bool),
        ("offload_kqv",  c_bool),
        ("no_perf",      c_bool),
        ("op_offload",   c_bool),
        ("swa_full",     c_bool),
        ("kv_unified",   c_bool),
        # sampler chain
        ("samplers",   c_void_p),
        ("n_samplers", c_size_t),
    ]


class LlamaBatch(ctypes.Structure):
    """Matches typedef struct llama_batch in llama.h."""
    _fields_ = [
        ("n_tokens",  c_int32),
        ("token",     ctypes.POINTER(c_int32)),   # llama_token*
        ("embd",      ctypes.POINTER(c_float)),
        ("pos",       ctypes.POINTER(c_int32)),   # llama_pos*
        ("n_seq_id",  ctypes.POINTER(c_int32)),
        ("seq_id",    ctypes.POINTER(ctypes.POINTER(c_int32))),  # llama_seq_id**
        ("logits",    ctypes.POINTER(c_int8)),
    ]


# ---------------------------------------------------------------------------
# Wire up function signatures
# ---------------------------------------------------------------------------

def _configure_lib(lib: ctypes.CDLL) -> None:
    # --- lifecycle ---
    lib.llama_backend_init.restype  = None
    lib.llama_backend_init.argtypes = []

    lib.llama_backend_free.restype  = None
    lib.llama_backend_free.argtypes = []

    # --- backend device enumeration (for tensor_buft_overrides) ---
    lib.ggml_backend_dev_count.restype  = c_size_t
    lib.ggml_backend_dev_count.argtypes = []

    lib.ggml_backend_dev_get.restype  = c_void_p
    lib.ggml_backend_dev_get.argtypes = [c_size_t]

    lib.ggml_backend_dev_name.restype  = ctypes.c_char_p
    lib.ggml_backend_dev_name.argtypes = [c_void_p]

    lib.ggml_backend_dev_buffer_type.restype  = c_void_p
    lib.ggml_backend_dev_buffer_type.argtypes = [c_void_p]

    # --- default params (returned by value) ---
    lib.llama_model_default_params.restype  = LlamaModelParams
    lib.llama_model_default_params.argtypes = []

    lib.llama_context_default_params.restype  = LlamaContextParams
    lib.llama_context_default_params.argtypes = []

    # --- model ---
    lib.llama_model_load_from_file.restype  = c_void_p
    lib.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]

    lib.llama_model_free.restype  = None
    lib.llama_model_free.argtypes = [c_void_p]

    lib.llama_model_n_embd.restype  = c_int32
    lib.llama_model_n_embd.argtypes = [c_void_p]

    lib.llama_model_n_ctx_train.restype  = c_int32
    lib.llama_model_n_ctx_train.argtypes = [c_void_p]

    lib.llama_model_get_vocab.restype  = c_void_p
    lib.llama_model_get_vocab.argtypes = [c_void_p]

    lib.llama_vocab_n_tokens.restype  = c_int32
    lib.llama_vocab_n_tokens.argtypes = [c_void_p]

    # --- context ---
    lib.llama_init_from_model.restype  = c_void_p
    lib.llama_init_from_model.argtypes = [c_void_p, LlamaContextParams]

    lib.llama_free.restype  = None
    lib.llama_free.argtypes = [c_void_p]

    # --- memory / KV cache ---
    lib.llama_get_memory.restype  = c_void_p
    lib.llama_get_memory.argtypes = [c_void_p]

    lib.llama_memory_clear.restype  = None
    lib.llama_memory_clear.argtypes = [c_void_p, c_bool]

    # --- cross-attention embeddings ---
    lib.llama_set_cross_embd.restype  = None
    lib.llama_set_cross_embd.argtypes = [
        c_void_p,                        # ctx
        ctypes.POINTER(c_float),         # data: float[n_embd * n_enc]
        c_int32,                         # n_embd
        c_int32,                         # n_enc
        c_int32,                         # seq_id
    ]

    # --- batch ---
    lib.llama_batch_init.restype  = LlamaBatch
    lib.llama_batch_init.argtypes = [c_int32, c_int32, c_int32]  # n_tokens, embd, n_seq_max

    lib.llama_batch_free.restype  = None
    lib.llama_batch_free.argtypes = [LlamaBatch]

    # --- decode ---
    lib.llama_decode.restype  = c_int32
    lib.llama_decode.argtypes = [c_void_p, LlamaBatch]

    # --- logits ---
    lib.llama_get_logits.restype  = ctypes.POINTER(c_float)
    lib.llama_get_logits.argtypes = [c_void_p]

    lib.llama_get_logits_ith.restype  = ctypes.POINTER(c_float)
    lib.llama_get_logits_ith.argtypes = [c_void_p, c_int32]


# ---------------------------------------------------------------------------
# Context-length helper (long-form / long utterances)
# ---------------------------------------------------------------------------

def magpietts_ggml_recommended_n_ctx(
    enc_and_ctx_prefill_len: int,
    max_decoder_steps: int,
    frame_stacking_factor: int,
    model_ctx_train: int,
    margin: int = 128,
) -> int:
    """
    Lower bound on llama_context n_ctx for one Magpie decode pass.

    Positions are consumed as: prefill (speaker/context embeds) plus one slot
    per outer AR iteration (see infer_decoder_ggml: pos = ctx_len + idx).
    """
    fsf = max(1, int(frame_stacking_factor))
    ar_iters = (int(max_decoder_steps) + fsf - 1) // fsf
    need = int(enc_and_ctx_prefill_len) + ar_iters + int(margin)
    return max(int(model_ctx_train), need)


# ---------------------------------------------------------------------------
# Tensor buffer-type override helpers
# ---------------------------------------------------------------------------

def _find_cuda_buft(lib: ctypes.CDLL):
    """
    Return the ggml_backend_buffer_type_t for CUDA device 0, or None.
    Used to build tensor_buft_overrides that pin specific tensors onto GPU,
    bypassing the CPU_REPACK / CUDA_Host fallback heuristic.
    """
    n = lib.ggml_backend_dev_count()
    for i in range(n):
        dev  = lib.ggml_backend_dev_get(i)
        name = lib.ggml_backend_dev_name(dev)
        if name and b"CUDA" in name:
            return lib.ggml_backend_dev_buffer_type(dev)
    return None


def _make_cuda_tensor_overrides(lib: ctypes.CDLL):
    """
    Build a NULL-terminated LlamaModelTensorBuftOverride array that forces
    all non-block model tensors onto CUDA.  Without this, token_embd.weight,
    position_embd.weight, output.weight and output.bias fall back to CPU,
    inserting backend boundaries in the compute graph and raising graph splits.

    Returns (overrides_array, cuda_buft), or (None, None) if no CUDA device.
    The returned array must be kept alive for the duration of model loading.
    """
    cuda_buft = _find_cuda_buft(lib)
    if not cuda_buft:
        return None, None
    _tensors = [
        b"token_embd.weight",
        b"position_embd.weight",
        b"output.weight",
        b"output.bias",
    ]
    arr = (LlamaModelTensorBuftOverride * (len(_tensors) + 1))()
    for i, name in enumerate(_tensors):
        arr[i].pattern = name
        arr[i].buft    = cuda_buft
    arr[len(_tensors)].pattern = None  # sentinel — NULL terminates the list
    arr[len(_tensors)].buft    = 0
    return arr, cuda_buft


# ---------------------------------------------------------------------------
# High-level Python class
# ---------------------------------------------------------------------------

class MagpieTTSDecoder:
    """
    Wraps the GGML MagpieTTS decoder for Python callers.

    The decoder is an encoder-decoder model.  Call flow:
      1. set_encoder(enc_embd)     — inject T5/encoder output once per utterance
      2. decode(dec_embd, pos)     — one auto-regressive step → logits
      3. reset_kv_cache()          — between utterances
      4. close() / use as context manager

    Parameters
    ----------
    gguf_path    : path to the decoder .gguf file
    n_gpu_layers : layers to offload to GPU (0 = CPU only, -1 = all)
    n_threads    : CPU thread count (ignored when fully on GPU)
    n_ctx        : KV-cache size (default 2048)
    lib_path     : override path to libllama.so
    """

    def __init__(
        self,
        gguf_path: str,
        n_gpu_layers: int = 0,
        n_threads: int = 4,
        n_ctx: int = 2048,
        lib_path: Optional[str] = None,
    ):
        self._lib = _load_lib(lib_path)
        _configure_lib(self._lib)
        self._lib.llama_backend_init()

        # --- load model ---
        mparams = self._lib.llama_model_default_params()
        mparams.n_gpu_layers = n_gpu_layers
        if n_gpu_layers != 0:
            # Force token_embd.weight and output.weight onto CUDA so they don't
            # fall back to CPU (which would cause graph splits = 2).
            _buft_overrides, _ = _make_cuda_tensor_overrides(self._lib)
            if _buft_overrides is not None:
                mparams.tensor_buft_overrides = ctypes.cast(
                    _buft_overrides, c_void_p
                )
        self._model = self._lib.llama_model_load_from_file(
            gguf_path.encode(), mparams
        )
        if not self._model:
            raise RuntimeError(f"Failed to load model from {gguf_path}")

        # --- query model dimensions ---
        self.n_embd  = self._lib.llama_model_n_embd(self._model)
        vocab        = self._lib.llama_model_get_vocab(self._model)
        self.n_vocab = self._lib.llama_vocab_n_tokens(vocab)

        train_ctx = int(self._lib.llama_model_n_ctx_train(self._model))
        if n_ctx < train_ctx:
            n_ctx = train_ctx

        # --- create context ---
        cparams = self._lib.llama_context_default_params()
        cparams.n_ctx           = n_ctx
        cparams.n_batch         = 1
        cparams.n_threads       = 1 if n_gpu_layers != 0 else n_threads
        cparams.n_threads_batch = 1 if n_gpu_layers != 0 else n_threads

        self._ctx = self._lib.llama_init_from_model(self._model, cparams)
        if not self._ctx:
            self._lib.llama_model_free(self._model)
            raise RuntimeError("Failed to create llama context")

        self._mem = self._lib.llama_get_memory(self._ctx)

        # --- allocate a single-token embedding batch ---
        self._batch = self._lib.llama_batch_init(1, self.n_embd, 1)
        self._batch.n_tokens    = 1
        self._batch.n_seq_id[0] = 1
        self._batch.seq_id[0][0] = 0
        self._batch.logits[0]   = 1   # request logits for this token

        self._closed = False
        self.n_ctx = int(n_ctx)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def model_ctx_train(self) -> int:
        """context_length from GGUF (same as llama_model_n_ctx_train)."""
        return int(self._lib.llama_model_n_ctx_train(self._model))

    def set_encoder(self, enc_embd: np.ndarray, seq_id: int = 0) -> None:
        """
        Inject encoder output embeddings.  Must be called before decode().

        Parameters
        ----------
        enc_embd : float32 array of shape (enc_len, n_embd)
        seq_id   : sequence id (default 0)
        """
        enc = np.ascontiguousarray(enc_embd, dtype=np.float32)
        if enc.ndim != 2 or enc.shape[1] != self.n_embd:
            raise ValueError(
                f"enc_embd must be (enc_len, {self.n_embd}), got {enc.shape}"
            )
        enc_len = enc.shape[0]
        ptr = enc.ctypes.data_as(ctypes.POINTER(c_float))
        self._lib.llama_set_cross_embd(self._ctx, ptr, self.n_embd, enc_len, seq_id)

    def decode(self, dec_embd: np.ndarray, pos: int) -> np.ndarray:
        """
        Run one decoder step.

        Parameters
        ----------
        dec_embd : float32 array of shape (n_embd,) — the decoder input embedding
        pos      : autoregressive position index (0-based)

        Returns
        -------
        logits : float32 array of shape (n_vocab,)
        """
        embd = np.ascontiguousarray(dec_embd.flatten(), dtype=np.float32)
        if embd.shape[0] != self.n_embd:
            raise ValueError(
                f"dec_embd must have {self.n_embd} elements, got {embd.shape[0]}"
            )

        # copy embedding into batch buffer
        ctypes.memmove(
            self._batch.embd,
            embd.ctypes.data,
            self.n_embd * ctypes.sizeof(c_float),
        )
        self._batch.pos[0] = pos

        ret = self._lib.llama_decode(self._ctx, self._batch)
        if ret != 0:
            raise RuntimeError(f"llama_decode failed at pos={pos} (ret={ret})")

        logits_ptr = self._lib.llama_get_logits(self._ctx)
        return np.ctypeslib.as_array(logits_ptr, shape=(self.n_vocab,)).copy()

    def reset_kv_cache(self) -> None:
        """Clear the KV cache. Call between utterances."""
        self._lib.llama_memory_clear(self._mem, False)

    def close(self) -> None:
        """Release all resources."""
        if self._closed:
            return
        self._lib.llama_batch_free(self._batch)
        self._lib.llama_free(self._ctx)
        self._lib.llama_model_free(self._model)
        self._lib.llama_backend_free()
        self._closed = True

    # context manager support
    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return (
            f"MagpieTTSDecoder(n_embd={self.n_embd}, n_vocab={self.n_vocab}, "
            f"closed={self._closed})"
        )


# ---------------------------------------------------------------------------
# Batched CFG decoder: cond (seq 0) + uncond (seq 1) in one llama_decode call
# ---------------------------------------------------------------------------

class MagpieTTSDecoderCFG:
    """
    Single GGML context that runs the conditional (seq 0) and unconditional
    (seq 1) CFG paths in one batched llama_decode call instead of two
    sequential calls, halving kernel-launch overhead.

    Call flow:
      1. set_encoder_pair(cond_enc, uncond_enc)  — once per utterance
      2. decode(embd0, embd1, pos)               — one AR step → (cond_logits, uncond_logits)
      3. reset_kv_cache()                        — between utterances
      4. close() / use as context manager

    Parameters
    ----------
    gguf_path    : path to the decoder .gguf file
    n_gpu_layers : layers to offload to GPU (0 = CPU only, -1 = all)
    n_threads    : CPU thread count (ignored when fully on GPU)
    n_ctx        : KV-cache capacity (shared pool for both sequences)
    lib_path     : override path to libllama.so
    """

    def __init__(
        self,
        gguf_path: str,
        n_gpu_layers: int = 0,
        n_threads: int = 4,
        n_ctx: int = 2048,
        lib_path: Optional[str] = None,
    ):
        self._lib = _load_lib(lib_path)
        _configure_lib(self._lib)
        self._lib.llama_backend_init()

        mparams = self._lib.llama_model_default_params()
        mparams.n_gpu_layers = n_gpu_layers
        if n_gpu_layers != 0:
            # Force token_embd.weight and output.weight onto CUDA so they don't
            # fall back to CPU (which would cause graph splits = 2).
            _buft_overrides, _ = _make_cuda_tensor_overrides(self._lib)
            if _buft_overrides is not None:
                mparams.tensor_buft_overrides = ctypes.cast(
                    _buft_overrides, c_void_p
                )
        self._model = self._lib.llama_model_load_from_file(gguf_path.encode(), mparams)
        if not self._model:
            raise RuntimeError(f"Failed to load model from {gguf_path}")

        self.n_embd  = self._lib.llama_model_n_embd(self._model)
        vocab        = self._lib.llama_model_get_vocab(self._model)
        self.n_vocab = self._lib.llama_vocab_n_tokens(vocab)

        train_ctx = int(self._lib.llama_model_n_ctx_train(self._model))
        if n_ctx < train_ctx:
            n_ctx = train_ctx

        cparams = self._lib.llama_context_default_params()
        cparams.n_ctx           = n_ctx      # pool shared by seq 0 and seq 1
        cparams.n_batch         = 2
        cparams.n_ubatch        = 2
        cparams.n_seq_max       = 2
        # kv_unified=True forces n_stream=1 → split_simple → equal_seqs=False,
        # which is required by the cross-attention set_input path.
        cparams.kv_unified      = True
        cparams.n_threads       = 1 if n_gpu_layers != 0 else n_threads
        cparams.n_threads_batch = 1 if n_gpu_layers != 0 else n_threads

        self._ctx = self._lib.llama_init_from_model(self._model, cparams)
        if not self._ctx:
            self._lib.llama_model_free(self._model)
            raise RuntimeError("Failed to create llama context")

        self._mem = self._lib.llama_get_memory(self._ctx)

        # Batch of 2 embedding-tokens, n_seq_max=2
        self._batch = self._lib.llama_batch_init(2, self.n_embd, 2)
        self._batch.n_tokens = 2
        # token slot 0 → cond, seq_id 0
        self._batch.n_seq_id[0] = 1
        self._batch.seq_id[0][0] = 0
        self._batch.logits[0]    = 1
        # token slot 1 → uncond, seq_id 1
        self._batch.n_seq_id[1] = 1
        self._batch.seq_id[1][0] = 1
        self._batch.logits[1]    = 1

        # Pre-compute the byte stride between the two embedding slots
        self._embd_bytes = self.n_embd * ctypes.sizeof(c_float)
        self._embd_base  = ctypes.cast(self._batch.embd, ctypes.c_void_p).value

        self._closed = False
        self.n_ctx = int(n_ctx)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def model_ctx_train(self) -> int:
        return int(self._lib.llama_model_n_ctx_train(self._model))

    def set_encoder_pair(
        self,
        cond_enc:   np.ndarray,   # (enc_len, n_embd) — real encoder output
        uncond_enc: np.ndarray,   # (1, n_embd)       — zero/dummy for uncond
    ) -> None:
        """Inject encoder embeddings for both CFG sequences."""
        for seq_id, enc in ((0, cond_enc), (1, uncond_enc)):
            enc = np.ascontiguousarray(enc, dtype=np.float32)
            if enc.ndim != 2 or enc.shape[1] != self.n_embd:
                raise ValueError(f"enc must be (enc_len, {self.n_embd}), got {enc.shape}")
            ptr = enc.ctypes.data_as(ctypes.POINTER(c_float))
            self._lib.llama_set_cross_embd(self._ctx, ptr, self.n_embd, enc.shape[0], seq_id)

    def decode(
        self,
        embd0: np.ndarray,   # (n_embd,) — cond decoder input   (seq 0)
        embd1: np.ndarray,   # (n_embd,) — uncond decoder input  (seq 1)
        pos: int,
    ):
        """
        Run one AR step for both sequences in a single llama_decode call.

        Returns
        -------
        (cond_logits, uncond_logits) — each float32 array of shape (n_vocab,)
        """
        embd0 = np.ascontiguousarray(embd0.flatten(), dtype=np.float32)
        embd1 = np.ascontiguousarray(embd1.flatten(), dtype=np.float32)

        ctypes.memmove(self._embd_base,                    embd0.ctypes.data, self._embd_bytes)
        ctypes.memmove(self._embd_base + self._embd_bytes, embd1.ctypes.data, self._embd_bytes)
        self._batch.pos[0] = pos
        self._batch.pos[1] = pos

        ret = self._lib.llama_decode(self._ctx, self._batch)
        if ret != 0:
            raise RuntimeError(f"llama_decode failed at pos={pos} (ret={ret})")

        cond_ptr   = self._lib.llama_get_logits_ith(self._ctx, 0)
        uncond_ptr = self._lib.llama_get_logits_ith(self._ctx, 1)
        cond_logits   = np.ctypeslib.as_array(cond_ptr,   shape=(self.n_vocab,)).copy()
        uncond_logits = np.ctypeslib.as_array(uncond_ptr, shape=(self.n_vocab,)).copy()
        return cond_logits, uncond_logits

    def reset_kv_cache(self) -> None:
        """Clear KV cache for both sequences."""
        self._lib.llama_memory_clear(self._mem, False)

    def close(self) -> None:
        if self._closed:
            return
        self._lib.llama_batch_free(self._batch)
        self._lib.llama_free(self._ctx)
        self._lib.llama_model_free(self._model)
        self._lib.llama_backend_free()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return (
            f"MagpieTTSDecoderCFG(n_embd={self.n_embd}, n_vocab={self.n_vocab}, "
            f"closed={self._closed})"
        )


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, time, statistics

    ap = argparse.ArgumentParser(description="MagpieTTS GGML decoder — Python ctypes wrapper demo")
    ap.add_argument("gguf",         help="path to decoder .gguf")
    ap.add_argument("--enc-len",    type=int,   default=100)
    ap.add_argument("--n-steps",    type=int,   default=200)
    ap.add_argument("--n-warmup",   type=int,   default=10)
    ap.add_argument("--gpu-layers", type=int,   default=0)
    ap.add_argument("--threads",    type=int,   default=4)
    ap.add_argument("--seed",       type=int,   default=1234)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    with MagpieTTSDecoder(
        args.gguf,
        n_gpu_layers=args.gpu_layers,
        n_threads=args.threads,
    ) as dec:
        print(f"Loaded: {dec}")

        enc_embd = (rng.standard_normal((args.enc_len, dec.n_embd)) * 0.1).astype(np.float32)
        dec_embd = (rng.standard_normal((dec.n_embd,)) * 0.1).astype(np.float32)

        dec.set_encoder(enc_embd)

        # warmup
        print(f"Warming up ({args.n_warmup} steps)...")
        dec.reset_kv_cache()
        for s in range(args.n_warmup):
            dec.decode(dec_embd, s)

        # benchmark
        print(f"Benchmarking {args.n_steps} steps...")
        dec.reset_kv_cache()
        timings = []
        for s in range(args.n_steps):
            t0 = time.perf_counter()
            logits = dec.decode(dec_embd, s)
            timings.append((time.perf_counter() - t0) * 1000)

        frame_ms = 1000.0 / 21.0
        mean = statistics.mean(timings)
        p50  = statistics.median(timings)
        p99  = sorted(timings)[int(len(timings) * 0.99)]
        print(f"\n--- Results (gpu_layers={args.gpu_layers}, threads={args.threads}, enc_len={args.enc_len}) ---")
        print(f"  mean: {mean:8.2f} ms   RTF={mean/frame_ms:.3f}   [{1000/mean:.1f} frames/s]")
        print(f"  p50:  {p50:8.2f} ms")
        print(f"  p99:  {p99:8.2f} ms")
        print(f"  min:  {min(timings):8.2f} ms")
        print(f"  max:  {max(timings):8.2f} ms")
        print(f"\nTop-5 logits: {np.argsort(logits)[-5:][::-1].tolist()}")
