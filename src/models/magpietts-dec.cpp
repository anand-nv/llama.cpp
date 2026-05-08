#include "models.h"

// MagpieTTS Decoder (GGML implementation)
//
// Architecture (per decoder layer):
//   1. Pre-LayerNorm  → causal self-attention (12h×64d)  → residual add
//   2. Pre-LayerNorm on query + Pre-LayerNorm on encoder memory
//      → cross-attention (1h×128d)  → residual add
//   3. Pre-LayerNorm  → FFN (Conv1d k=1 ≡ Linear, GELU)  → residual add
//
// Input embeddings:
//   NeMo stores num_audio_codebooks separate embedding tables (audio_embeddings.{i}).
//   At each decode step, num_codebooks token IDs are looked up (one per codebook)
//   and their embeddings are *averaged*.  In GGUF the tables are concatenated into
//   a single tok_embd of shape (audio_codebook_size * num_codebooks, d_model) so that
//   ggml_get_rows works.
//
//   When num_audio_codebooks > 1, build_inp_codebook_embd is used: the graph performs
//   num_codebooks ggml_get_rows calls and averages (scales by 1/num_codebooks) in-graph.
//   ubatch.token must carry n_tokens * num_audio_codebooks pre-offset IDs in
//   codebook-major order.  The caller pre-offsets token IDs:
//       codebook c, local token t  →  input_id = c * audio_codebook_size + t
//   Alternatively the caller may pre-average and pass the result via ubatch.embd.
//
//   When num_audio_codebooks == 0 or 1, the standard build_inp_embd is used (single
//   table lookup or raw embedding passthrough).
//
// Output projection:
//   NeMo's final_proj is nn.Linear with bias.  model.output holds the weight and
//   model.output_norm_b (reused) holds the bias — added after the matmul.
//   If no bias tensor is present in the GGUF the bias add is skipped.
//
// References:
//   NeMo: nemo/collections/tts/modules/transformer_2501.py  (TransformerLayer)
//   NeMo: nemo/collections/tts/modules/ffn_modules.py       (PositionwiseConvFF)
//   NeMo: nemo/collections/tts/models/magpietts.py          (MagpieTTSModel)
//   TRT-LLM: tensorrt_llm/models/t5tts/model.py             (T5TTSDecoderLayer)
//
// Long-form speech (NeMo): orchestrated outside this graph via chunked text,
// sliding-window encoder inputs, optional attention priors, and chunk/full EOS
// rules (generate_long_form_speech).  GGML mirrors only the decoder forward;
// callers must size llama_context (n_ctx) for prefill length plus AR steps and
// optionally reset KV between chunks — see tools/magpietts_decoder.py and
// tools/magpie_nemo_ggml_infer.py (infer_longform_ggml).

llm_build_magpietts_dec::llm_build_magpietts_dec(const llama_model & model, const llm_graph_params & params)
        : llm_graph_context(params) {

    // self-attention head dimensions (d_model / n_head = 768 / 12 = 64)
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // cross-attention head dimensions (xa_n_heads=1, xa_d_head=128 for standard MagpieTTS)
    const int64_t n_head_xa      = hparams.n_head_xa      ? hparams.n_head_xa      : 1;
    const int64_t n_embd_head_xa = hparams.n_embd_head_xa ? hparams.n_embd_head_xa : 128;

    const float kq_scale    = 1.0f / sqrtf(float(n_embd_head));
    const float kq_scale_xa = 1.0f / sqrtf(float(n_embd_head_xa));

    const int64_t dec_n_layer = hparams.dec_n_layer;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // ------------------------------------------------------------------ inputs
    // Two input modes are supported:
    //   • ubatch.token is set  → token-ID lookup(s) via ggml_get_rows
    //   • ubatch.embd  is set  → raw float embedding passed directly
    //
    // Multi-codebook MagpieTTS (num_audio_codebooks > 1):
    //   The NeMo model looks up each codebook's embedding separately and averages.
    //   build_inp_codebook_embd implements this averaging inside the GGML graph.
    //   ubatch.token must carry n_tokens * num_audio_codebooks pre-offset IDs in
    //   codebook-major order; each ID is pre-offset by the caller:
    //       codebook c, local token t  →  c * audio_codebook_size + t
    //   Alternatively, the caller may pre-average and pass via ubatch.embd.
    //
    // Single-codebook / no-codebook fallback:
    //   Uses the standard build_inp_embd (single get_rows or raw embd).
    const int64_t num_audio_codebooks = hparams.num_audio_codebooks;

    if (num_audio_codebooks > 1) {
        inpL = build_inp_codebook_embd(model.tok_embd, num_audio_codebooks);
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }

    // learnable absolute positional embeddings (Transformer.position_embeddings)
    if (model.pos_embd) {
        ggml_tensor * inp_pos = build_inp_pos();
        ggml_tensor * pos_emb = ggml_get_rows(ctx0, model.pos_embd, inp_pos);
        cb(pos_emb, "pos_embd", -1);
        inpL = ggml_add(ctx0, inpL, pos_emb);
    }
    cb(inpL, "inp_embd", -1);

    // encoder output supplied externally for cross-attention
    ggml_tensor * embd_enc       = build_inp_cross_embd();
    const int64_t n_outputs_enc  = embd_enc->ne[1];

    auto * inp_attn_self  = build_attn_inp_kv();
    auto * inp_attn_cross = build_attn_inp_cross();

    // used to gather only the last token's logits during generation
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // ------------------------------------------------------------------ layers
    for (int il = 0; il < dec_n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        // ---- 1. self-attention block ----------------------------------------
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM, il);
        cb(cur, "sa_norm", il);

        {
            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
            cb(Qcur, "Qcur", il);
            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
            cb(Kcur, "Kcur", il);
            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
            cb(Vcur, "Vcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            cur = build_attn(inp_attn_self,
                    model.layers[il].wo, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "sa_out", il);
        }

        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "sa_res", il);

        ggml_tensor * inpCA = cur;

        // ---- 2. cross-attention block ----------------------------------------
        // norm applied to the decoder hidden state (query)
        cur = build_norm(cur,
                model.layers[il].attn_norm_cross, NULL,
                LLM_NORM, il);
        cb(cur, "xa_norm_q", il);

        // norm applied to the encoder memory per layer (norm_xattn_memory in NeMo)
        // stored in attn_norm_2 to avoid adding a new llama_layer field
        ggml_tensor * memory_normed = build_norm(embd_enc,
                model.layers[il].attn_norm_2, NULL,
                LLM_NORM, il);
        cb(memory_normed, "xa_norm_mem", il);

        {
            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq_cross, cur);
            cb(Qcur, "Qcur_xa", il);
            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk_cross, memory_normed);
            cb(Kcur, "Kcur_xa", il);
            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv_cross, memory_normed);
            cb(Vcur, "Vcur_xa", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_xa, n_head_xa, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_xa, n_head_xa, n_outputs_enc);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_xa, n_head_xa, n_outputs_enc);

            cur = build_attn(inp_attn_cross,
                    model.layers[il].wo_cross, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale_xa, il);
            cb(cur, "xa_out", il);
        }

        // at the final layer, gather only the requested output positions
        if (il == dec_n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpCA = ggml_get_rows(ctx0, inpCA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpCA);
        cb(ffn_inp, "xa_res", il);

        // ---- 3. FFN block ------------------------------------------------
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM, il);
        cb(cur, "ffn_norm", il);

        // PositionwiseConvFF with kernel_size=1 is equivalent to a two-layer MLP.
        // NeMo uses GELU(approximate="tanh") which maps to LLM_FFN_GELU in GGML.
        // No gate projection (LLM_FFN_SEQ, not PAR).
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL, NULL,
                NULL,                      NULL, NULL,
                model.layers[il].ffn_down, NULL, NULL,
                NULL,
                LLM_FFN_GELU,
                LLM_FFN_SEQ,
                il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    // ------------------------------------------------------------------ output
    cur = inpL;
    cb(cur, "result_embd", -1);

    // final LayerNorm (Transformer.norm_out in NeMo, when apply_norm_out=True)
    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // output projection to vocabulary logits (NeMo: final_proj, an nn.Linear with bias)
    cur = build_lora_mm(model.output, cur);
    // add output bias if present (NeMo's final_proj.bias)
    if (model.output_b) {
        cur = ggml_add(ctx0, cur, model.output_b);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
