import argparse, contextlib, copy, time, sys, os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch

# GGML decoder
_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from magpietts_decoder import (
    MagpieTTSDecoder,
    MagpieTTSDecoderCFG,
    magpietts_ggml_recommended_n_ctx,
)
from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths

# NeMo utilities (imported lazily in main so the file is importable without NeMo)
def _nemo_imports():
    return get_mask_from_lengths

@contextlib.contextmanager
def _nvtx_range(msg):
    nvtx = getattr(getattr(torch.cuda, 'nvtx', None), 'range_push', None)
    if nvtx:
        torch.cuda.nvtx.range_push(msg)
    try:
        yield
    finally:
        if nvtx:
            torch.cuda.nvtx.range_pop()

def construct_streaming_inference_prior(
        prior_epsilon,
        cross_attention_scores,
        text_lens,
        text_time_step_attended,
        attended_timestep_counter,
        unfinished_texts,
        finished_texts_counter,
        end_indices,
        lookahead_window_size,
        batch_size,
        end_of_text,
        left_offset=0,
        use_exponential=False,
    ):
        # Attn prior for the next timestep
        _attn_prior = (
            torch.zeros(
                cross_attention_scores.shape[0], 1, cross_attention_scores.shape[1], dtype=cross_attention_scores.dtype
            )
            + prior_epsilon
        )
        _attn_prior = _attn_prior.to(cross_attention_scores.device)
        for bidx in range(cross_attention_scores.shape[0]):
            if bidx < batch_size:
                _text_len = text_lens[bidx]
                if text_lens[bidx] <= 35:
                    # Very short sentences, No Prior
                    _attn_prior[bidx, 0, :] = 1.0
                else:
                    if use_exponential:
                        scale = 1.25
                        n_steps = text_time_step_attended[bidx] - left_offset + 1
                        # Create an exponential pdf for the past steps
                        x_pdf = list(range(n_steps))
                        pdf = [(1 / scale) * np.exp(-x / 2) for x in x_pdf]
                        pdf = pdf[::-1]
                        for ii, p in enumerate(pdf):
                            _attn_prior[bidx, 0, ii] = max(p, prior_epsilon * prior_epsilon)
                        # Future
                        _attn_prior[bidx, 0, min(text_time_step_attended[bidx] + 1 - left_offset, _text_len - 1)] = 1.0
                        _attn_prior[bidx, 0, min(text_time_step_attended[bidx] + 2 - left_offset, _text_len - 1)] = 0.8
                        _attn_prior[
                            bidx,
                            0,
                            min(text_time_step_attended[bidx] + 2 - left_offset + 1, _text_len - 1) : min(
                                text_time_step_attended[bidx] + 2 - left_offset + 10, _text_len - 1
                            ),
                        ] = prior_epsilon
                        _attn_prior[
                            bidx, 0, min(text_time_step_attended[bidx] + 2 - left_offset + 10, _text_len - 1) :
                        ] = (prior_epsilon * prior_epsilon)
                    else:
                        _attn_prior[bidx, 0, : max(1, text_time_step_attended[bidx] - 1 - left_offset)] = (
                            prior_epsilon * prior_epsilon
                        )
                        _attn_prior[
                            bidx, 0, max(1, text_time_step_attended[bidx] - 1 - left_offset)
                        ] = 0.2  # Slight exposure to history for better pronounciation. Not very important.
                        _attn_prior[
                            bidx, 0, text_time_step_attended[bidx] - left_offset
                        ] = 1.0  # Slightly bias to continue moving forward. Not very important.
                        _attn_prior[
                            bidx, 0, min(text_time_step_attended[bidx] - left_offset + 1, _text_len - 1)
                        ] = 0.6  # Slightly bias to continue moving forward. Not very important.
                        if text_time_step_attended[bidx] - left_offset + 2 < _text_len:
                            _attn_prior[
                                bidx, 0, min(text_time_step_attended[bidx] - left_offset + 2, _text_len - 1)
                            ] = 0.4
                        if text_time_step_attended[bidx] - left_offset + 3 < _text_len:
                            _attn_prior[
                                bidx, 0, min(text_time_step_attended[bidx] - left_offset + 3, _text_len - 1)
                            ] = 0.2
                        if text_time_step_attended[bidx] - left_offset + 4 < _text_len:
                            _attn_prior[
                                bidx, 0, min(text_time_step_attended[bidx] - left_offset + 4, _text_len - 1)
                            ] = 0.2
                        if text_time_step_attended[bidx] - left_offset + 5 < _text_len:
                            _attn_prior[
                                bidx, 0, min(text_time_step_attended[bidx] - left_offset + 5, _text_len - 1) :
                            ] = (prior_epsilon * prior_epsilon)
                for _timestep in attended_timestep_counter[bidx]:
                    if _timestep > left_offset and attended_timestep_counter[bidx][_timestep] >= 10:
                        # This means the timestep has been attended to more than 10 times (To avoid getting stuck)
                        _attn_prior[bidx, 0, : _timestep - left_offset + 1] = prior_epsilon * prior_epsilon

                if not end_of_text:
                    unfinished_texts[bidx] = True
                else:
                    unfinished_texts[bidx] = False
                    if text_time_step_attended[bidx] - left_offset < text_lens[bidx] - 5:
                        # This means the sentence has definitely not ended
                        if bidx not in end_indices:
                            unfinished_texts[bidx] = True

                if end_of_text and (
                    text_time_step_attended[bidx] - left_offset >= text_lens[bidx] - 3 or bidx in end_indices
                ):
                    if bidx not in finished_texts_counter:
                        finished_texts_counter[bidx] = 0

                chunk_end_has_reached = False
                if not end_of_text and text_time_step_attended[bidx] - left_offset >= text_lens[bidx] - 3:
                    # This means entire text has not been provided yet and audio generation for current chunk has almost reached the end
                    chunk_end_has_reached = True

                return _attn_prior, unfinished_texts, finished_texts_counter, chunk_end_has_reached

def infer_decoder(
    model,
    encoder_out: torch.Tensor,
    context_features: torch.Tensor,
    _attn_prior: torch.Tensor,
    last_attended_timesteps: List[List[int]],
    attended_timestep_counter: List[Dict[int, int]],
    left_offset: int,
    end_of_text: bool,
    overall_idx: int,
    response_sender,
    use_cfg=True,
    cfg_scale=2.5,
    use_kv_cache=True,
    topk=80,
    temperature=0.6,
    max_decoder_steps=500,
    start_prior_after_n_audio_steps=10,
    lookahead_window_size=5,
    prior_epsilon=0.1,
    apply_prior_to_layers=None,  # [4, 5, 6, 7, 8, 10],
    apply_attention_prior=True,
    estimate_alignment_from_layers=None,  # [4, 5, 7, 8, 10],
) -> List[torch.Tensor]:
    with _nvtx_range('magpie_infer_decoder'), torch.no_grad():
        model.decoder.reset_cache(use_cache=True)

        encoder_out = encoder_out.unsqueeze(0)
        context_features = context_features.unsqueeze(0)
        # context_features = torch.load("/mnt/ssd/NeMo/tllm_debug/context_tensors_additional_decoder_input.pt").to(encoder_out.device).to(encoder_out.dtype)
        # context_features = torch.load("/mnt/ssd/NeMo/tllm_debug/context_tensors_additional_decoder_input_Female-1.pt").to(encoder_out.device).to(encoder_out.dtype)

        audio_codes_input = torch.full(
            (encoder_out.size(0), model.num_audio_codebooks, model.frame_stacking_factor),
            model.audio_bos_id,
            device=encoder_out.device,
        ).long()
        audio_codes_lens = torch.full(
            (encoder_out.size(0),), model.frame_stacking_factor, device=encoder_out.device
        ).long()

        audio_codes_mask = get_mask_from_lengths(audio_codes_lens)

        text_lens = torch.full((encoder_out.size(0),), encoder_out.size(1), device=encoder_out.device).long()
        encoder_out_mask = get_mask_from_lengths(text_lens)

        context_lens = torch.full(
            (encoder_out.size(0),), context_features.size(1), device=encoder_out.device
        ).long()
        context_mask = get_mask_from_lengths(context_lens)

        end_indices = {}

        if use_cfg:
            dummy_context_features = torch.zeros_like(context_features)
            dummy_context_mask = torch.ones_like(context_mask)

            dummy_encoder_out = torch.zeros_like(encoder_out)
            dummy_encoder_out_mask = torch.zeros_like(encoder_out_mask)
            dummy_encoder_out_mask[:, 0] = 1  # ignore all timesteps except the first one
        _attn_prior = _attn_prior
        previous_attn_prior_len = 0
        unfinished_texts = {}
        finished_texts_counter = {}
        for idx in range(max_decoder_steps // model.frame_stacking_factor):
                audio_codes_embedded, audio_codes_lens = model.embed_audio_tokens(
                    audio_codes_input, audio_tokens_lens=audio_codes_lens
                )
                _audio_codes_embedded = torch.cat([context_features, audio_codes_embedded], dim=1)
                _audio_codes_mask = torch.cat([context_mask, audio_codes_mask], dim=1)
                if apply_prior_to_layers is not None:
                    attn_prior = [None for _ in range(model.decoder.n_layers)]
                    for layer_idx in apply_prior_to_layers:
                        attn_prior[layer_idx] = _attn_prior
                else:
                    attn_prior = _attn_prior

                batch_size = audio_codes_embedded.size(0)
                cfg_cond = torch.cat([encoder_out, dummy_encoder_out], dim=0)
                cfg_cond_mask = torch.cat([encoder_out_mask, dummy_encoder_out_mask], dim=0)

                cfg_audio_codes_embedded = torch.cat([_audio_codes_embedded, _audio_codes_embedded], dim=0)
                cfg_audio_codes_mask = torch.cat([_audio_codes_mask, _audio_codes_mask], dim=0)

                cfg_audio_codes_embedded[batch_size:, : context_features.size(1)] = dummy_context_features
                cfg_audio_codes_mask[batch_size:, : context_mask.size(1)] = dummy_context_mask
                print("cfg_audio_codes_embedded.shape", cfg_audio_codes_embedded.shape)
                print("cfg_audio_codes_mask.shape", cfg_audio_codes_mask.shape)

                with _nvtx_range('magpie_decoder_forward'):
                    combined_logits, attn_probs, dec_out = model.forward(
                        dec_input_embedded=cfg_audio_codes_embedded,
                        dec_input_mask=cfg_audio_codes_mask,
                        cond=cfg_cond,
                        cond_mask=cfg_cond_mask,
                        attn_prior=attn_prior,
                        multi_encoder_mapping=None,
                    )

                cond_logits = combined_logits[:batch_size]
                uncond_logits = combined_logits[batch_size:]
                all_code_logits = (1 - cfg_scale) * uncond_logits + cfg_scale * cond_logits

                if apply_attention_prior:
                    cross_attention_scores, all_heads_cross_attn_scores = model.get_cross_attention_scores(
                        attn_probs
                    )  # B, text_timesteps
                    alignment_attention_scores = cross_attention_scores
                    if estimate_alignment_from_layers is not None:
                        alignment_attention_scores, _ = model.get_cross_attention_scores(
                            attn_probs, filter_layers=estimate_alignment_from_layers
                        )  # B, text_timesteps
                if apply_attention_prior:
                    (
                        text_time_step_attended,
                        attended_timestep_counter,
                    ) = model.get_most_attended_text_timestep(
                        alignment_attention_scores=alignment_attention_scores,
                        last_attended_timesteps=last_attended_timesteps,
                        text_lens=text_lens,
                        lookahead_window_size=lookahead_window_size,
                        attended_timestep_counter=attended_timestep_counter,
                        batch_size=batch_size,
                        left_offset=[left_offset],
                    )
                    last_attended_timesteps.append(text_time_step_attended)
                    (
                        _attn_prior,
                        unfinished_texts,
                        finished_texts_counter,
                        chunk_end_has_reached,
                    ) = construct_streaming_inference_prior(
                        prior_epsilon=prior_epsilon,
                        cross_attention_scores=cross_attention_scores,
                        text_lens=text_lens,
                        text_time_step_attended=text_time_step_attended,
                        attended_timestep_counter=attended_timestep_counter,
                        unfinished_texts=unfinished_texts,
                        finished_texts_counter=finished_texts_counter,
                        lookahead_window_size=lookahead_window_size,
                        end_indices=end_indices,
                        batch_size=batch_size,
                        end_of_text=end_of_text,
                        left_offset=left_offset,
                    )
                    previous_attn_prior_len = _attn_prior.size(2)
                for key in finished_texts_counter:
                    finished_texts_counter[key] += 1
                    if finished_texts_counter[key] > 5:
                        # We should allow EOS to be predicted now.
                        unfinished_texts[key] = False

                finished_items = {
                    k: v for k, v in finished_texts_counter.items() if v >= 5
                }  # Items that have been close to the end for atleast 20 timesteps
                unfinished_items = {k: v for k, v in unfinished_texts.items() if v}

                with _nvtx_range('magpie_decoder_sample'):
                    all_code_logits_t = all_code_logits[:, -1, :]  # (B, num_codebooks * num_tokens_per_codebook)
                    if False:
                        with torch.autocast(device_type=model.device.type, dtype=model.dtype):
                            if model.local_transformer_type == LocalTransformerType.AR:
                                audio_codes_next = model.local_transformer_sample_autoregressive(
                                    dec_output=dec_out[:, -1, :],
                                    temperature=temperature,
                                    topk=topk,
                                    unfinished_items=unfinished_items,
                                    finished_items=finished_items,
                                    use_cfg=use_cfg,
                                    cfg_scale=cfg_scale,
                                    use_kv_cache=model.use_kv_cache_for_inference,
                                )
                            elif model.local_transformer_type == LocalTransformerType.MASKGIT:
                                audio_codes_next = model.local_transformer_sample_maskgit(
                                    dec_output=dec_out[:, -1, :],
                                    temperature=temperature,
                                    topk=topk,
                                    unfinished_items=unfinished_items,
                                    finished_items=finished_items,
                                    use_cfg=use_cfg,
                                    cfg_scale=cfg_scale,
                                    n_steps=3,
                                    noise_scale=0.0,
                                    fixed_schedule=None,
                                    dynamic_cfg_scale=False,
                                    sampling_type=None,
                                )
                            else:
                                raise ValueError(
                                    f"Invalid local transformer type: {model.local_transformer_type}"
                                )
                    else:
                        audio_codes_next = model.sample_codes_from_logits(
                            all_code_logits_t,
                            temperature=temperature,
                            topk=topk,
                            unfinished_items=unfinished_items,
                            finished_items=finished_items,
                        )  # (B, num_codebooks)
                    all_codes_next_argmax = model.sample_codes_from_logits(
                        all_code_logits_t,
                        temperature=0.01,
                        unfinished_items=unfinished_items,
                        finished_items=finished_items,
                    )  # (B, num_codebooks)

                audio_codes_input = torch.cat([audio_codes_input, audio_codes_next], dim=-1)  # (B, C, T')
                audio_codes_lens = audio_codes_lens + 1
                audio_codes_mask = get_mask_from_lengths(audio_codes_lens)

                for item_idx in range(all_codes_next_argmax.size(0)):
                    if item_idx not in end_indices:
                        eos_in_pred_tokens_argmax = (
                            (all_codes_next_argmax[item_idx] == model.audio_eos_id).any().item()
                        )
                        eos_in_pred_tokens_multinomial = (
                            (audio_codes_next[item_idx] == model.audio_eos_id).any().item()
                        )
                        if (eos_in_pred_tokens_argmax or eos_in_pred_tokens_multinomial) and end_of_text:
                            print("End detected for item {} at timestep {}".format(item_idx, idx))
                            end_indices[item_idx] = idx
                end_req = False
                if len(end_indices) == encoder_out.size(0):
                    # Codec must be of atleast 4 timesteps to be decoded properly
                    end_req = True

                # yield audio_codes_next, overall_idx, chunk_end_has_reached, previous_attn_prior_len, last_attended_timesteps, attended_timestep_counter, end_req

                if len(end_indices) == encoder_out.size(0):
                    # Codec must be of atleast 4 timesteps to be decoded properly
                    break

                if not end_of_text and chunk_end_has_reached:
                    # print("END DETECTED CHUNK END REACHED")
                    break
                # overall_idx += 1
        return audio_codes_input, audio_codes_lens

        torch.cuda.empty_cache()


def prepare_ggml_tensors_from_longform_chunk(
    model,
    chunk_state,
    batch: Dict[str, Any],
    beginning_of_text: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build (encoder memory, speaker/context prefill) for one long-form chunk using
    NeMo sliding-window text history — same prep as MagpieTTSModel.generate_long_form_speech
    before the inner decode loop (prepare_context_tensors + history splice).
    """
    batch_work: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            batch_work[k] = v.clone()
        else:
            batch_work[k] = copy.deepcopy(v)

    current_chunk_len = batch_work["text_lens"].clone()
    batch_size = batch_work["text"].size(0)
    batch_prepared, max_text_len = model._prepare_longform_text_tensors(
        chunk_state, batch_work, current_chunk_len, beginning_of_text, device
    )
    context_tensors = model.prepare_context_tensors(batch_prepared)
    model._update_context_from_history(
        chunk_state,
        context_tensors,
        current_chunk_len,
        max_text_len,
        beginning_of_text,
        batch_prepared["text_lens"],
        batch_size,
    )
    enc = context_tensors.cond
    add = context_tensors.additional_decoder_input
    enc0 = enc[0].contiguous()
    if add is not None:
        ctx0 = add[0].contiguous()
    else:
        ctx0 = torch.zeros(0, enc0.shape[-1], device=enc0.device, dtype=enc0.dtype)
    return enc0, ctx0


def infer_decoder_ggml(
    model,
    ggml_dec_cfg:     MagpieTTSDecoderCFG,
    encoder_out:      torch.Tensor,      # (enc_len, n_embd)  — NOT yet unsqueezed
    context_features: torch.Tensor,      # (ctx_len, n_embd)
    end_of_text: bool = True,
    use_cfg:     bool  = True,
    cfg_scale:   float = 2.5,
    topk:        int   = 80,
    temperature: float = 0.6,
    max_decoder_steps: int = 500,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    GGML-backed decoder inference — drop-in counterpart to infer_decoder().

    Uses MagpieTTSDecoderCFG to run both CFG paths (cond seq 0, uncond seq 1)
    in a single batched llama_decode call per AR step.

    Attention-prior tracking is omitted because GGML does not expose
    intermediate cross-attention scores.

    When ``end_of_text`` is False (more text will follow), EOS still ends the
    current chunk, matching NeMo ``_check_eos_and_update_state`` chunk-boundary
    behaviour; final chunk should use ``end_of_text=True``.

    Returns
    -------
    audio_codes_input : (1, num_codebooks, T)  — all generated token IDs incl. BOS
    audio_codes_lens  : (1,)                   — number of valid frames
    """
    get_mask_from_lengths = _nemo_imports()

    with torch.no_grad():
        encoder_out      = encoder_out.unsqueeze(0)       # (1, enc_len, n_embd)
        context_features = context_features.unsqueeze(0)  # (1, ctx_len, n_embd)

        device = encoder_out.device
        dtype  = encoder_out.dtype
        n_embd = ggml_dec_cfg.n_embd

        # ---- set encoder embeddings for both sequences ----
        enc_np = encoder_out[0].cpu().float().numpy()    # (enc_len, n_embd)
        ggml_dec_cfg.reset_kv_cache()
        ggml_dec_cfg.set_encoder_pair(
            enc_np,                                        # seq 0: real encoder output
            np.zeros((1, n_embd), dtype=np.float32),      # seq 1: zero/dummy (uncond)
        )

        do_cfg = use_cfg and cfg_scale != 0.0

        # ---- prefill context features (positions 0 .. ctx_len-1) ----
        # Cond seq uses real speaker features; uncond seq uses zeros.
        ctx_np   = context_features[0].cpu().float().numpy()   # (ctx_len, n_embd)
        ctx_len  = ctx_np.shape[0]
        zero_ctx = np.zeros(n_embd, dtype=np.float32)
        for i in range(ctx_len):
            ggml_dec_cfg.decode(ctx_np[i], zero_ctx, pos=i)

        # ---- autoregressive setup (mirrors infer_decoder) ----
        audio_codes_input = torch.full(
            (encoder_out.size(0), model.num_audio_codebooks, model.frame_stacking_factor),
            model.audio_bos_id, device=device,
        ).long()
        audio_codes_lens = torch.full(
            (encoder_out.size(0),), model.frame_stacking_factor, device=device
        ).long()

        end_indices: Dict[int, int] = {}
        unfinished_texts:    Dict[int, bool] = {}
        finished_texts_counter: Dict[int, int] = {}

        # ---- AR loop ----
        for idx in range(max_decoder_steps // model.frame_stacking_factor):

            # Embed only the newest audio frame; GGML KV cache handles prior positions.
            with _nvtx_range('magpie_ggml_embed'):
                last_codes = audio_codes_input[:, :, -1:]   # (1, C, 1)
                last_lens  = torch.ones(encoder_out.size(0), dtype=torch.long, device=device)
                last_emb, _ = model.embed_audio_tokens(last_codes, audio_tokens_lens=last_lens)
            last_emb_np = last_emb[0, 0].cpu().float().numpy()   # (n_embd,)

            pos = ctx_len + idx

            with _nvtx_range('magpie_ggml_decode'):
                # Both CFG paths decoded in one kernel launch
                cond_logits_np, uncond_logits_np = ggml_dec_cfg.decode(
                    last_emb_np, last_emb_np, pos=pos
                )

            if do_cfg:
                all_logits_np = (1.0 - cfg_scale) * uncond_logits_np + cfg_scale * cond_logits_np
            else:
                all_logits_np = cond_logits_np

            # (1, n_vocab) tensor on device for NeMo's sampler
            all_code_logits_t = (
                torch.from_numpy(all_logits_np)
                .to(device=device, dtype=dtype)
                .unsqueeze(0)
            )

            # EOS-gating mirrors infer_decoder
            finished_items  = {k: v for k, v in finished_texts_counter.items() if v >= 5}
            unfinished_items = {k: v for k, v in unfinished_texts.items() if v}

            with _nvtx_range('magpie_ggml_sample'):
                audio_codes_next = model.sample_codes_from_logits(
                    all_code_logits_t,
                    temperature=temperature,
                    topk=topk,
                    unfinished_items=unfinished_items,
                    finished_items=finished_items,
                )
                all_codes_next_argmax = model.sample_codes_from_logits(
                    all_code_logits_t,
                    temperature=0.01,
                    unfinished_items=unfinished_items,
                    finished_items=finished_items,
                )

            audio_codes_input = torch.cat([audio_codes_input, audio_codes_next], dim=-1)
            audio_codes_lens  = audio_codes_lens + 1

            # EOS: full utterance end when end_of_text; else chunk boundary (NeMo long-form)
            chunk_boundary_hit = False
            for item_idx in range(all_codes_next_argmax.size(0)):
                if item_idx not in end_indices:
                    eos_argmax = (all_codes_next_argmax[item_idx] == model.audio_eos_id).any().item()
                    eos_sample = (audio_codes_next[item_idx] == model.audio_eos_id).any().item()
                    if eos_argmax or eos_sample:
                        if end_of_text:
                            print(f"End detected for item {item_idx} at timestep {idx}")
                            end_indices[item_idx] = idx
                        else:
                            chunk_boundary_hit = True
                            print(f"Chunk EOS (boundary) for item {item_idx} at timestep {idx}")

            # Track finished counter (same logic as infer_decoder)
            for key in finished_texts_counter:
                finished_texts_counter[key] += 1
                if finished_texts_counter[key] > 5:
                    unfinished_texts[key] = False

            if len(end_indices) == encoder_out.size(0):
                break
            if chunk_boundary_hit and not end_of_text:
                break

        torch.cuda.empty_cache()
        return audio_codes_input, audio_codes_lens


def infer_longform_ggml(
    model,
    ggml_dec_cfg: MagpieTTSDecoderCFG,
    batches: List[Dict[str, Any]],
    *,
    use_cfg: bool = True,
    cfg_scale: float = 2.5,
    topk: int = 80,
    temperature: float = 0.6,
    max_decoder_steps: int = 50000,
    stitch_segments: bool = True,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[List[torch.Tensor], List[torch.Tensor]],
]:
    """
    Long-form Magpie TTS using NeMo chunk state (sliding text window + context
    carry-over) and the GGML decoder for each chunk.

    Pass one batch dict per text chunk (same keys as ``prepare_context_tensors`` —
    e.g. ``text``, ``text_lens``, ``speaker_indices``, context-audio fields). The
    first chunk uses ``beginning_of_text=True`` internally; the last uses
    ``end_of_text=True`` for EOS.

    GGML cannot apply NeMo's dynamic attention priors; chunk boundaries rely on
    EOS (or ``max_decoder_steps``). Size the context with
    ``magpietts_ggml_recommended_n_ctx`` before creating ``MagpieTTSDecoderCFG``.

    Parameters
    ----------
    stitch_segments
        If True (default), concatenate chunk outputs and drop duplicate per-chunk
        BOS frames (``frame_stacking_factor``) from chunks after the first.
    """
    if not batches:
        raise ValueError("batches must be non-empty")

    batch_size = batches[0]["text"].size(0)
    chunk_state = model.create_longform_chunk_state(batch_size=batch_size)
    device = batches[0]["text"].device
    fsf = model.frame_stacking_factor
    train_ctx = ggml_dec_cfg.model_ctx_train()

    segments: List[torch.Tensor] = []
    seg_lens: List[torch.Tensor] = []

    for i, batch_template in enumerate(batches):
        beginning = i == 0
        eot = i == len(batches) - 1
        enc0, ctx0 = prepare_ggml_tensors_from_longform_chunk(
            model, chunk_state, batch_template, beginning, device
        )
        prefill = int(enc0.shape[0]) + int(ctx0.shape[0])
        need_ctx = magpietts_ggml_recommended_n_ctx(
            prefill, max_decoder_steps, fsf, train_ctx
        )
        if need_ctx > ggml_dec_cfg.n_ctx:
            raise ValueError(
                f"GGML n_ctx={ggml_dec_cfg.n_ctx} is too small for this chunk "
                f"(prefill≈{prefill}, max_decoder_steps={max_decoder_steps}); "
                f"use at least n_ctx={need_ctx} when constructing MagpieTTSDecoderCFG."
            )

        codes, lens = infer_decoder_ggml(
            model=model,
            ggml_dec_cfg=ggml_dec_cfg,
            encoder_out=enc0,
            context_features=ctx0,
            end_of_text=eot,
            use_cfg=use_cfg,
            cfg_scale=cfg_scale,
            topk=topk,
            temperature=temperature,
            max_decoder_steps=max_decoder_steps,
        )
        if stitch_segments and i > 0:
            codes = codes[:, :, fsf:]
        segments.append(codes)
        seg_lens.append(lens)

        ggml_dec_cfg.reset_kv_cache()

    if stitch_segments:
        full = torch.cat(segments, dim=-1)
        full_lens = torch.tensor([full.shape[-1]], device=full.device, dtype=torch.long)
        return full, full_lens

    return segments, seg_lens


def main():
    ap = argparse.ArgumentParser(
        description="Run NeMo and/or GGML MagpieTTS decoder and print output shapes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--gguf",   required=True, help="GGUF decoder path")
    ap.add_argument("--device", default="cuda", help="torch device for NeMo (default: cuda)")

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--nemo",   help=".nemo archive (or directory with model_config.yaml)")
    src.add_argument("--hparams", help="hparams.yaml from a PyTorch Lightning training run")
    ap.add_argument("--ckpt",    help="PyTorch Lightning .ckpt file (required with --hparams)")
    ap.add_argument("--enc-len",       type=int,   default=50,  help="synthetic encoder sequence length")
    ap.add_argument("--max-steps",     type=int,   default=500, help="max decoder steps")
    ap.add_argument("--cfg-scale",     type=float, default=2.5)
    ap.add_argument("--temperature",   type=float, default=0.6)
    ap.add_argument("--topk",          type=int,   default=80)
    ap.add_argument("--gpu-layers",    type=int,   default=999, help="GGML GPU layers (0=CPU)")
    ap.add_argument("--seed",          type=int,   default=42)
    ap.add_argument("--run-nemo",      action="store_true", default=True)
    ap.add_argument("--no-nemo",       dest="run_nemo", action="store_false")
    ap.add_argument("--run-ggml",      action="store_true", default=True)
    ap.add_argument("--no-ggml",       dest="run_ggml", action="store_false")
    args = ap.parse_args()

    if args.hparams and not args.ckpt:
        ap.error("--ckpt is required when --hparams is used")

    import torch
    from nemo.collections.tts.models import MagpieTTSModel
    from nemo.collections.tts.parts.utils.helpers import get_mask_from_lengths

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # ---- load NeMo model (needed by both paths for embed/sample utilities) ----
    if args.nemo:
        print(f"Loading NeMo model from {args.nemo} ...")
        model = MagpieTTSModel.restore_from(args.nemo, map_location=args.device)
    else:
        print(f"Loading NeMo model from {args.hparams} + {args.ckpt} ...")
        model = MagpieTTSModel.load_from_checkpoint(
            args.ckpt,
            hparams_file=args.hparams,
            map_location=args.device,
        )
    model.eval()
    with torch.no_grad():
        _probe, _ = model.embed_audio_tokens(
            torch.full((1, model.num_audio_codebooks, 1), model.audio_bos_id, device=args.device),
            audio_tokens_lens=torch.ones(1, dtype=torch.long, device=args.device),
        )
    d_model = _probe.shape[-1]
    print(f"  n_embd={d_model}  num_codebooks={model.num_audio_codebooks}  "
          f"frame_stacking={model.frame_stacking_factor}  audio_eos={model.audio_eos_id}")

    encoder_out      = torch.load("/mnt/ssd/ggml/llama.cpp/encoder_out.pt").to(device=args.device, dtype=torch.float32).squeeze(0)
    context_features = torch.load("/mnt/ssd/ggml/llama.cpp/context_features.pt").to(device=args.device, dtype=torch.float32).squeeze(0)

    dummy_attn_prior = None

    # ------------------------------------------------------------------ NeMo
    if args.run_nemo:
        print(f"\n{'='*60}")
        print(f"Running infer_decoder (NeMo PyTorch, device={args.device}) ...")
        t0 = time.perf_counter()
        nemo_codes, nemo_lens = infer_decoder(
            model=model,
            encoder_out=encoder_out,
            context_features=context_features,
            _attn_prior=dummy_attn_prior,
            last_attended_timesteps=[[1]],
            attended_timestep_counter=[{}],
            left_offset=0,
            end_of_text=True,
            overall_idx=0,
            response_sender=None,
            use_cfg=True,
            cfg_scale=args.cfg_scale,
            topk=args.topk,
            temperature=args.temperature,
            max_decoder_steps=args.max_steps,
            apply_attention_prior=False,  # no prior for synthetic test
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  audio_codes_input shape : {tuple(nemo_codes.shape)}")
        print(f"  audio_codes_lens        : {nemo_lens.tolist()}")
        print(f"  generated frames        : {nemo_codes.shape[-1] - model.frame_stacking_factor}")
        print(f"  wall time               : {elapsed:.1f} ms")

    # ------------------------------------------------------------------ GGML
    if args.run_ggml:
        print(f"\n{'='*60}")
        print(f"Running infer_decoder_ggml (GGML batch-2 CFG, gpu_layers={args.gpu_layers}) ...")
        dec_cfg = MagpieTTSDecoderCFG(args.gguf, n_gpu_layers=args.gpu_layers)
        print(f"  {dec_cfg}")

        t0 = time.perf_counter()
        ggml_codes, ggml_lens = infer_decoder_ggml(
            model=model,
            ggml_dec_cfg=dec_cfg,
            encoder_out=encoder_out,
            context_features=context_features,
            end_of_text=True,
            use_cfg=True,
            cfg_scale=args.cfg_scale,
            topk=args.topk,
            temperature=args.temperature,
            max_decoder_steps=args.max_steps,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  audio_codes_input shape : {tuple(ggml_codes.shape)}")
        print(f"  audio_codes_lens        : {ggml_lens.tolist()}")
        print(f"  generated frames        : {ggml_codes.shape[-1] - model.frame_stacking_factor}")
        print(f"  wall time               : {elapsed:.1f} ms")

        dec_cfg.close()

    # ------------------------------------------------------------------ compare
    if args.run_nemo and args.run_ggml:
        print(f"\n{'='*60}")
        print("Shape comparison:")
        print(f"  NeMo : {tuple(nemo_codes.shape)}  lens={nemo_lens.tolist()}")
        print(f"  GGML : {tuple(ggml_codes.shape)}  lens={ggml_lens.tolist()}")
        frames_match = nemo_codes.shape == ggml_codes.shape
        print(f"  Shapes match: {frames_match}")
        if not frames_match:
            print(f"  (different EOS timing is expected with different decoders)")

    import onnxruntime as ort
    import soundfile as sf
    codec_path = "/data/models/magpie_tts-Magpie-ZeroShot-Multilingual-zeroshot/1/codec_decoder.onnx"
    model_session = ort.InferenceSession(codec_path)

    if args.run_nemo:
        audio, audio_len = model_session.run(None, {"codes": nemo_codes.cpu().numpy().astype(np.int32()), "codes_length": nemo_lens.cpu().numpy().astype(np.int32()).reshape(1, 1)})
        print(audio.shape, audio_len)
        sf.write("nemo_audio.wav", audio[0].astype(np.float32), 22050)

    if args.run_ggml:
        audio, audio_len = model_session.run(None, {"codes": ggml_codes.cpu().numpy().astype(np.int32()), "codes_length": ggml_lens.cpu().numpy().astype(np.int32()).reshape(1, 1)})
        print(audio.shape, audio_len)
        sf.write("ggml_audio.wav", audio[0].astype(np.float32), 22050)

if __name__ == "__main__":
    main()