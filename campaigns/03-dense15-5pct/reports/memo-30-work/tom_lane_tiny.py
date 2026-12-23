# memo-30 (Tom): a tiny random-weight llama GGUF for the lane's host checks (no served model needed).
# Q4_0 body (attn q/k/v/o, ffn gate/up/down), F16 embeddings and head, byte-level SPM vocabulary.
# usage: PYTHONPATH=<llama.cpp>/gguf-py python tom_lane_tiny.py out.gguf
import sys
import numpy as np
import gguf

E, H, HKV, FF, L, CTX = 256, 4, 2, 704, 2, 512
rng = np.random.default_rng(37)
w = gguf.GGUFWriter(sys.argv[1], "llama")
w.add_name("vollie-lane-tiny")
w.add_context_length(CTX); w.add_embedding_length(E); w.add_block_count(L); w.add_feed_forward_length(FF)
w.add_head_count(H); w.add_head_count_kv(HKV); w.add_rope_dimension_count(E // H); w.add_layer_norm_rms_eps(1e-5)
w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)
toks = [b"<unk>", b"<s>", b"</s>"] + [("<0x%02X>" % i).encode() for i in range(256)]
w.add_tokenizer_model("llama"); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
w.add_token_types([2, 3, 3] + [6] * 256); w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
V = len(toks)

def q4(name, rows, cols, std):
    a = (rng.standard_normal((rows, cols)) * std).astype(np.float32)
    w.add_tensor(name, gguf.quants.quantize(a, gguf.GGMLQuantizationType.Q4_0), raw_dtype=gguf.GGMLQuantizationType.Q4_0)

w.add_tensor("token_embd.weight", rng.standard_normal((V, E)).astype(np.float16))
for l in range(L):
    p = f"blk.{l}."
    w.add_tensor(p + "attn_norm.weight", np.ones(E, np.float32)); w.add_tensor(p + "ffn_norm.weight", np.ones(E, np.float32))
    q4(p + "attn_q.weight", E, E, E ** -0.5); q4(p + "attn_k.weight", E // H * HKV, E, E ** -0.5)
    q4(p + "attn_v.weight", E // H * HKV, E, E ** -0.5); q4(p + "attn_output.weight", E, E, E ** -0.5)
    q4(p + "ffn_gate.weight", FF, E, E ** -0.5); q4(p + "ffn_up.weight", FF, E, E ** -0.5); q4(p + "ffn_down.weight", E, FF, FF ** -0.5)
w.add_tensor("output_norm.weight", np.ones(E, np.float32))
w.add_tensor("output.weight", (rng.standard_normal((V, E)) * E ** -0.5).astype(np.float16))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
