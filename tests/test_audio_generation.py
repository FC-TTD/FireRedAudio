from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import GenerationConfig, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from fireredaudio import modeling_fireredaudio
from fireredaudio.modeling_fireredaudio import FireRedAudioForCausalLM, _unpadded_cuda_gqa


class AudioGenerationTests(unittest.TestCase):
    def test_grouped_attention_aligns_causal_mask_to_cached_prefix(self):
        torch.manual_seed(42)
        key = torch.randn(1, 2, 7, 8)
        value = torch.randn_like(key)
        for query_length in (1, 3, 7):
            with self.subTest(query_length=query_length):
                query = torch.randn(1, 4, query_length, 8)
                positions = torch.arange(7)
                mask = positions <= positions[-query_length:, None]
                dense = torch.nn.functional.scaled_dot_product_attention(
                    query, key.repeat_interleave(2, dim=1), value.repeat_interleave(2, dim=1),
                    attn_mask=mask,
                )
                grouped, _ = _unpadded_cuda_gqa(None, query, key, value, None)
                torch.testing.assert_close(grouped, dense.transpose(1, 2))

    def test_chunked_audio_prefill_preserves_generated_tokens(self):
        torch.manual_seed(42)
        config = Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            attn_implementation="sdpa",
        )
        backbone = Qwen3_5ForCausalLM(config).eval()
        audio_embeddings = torch.randn(6, config.hidden_size)
        model = SimpleNamespace(
            backbone_llm=backbone,
            config=SimpleNamespace(audio_special_token_id=3),
            get_audio_features=lambda **kwargs: audio_embeddings,
        )
        input_ids = torch.tensor([[4, 5, 3, 3, 3, 3, 3, 3, 6, 7]])
        args = dict(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            generation_config=GenerationConfig(do_sample=False, max_new_tokens=4, pad_token_id=0),
        )

        dense = FireRedAudioForCausalLM.generate(model, **args)
        with (
            patch.object(modeling_fireredaudio, "_PREFILL_CHUNK_TOKENS", 4),
            patch.object(backbone.model, "forward", wraps=backbone.model.forward) as forward,
        ):
            chunked = FireRedAudioForCausalLM.generate(model, **args)

        self.assertEqual(tuple(chunked.shape), (1, 4))
        self.assertEqual([call.kwargs["inputs_embeds"].shape[1] for call in forward.call_args_list[:3]], [4, 4, 1])
        self.assertEqual(forward.call_args_list[3].kwargs["input_ids"].shape[1], 1)
        torch.testing.assert_close(chunked, dense)
