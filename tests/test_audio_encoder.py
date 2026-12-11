import unittest
from unittest.mock import patch

import torch

from fireredaudio.audio_encoder import modeling_audio_encoder
from fireredaudio.audio_encoder.configuration_audio_encoder import FireRedAudioEncoderConfig
from fireredaudio.audio_encoder.modeling_audio_encoder import FireRedAudioEncoder


class AudioEncoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_window_batches_match_dense_attention_for_multiple_recordings(self):
        torch.manual_seed(42)
        config = FireRedAudioEncoderConfig(
            n_window=4,
            num_mel_bins=8,
            d_model=16,
            encoder_layers=2,
            encoder_attention_heads=2,
            encoder_ffn_dim=32,
            output_dim=12,
            max_source_positions=8,
            attn_implementation="sdpa",
        )
        encoder = FireRedAudioEncoder(config).eval()
        lengths = torch.tensor([25, 18])
        convolution_lengths, output_lengths = encoder._get_feat_extract_output_lengths(lengths)
        features = torch.randn(8, 43)

        # Four windows from the first recording, then three from the second.
        with patch.object(modeling_audio_encoder, "_WINDOWS_PER_SDPA_BATCH", 7):
            dense = encoder(features, lengths, convolution_lengths)
        with patch.object(encoder, "_prepare_attention_mask", wraps=encoder._prepare_attention_mask) as mask:
            bounded = encoder(features, lengths, convolution_lengths)

        self.assertEqual(list(bounded.shape), [output_lengths.sum().item(), 12])
        self.assertEqual([call.args[0].shape[0] for call in mask.call_args_list], [8, 5, 8, 1])
        torch.testing.assert_close(bounded, dense)
