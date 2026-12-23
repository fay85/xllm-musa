/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "processors/qwen3_omni_audio_processor.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>

#include "processors/audio_utils.h"

namespace xllm {
namespace {

// Raw values of the mm_audio_padding_strategy config (HF PaddingStrategy).
constexpr int64_t kPaddingMaxLength = 2;

// Round `max_length` up to a multiple of `pad_to_multiple_of` (HF
// FeatureExtractor._truncate / _pad behavior); no-op when either is unset.
int64_t round_up_to_multiple(int64_t max_length, int64_t pad_to_multiple_of) {
  if (pad_to_multiple_of <= 0 || max_length % pad_to_multiple_of == 0) {
    return max_length;
  }
  return (max_length / pad_to_multiple_of + 1) * pad_to_multiple_of;
}

void set_audio_metadata(int64_t frames, MMDataItem& item) {
  const auto lengths = torch::tensor({frames}, torch::kInt64);
  const auto tokens = audio_utils::get_feat_extract_output_lengths(lengths);
  item.add("feat_length", tokens);
  item.add("feat_origin_lens", lengths);
  item.mutable_state().mutable_mm_token_num() = tokens.item<int32_t>();
}

}  // namespace

Qwen3OmniAudioProcessor::Qwen3OmniAudioProcessor(const ModelArgs& args)
    : feature_size_(args.mm_audio_feature_size()),
      sampling_rate_(args.mm_audio_sampling_rate()),
      n_fft_(args.mm_audio_n_fft()),
      hop_length_(args.mm_audio_hop_length()),
      n_samples_(args.mm_audio_chunk_length() * args.mm_audio_sampling_rate()),
      max_length_(args.mm_audio_max_length()),
      pad_to_multiple_of_(args.mm_audio_pad_to_multiple_of()),
      padding_strategy_(args.mm_audio_padding_strategy()),
      padding_value_(args.mm_audio_padding_value()),
      dither_(args.mm_audio_dither()),
      truncation_(args.mm_audio_truncation()),
      do_normalize_(args.mm_audio_do_normalize()),
      return_attention_mask_(args.mm_audio_return_attention_mask()),
      padding_side_(args.mm_audio_padding_side()),
      options_(
          torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)) {
  CHECK_GT(feature_size_, 0);
  CHECK_GT(n_fft_, 0);
  CHECK_GT(hop_length_, 0);
  window_ = torch::hann_window(n_fft_, /*periodic=*/true, options_);
  // Same filterbank as HF whisper: slaney mel scale + slaney norm, 8kHz cap.
  mel_filters_ = audio_utils::mel_filter_bank(
      /*num_frequency_bins=*/1 + n_fft_ / 2,
      /*num_mel_filters=*/feature_size_,
      /*min_frequency=*/0.0,
      /*max_frequency=*/8000.0,
      /*sampling_rate=*/sampling_rate_,
      /*norm=*/"slaney",
      /*mel_scale=*/"slaney");
  LOG(INFO) << "Qwen3OmniAudioProcessor: feature_size=" << feature_size_
            << " n_fft=" << n_fft_ << " hop_length=" << hop_length_
            << " sampling_rate=" << sampling_rate_;
}

torch::Tensor Qwen3OmniAudioProcessor::extract_log_mel_features(
    const torch::Tensor& waveform) const {
  torch::Tensor wave = waveform.to(options_.device(), torch::kFloat32);
  if (dither_ != 0.0) {
    wave = wave + dither_ * torch::randn(wave.sizes(), wave.options());
  }
  torch::Tensor stft = torch::stft(wave,
                                   /*n_fft=*/n_fft_,
                                   /*hop_length=*/hop_length_,
                                   /*win_length=*/n_fft_,
                                   /*window=*/window_,
                                   /*center=*/true,
                                   /*pad_mode=*/"reflect",
                                   /*normalized=*/false,
                                   /*onesided=*/std::nullopt,
                                   /*return_complex=*/true);
  // HF whisper drops the last STFT frame before the power spectrum.
  torch::Tensor magnitudes = stft.slice(-1, 0, -1).abs().pow(2);
  torch::Tensor mel_spec =
      torch::matmul(mel_filters_.to(wave.options()).t(), magnitudes);
  torch::Tensor log_spec = torch::clamp(mel_spec, 1e-10).log10();
  // waveform is [1, T], so log_spec is [1, feature_size_, frames]: the
  // dynamic-range clamp takes the max over the whole clip (HF batched path).
  torch::Tensor max_val =
      log_spec.amax({2}, /*keepdim=*/true).amax({1}, /*keepdim=*/true);
  log_spec = torch::maximum(log_spec, max_val - 8.0);
  return (log_spec + 4.0) / 4.0;
}

std::optional<Qwen3OmniAudioProcessor::AudioWindow>
Qwen3OmniAudioProcessor::audio_window(int64_t samples) const {
  // HF trims incomplete hops before truncation and padding.
  const int64_t limit = round_up_to_multiple(
      max_length_ > 0 ? max_length_ : n_samples_, pad_to_multiple_of_);
  const int64_t aligned = samples / hop_length_ * hop_length_;
  const int64_t valid = truncation_ ? std::min(aligned, limit) : aligned;
  const int64_t padded =
      padding_strategy_ == kPaddingMaxLength ? std::max(valid, limit) : valid;
  if (valid <= 0 || padded <= n_fft_ / 2 ||
      (padded > valid && padding_side_ != "right" && padding_side_ != "left")) {
    return std::nullopt;
  }

  // Centered STFT uses reflect padding on both sides and drops its last frame.
  // The valid sample mask is one contiguous interval. Select exactly the hop
  // starts inside it, including when left padding ends between hops.
  const int64_t total = (padded - n_fft_ % 2) / hop_length_;
  const int64_t offset = padding_side_ == "left" ? padded - valid : 0;
  const int64_t first =
      return_attention_mask_ && offset > 0 ? 1 + (offset - 1) / hop_length_ : 0;
  const int64_t frames = return_attention_mask_
                             ? std::min(valid / hop_length_, total - first)
                             : total;
  if (frames <= 0) {
    return std::nullopt;
  }
  return AudioWindow{valid, padded, first, frames};
}

std::optional<MMDataItem> Qwen3OmniAudioProcessor::compute_metadata(
    const MediaHeader& header) const {
  const auto window = audio_window(header.samples);
  if (!window) {
    return std::nullopt;
  }
  MMDataItem item(MMType::AUDIO);
  set_audio_metadata(window->frames, item);
  return item;
}

bool Qwen3OmniAudioProcessor::process(const torch::Tensor& origin_audio,
                                      const AudioMetadata& /*metadata*/,
                                      MMDataItem& output_item) const {
  // mm_codec decodes audio as [channels, samples]; squeeze the mono case to a
  // plain 1D waveform so the hop-aligned trim below applies.
  torch::Tensor wave = origin_audio;
  if (wave.dim() == 2 && wave.size(0) == 1) {
    wave = wave.squeeze(0);
  }
  if (wave.dim() != 1) {
    LOG(ERROR) << "Only mono-channel audio is supported";
    return false;
  }

  const auto window = audio_window(wave.size(0));
  if (!window) {
    LOG(ERROR) << "Invalid audio length or padding configuration";
    return false;
  }
  const int64_t valid_length = window->valid;
  const int64_t padded_length = window->padded;
  const bool pad_right = padding_side_ == "right";
  wave = wave.slice(0, 0, valid_length);
  torch::Tensor padded = wave;
  if (padded_length > valid_length) {
    padded = torch::full({padded_length}, padding_value_, wave.options());
    const int64_t offset = pad_right ? 0 : padded_length - valid_length;
    padded.narrow(0, offset, valid_length).copy_(wave);
  }

  if (do_normalize_) {
    // Zero-mean/unit-var over the valid region; the padding region is reset
    // to padding_value_ (HF WhisperFeatureExtractor zero_mean_unit_var_norm).
    // For left padding the valid region sits at the tail.
    const int64_t data_offset = pad_right ? 0 : padded_length - valid_length;
    torch::Tensor valid = padded.narrow(0, data_offset, valid_length);
    torch::Tensor mean_val = valid.mean();
    torch::Tensor var_val = valid.var(/*unbiased=*/false);
    padded = (padded - mean_val) / torch::sqrt(var_val + 1e-7f);
    if (valid_length < padded_length) {
      const int64_t pad_offset = pad_right ? valid_length : 0;
      padded.narrow(0, pad_offset, padded_length - valid_length) =
          padding_value_;
    }
  }

  // [1, feature_size_, frames] -> [frames, feature_size_].
  torch::Tensor frame_features =
      extract_log_mel_features(padded.unsqueeze(0))[0].permute({1, 0});

  if (return_attention_mask_) {
    frame_features =
        frame_features.narrow(0, window->first_frame, window->frames)
            .contiguous();
  }
  set_audio_metadata(window->frames, output_item);
  output_item.add("input_features", frame_features);
  return true;
}

}  // namespace xllm
