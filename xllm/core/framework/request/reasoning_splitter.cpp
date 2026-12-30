/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
=============================================================================*/

#include "core/framework/request/reasoning_splitter.h"

#include <algorithm>

#include "core/framework/request/incremental_decoder.h"

namespace xllm {
namespace {

bool is_separator_byte(char byte) {
  return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r';
}

// Number of trailing bytes of `text` that begin an incomplete UTF-8 sequence
// (0 when the text ends on a character boundary). Continuation runs without
// a valid lead byte cannot start a sequence and pass through unchanged.
size_t incomplete_utf8_tail_len(std::string_view text) {
  const size_t size = text.size();
  if (size == 0) {
    return 0;
  }
  // Walk back over at most three continuation bytes: a valid sequence has
  // at most three after its lead byte.
  size_t continuations = 0;
  while (continuations < 3 && continuations < size &&
         (static_cast<uint8_t>(text[size - 1 - continuations]) & 0xC0) ==
             0x80) {
    ++continuations;
  }
  if (continuations == 0) {
    // A trailing lead byte still expects at least one continuation byte.
    return static_cast<uint8_t>(text[size - 1]) >= 0x80 ? 1 : 0;
  }
  if (continuations == size) {
    // Continuation bytes with no lead byte anywhere: invalid bytes, pass
    // them through.
    return 0;
  }
  const uint8_t lead = static_cast<uint8_t>(text[size - continuations - 1]);
  size_t expected = 0;
  if (lead >= 0xC0 && lead <= 0xDF) {
    expected = 2;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    expected = 3;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    expected = 4;
  }
  return expected > continuations + 1 ? continuations + 1 : 0;
}

// Start position of the longest proper prefix of `marker` that is a suffix
// of `text`; `text.size()` when nothing matches. Every partial marker
// occurrence that could complete in a later feed starts at or after this
// position, so the bytes before it are safe to emit.
size_t longest_marker_prefix_suffix_start(std::string_view text,
                                          std::string_view marker) {
  if (marker.empty()) {
    return text.size();
  }
  const size_t max_len = std::min(marker.size() - 1, text.size());
  for (size_t len = max_len; len >= 1; --len) {
    if (text.substr(text.size() - len) == marker.substr(0, len)) {
      return text.size() - len;
    }
  }
  return text.size();
}

}  // namespace

ReasoningSplitter::ReasoningSplitter(std::string reasoning_end_marker,
                                     bool thinking_enabled)
    : phase_(thinking_enabled && !reasoning_end_marker.empty() ? Phase::THINKING
                                                               : Phase::BODY),
      marker_(std::move(reasoning_end_marker)) {}

std::string ReasoningSplitter::decode(IncrementalDecoder& decoder,
                                      const Slice<int32_t>& ids,
                                      const Tokenizer& tokenizer,
                                      std::string* reasoning_delta) {
  const auto id = phase_ == Phase::THINKING
                      ? tokenizer.reasoning_end_token_id(marker_)
                      : std::nullopt;
  if (!id) {
    std::string text = decoder.decode(ids, tokenizer);
    if (reasoning_delta == nullptr) {
      return text;
    }
    std::string body;
    feed(text, reasoning_delta, &body);
    return body;
  }

  // PD skips the first visible token on decode. Legacy chat may have held
  // back a marker prefix at the end of that token on the prefill side.
  const size_t start = decoder.output_offset();
  if (reasoning_delta == nullptr && decoder.checking_prefill_token() &&
      start < ids.size() && ids[start] != *id) {
    const std::string first = tokenizer.decode(ids.slice(start, start + 1),
                                               /*skip_special_tokens=*/true);
    pending_.assign(first, longest_marker_prefix_suffix_start(first, marker_));
  }

  bool already_emitted = false;
  std::string prefix;
  const bool closed =
      decoder.decode_until(ids, tokenizer, *id, prefix, already_emitted);
  if (!closed) {
    prefix = decoder.decode(ids, tokenizer);
  }
  if (reasoning_delta != nullptr) {
    // Quoted ordinary pieces are reasoning. Only the control ID ends it.
    reasoning_delta->append(prefix);
    if (!closed) {
      return {};
    }
    phase_ = Phase::BODY;
    skipping_separator_ = true;
    std::string body;
    feed_body(decoder.decode(ids, tokenizer), &body);
    return body;
  }

  // The legacy parser consumes the first textual marker. Keep a partial
  // marker together even when a delta ends in e.g. "answer</".
  if (!pending_.empty()) {
    prefix.insert(0, pending_);
    pending_.clear();
  }
  const bool literal = prefix.find(marker_) != std::string::npos;
  if (!closed && !literal) {
    const size_t hold = longest_marker_prefix_suffix_start(prefix, marker_);
    pending_.assign(prefix, hold);
    prefix.resize(hold);
    return prefix;
  }
  phase_ = Phase::BODY;
  if (closed) {
    if (!literal && !already_emitted) {
      prefix += marker_;
    }
    prefix += decoder.decode(ids, tokenizer);
  }
  return prefix;
}

void ReasoningSplitter::feed(std::string_view text,
                             std::string* reasoning_delta,
                             std::string* body_delta) {
  if (text.empty()) {
    return;
  }
  if (phase_ == Phase::BODY) {
    feed_body(text, body_delta);
    return;
  }
  // THINKING phase (marker_ is non-empty here): accumulate the holdback and
  // scan for the first complete marker. Everything held so far is reasoning
  // text that may still turn out to be a marker prefix.
  pending_ += text;
  const size_t marker_pos = pending_.find(marker_);
  if (marker_pos != std::string::npos) {
    if (reasoning_delta != nullptr) {
      reasoning_delta->append(pending_, 0, marker_pos);
    }
    // The marker is consumed and hidden; the following [ \t\n\r]* separator
    // stays hidden too, then the body channel starts. All later marker
    // occurrences are ordinary body content.
    phase_ = Phase::BODY;
    skipping_separator_ = true;
    feed_body(std::string_view(pending_).substr(marker_pos + marker_.size()),
              body_delta);
    pending_.clear();
    return;
  }
  // No complete marker yet: emit the bytes that can be neither the start of
  // a marker occurrence nor the tail of an incomplete UTF-8 sequence, and
  // hold the rest back for the next feed.
  const size_t prefix_start =
      longest_marker_prefix_suffix_start(pending_, marker_);
  const size_t utf8_start =
      pending_.size() - incomplete_utf8_tail_len(pending_);
  const size_t hold_start = std::min(prefix_start, utf8_start);
  if (reasoning_delta != nullptr && hold_start > 0) {
    reasoning_delta->append(pending_, 0, hold_start);
  }
  pending_.erase(0, hold_start);
}

void ReasoningSplitter::flush(std::string* reasoning_delta) {
  if (phase_ != Phase::THINKING) {
    // The stream ended in body phase: a held trailing incomplete UTF-8
    // sequence is a truncated character and stays hidden, exactly like the
    // reasoning tail below. Body content that is complete was already
    // emitted by feed_body().
    body_holdback_.clear();
    return;
  }
  if (pending_.empty()) {
    return;
  }
  // The stream ended during the thinking phase: the held bytes are literal
  // reasoning text (a truncated thinking tail). Drop only a trailing
  // incomplete UTF-8 sequence, matching the decoder's end-of-stream
  // behavior.
  const size_t tail = incomplete_utf8_tail_len(pending_);
  if (reasoning_delta != nullptr && tail < pending_.size()) {
    reasoning_delta->append(pending_, 0, pending_.size() - tail);
  }
  pending_.clear();
}

void ReasoningSplitter::feed_body(std::string_view text,
                                  std::string* body_delta) {
  std::string joined;
  if (!body_holdback_.empty()) {
    // Re-attach last feed's incomplete tail so the character can complete
    // across the boundary.
    joined.reserve(body_holdback_.size() + text.size());
    joined.append(body_holdback_);
    joined.append(text);
    body_holdback_.clear();
    text = joined;
  }
  if (skipping_separator_) {
    size_t start = 0;
    while (start < text.size() && is_separator_byte(text[start])) {
      ++start;
    }
    // The separator never reaches a public channel; body content starts at
    // the first non-separator byte.
    skipping_separator_ = start == text.size();
    text = text.substr(start);
  }
  if (text.empty()) {
    return;
  }
  // Body deltas are public text too: hold back a trailing incomplete UTF-8
  // sequence so a delta boundary can never publish half a character. The
  // held bytes are re-attached by the next feed (or dropped by flush() when
  // the stream ends mid-character).
  const size_t tail = incomplete_utf8_tail_len(text);
  body_holdback_.assign(text.substr(text.size() - tail));
  if (tail == text.size()) {
    return;
  }
  if (body_delta != nullptr) {
    body_delta->append(text.substr(0, text.size() - tail));
  }
}

}  // namespace xllm
