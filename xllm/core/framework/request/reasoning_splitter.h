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

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/util/slice.h"

namespace xllm {

class IncrementalDecoder;
class Tokenizer;

// Byte-exact streaming splitter for the SPLIT_REASONING_BODY output contract.
//
// The composed structured-output grammars generate a fixed
// THINKING -> END_MARKER -> SEPARATOR -> CONSTRAINED_BODY order. The splitter
// scans the decoded text for the first complete end marker and routes the
// bytes before it to the reasoning channel and everything after the hidden
// separator to the body channel.
//
// Guarantees:
// - The end marker and its trailing [ \t\n\r]* separator never reach any
//   public channel.
// - Only bytes that are still a potential marker prefix (thinking phase) or
//   the start of an incomplete UTF-8 sequence (either phase) are held back;
//   no channel ever receives half a marker or half a UTF-8 character, even
//   when a feed boundary, the marker boundary and a multi-byte character all
//   meet in the same delta.
// - Once the marker is consumed the splitter is permanently in body phase:
//   marker-looking bytes in the body are ordinary body content.
// - With thinking disabled the splitter never scans and routes everything to
//   the body channel; an empty marker degrades to the same fail-closed
//   body-only behavior.
//
// The splitter is copyable: a beam/best_of fork copies the scanning state and
// keeps splitting its own stream from the copied position. The `text` passed
// to feed() must not alias the delta output buffers.
class ReasoningSplitter final {
 public:
  // Body-only passthrough: no marker scanning, everything goes to the body.
  ReasoningSplitter() = default;

  // `thinking_enabled=false` keeps the splitter in body phase forever.
  ReasoningSplitter(std::string reasoning_end_marker, bool thinking_enabled);

  // Feed one decoded delta. Appends the reasoning delta to *reasoning_delta
  // and the body delta to *body_delta (either may stay empty); a single feed
  // may produce both when the marker boundary falls inside `text`.
  void feed(std::string_view text,
            std::string* reasoning_delta,
            std::string* body_delta);

  // A null reasoning channel keeps the legacy chat parser and its logprobs.
  // Only split output treats a quoted end marker as literal reasoning.
  std::string decode(IncrementalDecoder& decoder,
                     const Slice<int32_t>& ids,
                     const Tokenizer& tokenizer,
                     std::string* reasoning_delta);

  // Emits the bytes still held back by an unfinished thinking phase (a
  // truncated reasoning tail) into *reasoning_delta. Call once when the
  // sequence finishes. A trailing incomplete UTF-8 sequence in either phase
  // stays hidden, matching the incremental decoder's end-of-stream behavior.
  void flush(std::string* reasoning_delta);

 private:
  enum class Phase : int8_t { THINKING = 0, BODY = 1 };

  void feed_body(std::string_view text, std::string* body_delta);

  Phase phase_ = Phase::BODY;
  // True right after the marker while the hidden [ \t\n\r]* separator is
  // still being consumed.
  bool skipping_separator_ = false;
  // THINKING-phase holdback: a potential marker prefix plus a possible
  // trailing incomplete UTF-8 sequence. Always empty in body phase.
  std::string pending_;
  // BODY-phase holdback: the trailing incomplete UTF-8 sequence of the last
  // body delta, carried to the next feed so no body delta ends mid-character.
  // Cleared by flush(), which drops a truncated tail instead of publishing it.
  std::string body_holdback_;
  std::string marker_;
};

}  // namespace xllm
