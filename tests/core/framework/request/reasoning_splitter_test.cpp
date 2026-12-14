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

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace xllm {
namespace {

struct SplitResult {
  std::string reasoning;
  std::string body;
};

SplitResult feed_all(ReasoningSplitter* splitter,
                     const std::vector<std::string>& chunks,
                     bool flush_at_end = true) {
  SplitResult result;
  for (const auto& chunk : chunks) {
    splitter->feed(chunk, &result.reasoning, &result.body);
  }
  if (flush_at_end) {
    splitter->flush(&result.reasoning);
  }
  return result;
}

TEST(ReasoningSplitterTest, MarkerWithinOneChunkSplitsAndHidesSeparator) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"abc</think>\n\n  body"});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, MarkerAcrossChunks) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"reason", "ing</th", "ink>\n\nbo", "dy"});
  EXPECT_EQ(result.reasoning, "reasoning");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, MarkerByteByByteAcrossChunks) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(
      &splitter,
      {"a", "b", "c", "<", "/", "t", "h", "i", "n", "k", ">", "\n", "X"});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "X");
}

TEST(ReasoningSplitterTest, FalseMarkerPrefixBecomesReasoningText) {
  // "</think" followed by "x" breaks the prefix: the false prefix is literal
  // reasoning text and the real marker still splits afterwards.
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"abc</think", "x</think>", "body"});
  EXPECT_EQ(result.reasoning, "abc</thinkx");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, MultibyteUtf8CharSplitAcrossChunks) {
  // "你好" = E4 BD A0 E5 A5 BD; the holdback must never emit a partial
  // character.
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"\xE4\xBD", "\xA0\xE5\xA5\xBD</think>ok"});
  EXPECT_EQ(result.reasoning, "你好");
  EXPECT_EQ(result.body, "ok");
}

TEST(ReasoningSplitterTest, MarkerHitDoesNotPublishPartialUtf8InBody) {
  // The feed that completes the marker also ends in the middle of a
  // multi-byte character: the post-marker tail must not reach the body
  // channel as a half character, it completes on the next feed instead.
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  std::string reasoning;
  std::string body;
  splitter.feed("abc</think", &reasoning, &body);
  splitter.feed(">\n\xE4\xB8", &reasoning, &body);
  EXPECT_EQ(reasoning, "abc");
  EXPECT_EQ(body, "");
  splitter.feed("\xAD", &reasoning, &body);
  EXPECT_EQ(body, "\xE4\xB8\xAD");
}

TEST(ReasoningSplitterTest, BodyChunkBoundaryDoesNotSplitUtf8) {
  // Body-only splitter: a feed boundary inside "你好" must hold the partial
  // character back instead of publishing it.
  ReasoningSplitter splitter("", /*thinking_enabled=*/true);
  std::string reasoning;
  std::string body;
  splitter.feed("\xE4\xBD", &reasoning, &body);
  EXPECT_EQ(body, "");
  splitter.feed("\xA0\xE5\xA5\xBD", &reasoning, &body);
  EXPECT_EQ(body, "你好");
}

TEST(ReasoningSplitterTest, FlushDropsTruncatedBodyUtf8Tail) {
  // The stream ends inside a body character: the truncated tail stays hidden
  // and the complete bytes before it are still delivered.
  ReasoningSplitter splitter("", /*thinking_enabled=*/true);
  std::string reasoning;
  std::string body;
  splitter.feed("abc\nok\xE4\xB8", &reasoning, &body);
  EXPECT_EQ(reasoning, "");
  EXPECT_EQ(body, "abc\nok");
  splitter.flush(&reasoning);
  EXPECT_EQ(body, "abc\nok");
}

TEST(ReasoningSplitterTest, FinalFeedCompletesCharacterAcrossFinishBoundary) {
  // The last feed completes a multi-byte character whose leading bytes were
  // held back: flush() at end of stream must not drop the completed character,
  // and must not emit it twice.
  ReasoningSplitter splitter("", /*thinking_enabled=*/true);
  std::string reasoning;
  std::string body;
  splitter.feed("ab\xE4\xBD", &reasoning, &body);
  EXPECT_EQ(body, "ab");
  splitter.feed("\xA0", &reasoning, &body);
  splitter.flush(&reasoning);
  EXPECT_EQ(body, "ab\xE4\xBD\xA0");
  splitter.flush(&reasoning);
  EXPECT_EQ(body, "ab\xE4\xBD\xA0");
}

TEST(ReasoningSplitterTest, SeparatorHiddenAcrossChunks) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"abc</think>", "\n\r\t \n ", "body"});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, ThinkingDisabledRoutesEverythingToBody) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/false);
  const SplitResult result = feed_all(&splitter, {"abc</think>", "\n\nbody"});
  EXPECT_EQ(result.reasoning, "");
  EXPECT_EQ(result.body, "abc</think>\n\nbody");
}

TEST(ReasoningSplitterTest, MarkerInBodyIsOrdinaryContent) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"abc</think>\n\n", "json has </think> literal"});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "json has </think> literal");
}

TEST(ReasoningSplitterTest, ReasoningOnlyStreamEmitsAllReasoning) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"thinking out loud", " without a marker"});
  EXPECT_EQ(result.reasoning, "thinking out loud without a marker");
  EXPECT_EQ(result.body, "");
}

TEST(ReasoningSplitterTest, FlushEmitsTruncatedMarkerPrefixTail) {
  // The stream ends mid-marker: the held bytes are reasoning text.
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"thinking", "</think"});
  EXPECT_EQ(result.reasoning, "thinking</think");
  EXPECT_EQ(result.body, "");
}

TEST(ReasoningSplitterTest, FlushDropsOnlyTruncatedUtf8Tail) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"abc\xE4\xB8"});
  // The trailing incomplete sequence stays hidden; the complete bytes before
  // it are reasoning text.
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "");
}

TEST(ReasoningSplitterTest, EmptyChunksAreNoOps) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result =
      feed_all(&splitter, {"", "abc", "", "</think>", "", "body", ""});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, EmptyMarkerDegradesToBodyOnly) {
  ReasoningSplitter splitter("", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"abc</think>body"});
  EXPECT_EQ(result.reasoning, "");
  EXPECT_EQ(result.body, "abc</think>body");
}

TEST(ReasoningSplitterTest, CopyCarriesScanState) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  std::string reasoning;
  std::string body;
  splitter.feed("abc</think", &reasoning, &body);
  EXPECT_EQ(reasoning, "abc");
  EXPECT_EQ(body, "");

  ReasoningSplitter forked = splitter;
  std::string fork_reasoning;
  std::string fork_body;
  forked.feed(">\n\nfork", &fork_reasoning, &fork_body);
  EXPECT_EQ(fork_reasoning, "");
  EXPECT_EQ(fork_body, "fork");

  // The original keeps scanning its own stream independently.
  splitter.feed(">\n\norig", &reasoning, &body);
  EXPECT_EQ(reasoning, "abc");
  EXPECT_EQ(body, "orig");
}

TEST(ReasoningSplitterTest, MarkerAtStartOfStreamHidesEverythingBeforeBody) {
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"</think>body"});
  EXPECT_EQ(result.reasoning, "");
  EXPECT_EQ(result.body, "body");
}

TEST(ReasoningSplitterTest, SeparatorOnlyTailStaysHidden) {
  // The stream ends right after the marker: nothing reaches the body.
  ReasoningSplitter splitter("</think>", /*thinking_enabled=*/true);
  const SplitResult result = feed_all(&splitter, {"abc</think>", "\n\n \t"});
  EXPECT_EQ(result.reasoning, "abc");
  EXPECT_EQ(result.body, "");
}

}  // namespace
}  // namespace xllm
