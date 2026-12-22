/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/observability/encoder_trace.h"

#include <algorithm>
#include <limits>

#include "core/framework/observability/encoder_trace_contract.h"

namespace xllm {
namespace {
using Item = proto::EncoderItemTrace;
using Cache = proto::EncoderCacheTrace;
using Tier = proto::EncoderTierState;
using encoder_trace_contract::kMaxItems;
using encoder_trace_contract::kMaxSummaryBytes;

void count(proto::EncoderAmount* amount, uint64_t rows, uint64_t n = 1) {
  amount->set_items(amount->items() + n);
  amount->set_mm_tokens(amount->mm_tokens() + rows * n);
}

void init_work(proto::EncoderWork* work) {
  for (auto* amount : {work->mutable_hbm(),
                       work->mutable_host(),
                       work->mutable_store(),
                       work->mutable_cold(),
                       work->mutable_bypass(),
                       work->mutable_dedup(),
                       work->mutable_computed()}) {
    count(amount, 0, 0);
  }
}

void accumulate(proto::EncoderWork* work, const Item& item) {
  const uint64_t rows = item.mm_tokens();
  switch (item.source()) {
    case Item::HBM:
      count(work->mutable_hbm(), rows);
      break;
    case Item::HOST:
      count(work->mutable_host(), rows);
      break;
    case Item::STORE:
      count(work->mutable_store(), rows);
      break;
    case Item::COLD:
      count(work->mutable_cold(), rows);
      break;
    case Item::BYPASS:
      count(work->mutable_bypass(), rows);
      break;
    default:
      return;
  }
  if (item.action() == Item::DEDUP) {
    count(work->mutable_dedup(), rows);
  } else if (item.action() == Item::COMPUTED) {
    count(work->mutable_computed(), rows);
  }
}

Tier::State merge_state(Tier::State prior, Tier::State next) {
  if (prior == Tier::STATE_UNKNOWN) {
    return next;
  }
  return next == prior ? prior : Tier::MIXED;
}

void merge_op(Cache& summary, const proto::EncoderOperation& sample) {
  for (auto& op : *summary.mutable_operations()) {
    if (op.op() != sample.op() || op.result() != sample.result()) {
      continue;
    }
    op.set_count(op.count() + 1);
    if (sample.has_elapsed_us()) {
      op.set_elapsed_us(op.elapsed_us() + sample.elapsed_us());
      op.set_timed_count(op.timed_count() + 1);
    }
    if (sample.has_io_bytes()) {
      op.set_io_bytes(op.io_bytes() + sample.io_bytes());
    }
    return;
  }
  *summary.add_operations() = sample;
}

bool valid_action(const Item& item) {
  switch (item.source()) {
    case Item::HBM:
    case Item::HOST:
    case Item::STORE:
      return item.action() == Item::REUSED;
    case Item::COLD:
      return item.action() == Item::COMPUTED || item.action() == Item::DEDUP;
    case Item::BYPASS:
      return item.action() == Item::COMPUTED;
    case Item::PROVIDED:
      return item.action() == Item::PASSTHROUGH;
    default:
      return false;
  }
}

int32_t priority(const Item& item) {
  if (!item.reason().empty()) {
    return 2;
  }
  return item.occurrence() == 1 ? 1 : 0;
}

uint64_t micros(EncoderTrace::Clock::duration elapsed) {
  return std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
}
}  // namespace

EncoderTrace::EncoderTrace(const proto::RequestObservationContext& context,
                           size_t inputs,
                           bool remote)
    : level_(context.trace_level()),
      attempt_(
          context.correlation().has_attempt_seq()
              ? std::optional<uint64_t>(context.correlation().attempt_seq())
              : std::nullopt) {
  summary_.set_placement(remote ? Cache::REMOTE : Cache::COLOCATED);
  summary_.set_input_items(inputs);
  summary_.set_coverage(Cache::NO_WORK);
  timing_.set_partial(false);
  if (remote) {
    auto* d = summary_.mutable_delivery();
    d->set_expected_items(inputs);
    d->set_ready_items(0);
    d->set_failed_items(0);
    d->set_observed_items(0);
    d->set_blocked_intervals(0);
  }
  if (level_ >= 2) {
    count(summary_.mutable_provided(), 0, 0);
    summary_.set_missing_records(0);
    init_work(summary_.mutable_first());
    init_work(summary_.mutable_events());
  }
}

void EncoderTrace::incomplete(const char* reason) {
  timing_.set_partial(true);
  summary_.set_coverage(Cache::PARTIAL);
  if (!summary_.has_partial_reason()) {
    summary_.set_partial_reason(reason);
  }
  summary_.set_missing_records(summary_.missing_records() + 1);
}
void EncoderTrace::missing() {
  std::lock_guard<std::mutex> lock(mutex_);
  incomplete("missing_report");
}

void EncoderTrace::retain(Item item) {
  if (level_ < 3) {
    return;
  }
  if (summary_.items_size() == kMaxItems) {
    auto* items = summary_.mutable_items();
    auto least = std::min_element(
        items->begin(), items->end(), [](const Item& a, const Item& b) {
          return priority(a) < priority(b);
        });
    summary_.set_dropped_items(summary_.dropped_items() + 1);
    if (priority(*least) >= priority(item)) {
      return;
    }
    items->erase(least);
  }
  *summary_.add_items() = std::move(item);
}

void EncoderTrace::add(Item item) {
  if (!item.has_item_index() ||
      (summary_.placement() == Cache::COLOCATED &&
       item.item_index() >= summary_.input_items()) ||
      !valid_action(item) || !item.has_mm_tokens() ||
      item.mm_tokens() > std::numeric_limits<int32_t>::max() ||
      !encoder_trace_contract::valid_item(item)) {
    incomplete("inconsistent");
    return;
  }
  auto& pos = positions_[item.item_index()];
  const bool provided = item.source() == Item::PROVIDED;
  if (pos.visits != 0 &&
      (pos.rows != item.mm_tokens() || pos.provided != provided)) {
    incomplete("inconsistent");
    return;
  }
  pos.rows = item.mm_tokens();
  pos.provided = provided;
  item.set_occurrence(++pos.visits);
  pos.computed += item.action() == Item::COMPUTED;
  if (provided) {
    if (pos.visits == 1) {
      count(summary_.mutable_provided(), pos.rows);
    }
    retain(std::move(item));
    return;
  }
  if (summary_.coverage() == Cache::NO_WORK) {
    summary_.set_coverage(Cache::COMPLETE);
  }
  if (pos.visits == 1) {
    accumulate(summary_.mutable_first(), item);
  }
  accumulate(summary_.mutable_events(), item);
  auto* tiers = summary_.mutable_tiers();
  tiers->set_hbm(merge_state(tiers->hbm(), item.tiers().hbm()));
  tiers->set_host(merge_state(tiers->host(), item.tiers().host()));
  tiers->set_store(merge_state(tiers->store(), item.tiers().store()));
  tiers->set_store_io(merge_state(tiers->store_io(), item.tiers().store_io()));
  for (const auto& op : item.operations()) {
    merge_op(summary_, op);
  }
  retain(std::move(item));
}

void EncoderTrace::local(const proto::EncoderWorkerTrace& result,
                         uint32_t sequence) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (result.partial()) {
    incomplete("budget");
  }
  if (!result.has_executor_us()) {
    incomplete("missing_report");
  } else {
    timing_.set_executor_max_ms(
        std::max(timing_.executor_max_ms(), result.executor_us() / 1000.0));
  }
  if (level_ >= 2) {
    for (auto item : result.decisions()) {
      item.set_sequence_index(sequence);
      add(std::move(item));
    }
  }
}

void EncoderTrace::receive_started() {
  std::lock_guard<std::mutex> lock(mutex_);
  start_ = Clock::now();
}

void EncoderTrace::blocked(std::optional<uint32_t> index) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!blocked_since_) {
    blocked_since_ = Clock::now();
    waiting_ = index;
    auto* d = summary_.mutable_delivery();
    d->set_blocked_intervals(d->blocked_intervals() + 1);
  }
}

void EncoderTrace::delivery(uint32_t index,
                            int64_t rows,
                            bool ok,
                            const proto::EncoderDeliveryTrace* report) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto now = Clock::now();
  auto* d = summary_.mutable_delivery();
  if (!ok) {
    d->set_failed_items(d->failed_items() + 1);
    incomplete("delivery");
    return;
  }
  d->set_ready_items(d->ready_items() + 1);
  const bool all = d->ready_items() == d->expected_items();
  if (blocked_since_ && (all || waiting_ == index)) {
    blocked_us_ += micros(now - *blocked_since_);
    blocked_since_.reset();
  }
  if (all) {
    timing_.set_embedding_receive_ms(micros(now - start_) / 1000.0);
    timing_.set_embedding_blocked_ms(blocked_us_ / 1000.0);
  }
  if (!report || !report->has_executor_us() || !report->has_write_us() ||
      report->partial()) {
    incomplete("missing_report");
    return;
  }
  if (report->has_attempt_seq() != attempt_.has_value() ||
      (attempt_ && report->attempt_seq() != *attempt_)) {
    incomplete("identity");
    return;
  }
  timing_.set_executor_max_ms(
      std::max(timing_.executor_max_ms(), report->executor_us() / 1000.0));
  timing_.set_delivery_write_max_ms(
      std::max(timing_.delivery_write_max_ms(), report->write_us() / 1000.0));
  if (level_ < 2) {
    return;
  }
  if (!report->has_decision() || !report->decision().has_item_index() ||
      report->decision().item_index() != index || rows < 0 ||
      report->decision().mm_tokens() != static_cast<uint64_t>(rows)) {
    incomplete("unmapped");
    return;
  }
  Item item = report->decision();
  item.set_receive_ready_us(micros(now - start_));
  trace_encoder_op(&item, "receive", "ok", item.receive_ready_us());
  item.set_delivery_write_us(report->write_us());
  if (report->has_payload_bytes()) {
    item.set_delivery_bytes(report->payload_bytes());
    d->set_delivered_bytes(d->delivered_bytes() + report->payload_bytes());
  }
  const auto missing = summary_.missing_records();
  add(std::move(item));
  if (missing == summary_.missing_records()) {
    d->set_observed_items(d->observed_items() + 1);
  }
}

void EncoderTrace::snapshot(proto::EngineTraceVisit& visit) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* timing = visit.mutable_timing()->mutable_encoder();
  *timing = timing_;
  const auto& d = summary_.delivery();
  const bool unfinished = d.ready_items() != d.expected_items();
  if (unfinished) {
    timing->set_partial(true);
  }
  if (level_ < 2) {
    return;
  }
  auto* out = visit.mutable_encoder_cache();
  *out = summary_;
  if (unfinished) {
    out->set_coverage(Cache::PARTIAL);
    if (!out->has_partial_reason()) {
      out->set_partial_reason("unfinished");
    }
  }
  if (out->coverage() == Cache::PARTIAL) {
    out->clear_first();
  } else {
    out->set_unvisited_items(out->input_items() - positions_.size());
    auto* saved = out->mutable_avoided();
    auto* extra = out->mutable_extra_compute();
    count(saved, 0, 0);
    count(extra, 0, 0);
    for (const auto& [index, pos] : positions_) {
      if (pos.provided) {
        continue;
      }
      if (!pos.computed) {
        count(saved, pos.rows);
      } else if (pos.computed > 1) {
        count(extra, pos.rows, pos.computed - 1);
      }
    }
    auto* delta = out->mutable_net_reduction();
    delta->set_items(static_cast<int64_t>(saved->items()) -
                     static_cast<int64_t>(extra->items()));
    delta->set_mm_tokens(static_cast<int64_t>(saved->mm_tokens()) -
                         static_cast<int64_t>(extra->mm_tokens()));
  }
  if (level_ >= 3) {
    out->set_dropped_items(out->dropped_items());
    while (out->items_size() > 0 && out->ByteSizeLong() > kMaxSummaryBytes) {
      out->mutable_items()->RemoveLast();
      out->set_dropped_items(out->dropped_items() + 1);
    }
  }
}
}  // namespace xllm
