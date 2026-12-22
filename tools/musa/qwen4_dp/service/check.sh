#!/usr/bin/env bash
# Run from the scratch directory holding src/, build/, and out/.
set -euo pipefail
: "$QWEN4_CHAT_TEMPLATE"
export QWEN4_CHAT_TEMPLATE
echo "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f  $QWEN4_CHAT_TEMPLATE" | sha256sum -c -
if [[ "$1" == focused ]]; then
  group=BatchCreditTest.ReclaimableWireCreditHonorsRankReserveAndSafety
  group+=:BatchCreditTest.RejectsMalformedCountersAndNeverInfersCache
  group+=:BatchCreditTest.EngineStateCapacityConversionIsProviderExact
  group+=:ProviderContractTest.AuthoritativeCapacityIsRollingUpgradeCompatibleAndBounded
  group+=:EngineRegistryTest.KVCapacityAggregatesOnlyFreshDpState
  group+=:PublicHttpErrorTest.InvalidUtf8StillReturnsJson
  group+=:ChatJsonParserTest.ToolArgumentsAcceptObjectAndStringHistory
  group+=:JinjaChatTemplate.StableSortByToolPosition
  group+=:Qwen4ToolDetector.*
  exec ./out/tests/check_service --gtest_filter="$group"
elif [[ "$1" == all ]]; then
  exec ./out/tests/check_service
else
  echo "Choose focused or all." >&2
  exit 2
fi
