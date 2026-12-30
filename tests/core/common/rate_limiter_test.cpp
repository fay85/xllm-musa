#include "core/common/rate_limiter.h"

#include <gtest/gtest.h>

#include <cstdint>

#include "core/framework/config/service_config.h"

namespace xllm {
namespace {

class RequestLimiterTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_max_ = ServiceConfig::get_instance().max_concurrent_requests();
  }

  void TearDown() override {
    ServiceConfig::get_instance().max_concurrent_requests(previous_max_);
  }

 private:
  int32_t previous_max_ = 0;
};

TEST_F(RequestLimiterTest, Basic) {
  ServiceConfig::get_instance().max_concurrent_requests(1);
  RateLimiter rate_limiter;

  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  EXPECT_TRUE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 1);

  rate_limiter.decrease_one_request();
}

TEST_F(RequestLimiterTest, NoLimitWhenMaxIsZero) {
  ServiceConfig::get_instance().max_concurrent_requests(0);
  RateLimiter rate_limiter;

  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 2);

  rate_limiter.decrease_one_request();
  rate_limiter.decrease_one_request();
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
}

TEST_F(RequestLimiterTest, BatchReservesAllSlotsOrNone) {
  ServiceConfig::get_instance().max_concurrent_requests(3);
  RateLimiter rate_limiter;
  EXPECT_FALSE(rate_limiter.is_limited(/*num_requests=*/2));
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 2);
  EXPECT_TRUE(rate_limiter.is_limited(/*num_requests=*/2));
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 2);
  EXPECT_FALSE(rate_limiter.is_limited());
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 3);
  for (int32_t i = 0; i < 3; ++i) {
    rate_limiter.decrease_one_request();
  }
  EXPECT_EQ(rate_limiter.get_num_concurrent_requests(), 0);
  EXPECT_TRUE(rate_limiter.try_set_sleeping());
  EXPECT_TRUE(rate_limiter.is_limited(/*num_requests=*/2));
  EXPECT_TRUE(rate_limiter.is_sleeping());
  EXPECT_TRUE(rate_limiter.try_wakeup());
}

TEST_F(RequestLimiterTest, SleepBlocksAcquisition) {
  ServiceConfig::get_instance().max_concurrent_requests(10);
  RateLimiter rate_limiter;

  EXPECT_TRUE(rate_limiter.try_set_sleeping());
  EXPECT_TRUE(rate_limiter.is_sleeping());
  // is_limited returns true (reject) while sleeping and does NOT change the
  // sleep sentinel or increment anything.
  EXPECT_TRUE(rate_limiter.is_limited());
  EXPECT_TRUE(rate_limiter.is_sleeping());

  EXPECT_TRUE(rate_limiter.try_wakeup());
  EXPECT_FALSE(rate_limiter.is_sleeping());
  EXPECT_FALSE(rate_limiter.is_limited());
  rate_limiter.decrease_one_request();
}

TEST_F(RequestLimiterTest, AdmissionSnapshotUsesRequestLedgerAndLiveLimit) {
  ServiceConfig::get_instance().max_concurrent_requests(3);
  RateLimiter limiter;
  EXPECT_EQ(limiter.admission_snapshot().total, 3u);
  EXPECT_EQ(limiter.admission_snapshot().free, 3u);
  ASSERT_FALSE(limiter.is_limited(2));
  auto state = limiter.admission_snapshot();
  EXPECT_EQ(state.active, 2u);
  EXPECT_EQ(state.free, 1u);
  EXPECT_FALSE(state.sleeping);
  // Reducing the configured bound does not pretend existing owners vanished.
  ServiceConfig::get_instance().max_concurrent_requests(1);
  state = limiter.admission_snapshot();
  EXPECT_EQ(state.total, 1u);
  EXPECT_EQ(state.active, 2u);
  EXPECT_EQ(state.free, 0u);
  EXPECT_TRUE(limiter.is_limited());
  limiter.decrease_one_request();
  limiter.decrease_one_request();
  // A duplicate cleanup at zero must not manufacture a second slot when
  // the API and forwarded Decode share a single-request limit.
  limiter.decrease_one_request();
  EXPECT_EQ(limiter.get_num_concurrent_requests(), 0);
  EXPECT_TRUE(limiter.is_limited(2));
  ASSERT_TRUE(limiter.try_set_sleeping());
  // A late cleanup cannot revoke the sleep sentinel either.
  limiter.decrease_one_request();
  state = limiter.admission_snapshot();
  EXPECT_TRUE(state.sleeping);
  EXPECT_EQ(state.active, 0u);
  EXPECT_EQ(state.free, 0u);
  ASSERT_TRUE(limiter.try_wakeup());
  EXPECT_EQ(limiter.admission_snapshot().free, 1u);
}

TEST_F(RequestLimiterTest,
       UnlimitedConfigurationPublishesEnforcedCounterCeiling) {
  for (int32_t configured : {0, -1}) {
    ServiceConfig::get_instance().max_concurrent_requests(configured);
    RateLimiter limiter;
    ASSERT_FALSE(limiter.is_limited(INT32_MAX));
    const auto state = limiter.admission_snapshot();
    EXPECT_EQ(state.total, static_cast<uint64_t>(INT32_MAX));
    EXPECT_EQ(state.active, state.total);
    EXPECT_EQ(state.free, 0u);
    EXPECT_TRUE(limiter.is_limited());
    limiter.decrease_one_request();
    EXPECT_EQ(limiter.admission_snapshot().free, 1u);
    EXPECT_FALSE(limiter.is_limited());
  }
}

}  // namespace
}  // namespace xllm
