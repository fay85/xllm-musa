/* Copyright 2026 The xLLM Authors.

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
#include "core/framework/multimodal/dvpp/video_decoder.h"

#include <acl/acl.h>
#include <acl/error_codes/rt_error_codes.h>
#include <acl/ops/acl_dvpp.h>
#include <glog/logging.h>
#include <pthread.h>
#include <torch/types.h>

#include <cstring>
#include <opencv2/opencv.hpp>
#include <stdexcept>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/cpu.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include "core/framework/config/distributed_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/platform/device_name_utils.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {
// Prepared host-side access units; no device work is performed by prepare.
struct DvppVideoInput {
  std::vector<std::string> packets;
  std::vector<size_t> gop_starts;
  VideoMetadata metadata;
  int32_t width = 0;
  int32_t height = 0;
  int32_t stream_format = 0;
  bool match_opencv_rgb = true;
  int32_t color_space = 0;
  int32_t color_range = 0;
  int32_t chroma_location = 0;
  size_t packet_bytes = 0;
  std::vector<int32_t> display_indices;
};

constexpr size_t kDepth = 16;
constexpr size_t kReferenceFrames = 16;
constexpr size_t kMaxChannelsPerDie = 4;
constexpr size_t kMiB = 1024 * 1024;
// Account for context and runtime allocations outside the frame buffers.
constexpr size_t kChannelBudget =
    MultimodalConfig::kMediaBudgetBytes - 48 * kMiB;

size_t channel_bytes(const DvppVideoInput& input) {
  const size_t stride = (input.width + 15) / 16 * 16;
  const size_t height = (input.height + 1) / 2 * 2;
  const size_t frame = stride * height * 3 / 2;
  // Include the retained input slots, NV12 outputs, reference surfaces and
  // a per-channel allowance for VDEC metadata and allocation alignment.
  return kDepth * (input.packet_bytes + frame) + kReferenceFrames * frame +
         16 * kMiB;
}

void check(aclError code) {
  if (code != ACL_SUCCESS) {
    throw std::runtime_error("VDEC ACL failure " + std::to_string(code));
  }
}

void require(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

class VideoSession final {
 public:
  VideoSession(uint32_t channel_id, int32_t depth, const DvppVideoInput& input)
      : slots_(depth),
        width_(input.width),
        height_(input.height),
        stride_((input.width + 15) / 16 * 16),
        height_stride_((input.height + 1) / 2 * 2),
        packet_bytes_(input.packet_bytes),
        stream_format_(input.stream_format),
        match_opencv_rgb_(input.match_opencv_rgb),
        color_space_(input.color_space),
        color_range_(input.color_range),
        chroma_location_(input.chroma_location) {
    ScopeGuard rollback([&] { release(); });
    check(aclrtGetCurrentContext(&context_));
    completed_.reserve(slots_.size());
    report_ = std::thread([this] { process_reports(); });
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ready_.wait(lock,
                  [this] { return tid_ != 0 || report_error_ != ACL_SUCCESS; });
      check(report_error_);
    }
    channel_ = aclvdecCreateChannelDesc();
    require(channel_, "allocate VDEC channel descriptor");
    check(aclvdecSetChannelDescChannelId(channel_, channel_id));
    check(aclvdecSetChannelDescThreadId(channel_, tid_));
    check(aclvdecSetChannelDescCallback(channel_, callback));
    check(aclvdecSetChannelDescEnType(
        channel_, static_cast<acldvppStreamFormat>(stream_format_)));
    check(aclvdecSetChannelDescOutPicWidth(channel_, width_));
    check(aclvdecSetChannelDescOutPicHeight(channel_, height_));
    check(aclvdecSetChannelDescOutMode(channel_, 0));
    check(aclvdecSetChannelDescBitDepth(channel_, 0));
    check(aclvdecSetChannelDescRefFrameNum(channel_, kReferenceFrames));
    check(aclvdecSetChannelDescOutPicFormat(channel_, output_format()));
    config_ = aclvdecCreateFrameConfig();
    require(config_, "allocate VDEC frame config");
    // Preserve main's CPU color conversion after hardware entropy decoding.
    host_ = torch::empty({height_stride_ * 3 / 2, stride_}, torch::kUInt8);
    planar_ = av_frame_alloc();
    rgba_ = av_frame_alloc();
    require(planar_ && rgba_, "allocate color frames");
    planar_->format = AV_PIX_FMT_YUV420P;
    bool use_rgba = false;
#if defined(__aarch64__) && LIBSWSCALE_VERSION_MAJOR == 7
    use_rgba = match_opencv_rgb_ && (av_get_cpu_flags() & AV_CPU_FLAG_NEON) &&
               color_range_ != AVCOL_RANGE_JPEG && width_ % 16 == 0;
#endif
    rgba_->format = use_rgba            ? AV_PIX_FMT_RGBA
                    : match_opencv_rgb_ ? AV_PIX_FMT_BGR24
                                        : AV_PIX_FMT_RGB24;
    for (AVFrame* frame : {planar_, rgba_}) {
      frame->width = width_;
      frame->height = height_;
      require(av_frame_get_buffer(frame, 0) >= 0, "allocate color frame");
    }
    color_ = sws_alloc_context();
    require(color_, "allocate color context");
    if (match_opencv_rgb_) {
      int32_t chroma_x = 0;
      int32_t chroma_y = 0;
      const auto chroma = chroma_location_ == AVCHROMA_LOC_UNSPECIFIED
                              ? AVCHROMA_LOC_CENTER
                              : static_cast<AVChromaLocation>(chroma_location_);
      if (av_chroma_location_enum_to_pos(&chroma_x, &chroma_y, chroma) == 0) {
        av_opt_set_int(color_, "src_h_chr_pos", chroma_x, 0);
        av_opt_set_int(color_, "src_v_chr_pos", chroma_y, 0);
      }
    }
    av_opt_set_int(color_, "srcw", width_, 0);
    av_opt_set_int(color_, "srch", height_, 0);
    av_opt_set_int(color_, "dstw", width_, 0);
    av_opt_set_int(color_, "dsth", height_, 0);
    av_opt_set_pixel_fmt(
        color_, "src_format", static_cast<AVPixelFormat>(planar_->format), 0);
    av_opt_set_pixel_fmt(
        color_, "dst_format", static_cast<AVPixelFormat>(rgba_->format), 0);
    av_opt_set_int(
        color_, "src_range", color_range_ == AVCOL_RANGE_JPEG ? 1 : 0, 0);
    av_opt_set_int(
        color_, "sws_flags", match_opencv_rgb_ ? SWS_BICUBIC : SWS_BILINEAR, 0);
    require(sws_init_context(color_, nullptr, nullptr) >= 0,
            "initialize color context");
    if (match_opencv_rgb_) {
      require(sws_setColorspaceDetails(
                  color_,
                  sws_getCoefficients(color_space_ == AVCOL_SPC_UNSPECIFIED
                                          ? SWS_CS_DEFAULT
                                          : color_space_),
                  color_range_ == AVCOL_RANGE_JPEG ? 1 : 0,
                  sws_getCoefficients(SWS_CS_DEFAULT),
                  1,
                  0,
                  1 << 16,
                  1 << 16) >= 0,
              "set color coefficients");
    }
    for (auto& slot : slots_) {
      slot.owner = this;
      if (acldvppMalloc(&slot.input, packet_bytes_) != ACL_SUCCESS ||
          acldvppMalloc(&slot.output, stride_ * height_stride_ * 3 / 2) !=
              ACL_SUCCESS) {
        throw std::runtime_error("DVPP channel buffer allocation failed");
      }
      slot.encoded = acldvppCreateStreamDesc();
      require(slot.encoded, "allocate VDEC input descriptor");
      check(acldvppSetStreamDescData(slot.encoded, slot.input));
      slot.picture = picture(slot.output,
                             stride_ * height_stride_ * 3 / 2,
                             output_format(),
                             stride_);
    }
    eos_ = acldvppCreateStreamDesc();
    require(eos_, "allocate VDEC EOS descriptor");
    check(acldvppSetStreamDescEos(eos_, 1));
    // Publish the channel only after all fallible buffer setup is complete.
    {
      std::lock_guard<std::mutex> lock(mutex_);
      check(aclvdecCreateChannel(channel_));
      channel_created_ = true;
    }
    ready_.notify_one();
    rollback.dismiss();
  }
  ~VideoSession() { release(); }

  // A failed destroy does not prove that the device has stopped using the
  // slots. Keep the session and its reservation until we can retire it.
  bool close_channel() {
    if (!channel_created_) {
      return true;
    }
    aclError status = aclvdecDestroyChannel(channel_);
    if (status != ACL_SUCCESS) {
      status = aclvdecDestroyChannel(channel_);
    }
    if (status != ACL_SUCCESS) {
      LOG(ERROR) << "VDEC channel shutdown failed: " << status;
      retired_ = true;
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    channel_created_ = false;
    return true;
  }

 private:
  void process_reports() {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      report_error_ = aclrtSetCurrentContext(context_);
      tid_ = pthread_self();
      ready_.notify_one();
      if (report_error_ != ACL_SUCCESS) {
        return;
      }
      ready_.wait(lock, [this] { return channel_created_ || !running_; });
    }
    while (running_) {
      const aclError code = aclrtProcessReport(20);
      if (code == ACL_SUCCESS || code == ACL_ERROR_RT_REPORT_TIMEOUT ||
          code == ACL_ERROR_WAIT_CALLBACK_TIMEOUT) {
        continue;
      }
      // Keep servicing callbacks while the worker tears down the channel.
      {
        std::lock_guard<std::mutex> lock(mutex_);
        report_error_ = code;
      }
      ready_.notify_one();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  void release() {
    // Destroy with the report thread live, then join the sole callback
    // executor before releasing any descriptor or slot it can reference.
    const bool closed = close_channel();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      running_ = false;
    }
    ready_.notify_one();
    if (report_.joinable()) {
      report_.join();
    }
    sws_freeContext(color_);
    av_frame_free(&planar_);
    av_frame_free(&rgba_);
    if (!closed) {
      // Only possible at pool shutdown. The worker destroys its private
      // context next. Do not free buffers the device could still be using.
      return;
    }
    if (eos_) {
      acldvppDestroyStreamDesc(eos_);
    }
    if (channel_) {
      aclvdecDestroyChannelDesc(channel_);
    }
    if (config_) {
      aclvdecDestroyFrameConfig(config_);
    }
    for (auto& slot : slots_) {
      if (slot.encoded) {
        acldvppDestroyStreamDesc(slot.encoded);
      }
      if (slot.picture) {
        acldvppDestroyPicDesc(slot.picture);
      }
      if (slot.input) {
        acldvppFree(slot.input);
      }
      if (slot.output) {
        acldvppFree(slot.output);
      }
    }
  }

 public:
  // Each packet is one access unit. Non-selected frames use VDEC skip.
  void decode(std::span<const std::string> packets,
              std::span<const int32_t> output_slots,
              torch::Tensor& destination) {
    require(
        packets.size() == output_slots.size() && destination.is_contiguous(),
        "invalid task");
    int32_t pending = 0;
    for (size_t index = 0; index < packets.size(); ++index) {
      if (pending == static_cast<int32_t>(slots_.size())) {
        receive(destination);
        --pending;
      }
      // Callback completion order may differ for skipped and sampled frames.
      // Reuse only a slot whose completion has been consumed.
      auto free_slot =
          std::find_if(slots_.begin(), slots_.end(), [](const Slot& candidate) {
            return !candidate.busy;
          });
      require(free_slot != slots_.end(), "no completed decode buffer");
      check(report_error_);
      Slot& slot = *free_slot;
      slot.busy = true;
      slot.destination = output_slots[index];
      require(packets[index].size() <= packet_bytes_,
              "packet exceeds reusable buffer");
      check(aclrtMemcpy(slot.input,
                        packet_bytes_,
                        packets[index].data(),
                        packets[index].size(),
                        ACL_MEMCPY_HOST_TO_DEVICE));
      check(acldvppSetStreamDescSize(slot.encoded, packets[index].size()));
      check(acldvppSetPicDescRetCode(slot.picture, 0));
      if (slot.destination < 0) {
        check(aclvdecSendSkippedFrame(channel_, slot.encoded, config_, &slot));
      } else {
        check(aclvdecSendFrame(
            channel_, slot.encoded, slot.picture, config_, &slot));
      }
      ++pending;
    }
    check(report_error_);
    check(aclvdecSendFrame(channel_, eos_, nullptr, config_, this));
    while (pending--) {
      receive(destination);
    }
    check(report_error_);
  }

  bool retired() const { return retired_; }
  bool matches(const DvppVideoInput& input) const {
    return report_error_ == ACL_SUCCESS && width_ == input.width &&
           height_ == input.height && packet_bytes_ >= input.packet_bytes &&
           stream_format_ == input.stream_format &&
           match_opencv_rgb_ == input.match_opencv_rgb &&
           color_space_ == input.color_space &&
           color_range_ == input.color_range &&
           chroma_location_ == input.chroma_location;
  }

 private:
  acldvppPixelFormat output_format() const {
    return PIXEL_FORMAT_YUV_SEMIPLANAR_420;
  }
  struct Slot {
    VideoSession* owner = nullptr;
    void* input = nullptr;
    void* output = nullptr;
    acldvppStreamDesc* encoded = nullptr;
    acldvppPicDesc* picture = nullptr;
    int32_t destination = -1;
    bool busy = false;
  };
  acldvppPicDesc* picture(void* data,
                          uint32_t size,
                          acldvppPixelFormat format,
                          uint32_t stride) {
    auto* pic = acldvppCreatePicDesc();
    require(pic, "allocate VDEC picture descriptor");
    ScopeGuard rollback([&] { acldvppDestroyPicDesc(pic); });
    check(acldvppSetPicDescData(pic, data));
    check(acldvppSetPicDescSize(pic, size));
    check(acldvppSetPicDescFormat(pic, format));
    check(acldvppSetPicDescWidth(pic, width_));
    check(acldvppSetPicDescHeight(pic, height_));
    check(acldvppSetPicDescWidthStride(pic, stride));
    check(acldvppSetPicDescHeightStride(pic, height_stride_));
    rollback.dismiss();
    return pic;
  }
  static void callback(acldvppStreamDesc* input,
                       acldvppPicDesc* output,
                       void* user) {
    if (acldvppGetStreamDescEos(input)) {
      return;
    }
    auto* slot = static_cast<Slot*>(user);
    auto* owner = slot->owner;
    {
      std::lock_guard<std::mutex> lock(owner->mutex_);
      const uint32_t result = output ? acldvppGetPicDescRetCode(output) : 0;
      if (result != 0) {
        owner->report_error_ = static_cast<aclError>(result);
      } else if ((slot->destination >= 0 && output != slot->picture) ||
                 owner->completed_.size() >= owner->slots_.size()) {
        owner->report_error_ = ACL_ERROR_INVALID_PARAM;
      } else {
        owner->completed_.push_back(slot);
      }
    }
    owner->ready_.notify_one();
  }
  void receive(torch::Tensor& destination) {
    Slot* slot;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      require(ready_.wait_for(lock,
                              std::chrono::seconds(30),
                              [this] {
                                return !completed_.empty() ||
                                       report_error_ != ACL_SUCCESS;
                              }),
              "VDEC frame timeout");
      check(report_error_);
      slot = completed_.front();
      completed_.erase(completed_.begin());
    }
    if (slot->destination >= 0) {
      auto* pic = slot->picture;
      require(
          acldvppGetPicDescWidth(pic) == static_cast<uint32_t>(width_) &&
              acldvppGetPicDescHeight(pic) == static_cast<uint32_t>(height_) &&
              acldvppGetPicDescWidthStride(pic) ==
                  static_cast<uint32_t>(stride_) &&
              acldvppGetPicDescHeightStride(pic) ==
                  static_cast<uint32_t>(height_stride_) &&
              acldvppGetPicDescFormat(pic) == output_format() &&
              acldvppGetPicDescSize(pic) ==
                  static_cast<uint32_t>(stride_ * height_stride_ * 3 / 2),
          "unexpected VDEC output layout");
      check(aclrtMemcpy(host_.data_ptr(),
                        stride_ * height_stride_ * 3 / 2,
                        slot->output,
                        stride_ * height_stride_ * 3 / 2,
                        ACL_MEMCPY_DEVICE_TO_HOST));
      const uint8_t* source = host_.data_ptr<uint8_t>();
      for (int32_t row = 0; row < height_; ++row) {
        std::memcpy(planar_->data[0] + row * planar_->linesize[0],
                    source + row * stride_,
                    width_);
      }
      const cv::Mat interleaved(
          height_ / 2,
          width_ / 2,
          CV_8UC2,
          const_cast<uint8_t*>(source) + stride_ * height_stride_,
          stride_);
      std::vector<cv::Mat> uv{cv::Mat(height_ / 2,
                                      width_ / 2,
                                      CV_8UC1,
                                      planar_->data[1],
                                      planar_->linesize[1]),
                              cv::Mat(height_ / 2,
                                      width_ / 2,
                                      CV_8UC1,
                                      planar_->data[2],
                                      planar_->linesize[2])};
      cv::split(interleaved, uv);
      require(sws_scale(color_,
                        planar_->data,
                        planar_->linesize,
                        0,
                        height_,
                        rgba_->data,
                        rgba_->linesize) == height_,
              "color conversion failed");
      uint8_t* target =
          destination.data_ptr<uint8_t>() +
          static_cast<int64_t>(slot->destination) * width_ * height_ * 3;
      cv::Mat input(height_,
                    width_,
                    rgba_->format == AV_PIX_FMT_RGBA ? CV_8UC4 : CV_8UC3,
                    rgba_->data[0],
                    rgba_->linesize[0]);
      std::vector<cv::Mat> channels;
      channels.reserve(3);
      for (int32_t i = 0; i < 3; ++i) {
        channels.emplace_back(
            height_, width_, CV_8UC1, target + i * width_ * height_);
      }
      const bool bgr = rgba_->format == AV_PIX_FMT_BGR24;
      const int32_t mapping[] = {bgr ? 2 : 0, 0, 1, 1, bgr ? 0 : 2, 2};
      cv::mixChannels(&input, 1, channels.data(), 3, mapping, 3);
    }
    slot->busy = false;
  }
  std::vector<Slot> slots_;
  int32_t width_;
  int32_t height_;
  int32_t stride_;
  int32_t height_stride_;
  size_t packet_bytes_;
  int32_t stream_format_;
  bool match_opencv_rgb_;
  int32_t color_space_;
  int32_t color_range_;
  int32_t chroma_location_;
  bool retired_ = false;
  bool channel_created_ = false;
  aclrtContext context_ = nullptr;
  SwsContext* color_ = nullptr;
  AVFrame* planar_ = nullptr;
  AVFrame* rgba_ = nullptr;
  aclvdecChannelDesc* channel_ = nullptr;
  acldvppStreamDesc* eos_ = nullptr;
  aclvdecFrameConfig* config_ = nullptr;

  torch::Tensor host_;
  std::thread report_;
  std::atomic<bool> running_{true};
  std::mutex mutex_;
  std::condition_variable ready_;
  uint64_t tid_ = 0;
  std::atomic<aclError> report_error_{ACL_SUCCESS};
  std::vector<Slot*> completed_;
};

class VideoWorkerPool final {
 public:
  explicit VideoWorkerPool(const std::vector<int32_t>& device_ids)
      : tasks_(device_ids.size()), budgets_(device_ids.size()) {
    const size_t devices = device_ids.size();
    for (auto& queue : tasks_) {
      queue.reserve(kMaxVideos * kMaxChannelsPerDie);
    }
    threads_.reserve(devices * kMaxChannelsPerDie);
    for (size_t rank = 0; rank < devices * kMaxChannelsPerDie; ++rank) {
      const size_t index = rank % devices;
      const int32_t device = device_ids[index];
      const size_t lane = rank / devices;
      threads_.emplace_back([this, index, device, lane](std::stop_token stop) {
        aclrtContext context = nullptr;
        ScopeGuard context_guard([&] {
          if (context) {
            aclrtDestroyContext(context);
          }
        });
        std::unique_ptr<VideoSession> session;
        size_t held = 0;
        auto& queue = tasks_[index];
        auto& budget = budgets_[index];
        while (true) {
          std::unique_lock<std::mutex> lock(mutex_);
          if (!ready_.wait(lock, stop, [&] {
                if (queue.empty()) {
                  return false;
                }
                const size_t needed = queue.front().job->bytes;
                return !budget.fits(needed) ||
                       (session ? !session->retired()
                                : budget.reserved + needed <= kChannelBudget);
              })) {
            break;
          }
          const auto task = queue.front();
          Job* job = task.job;
          // Never wait for memory pinned by a quarantined channel. Other
          // lanes can still run jobs that fit the remaining device budget.
          if (!budget.fits(job->bytes)) {
            queue.erase(queue.begin());
            job->finish(true);
            continue;
          }
          const auto& input = *job->input;
          if (session && !session->matches(input)) {
            // Keep the old reservation until all its device buffers are freed.
            lock.unlock();
            const bool closed = session->close_channel();
            if (closed) {
              session.reset();
            }
            lock.lock();
            if (!closed) {
              budget.retire(held);
              ready_.notify_all();
              continue;
            }
            budget.reserved -= held;
            held = 0;
            ready_.notify_all();
            continue;
          }
          queue.erase(queue.begin());
          if (!session) {
            held = job->bytes;
            budget.reserved += held;
          }
          lock.unlock();
          bool failed = false;
          try {
            if (!context &&
                aclrtCreateContext(&context, device) != ACL_SUCCESS) {
              throw std::runtime_error("DVPP context creation failed");
            }
            if (!session) {
              session =
                  std::make_unique<VideoSession>(40 + lane, kDepth, input);
              LOG(INFO) << "DVPP channel ready device=" << device
                        << " lane=" << lane << " estimated_bytes=" << held;
            }
            session->decode(std::span(input.packets)
                                .subspan(task.begin, task.end - task.begin),
                            std::span(job->mapping)
                                .subspan(task.begin, task.end - task.begin),
                            job->output);
          } catch (const std::exception& error) {
            LOG(ERROR) << "DVPP video failed on device " << device << ": "
                       << error.what();
            if (session && session->close_channel()) {
              session.reset();
            }
            failed = true;
          }
          lock.lock();
          if (failed) {
            if (session) {
              budget.retire(held);
            } else {
              budget.reserved -= held;
              held = 0;
            }
            ready_.notify_all();
          }
          job->finish(failed);
        }
      });
    }
  }
  ~VideoWorkerPool() {
    for (auto& thread : threads_) {
      thread.request_stop();
    }
    ready_.notify_all();
    for (auto& thread : threads_) {
      thread.join();
    }
  }
  bool decode(const DvppVideoInput& input,
              const std::vector<int64_t>& selected,
              torch::Tensor& output) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      admission_.wait(lock, [this] { return active_videos_ < kMaxVideos; });
      ++active_videos_;
    }
    ScopeGuard admission_guard([this] {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --active_videos_;
      }
      admission_.notify_one();
    });
    Job job;
    job.input = &input;
    job.bytes = channel_bytes(input);
    job.output = output;
    job.mapping.assign(input.packets.size(), -1);
    for (size_t slot = 0; slot < selected.size(); ++slot) {
      const auto iter = std::find(input.display_indices.begin(),
                                  input.display_indices.end(),
                                  selected[slot]);
      if (iter == input.display_indices.end()) {
        return false;
      }
      job.mapping[std::distance(input.display_indices.begin(), iter)] =
          static_cast<int32_t>(slot);
    }
    // Spread independent GOP ranges across dies, then use the other
    // channels on each die for the same video.
    const size_t lanes =
        std::min(kMaxChannelsPerDie, kChannelBudget / job.bytes);
    const size_t shards =
        std::min(tasks_.size() * lanes, input.gop_starts.size());
    if (shards == 0) {
      return false;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    for (size_t shard = 0; shard < shards; ++shard) {
      const size_t lo =
          input.gop_starts[input.gop_starts.size() * shard / shards];
      size_t hi =
          shard + 1 == shards
              ? input.packets.size()
              : input
                    .gop_starts[input.gop_starts.size() * (shard + 1) / shards];
      // Packets are in decode order, so trailing packets cannot be
      // dependencies of a selected frame, even with reordered B pictures.
      while (hi > lo && job.mapping[hi - 1] < 0) {
        --hi;
      }
      if (hi == lo) {
        continue;
      }
      ++job.pending;
      // A short or open-GOP video may have only one independent shard.
      // Rotate placement so concurrent clips can use every device.
      tasks_[next_device_].emplace_back(Task{&job, lo, hi});
      next_device_ = (next_device_ + 1) % tasks_.size();
    }
    ready_.notify_all();
    job.done.wait(lock, [&job] { return job.pending == 0; });
    return !job.failed;
  }

 private:
  static constexpr size_t kMaxVideos = 16;
  struct Job {
    const DvppVideoInput* input = nullptr;
    torch::Tensor output;
    std::vector<int32_t> mapping;
    size_t bytes = 0;
    bool failed = false;
    size_t pending = 0;
    std::condition_variable done;

    // Under the pool mutex, once per dequeued task.
    void finish(bool error) {
      failed |= error;
      if (--pending == 0) {
        done.notify_one();
      }
    }
  };
  struct Task {
    Job* job = nullptr;
    size_t begin = 0;
    size_t end = 0;
  };
  std::mutex mutex_;
  std::condition_variable_any ready_;
  std::condition_variable admission_;
  std::vector<std::vector<Task>> tasks_;
  struct DeviceBudget {
    size_t reserved = 0;
    size_t unavailable = 0;
    size_t retired = 0;

    bool fits(size_t bytes) const {
      return retired < kMaxChannelsPerDie &&
             unavailable + bytes <= kChannelBudget;
    }
    void retire(size_t bytes) {
      ++retired;
      unavailable += bytes;
    }
  };
  std::vector<DeviceBudget> budgets_;
  size_t active_videos_ = 0;
  size_t next_device_ = 0;
  // Destroy threads before the queues and synchronization objects on unwind.
  std::vector<std::jthread> threads_;
};

// Start each candidate shard with an empty parser: IDR alone does not prove
// that this slice's PPS and its SPS (and HEVC VPS) are available locally.
bool independent_picture(const AVPacket& packet, const DvppVideoInput& input) {
  const AVCodecID id = input.stream_format == H265_MAIN_LEVEL
                           ? AV_CODEC_ID_HEVC
                           : AV_CODEC_ID_H264;
  AVCodecParserContext* parser = av_parser_init(id);
  if (!parser) {
    return false;
  }
  AVCodecContext* context = avcodec_alloc_context3(nullptr);
  ScopeGuard cleanup([&] {
    av_parser_close(parser);
    avcodec_free_context(&context);
  });
  if (!context) {
    return false;
  }
  context->codec_id = id;
  parser->flags |= PARSER_FLAG_COMPLETE_FRAMES;
  uint8_t* data = nullptr;
  int32_t size = 0;
  const int32_t consumed = av_parser_parse2(parser,
                                            context,
                                            &data,
                                            &size,
                                            packet.data,
                                            packet.size,
                                            packet.pts,
                                            packet.dts,
                                            packet.pos);
  return consumed == packet.size && size > 0 && parser->key_frame == 1 &&
         parser->width == input.width && parser->height == input.height &&
         (parser->format == AV_PIX_FMT_YUV420P ||
          parser->format == AV_PIX_FMT_YUVJ420P);
}

// Admit a single stable configuration. Comparing entire NALs also catches
// in-band VUI/bit-depth changes without relying on container side data.
class ParameterSets final {
 public:
  const char* append(const AVPacket& packet, DvppVideoInput& input) {
    const bool hevc = input.stream_format == H265_MAIN_LEVEL;
    const std::string_view bytes(reinterpret_cast<const char*>(packet.data),
                                 packet.size);
    bool picture = false;
    bool idr = false;
    bool vps = !hevc;
    bool sps = false;
    bool pps = false;
    constexpr std::string_view kStartCode("\0\0\1", 3);
    size_t start = bytes.find(kStartCode);
    while (start != std::string_view::npos) {
      const size_t begin = start + kStartCode.size();
      start = bytes.find(kStartCode, begin);
      std::string_view nal = bytes.substr(begin, start - begin);
      while (!nal.empty() && nal.back() == '\0') {
        nal.remove_suffix(1);
      }
      if (nal.size() < (hevc ? 3u : 2u)) {
        return "invalid_access_unit";
      }
      const uint8_t header = static_cast<uint8_t>(nal.front());
      const uint8_t type = hevc ? (header >> 1) & 63 : header & 31;
      if (hevc && type == 32) {
        if (!matches(vps_, nal)) {
          return "in_band_vps_change";
        }
        vps |= !picture;
      } else if (type == (hevc ? 33 : 7)) {
        if (!matches(sps_, nal)) {
          return "in_band_sps_change";
        }
        sps |= !picture;
      } else if (type == (hevc ? 34 : 8)) {
        if (!matches(pps_, nal)) {
          return "in_band_pps_change";
        }
        pps |= !picture;
      } else if (!picture && (hevc ? type <= 31 : type == 1 || type == 5)) {
        picture = true;
        idr = hevc ? type == 19 || type == 20 : type == 5;
      }
    }
    if (!picture) {
      return "invalid_access_unit";
    }
    // Missing repetitions are valid for continuous decoding. Keep such IDRs
    // in the preceding shard, never relying on another channel's state.
    if (idr && vps && sps && pps) {
      if (!independent_picture(packet, input)) {
        return "unresolved_parameter_sets";
      }
      input.gop_starts.emplace_back(input.packets.size());
    } else if (input.packets.empty()) {
      return "missing_initial_parameter_sets_or_idr";
    }
    input.packet_bytes = std::max(input.packet_bytes, bytes.size());
    input.packets.emplace_back(bytes);
    return nullptr;
  }

 private:
  static bool matches(std::string& saved, std::string_view nal) {
    if (saved.empty()) {
      // Bound the scan's scratch space independently of the packet budget.
      if (nal.size() > 64 * 1024) {
        return false;
      }
      saved.assign(nal);
    }
    return saved == nal;
  }

  std::string vps_;
  std::string sps_;
  std::string pps_;
};

std::optional<DvppVideoInput> prepare_dvpp_video(std::string_view raw_data,
                                                 VideoByteReservation& packets,
                                                 uint64_t max_video_bytes,
                                                 uint64_t max_total_bytes) {
  const AVCodecParameters* codec = nullptr;
  const auto decline =
      [&](const char* reason) -> std::optional<DvppVideoInput> {
    LOG(WARNING) << "DVPP_VIDEO_FALLBACK backend=cpu reason=" << reason
                 << " codec="
                 << (codec ? avcodec_get_name(codec->codec_id) : "unknown")
                 << " profile=" << (codec ? codec->profile : -1)
                 << " level=" << (codec ? codec->level : -1)
                 << " pixel_format=" << (codec ? codec->format : -1)
                 << " width=" << (codec ? codec->width : 0)
                 << " height=" << (codec ? codec->height : 0);
    return std::nullopt;
  };
  MemoryMediaInput reader(raw_data);
  if (!reader.open()) {
    return decline("demux_failed");
  }
  auto* format = reader.format();
  const int32_t stream_index =
      av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (stream_index < 0) {
    return decline("no_video_stream");
  }
  AVStream* stream = format->streams[stream_index];
  codec = stream->codecpar;
  const bool hevc = codec->codec_id == AV_CODEC_ID_HEVC;
  if (!hevc && codec->codec_id != AV_CODEC_ID_H264) {
    return decline("codec_not_h264_or_hevc");
  }
  // Atlas A2/A3 VDEC: H.264 BP/MP/HP 8-bit, HEVC Main/Main10,
  // YUV420, up to level 5.1; input dimensions [128, 4096].
  // See CANN VDEC V1 function restrictions (aclcppdevg_03_0373).
  // The additional output/metadata checks below are adapter limitations.
  if (codec->width < 128 || codec->width > 4096 || codec->height < 128 ||
      codec->height > 4096) {
    return decline("dimensions_outside_128_to_4096");
  }
  if ((codec->width & 1) || (codec->height & 1)) {
    return decline("nv12_output_requires_even_dimensions");
  }
  if (codec->format != AV_PIX_FMT_YUV420P &&
      codec->format != AV_PIX_FMT_YUVJ420P &&
      !(hevc && codec->format == AV_PIX_FMT_YUV420P10LE)) {
    return decline("unsupported_chroma_or_bit_depth");
  }
  if (hevc && codec->field_order != AV_FIELD_UNKNOWN &&
      codec->field_order != AV_FIELD_PROGRESSIVE) {
    return decline("hevc_interlaced_not_supported");
  }
  // This AscendCL V1 path exposes 8-bit NV12 output. Passing the V2
  // 10-bit output enum to aclvdecSendFrame is rejected by CANN. Avoid
  // silently quantizing Main10 to NV12 before CPU color conversion.
  if (codec->format == AV_PIX_FMT_YUV420P10LE) {
    return decline("main10_requires_v2_10bit_output");
  }
  const int32_t profile = codec->profile & ~AV_PROFILE_H264_CONSTRAINED;
  if ((!hevc && profile != AV_PROFILE_H264_BASELINE &&
       profile != AV_PROFILE_H264_MAIN && profile != AV_PROFILE_H264_HIGH) ||
      (hevc && codec->profile != AV_PROFILE_HEVC_MAIN &&
       codec->profile != AV_PROFILE_HEVC_MAIN_10)) {
    return decline("unsupported_codec_profile");
  }
  if (codec->level < 0 || codec->level > (hevc ? 153 : 51)) {
    return decline("unsupported_codec_level");
  }
  // Rotation/HDR metadata needs the same downstream interpretation as CPU.
  // Keep those inputs on the existing CPU path until that adaptation exists.
  if (codec->nb_coded_side_data) {
    return decline("display_or_hdr_side_data");
  }
  const auto* rotation = av_dict_get(stream->metadata, "rotate", nullptr, 0);
  if (rotation && std::strcmp(rotation->value, "0")) {
    return decline("display_rotation");
  }
  if (codec->color_space == AVCOL_SPC_BT2020_NCL ||
      codec->color_space == AVCOL_SPC_BT2020_CL) {
    return decline("hdr_color_conversion");
  }
  const AVRational rate = stream->avg_frame_rate.num ? stream->avg_frame_rate
                                                     : stream->r_frame_rate;
  if (rate.num <= 0 || rate.den <= 0) {
    return decline("frame_rate_unavailable");
  }
  AVBSFContext* filter = nullptr;
  if (av_bsf_alloc(
          av_bsf_get_by_name(hevc ? "hevc_mp4toannexb" : "h264_mp4toannexb"),
          &filter) < 0) {
    return decline("annexb_filter_unavailable");
  }
  ScopeGuard filter_guard([&] { av_bsf_free(&filter); });
  if (avcodec_parameters_copy(filter->par_in, codec) < 0) {
    return decline("copy_codec_parameters_failed");
  }
  filter->time_base_in = stream->time_base;
  if (av_bsf_init(filter) < 0) {
    return decline("annexb_filter_init_failed");
  }
  AVPacket* packet = av_packet_alloc();
  AVPacket* encoded = av_packet_alloc();
  ScopeGuard packet_guard([&] {
    av_packet_free(&packet);
    av_packet_free(&encoded);
  });
  if (!packet || !encoded) {
    return decline("packet_allocation_failed");
  }
  DvppVideoInput input;
  input.width = codec->width;
  input.height = codec->height;
  input.stream_format = hevc ? H265_MAIN_LEVEL
                        : profile == AV_PROFILE_H264_BASELINE
                            ? H264_BASELINE_LEVEL
                        : profile == AV_PROFILE_H264_MAIN ? H264_MAIN_LEVEL
                                                          : H264_HIGH_LEVEL;
  input.color_space = codec->color_space;
  input.color_range = codec->color_range;
  input.chroma_location = codec->chroma_location;
  ParameterSets parameters;
  std::vector<int64_t> timestamps;
  int32_t result = 0;
  while ((result = av_read_frame(format, packet)) >= 0) {
    ScopeGuard unref([&] { av_packet_unref(packet); });
    if (packet->stream_index != stream_index || !packet->size) {
      continue;
    }
    size_t side_data_size = 0;
    if (av_packet_get_side_data(
            packet, AV_PKT_DATA_NEW_EXTRADATA, &side_data_size) ||
        av_packet_get_side_data(
            packet, AV_PKT_DATA_PARAM_CHANGE, &side_data_size)) {
      return decline("codec_parameters_change");
    }
    if (packet->flags & (AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT)) {
      return decline("discarded_or_corrupt_packet");
    }
    if (av_bsf_send_packet(filter, packet) < 0) {
      return decline("annexb_conversion_failed");
    }
    while ((result = av_bsf_receive_packet(filter, encoded)) >= 0) {
      // Bound retained Annex B bytes before copying. Account for per-packet
      // indexing as well so many tiny packets cannot bypass the limit.
      constexpr size_t kPacketMetadata = sizeof(std::string) + sizeof(int64_t) +
                                         2 * sizeof(size_t) +
                                         2 * sizeof(int32_t);
      if (encoded->size <= 0) {
        return decline("invalid_access_unit");
      }
      if (!packets.acquire(static_cast<size_t>(encoded->size) + kPacketMetadata,
                           max_video_bytes,
                           max_total_bytes)) {
        return decline("packet_memory_budget_exceeded");
      }
      if (const char* reason = parameters.append(*encoded, input)) {
        return decline(reason);
      }
      timestamps.emplace_back(encoded->pts);
      av_packet_unref(encoded);
      if (input.packets.size() >= INT32_MAX) {
        return decline("invalid_access_unit");
      }
    }
    if (result != AVERROR(EAGAIN) && result != AVERROR_EOF) {
      return decline("annexb_conversion_failed");
    }
  }
  if (result != AVERROR_EOF || input.packets.empty()) {
    return decline("incomplete_video");
  }
  if (channel_bytes(input) > kChannelBudget) {
    return decline("channel_exceeds_device_media_budget");
  }
  input.display_indices.resize(input.packets.size());
  std::vector<size_t> order(input.packets.size());
  std::iota(order.begin(), order.end(), 0);
  const bool has_pts =
      std::all_of(timestamps.begin(), timestamps.end(), [](int64_t pts) {
        return pts != AV_NOPTS_VALUE;
      });
  if (has_pts) {
    std::stable_sort(
        order.begin(), order.end(), [&](size_t left, size_t right) {
          return timestamps[left] < timestamps[right];
        });
    for (size_t index = 1; index < order.size(); ++index) {
      if (timestamps[order[index]] == timestamps[order[index - 1]]) {
        return decline("ambiguous_frame_timestamps");
      }
    }
  } else if (codec->video_delay) {
    return decline("reordered_frames_without_timestamps");
  }
  for (size_t index = 0; index < order.size(); ++index) {
    input.display_indices[order[index]] = static_cast<int32_t>(index);
  }
  input.metadata.total_num_frames = static_cast<int32_t>(input.packets.size());
  input.metadata.fps = av_q2d(rate);
  input.metadata.duration =
      input.metadata.total_num_frames / input.metadata.fps;
  return input;
}

}  // namespace

class DvppVideoDecoder::Impl final {
 public:
  VideoWorkerPool* pool() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pool_) {
      const auto visible = DeviceNameUtils::parse_devices("auto");
      const int32_t ranks = DistributedConfig::get_instance().nnodes();
      if (visible.empty() || visible.front().is_cpu() || ranks <= 0) {
        LOG(WARNING)
            << "DVPP_VIDEO_FALLBACK backend=cpu reason=no_visible_device";
        return nullptr;
      }
      // Serving uses one rank per device. The mapping repeats after the
      // local visible set on multi-host deployments (see master.cpp).
      const int32_t count = static_cast<int32_t>(visible.size());
      const int32_t local_ranks = std::min(ranks, count);
      std::vector<int32_t> device_ids;
      device_ids.reserve(local_ranks);
      for (int32_t rank = 0; rank < local_ranks; ++rank) {
        const int32_t index =
            DeviceNameUtils::get_device_idx(rank, ranks, count);
        device_ids.emplace_back(visible[index].index());
      }
      pool_ = std::make_unique<VideoWorkerPool>(device_ids);
    }
    return pool_.get();
  }

 private:
  std::mutex mutex_;
  std::unique_ptr<VideoWorkerPool> pool_;
};

DvppVideoDecoder::DvppVideoDecoder() : impl_(std::make_unique<Impl>()) {}
DvppVideoDecoder::~DvppVideoDecoder() = default;

std::optional<SampledVideoDecodeStatus> DvppVideoDecoder::decode(
    std::string_view raw_data,
    const VideoFrameSelector& select_frames,
    torch::Tensor& tensor,
    VideoMetadata& metadata,
    uint64_t max_video_bytes,
    uint64_t max_total_bytes) {
  VideoByteReservation packets;
  auto input =
      prepare_dvpp_video(raw_data, packets, max_video_bytes, max_total_bytes);
  if (!input) {
    return std::nullopt;
  }
  input->match_opencv_rgb = select_frames.match_opencv_rgb;
  auto selected = select_frames(input->metadata);
  if (selected.empty() || !std::is_sorted(selected.begin(), selected.end()) ||
      selected.front() < 0 ||
      selected.back() >= input->metadata.total_num_frames) {
    return SampledVideoDecodeStatus::DECODE_ERROR;
  }
  selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
  auto* pool = impl_->pool();
  if (!pool) {
    return std::nullopt;
  }
  torch::Tensor decoded;
  const auto status = allocate_sampled_frames(selected.size(),
                                              input->height,
                                              input->width,
                                              /*planar=*/true,
                                              max_video_bytes,
                                              max_total_bytes,
                                              decoded);
  if (status == SampledVideoDecodeStatus::BUSY) {
    // CPU can stream packets instead of retaining the entire video. Release
    // this input before retrying; the CPU allocator still enforces the limit.
    LOG(WARNING) << "DVPP_VIDEO_FALLBACK backend=cpu "
                    "reason=packet_and_frame_budget_exceeded";
    return std::nullopt;
  }
  if (status != SampledVideoDecodeStatus::SUCCESS) {
    return status;
  }
  if (!pool->decode(*input, selected, decoded)) {
    return SampledVideoDecodeStatus::DECODE_ERROR;
  }
  tensor = std::move(decoded);
  metadata = std::move(input->metadata);
  metadata.frame_indices = torch::tensor(selected, torch::kInt64);
  metadata.frames_preselected = true;
  return SampledVideoDecodeStatus::SUCCESS;
}
}  // namespace xllm
