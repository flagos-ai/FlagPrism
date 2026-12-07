#include "Profiler/Instrumentation/InstrumentationProfiler.h"
#include "TraceDataIO/CircularLayoutParser.h"

#if FLAGTREE_PROFILER_CUDA_RUNTIME
#include "Driver/GPU/CudaApi.h"
#include "Profiler/Instrumentation/CudaRuntime.h"
#endif
#if FLAGTREE_PROFILER_ROCTRACER_RUNTIME
#include "Profiler/Instrumentation/HipRuntime.h"
#endif
#include "Utility/Numeric.h"
#include "Utility/String.h"
#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <stdexcept>
#include <utility>

namespace proton {

constexpr size_t DEFAULT_HOST_BUFFER_SIZE = 64 * 1024 * 1024;           // 64MB
constexpr size_t MAX_HOST_BUFFER_SIZE = 4LL * 1024LL * 1024LL * 1024LL; // 4GB

thread_local std::map<Data *, size_t> InstrumentationProfiler::dataScopeIdMap =
    std::map<Data *, size_t>(); // Initialize the static member variable

InstrumentationProfiler::~InstrumentationProfiler() {}

void InstrumentationProfiler::doStart() {
  // Start the instrumentation profiler.
}

void InstrumentationProfiler::doFlush() {
  // Flush the instrumentation profiler.
}

void InstrumentationProfiler::setObservationPrograms(
    const std::vector<uint32_t> &programs) {
  observationPrograms = programs;
}

void InstrumentationProfiler::setRawCaptureEnabled(bool enabled) {
  rawCaptureEnabled = enabled;
  rawHostBytes.clear();
}

std::vector<uint8_t>
InstrumentationProfiler::takeRawHostBuffer(uint64_t functionId,
                                           uint64_t streamId) {
  if (!rawCaptureEnabled || rawFunctionId != functionId ||
      rawStreamId != streamId || rawHostBytes.empty())
    throw std::runtime_error(
        "No raw instrumentation payload for this function/stream");
  return std::exchange(rawHostBytes, {});
}

void InstrumentationProfiler::doStop() {
  dataScopeIdMap.clear();
  rawHostBytes.clear();
  // Stop the instrumentation profiler.
  // FIXME: Also we should ensure the context is valid before releasing the
  // memory
  if (hostBuffer != nullptr) {
    runtime->freeHostBuffer(hostBuffer);
    hostBuffer = nullptr;
  }
}

InstrumentationProfiler *
InstrumentationProfiler::setMode(const std::vector<std::string> &mode) {
  if (mode.empty()) {
    throw std::runtime_error("Mode cannot be empty");
  }
  std::unique_ptr<Runtime> nextRuntime;
  std::map<std::string, std::string> nextOptions;
#if FLAGTREE_PROFILER_CUDA_RUNTIME
  if (toLower(mode[0]) == toLower(DeviceTraits<DeviceType::CUDA>::name)) {
    nextRuntime = std::make_unique<CudaRuntime>();
  } else
#endif
#if FLAGTREE_PROFILER_ROCTRACER_RUNTIME
      if (toLower(mode[0]) == toLower(DeviceTraits<DeviceType::HIP>::name)) {
    nextRuntime = std::make_unique<HipRuntime>();
  } else
#endif
  {
    throw std::runtime_error("Unknown device type: " + mode[0]);
  }
  for (size_t i = 1; i < mode.size(); ++i) {
    auto delimiterPos = mode[i].find('=');
    if (delimiterPos != std::string::npos) {
      std::string key = mode[i].substr(0, delimiterPos);
      std::string value = mode[i].substr(delimiterPos + 1);
      nextOptions[key] = value;
    } else {
      nextOptions[mode[i]] = "";
    }
  }

  runtime.swap(nextRuntime);
  modeOptions.swap(nextOptions);
  return this;
}
namespace {

std::vector<uint32_t>
getUnitIdVector(const std::map<std::string, std::string> &modeOptions,
                size_t totalUnits) {
  std::vector<uint32_t> unitIdVector;
  if (modeOptions.count("sampling_options") != 0) {
    auto &samplingOption = modeOptions.at("sampling_options");
    auto unitIds = proton::split(samplingOption, ",");
    for (auto uintId : unitIds) {
      if (proton::trim(uintId).empty()) {
        continue;
      }
      uint32_t id = std::stoi(uintId);
      unitIdVector.push_back(id);
    }
  }
  if (unitIdVector.empty()) {
    unitIdVector.resize(totalUnits);
    std::iota(unitIdVector.begin(), unitIdVector.end(), 0);
  }
  return unitIdVector;
}

} // namespace

std::shared_ptr<ParserConfig>
InstrumentationProfiler::getParserConfig(uint64_t functionId,
                                         size_t bufferSize) const {
  // Only support circular layout parser for now, but we will extend the support
  // to other parsers in the future
  auto config = std::make_shared<CircularLayoutParserConfig>();
  config->scratchMemSize =
      functionMetadata.at(functionId).getScratchMemorySize();
  if (!(modeOptions.count("granularity") == 0 ||
        modeOptions.at("granularity") == "GRANULARITY.WARP")) {
    throw std::runtime_error("Only warp granularity is supported for now");
  }
  config->totalUnits = functionMetadata.at(functionId).getNumWarps();
  config->numBlocks = bufferSize / config->scratchMemSize;
  config->uidVec = getUnitIdVector(modeOptions, config->totalUnits);
  config->selectedBlocks = observationPrograms;

  // Check if the uidVec is valid
  for (auto uid : config->uidVec)
    if (uid >= config->totalUnits) {
      throw std::runtime_error(
          "Invalid sampling warp id: " + std::to_string(uid) + ". We have " +
          std::to_string(config->totalUnits) +
          " warps in total. Please check the Profiler sampling options.");
    }

  config->device = Device();
  config->device.type = runtime->getDeviceType();

  return config;
}

void InstrumentationProfiler::initFunctionMetadata(
    uint64_t functionId, const std::string &functionName,
    const std::vector<std::pair<size_t, std::string>> &scopeIdPairs,
    const std::vector<std::pair<size_t, size_t>> &scopeIdParentPairs,
    const std::string &metadataPath) {
  // Driver handles can be registered again from cached compilation or reused
  // after module unload. This callback supplies the current emitted metadata.
  functionScopeIdNames.erase(functionId);
  functionScopeIdContexts.erase(functionId);
  functionMetadata.erase(functionId);
  functionNames[functionId] = functionName;
  for (auto &pair : scopeIdPairs) {
    auto scopeId = pair.first;
    auto scopeName = pair.second;
    if (functionScopeIdNames[functionId].count(scopeId)) {
      throw std::runtime_error(
          "Duplicate scope id: " + std::to_string(scopeId) + " for function " +
          functionName);
    }
    functionScopeIdNames[functionId][scopeId] = scopeName;
  }
  // Synthesize the calling contexts
  std::map<size_t, size_t> scopeIdParentMap;
  for (auto &pair : scopeIdParentPairs) {
    auto scopeId = pair.first;
    auto parentId = pair.second;
    scopeIdParentMap[scopeId] = parentId;
  }
  for (auto &[scopeId, name] : functionScopeIdNames[functionId]) {
    std::vector<Context> contexts = {name};
    auto currentId = scopeId;
    while (scopeIdParentMap.count(currentId) > 0) {
      auto parentId = scopeIdParentMap[currentId];
      auto parentName = functionScopeIdNames[functionId].at(parentId);
      contexts.emplace_back(parentName);
      currentId = parentId;
    }
    std::reverse(contexts.begin(), contexts.end());
    functionScopeIdContexts[functionId][scopeId] = contexts;
  }
  functionMetadata.emplace(functionId, InstrumentationMetadata(metadataPath));
}

void InstrumentationProfiler::enterInstrumentedOp(uint64_t streamId,
                                                  uint64_t functionId,
                                                  uint8_t *buffer,
                                                  size_t size) {
  if (!hostBuffer) {
    runtime->allocateHostBuffer(&hostBuffer, DEFAULT_HOST_BUFFER_SIZE);
  }
}

void InstrumentationProfiler::exitInstrumentedOp(uint64_t streamId,
                                                 uint64_t functionId,
                                                 uint8_t *buffer, size_t size) {
  // An exit hook can fail in synchronization, parsing, or a data sink. Scope
  // pointers belong to this launch only and must never survive into a new one.
  struct ScopeCleanup {
    std::map<Data *, size_t> &scopes;
    ~ScopeCleanup() { scopes.clear(); }
  } scopeCleanup{dataScopeIdMap};
  rawHostBytes.clear();
  if (!buffer || !hostBuffer)
    return;
  rawFunctionId = functionId;
  rawStreamId = streamId;

  uint64_t device = runtime->getDevice();
  void *&priorityStream = deviceStreams[reinterpret_cast<void *>(device)];
  if (!priorityStream) {
    priorityStream = runtime->getPriorityStream();
  }

  if (size > MAX_HOST_BUFFER_SIZE) {
    throw std::runtime_error("Buffer size " + std::to_string(size) +
                             " exceeds the limit " +
                             std::to_string(MAX_HOST_BUFFER_SIZE) +
                             ", not supported yet in FlagTree Profiler");
  } else if (size > DEFAULT_HOST_BUFFER_SIZE) {
    runtime->freeHostBuffer(hostBuffer);
    auto newSize = nextPowerOfTwo(size);
    runtime->allocateHostBuffer(&hostBuffer, newSize);
  }

  auto dataSet = getDataSet();
  const auto &functionName = functionNames[functionId];
  if (dataScopeIdMap.empty()) {
    for (auto &data : dataSet) {
      auto scopeId = Scope::getNewScopeId();
      data->addOp(scopeId, functionName);
      dataScopeIdMap[data] = scopeId;
    }
  }

  auto config = getParserConfig(functionId, size);
  auto circularLayoutConfig =
      std::dynamic_pointer_cast<CircularLayoutParserConfig>(config);
  if (!circularLayoutConfig) {
    throw std::runtime_error(
        "Only circular layout parser is supported for now");
  }

  int64_t timeShiftCost = 0;
  if (modeOptions.count("optimizations")) {
    auto optimizations = proton::split(modeOptions.at("optimizations"), ",");
    if (std::find(optimizations.begin(), optimizations.end(), "time_shift") !=
        optimizations.end())
      timeShiftCost = getTimeShiftCost(*circularLayoutConfig);
  }

  auto &scopeIdContexts = functionScopeIdContexts[functionId];

  runtime->synchronizeStream(reinterpret_cast<void *>(streamId));
  runtime->processHostBuffer(
      hostBuffer, size, buffer, size, priorityStream,
      [&](uint8_t *bufferPtr, size_t size) {
        if (rawCaptureEnabled)
          rawHostBytes.insert(rawHostBytes.end(), bufferPtr, bufferPtr + size);
        ByteSpan byteSpan(bufferPtr, size);
        CircularLayoutParser parser(byteSpan, *circularLayoutConfig);
        parser.parse();
        for (auto &blockTrace : parser.getResult()->blockTraces) {
          for (auto &trace : blockTrace.traces) {
            for (auto &event : trace.profileEvents) {
              auto &contexts = scopeIdContexts[event.first->scopeId];
              auto duration = event.second->cycle - event.first->cycle;
              auto normalizedDuration = static_cast<double>(duration) /
                                        (circularLayoutConfig->totalUnits *
                                         circularLayoutConfig->numBlocks);
              for (auto *data : dataSet) {
                auto kernelId = dataScopeIdMap[data];
                auto scopeId = data->addOp(kernelId, contexts);
                data->addMetric(
                    scopeId,
                    std::make_shared<CycleMetric>(
                        event.first->cycle, event.second->cycle, duration,
                        normalizedDuration, kernelId, functionName,
                        blockTrace.blockId, blockTrace.procId, trace.uid,
                        device, static_cast<uint64_t>(runtime->getDeviceType()),
                        timeShiftCost));
              }
            }
          }
        }
      });
}

} // namespace proton
