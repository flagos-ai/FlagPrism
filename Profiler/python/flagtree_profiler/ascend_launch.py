"""Authoritative C++ capsule ABI for the generated Ascend launch worker."""
from pathlib import Path


def get_launch_receipt_abi():
    """Read the installed header, or its canonical source for editable builds.

    The generated launcher embeds these exact bytes in its source/cache key.
    This reads no SDK, starts no collector and imports no native module.
    """
    package = Path(__file__).resolve().parent
    packaged = package / '_cann_launch_receipt.h'
    source = package.parents[
        1] / 'csrc/include/Profiler/Vendor/CannLaunchReceipt.h'
    path = packaged if packaged.is_file() else source
    if not path.is_file():
        raise RuntimeError(
            'CANN receipt ABI header missing from the profiler installation; rebuild/install with its packaged _cann_launch_receipt.h'
        )
    text = path.read_text(encoding='utf-8')
    if 'struct CannLaunchWorkerRecordV1' not in text or 'struct CannLaunchReceiptSinkV1' not in text:
        raise RuntimeError(
            'CANN receipt ABI header does not contain the supported versioned declarations'
        )
    return text


def get_launch_receipt_source():
    """Return the generated C++ adapter for the host's actual submission worker."""
    return _RECEIPT_ADAPTER.replace("FLAGPRISM_ABI", get_launch_receipt_abi(),
                                    1)


_RECEIPT_ADAPTER = r"""
#include <memory>
#include <dlfcn.h>
#include <unistd.h>
#include <sys/syscall.h>

static PyObject* flagprism_receipt_capsule(PyObject* metadata) {
  if (!metadata || metadata == Py_None) return nullptr;
  if (PyDict_Check(metadata)) {
    PyObject* value = PyDict_GetItemString(metadata, "_flagprism_cann_launch_receipt_v1");
    if (value) { Py_INCREF(value); return value; }
  }
  PyObject* value = PyObject_GetAttrString(metadata, "_flagprism_cann_launch_receipt_v1");
  if (!value && PyErr_ExceptionMatches(PyExc_AttributeError)) PyErr_Clear();
  return value;
}
FLAGPRISM_ABI

using FlagPrismReceiptSinkHandle = std::shared_ptr<proton::CannLaunchReceiptSinkV1>;

static FlagPrismReceiptSinkHandle flagprism_get_receipt_sink(PyObject* metadata) {
  PyObject* capsule = flagprism_receipt_capsule(metadata);
  if (!capsule) return {};
  if (capsule == Py_None) { Py_DECREF(capsule); return {}; }
  if (!PyCapsule_IsValid(capsule, proton::kCannLaunchReceiptCapsuleName)) {
    Py_DECREF(capsule);
    PyErr_SetString(PyExc_TypeError, "CANN launch receipt capsule name/version mismatch");
    return {};
  }
  auto* sink = static_cast<proton::CannLaunchReceiptSinkV1*>(
      PyCapsule_GetPointer(capsule, proton::kCannLaunchReceiptCapsuleName));
  if (!sink || sink->abiVersion != proton::kCannLaunchReceiptAbiVersion ||
      sink->structSize != sizeof(proton::CannLaunchReceiptSinkV1) ||
      !sink->context || !sink->retain || !sink->release || !sink->publish || !sink->cancel) {
    Py_DECREF(capsule);
    PyErr_SetString(PyExc_ValueError, "CANN launch receipt capsule ABI is incomplete");
    return {};
  }
  sink->retain(sink->context);
  Py_DECREF(capsule);
  try {
    return FlagPrismReceiptSinkHandle(sink, [](auto* retained) {
      retained->release(retained->context);
    });
  } catch (const std::bad_alloc&) {
    // shared_ptr's constructor invokes the deleter on allocation failure.
    PyErr_NoMemory();
    return {};
  }
}

static void flagprism_publish_receipt(const FlagPrismReceiptSinkHandle& sink,
                                     cann_stream stream, cann_error launchStatus,
                                     uint32_t actualBlockNum) {
  if (!sink) return;
  proton::CannLaunchWorkerRecordV1 record;
  record.processId = static_cast<uint64_t>(getpid());
  record.threadId = static_cast<uint64_t>(syscall(SYS_gettid));
  record.streamHandle = reinterpret_cast<uint64_t>(stream);
  record.launchStatus = static_cast<int32_t>(launchStatus);
  if (launchStatus == CANN_SUCCESS && actualBlockNum) {
    // Read the last task before any other SDK call, on this actual worker.
    using TaskQuery = aclError (*)(uint32_t*);
    using StreamQuery = aclError (*)(aclrtStream, int32_t*);
    using DeviceQuery = aclError (*)(int32_t*);
    static auto taskQuery = reinterpret_cast<TaskQuery>(
        dlsym(RTLD_DEFAULT, "aclrtGetThreadLastTaskId"));
    static auto streamQuery = reinterpret_cast<StreamQuery>(
        dlsym(RTLD_DEFAULT, "aclrtStreamGetId"));
    static auto deviceQuery = reinterpret_cast<DeviceQuery>(
        dlsym(RTLD_DEFAULT, "aclrtGetDevice"));
    record.taskQueryStatus = taskQuery ? taskQuery(&record.taskId) : -2;
    record.streamQueryStatus = streamQuery ? streamQuery(stream, &record.streamId) : -2;
    record.deviceQueryStatus = deviceQuery ? deviceQuery(&record.deviceId) : -2;
  }
  sink->publish(sink->context, &record);
}
"""
