"""Optional NVIDIA device telemetry, sampled off the training thread."""

import os
from threading import Event, Thread


class EpochGpuTelemetry:
    def __init__(self, device_uuid, logger, interval=2.0):
        self.device_uuid = device_uuid
        self.logger = logger
        self.interval = interval
        self.warned = set()
        self.stop = Event()
        self.thread = None
        self.values = {}
        self.disabled = False
        self.sm_disabled = False
        self.gpm_fields = {"sm_active_pct": 2}

    def _warn_once(self, source, error):
        if source not in self.warned:
            self.warned.add(source)
            self.logger.warning("GPU telemetry: %s unavailable (%s)", source, error)

    def _sample(self):
        try:
            import pynvml as nvml

            nvml.nvmlInit()
        except Exception as exc:  # Missing package, driver or NVML permissions.
            self._warn_once("NVML", exc)
            self.disabled = True
            return
        samples = []
        try:
            uuid = self.device_uuid
            if uuid and not str(uuid).startswith(("GPU-", "MIG-")):
                uuid = f"GPU-{uuid}"
            if not uuid:
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                if visible.startswith("GPU-") and "," not in visible:
                    uuid = visible
            if uuid:
                handle = nvml.nvmlDeviceGetHandleByUUID(str(uuid))
            elif nvml.nvmlDeviceGetCount() == 1:
                handle = nvml.nvmlDeviceGetHandleByIndex(0)
            else:
                raise RuntimeError("cannot match the training GPU to an NVML UUID")
            gpm = None
            if not self.sm_disabled:
                try:
                    if not nvml.nvmlGpmQueryDeviceSupport(handle).isSupportedDevice:
                        raise RuntimeError("device does not support NVML GPM")
                    for _ in range(2):
                        samples.append(nvml.nvmlGpmSampleAlloc())
                    gpm = nvml.c_nvmlGpmMetricsGet_t()
                    gpm.version = nvml.NVML_GPM_METRICS_GET_VERSION
                    gpm.numMetrics = len(self.gpm_fields)
                    for i, metric_id in enumerate(self.gpm_fields.values()):
                        gpm.metrics[i].metricId = metric_id
                    gpm.sample1, gpm.sample2 = samples
                    nvml.nvmlGpmSampleGet(handle, gpm.sample1)
                except (AttributeError, nvml.NVMLError, RuntimeError) as exc:
                    self._warn_once("SM utilization", exc)
                    self.sm_disabled = True
                    gpm = None
            first = True
            while not self.stop.is_set():
                try:
                    self.values.setdefault("busy_pct", []).append(
                        nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                    )
                except nvml.NVMLError as exc:
                    self._warn_once("GPU busy", exc)
                try:
                    used = nvml.nvmlDeviceGetMemoryInfo(handle).used / 2**30
                    self.values.setdefault("memory_used_peak_gib", []).append(used)
                except nvml.NVMLError as exc:
                    self._warn_once("framebuffer memory", exc)
                if gpm is not None and not first:
                    try:
                        nvml.nvmlGpmSampleGet(handle, gpm.sample2)
                        nvml.nvmlGpmMetricsGet(gpm)
                        for i, key in enumerate(self.gpm_fields):
                            metric = gpm.metrics[i]
                            if metric.nvmlReturn == 0 and 0 <= metric.value <= 100:
                                self.values.setdefault(key, []).append(metric.value)
                            else:
                                self._warn_once(key, f"GPM status {metric.nvmlReturn}")
                        # ctypes fields may alias each other. Swap the owning handles.
                        samples.reverse()
                        gpm.sample1, gpm.sample2 = samples
                    except (nvml.NVMLError, RuntimeError) as exc:
                        self._warn_once("SM utilization", exc)
                        self.sm_disabled = True
                        gpm = None
                first = False
                self.stop.wait(self.interval)
        except Exception as exc:
            self._warn_once("device monitor", exc)
            self.disabled = True
        finally:
            for sample in samples:
                try:
                    nvml.nvmlGpmSampleFree(sample)
                except nvml.NVMLError:
                    pass
            try:
                nvml.nvmlShutdown()
            except nvml.NVMLError:
                pass

    def start(self):
        if not self.disabled:
            self.values = {}
            self.stop.clear()
            self.thread = Thread(target=self._sample, name="gpu-telemetry", daemon=True)
            self.thread.start()

    def finish(self):
        if self.thread is None:
            return {}
        self.stop.set()
        self.thread.join(timeout=1.0)
        if self.thread.is_alive():
            self._warn_once("device monitor", "sampling did not stop in time")
            self.disabled = True
            self.thread = None
            return {}
        self.thread = None
        return {
            key: max(items)
            if key == "memory_used_peak_gib"
            else sum(items) / len(items)
            for key, items in self.values.items()
            if items
        }


def log_gpu_epoch(writer, epoch, metrics):
    for key, value in metrics.items():
        if key in ("busy_pct", "memory_used_peak_gib", "sm_active_pct"):
            writer.add_scalar(f"gpu/{key}", value, epoch)
