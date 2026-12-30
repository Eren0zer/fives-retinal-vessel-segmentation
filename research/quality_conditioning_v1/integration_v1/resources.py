"""Windows memory observations for the separately authorized CUDA pilot."""
import ctypes
from ctypes import wintypes
import time
import torch


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
        ('PrivateUsage', ctypes.c_size_t),
    ]


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ('dwLength', wintypes.DWORD), ('dwMemoryLoad', wintypes.DWORD),
        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
        ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
    ]


def windows_memory_sample():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    process_api = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
    process_api.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    process_api.GetProcessMemoryInfo.restype = wintypes.BOOL
    memory = MemoryStatus()
    memory.dwLength = ctypes.sizeof(memory)
    process = ProcessMemoryCounters()
    process.cb = ctypes.sizeof(process)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not process_api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(process), process.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        'parent_working_set_bytes': process.WorkingSetSize,
        'parent_peak_working_set_bytes': process.PeakWorkingSetSize,
        'parent_private_commit_bytes': process.PrivateUsage,
        'available_ram_bytes': memory.ullAvailPhys,
        'physical_ram_bytes': memory.ullTotalPhys,
        'available_commit_bytes': memory.ullAvailPageFile,
        'commit_limit_bytes': memory.ullTotalPageFile,
    }


class ResourceProbe:
    def __init__(self):
        self.started = time.perf_counter()
        self.peak_parent_working_set = 0
        self.minimum_available_ram = None
        self.minimum_available_commit = None
        torch.cuda.reset_peak_memory_stats()
        self.observe()

    def observe(self):
        sample = windows_memory_sample()
        self.peak_parent_working_set = max(self.peak_parent_working_set, sample['parent_peak_working_set_bytes'])
        available_ram = sample['available_ram_bytes']
        available_commit = sample['available_commit_bytes']
        if self.minimum_available_ram is None:
            self.minimum_available_ram = available_ram
            self.minimum_available_commit = available_commit
        else:
            self.minimum_available_ram = min(self.minimum_available_ram, available_ram)
            self.minimum_available_commit = min(self.minimum_available_commit, available_commit)

    def summary(self):
        self.observe()
        torch.cuda.synchronize()
        return {
            'elapsed_seconds': time.perf_counter() - self.started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
            'parent_lifetime_peak_working_set_bytes': self.peak_parent_working_set,
            'observed_minimum_available_ram_bytes': self.minimum_available_ram,
            'observed_minimum_available_commit_bytes': self.minimum_available_commit,
            'memory_observation': 'Windows API samples after batches. Parent peak covers process lifetime. System availability includes workers and other applications.',
        }
