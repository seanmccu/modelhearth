#!/usr/bin/env python3
"""WSL2 go/no-go probe for vllm-expert-cache. Uses only libcuda (ctypes), no downloads. modelhearth setup runs it
with WSL's python3 (the script on stdin); it ends with GO or NO-GO, and exit code 0 for GO.
Replicates the extension's calls: cuMemCreate(PINNED, HOST_NUMA node 0) mapped at a reserved
device VA with device access, plus device VMM (sleep-mode allocator) and plain pinned memory."""
import ctypes as C
import os
import sys
import time

GiB = 1 << 30
TARGET_GIB = int(os.environ.get("TARGET_GIB", "20"))   # extension needs ~16.7 GiB of experts

try:
    cu = C.CDLL("libcuda.so.1")
except OSError:
    cu = C.CDLL("/usr/lib/wsl/lib/libcuda.so.1")

def err_name(r):
    s = C.c_char_p()
    cu.cuGetErrorName(r, C.byref(s))
    return s.value.decode() if s.value else str(r)

def ck(r, what):
    if r != 0:
        raise RuntimeError(f"{what}: {err_name(r)} ({r})")

class Loc(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]

class AllocFlags(C.Structure):
    _fields_ = [("compressionType", C.c_ubyte), ("gpuDirectRDMACapable", C.c_ubyte),
                ("usage", C.c_ushort), ("reserved", C.c_ubyte * 4)]

class Prop(C.Structure):
    _fields_ = [("type", C.c_int), ("requestedHandleTypes", C.c_int), ("location", Loc),
                ("win32HandleMetaData", C.c_void_p), ("allocFlags", AllocFlags)]

class AccessDesc(C.Structure):
    _fields_ = [("location", Loc), ("flags", C.c_int)]

PINNED, LOC_DEVICE, LOC_HOST_NUMA, RW = 1, 1, 3, 3
u64 = C.c_uint64

def section(t):
    print(f"\n== {t} ==", flush=True)

# ---- environment -------------------------------------------------------------------------
section("environment")
print("kernel:", os.uname().release)
print("NUMA node0 present:", os.path.isdir("/sys/devices/system/node/node0"))
with open("/proc/meminfo") as f:
    mem = {line.split(":")[0]: line.split()[1] for line in f}
print(f"MemTotal: {int(mem['MemTotal'])/2**20:.1f} GiB   MemAvailable: {int(mem['MemAvailable'])/2**20:.1f} GiB")
print("ulimit -l (memlock):", os.popen("sh -c 'ulimit -l'").read().strip())

ck(cu.cuInit(0), "cuInit")
v = C.c_int()
cu.cuDriverGetVersion(C.byref(v))
print("CUDA driver API:", v.value)
dev = C.c_int()
ck(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
name = C.create_string_buffer(128)
cu.cuDeviceGetName(name, 128, dev)
print("GPU:", name.value.decode())
ctx = C.c_void_p()
ck(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
ck(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

def attr(n):
    a = C.c_int()
    r = cu.cuDeviceGetAttribute(C.byref(a), n, dev)
    return a.value if r == 0 else f"err {err_name(r)}"
print("UNIFIED_ADDRESSING (UVA):", attr(41))
print("CAN_MAP_HOST_MEMORY:", attr(19))
print("HOST_REGISTER_SUPPORTED:", attr(99))
print("VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:", attr(102))

results = {}

def granularity(prop):
    g = C.c_size_t()
    ck(cu.cuMemGetAllocationGranularity(C.byref(g), C.byref(prop), 0), "cuMemGetAllocationGranularity")
    return g.value

def access_desc():
    d = AccessDesc()
    d.location.type = LOC_DEVICE
    d.location.id = dev.value
    d.flags = RW
    return d

def timed_copy(dst, src, size, label):
    cu.cuCtxSynchronize()
    t = time.perf_counter()
    for _ in range(3):
        ck(cu.cuMemcpyDtoD_v2(u64(dst), u64(src), C.c_size_t(size)), label)
    ck(cu.cuCtxSynchronize(), "sync")
    gbs = 3 * size / (time.perf_counter() - t) / 1e9
    print(f"{label}: {gbs:.1f} GB/s")
    return gbs

# ---- 1. device VMM (vLLM sleep-mode allocator) -------------------------------------------
section("1. device VMM: cuMemCreate(device) + cuMemMap + cuMemSetAccess")
try:
    p = Prop()
    p.type = PINNED
    p.location.type = LOC_DEVICE
    p.location.id = dev.value
    g = granularity(p)
    size = 256 << 20
    h = u64()
    ck(cu.cuMemCreate(C.byref(h), C.c_size_t(size), C.byref(p), u64(0)), "cuMemCreate(device)")
    va = u64()
    ck(cu.cuMemAddressReserve(C.byref(va), C.c_size_t(size), C.c_size_t(0), u64(0), u64(0)), "cuMemAddressReserve")
    ck(cu.cuMemMap(va, C.c_size_t(size), C.c_size_t(0), h, u64(0)), "cuMemMap")
    d = access_desc()
    ck(cu.cuMemSetAccess(va, C.c_size_t(size), C.byref(d), C.c_size_t(1)), "cuMemSetAccess")
    ck(cu.cuMemsetD8_v2(va, C.c_ubyte(7), C.c_size_t(size)), "cuMemsetD8")
    ck(cu.cuCtxSynchronize(), "sync")
    print(f"PASS (granularity {g >> 20} MiB)")
    results["device_vmm"] = True
except Exception as e:
    print("FAIL:", e)
    results["device_vmm"] = False

# ---- 2. HOST_NUMA pinned via VMM, mapped at device VA (what the extension does) ---------
section(f"2. HOST_NUMA pinned VMM, 1 GiB chunks up to {TARGET_GIB} GiB, GPU-mapped")
host_chunks, host_ok = [], 0
try:
    p = Prop()
    p.type = PINNED
    p.location.type = LOC_HOST_NUMA
    p.location.id = 0
    g = granularity(p)
    print(f"granularity {g >> 10} KiB")
    for i in range(TARGET_GIB):
        h = u64()
        r = cu.cuMemCreate(C.byref(h), C.c_size_t(GiB), C.byref(p), u64(0))
        if r != 0:
            print(f"cuMemCreate(HOST_NUMA) failed at chunk {i + 1}: {err_name(r)}")
            break
        va = u64()
        ck(cu.cuMemAddressReserve(C.byref(va), C.c_size_t(GiB), C.c_size_t(0), u64(0), u64(0)), "reserve")
        r = cu.cuMemMap(va, C.c_size_t(GiB), C.c_size_t(0), h, u64(0))
        if r != 0:
            print(f"cuMemMap(HOST_NUMA) failed at chunk {i + 1}: {err_name(r)}")
            break
        d = access_desc()
        r = cu.cuMemSetAccess(va, C.c_size_t(GiB), C.byref(d), C.c_size_t(1))
        if r != 0:
            print(f"cuMemSetAccess(HOST_NUMA) failed at chunk {i + 1}: {err_name(r)}")
            break
        host_chunks.append(va.value)
        host_ok = i + 1
        if host_ok % 4 == 0:
            print(f"  {host_ok} GiB pinned+mapped", flush=True)
    print(f"HOST_NUMA total: {host_ok} GiB")
except Exception as e:
    print("FAIL:", e)
results["host_numa_gib"] = host_ok

# GPU reads/writes that memory: write a pattern with the GPU, copy to device, read back
if host_chunks:
    section("2b. GPU access to HOST_NUMA memory + PCIe bandwidth")
    try:
        dbuf = u64()
        ck(cu.cuMemAlloc_v2(C.byref(dbuf), C.c_size_t(GiB)), "cuMemAlloc")
        ck(cu.cuMemsetD8_v2(u64(host_chunks[0]), C.c_ubyte(0xA5), C.c_size_t(GiB)), "GPU memset on host VA")
        ck(cu.cuMemcpyDtoD_v2(dbuf, u64(host_chunks[0]), C.c_size_t(GiB)), "host VA -> device")
        out = (C.c_ubyte * 4096)()
        ck(cu.cuMemcpyDtoH_v2(out, u64(dbuf.value + GiB - 4096), C.c_size_t(4096)), "readback")
        ok = all(b == 0xA5 for b in out)
        print("data round-trip:", "PASS" if ok else "FAIL (corrupt)")
        results["host_numa_rw"] = ok
        results["h2d_gbs"] = timed_copy(dbuf.value, host_chunks[0], GiB, "host(HOST_NUMA) -> GPU copy")
        cu.cuMemFree_v2(dbuf)
    except Exception as e:
        print("FAIL:", e)
        results["host_numa_rw"] = False

# ---- 3. plain pinned (torch pin_memory path), on top of the HOST_NUMA pool ---------------
section("3. cuMemHostAlloc (torch pin_memory path), 4 x 256 MiB on top")
try:
    for _ in range(4):
        hp = C.c_void_p()
        ck(cu.cuMemHostAlloc(C.byref(hp), C.c_size_t(256 << 20), 0x02), "cuMemHostAlloc")
    print("PASS")
    results["host_alloc"] = True
except Exception as e:
    print("FAIL:", e)
    results["host_alloc"] = False

# ---- verdict -----------------------------------------------------------------------------
section("verdict")
need = 17
go = results.get("device_vmm") and results.get("host_numa_rw") and results["host_numa_gib"] >= need \
     and results.get("host_alloc")
print(results)
print("GO: the extension's memory model works here." if go else
      f"NO-GO: needs device VMM, GPU-mapped HOST_NUMA >= {need} GiB, and plain pinned memory.")
sys.exit(0 if go else 1)
