# -*- coding: utf-8 -*-
"""GPU 带宽探针：纯 ctypes + CUDA Driver API（单文件、零依赖、无需 torch/编译器）。

测什么:
  - d2d_ce : 显存内 D2D，Copy Engine（DMA）路径 —— cuMemcpyDtoDAsync
  - d2d_sm : 显存内 D2D，SM Kernel 路径 —— 内嵌 PTX float4 拷贝核（驱动 JIT 编译）
  - h2d    : 主机 -> 显存，页锁定内存 —— cuMemcpyHtoDAsync
  - p2p    : 全部卡对 i<j —— cuMemcpyPeerAsync（尽量启用 Peer Access，否则经主机中转）
块尺寸扫描: 64KB / 256KB / 1MB / 4MB / 16MB / 64MB / 256MB
计时: 同一流上 CUDA event 包夹，d2d 按 读+写双倍计，h2d/p2p 按单倍计。

上下文注意: Driver API 的 module / stream / event 都是“每上下文”对象，
必须先 cuDevicePrimaryCtxRetain + cuCtxSetCurrent 之后再加载/创建，
用完在同一个上下文内销毁（本文件早期版本在创建上下文之前加载 module，
导致 cuModuleLoadData rc=201 invalid context）。

输出一行: PROBE_JSON:<json>
"""
import ctypes
import json
import platform
import sys

SIZES = [(64 << 10, "64KB"), (256 << 10, "256KB"), (1 << 20, "1MB"), (4 << 20, "4MB"),
         (16 << 20, "16MB"), (64 << 20, "64MB"), (256 << 20, "256MB")]
MAX_SIZE = SIZES[-1][0]
THREADS = 256
GRID_CAP = 8192

# float4 网格跨步拷贝核（驱动 JIT 编译，前向兼容任意 sm_70+ GPU）
COPY_PTX = r"""
.version 7.0
.target sm_70
.visible .entry copy_kernel(.param .u64 pdst, .param .u64 psrc, .param .u64 elems)
{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<14>;
    ld.param.u64 %rd1, [pdst];
    ld.param.u64 %rd2, [psrc];
    ld.param.u64 %rd3, [elems];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    cvt.u64.u32 %rd4, %r1;
    cvt.u64.u32 %rd5, %r2;
    cvt.u64.u32 %rd6, %r3;
    mad.lo.u64 %rd7, %rd4, %rd5, %rd6;
    mov.u32 %r4, %nctaid.x;
    cvt.u64.u32 %rd8, %r4;
    mul.lo.u64 %rd9, %rd8, %rd5;
LOOP:
    setp.ge.u64 %p1, %rd7, %rd3;
    @%p1 bra DONE;
    mul.lo.u64 %rd10, %rd7, 16;
    add.u64 %rd11, %rd2, %rd10;
    add.u64 %rd12, %rd1, %rd10;
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd11];
    st.global.v4.u32 [%rd12], {%r5, %r6, %r7, %r8};
    add.u64 %rd7, %rd7, %rd9;
    bra LOOP;
DONE:
    ret;
}
"""

RESULT = {"available": False, "mode": "cuda-driver-api (ctypes, 无需 torch)", "error": None,
          "driver_version": None, "gpu_count": 0, "devices": [], "sizes": [s[1] for s in SIZES],
          "d2d_ce": {}, "d2d_sm": {}, "h2d": {}, "p2p": {}}


def emit():
    sys.stdout.write("PROBE_JSON:" + json.dumps(RESULT) + "\n")
    sys.stdout.flush()


class CudaError(RuntimeError):
    pass


class Cuda(object):
    """CUDA Driver API 的 ctypes 绑定（libcuda.so.1 / nvcuda.dll 随驱动自带）。"""

    def __init__(self):
        name = "nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1"
        try:
            self.lib = ctypes.CDLL(name)
        except OSError as e:
            raise CudaError("无法加载 %s（NVIDIA 驱动未安装?）: %s" % (name, e))
        self._bind()

    def _bind(self):
        lib = self.lib
        iP = ctypes.POINTER(ctypes.c_int)
        uP = ctypes.POINTER(ctypes.c_uint64)
        fP = ctypes.POINTER(ctypes.c_float)
        vP = ctypes.c_void_p
        sz = ctypes.c_size_t

        def fn(names, restype, *argtypes):
            """按候选名依次绑定（兼容不同驱动版本的导出别名，如 cuStreamDestroy(_v2)）。"""
            last = None
            for nm in names.split("|"):
                try:
                    f = getattr(lib, nm)
                except AttributeError as e:
                    last = e
                    continue
                f.restype = restype
                f.argtypes = list(argtypes)
                return f
            raise CudaError("驱动缺少导出符号: %s (%s)" % (names, last))

        self.cuInit = fn("cuInit", ctypes.c_int, ctypes.c_int)
        self.cuDriverGetVersion = fn("cuDriverGetVersion", ctypes.c_int, iP)
        self.cuDeviceGetCount = fn("cuDeviceGetCount", ctypes.c_int, iP)
        self.cuDeviceGet = fn("cuDeviceGet", ctypes.c_int, iP, ctypes.c_int)
        self.cuDeviceGetName = fn("cuDeviceGetName", ctypes.c_int,
                                  ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
        self.cuDeviceGetAttribute = fn("cuDeviceGetAttribute", ctypes.c_int, iP, ctypes.c_int, ctypes.c_int)
        self.cuDeviceCanAccessPeer = fn("cuDeviceCanAccessPeer", ctypes.c_int, iP, ctypes.c_int, ctypes.c_int)
        self.cuDevicePrimaryCtxRetain = fn("cuDevicePrimaryCtxRetain", ctypes.c_int, vP, ctypes.c_int)
        self.cuDevicePrimaryCtxRelease = fn("cuDevicePrimaryCtxRelease", ctypes.c_int, ctypes.c_int)
        self.cuCtxSetCurrent = fn("cuCtxSetCurrent", ctypes.c_int, vP)
        self.cuCtxEnablePeerAccess = fn("cuCtxEnablePeerAccess", ctypes.c_int, vP, ctypes.c_uint)
        self.cuMemGetInfo_v2 = fn("cuMemGetInfo_v2|cuMemGetInfo", ctypes.c_int, uP, uP)
        # 注意：内存/拷贝系列必须优先绑 _v2 —— libcuda 里的非 _v2 老符号作用于
        # “legacy default context”（本探针不存在），会报 rc=201 invalid context；
        # _v2 系列才作用于 cuCtxSetCurrent 设置的 current context。
        self.cuMemAlloc = fn("cuMemAlloc_v2|cuMemAlloc", ctypes.c_int, uP, sz)
        self.cuMemFree = fn("cuMemFree_v2|cuMemFree", ctypes.c_int, ctypes.c_uint64)
        self.cuMemAllocHost = fn("cuMemAllocHost_v2|cuMemAllocHost", ctypes.c_int, vP, sz)
        self.cuMemFreeHost = fn("cuMemFreeHost_v2|cuMemFreeHost", ctypes.c_int, vP)
        self.cuStreamCreate = fn("cuStreamCreate", ctypes.c_int, vP, ctypes.c_uint)
        self.cuStreamDestroy = fn("cuStreamDestroy|cuStreamDestroy_v2", ctypes.c_int, vP)
        self.cuStreamSynchronize = fn("cuStreamSynchronize", ctypes.c_int, vP)
        self.cuEventCreate = fn("cuEventCreate", ctypes.c_int, vP, ctypes.c_uint)
        self.cuEventRecord = fn("cuEventRecord|cuEventRecord_v2", ctypes.c_int, vP, vP)
        self.cuEventSynchronize = fn("cuEventSynchronize", ctypes.c_int, vP)
        self.cuEventElapsedTime = fn("cuEventElapsedTime", ctypes.c_int, fP, vP, vP)
        self.cuEventDestroy = fn("cuEventDestroy|cuEventDestroy_v2", ctypes.c_int, vP)
        self.cuMemcpyHtoDAsync = fn("cuMemcpyHtoDAsync_v2|cuMemcpyHtoDAsync", ctypes.c_int,
                                    ctypes.c_uint64, vP, sz, vP)
        self.cuMemcpyDtoDAsync = fn("cuMemcpyDtoDAsync_v2|cuMemcpyDtoDAsync", ctypes.c_int,
                                    ctypes.c_uint64, ctypes.c_uint64, sz, vP)
        self.cuMemcpyPeerAsync = fn("cuMemcpyPeerAsync_v2|cuMemcpyPeerAsync", ctypes.c_int,
                                    ctypes.c_uint64, vP, ctypes.c_uint64, vP, sz, vP)
        self.cuModuleLoadData = fn("cuModuleLoadData", ctypes.c_int, vP, vP)
        self.cuModuleGetFunction = fn("cuModuleGetFunction", ctypes.c_int, vP, vP, ctypes.c_char_p)
        self.cuModuleUnload = fn("cuModuleUnload", ctypes.c_int, vP)
        self.cuLaunchKernel = fn("cuLaunchKernel", ctypes.c_int, vP,
                                 ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                 ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                 ctypes.c_uint, vP, ctypes.POINTER(ctypes.c_void_p), vP)
        self.cuGetErrorString = fn("cuGetErrorString", ctypes.c_int,
                                   ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))

    def chk(self, rc, what):
        if rc != 0:
            s = ctypes.c_char_p()
            try:
                self.cuGetErrorString(rc, ctypes.byref(s))
                msg = (s.value or b"?").decode("ascii", "replace")
            except Exception:
                msg = "?"
            raise CudaError("%s 失败: rc=%d (%s)" % (what, rc, msg))


def iters_for(size):
    if size <= (1 << 20):
        return 30
    if size <= (16 << 20):
        return 20
    return 10


def timed(cu, stream, fn, iters):
    """同一流上 event 包夹 iters 次操作，返回单次耗时（秒）。须在正确上下文内调用。"""
    start, end = ctypes.c_void_p(), ctypes.c_void_p()
    cu.chk(cu.cuEventCreate(ctypes.byref(start), 0), "cuEventCreate")
    cu.chk(cu.cuEventCreate(ctypes.byref(end), 0), "cuEventCreate")
    try:
        cu.chk(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")
        cu.chk(cu.cuEventRecord(start, stream), "cuEventRecord")
        for _ in range(iters):
            fn()
        cu.chk(cu.cuEventRecord(end, stream), "cuEventRecord")
        cu.chk(cu.cuEventSynchronize(end), "cuEventSynchronize")
        ms = ctypes.c_float()
        cu.chk(cu.cuEventElapsedTime(ctypes.byref(ms), start, end), "cuEventElapsedTime")
        return ms.value / 1000.0 / iters
    finally:
        cu.cuEventDestroy(start)
        cu.cuEventDestroy(end)


def launch_copy(cu, kcopy, dst, src, nbytes, stream):
    """启动 PTX float4 拷贝核（SM 路径）。

    kernelParams 是 void* 数组，每个元素指向一个参数值；参数对象保活到调用结束。
    注意：不能对“数组元素”直接 byref —— 新版 ctypes 对简单类型数组下标返回
    原生值（int）而非实例，byref 会直接 TypeError；每个参数单独建实例最稳。
    """
    elems = nbytes // 16
    pdst = ctypes.c_uint64(dst.value)
    psrc = ctypes.c_uint64(src.value)
    pelems = ctypes.c_uint64(elems)
    ptrs = (ctypes.c_void_p * 3)(
        ctypes.cast(ctypes.byref(pdst), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(psrc), ctypes.c_void_p),
        ctypes.cast(ctypes.byref(pelems), ctypes.c_void_p))
    grid = max(1, min((elems + THREADS - 1) // THREADS, GRID_CAP))
    cu.chk(cu.cuLaunchKernel(kcopy, grid, 1, 1, THREADS, 1, 1, 0,
                             stream, ptrs, None), "cuLaunchKernel")


def gbps(nbytes, t, double_counted):
    eff = (2.0 * nbytes / t) if double_counted else (float(nbytes) / t)
    return round(eff / 1e9, 2)


def device_info(cu, dev):
    name = ctypes.create_string_buffer(256)
    cu.chk(cu.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")
    major, minor = ctypes.c_int(), ctypes.c_int()
    cu.chk(cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev), "attr cc major")
    cu.chk(cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev), "attr cc minor")
    sm = ctypes.c_int()
    cu.chk(cu.cuDeviceGetAttribute(ctypes.byref(sm), 16, dev), "attr sm count")
    memclk = ctypes.c_int()
    cu.chk(cu.cuDeviceGetAttribute(ctypes.byref(memclk), 36, dev), "attr mem clock")
    busw = ctypes.c_int()
    cu.chk(cu.cuDeviceGetAttribute(ctypes.byref(busw), 37, dev), "attr bus width")
    free_b, total_b = ctypes.c_uint64(), ctypes.c_uint64()
    cu.chk(cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(total_b)), "cuMemGetInfo")
    return {"name": name.value.decode("utf-8", "replace"),
            "cc": "%d.%d" % (major.value, minor.value),
            "sm_count": sm.value,
            "mem_clock_mhz": round(memclk.value / 1000.0, 1),
            "bus_width_bits": busw.value,
            "total_mem_gb": round(total_b.value / 1073741824.0, 1),
            "free_mem_gb": round(free_b.value / 1073741824.0, 1)}


def measure_one_device(cu, i, ctxs, host):
    """建立第 i 卡的 primary context，并在该上下文内完成 d2d_ce/d2d_sm/h2d 全部测量。

    module/stream/event 都是每上下文对象：加载、创建、销毁都必须在本卡上下文内进行。
    """
    dev = ctypes.c_int()
    cu.chk(cu.cuDeviceGet(ctypes.byref(dev), i), "cuDeviceGet(gpu%d)" % i)
    ctx = ctypes.c_void_p()
    cu.chk(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
           "cuDevicePrimaryCtxRetain(gpu%d)" % i)
    ctxs[i] = (dev.value, ctx)
    try:
        cu.chk(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent(gpu%d)" % i)
        RESULT["devices"].append(dict(index=i, **device_info(cu, dev.value)))

        # 页锁定主机缓冲（H2D 源）：host memory 与上下文无关，首个可用上下文里分配一次全卡复用
        if not host.value:
            cu.chk(cu.cuMemAllocHost(ctypes.byref(host), MAX_SIZE), "cuMemAllocHost")

        # PTX 拷贝核：module 属于上下文，必须在当前卡 ctx 内加载（修复 rc=201 的关键）
        mod = ctypes.c_void_p()
        cu.chk(cu.cuModuleLoadData(ctypes.byref(mod), COPY_PTX.encode("ascii")),
               "cuModuleLoadData(gpu%d)" % i)
        kcopy = ctypes.c_void_p()
        cu.chk(cu.cuModuleGetFunction(ctypes.byref(kcopy), mod, b"copy_kernel"),
               "cuModuleGetFunction(gpu%d)" % i)

        d2d_ce, d2d_sm, h2d = {}, {}, {}
        RESULT["d2d_ce"][str(i)] = d2d_ce
        RESULT["d2d_sm"][str(i)] = d2d_sm
        RESULT["h2d"][str(i)] = h2d
        stream = ctypes.c_void_p()
        cu.chk(cu.cuStreamCreate(ctypes.byref(stream), 0), "cuStreamCreate(gpu%d)" % i)
        try:
            for size, label in SIZES:
                src = ctypes.c_uint64()
                dst = ctypes.c_uint64()
                try:
                    cu.chk(cu.cuMemAlloc(ctypes.byref(src), size),
                           "cuMemAlloc src(gpu%d %s)" % (i, label))
                    cu.chk(cu.cuMemAlloc(ctypes.byref(dst), size),
                           "cuMemAlloc dst(gpu%d %s)" % (i, label))
                except CudaError as e:   # 显存紧张：记录并跳过该尺寸
                    d2d_ce[label] = d2d_sm[label] = h2d[label] = None
                    RESULT.setdefault("errors", {}).setdefault("gpu%d" % i, []).append(
                        "%s: %s" % (label, e))
                    if src.value:            # dst 分配失败时，已成功的 src 也要释放
                        cu.cuMemFree(src)
                    continue
                try:
                    iters = iters_for(size)
                    # CE 路径：cuMemcpyDtoDAsync（读+写双倍计）
                    t = timed(cu, stream,
                              lambda: cu.cuMemcpyDtoDAsync(dst, src, size, stream), iters)
                    d2d_ce[label] = gbps(size, t, True)
                    # SM 路径：PTX float4 拷贝核（读+写双倍计）
                    t = timed(cu, stream,
                              lambda: launch_copy(cu, kcopy, dst, src, size, stream), iters)
                    d2d_sm[label] = gbps(size, t, True)
                    # H2D：pinned 源（单倍计）
                    t = timed(cu, stream,
                              lambda: cu.cuMemcpyHtoDAsync(dst, host, size, stream), iters)
                    h2d[label] = gbps(size, t, False)
                except CudaError as e:
                    d2d_ce[label] = d2d_sm[label] = h2d[label] = None
                    RESULT.setdefault("errors", {}).setdefault("gpu%d" % i, []).append(
                        "%s: %s" % (label, e))
                finally:
                    cu.cuMemFree(src)
                    cu.cuMemFree(dst)
        finally:
            # stream/module 均属当前上下文：必须在切走上下文之前销毁
            cu.cuStreamDestroy(stream)
            if mod.value:
                cu.cuModuleUnload(mod)
    finally:
        cu.cuCtxSetCurrent(None)


def p2p_all_pairs(cu, ctxs):
    """全部卡对 i<j 的 P2P 带宽（与拓扑矩阵对齐）。

    尽量启用 Peer Access；4090 等 PCIe 卡通常不支持，将经主机中转（数值如实反映）。
    拷贝从源卡上下文的流发起：stream/event 建在 ctx_i，内存分别在各自上下文分配。
    """
    keys = sorted(ctxs)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            i, j = keys[a], keys[b]
            key = "%d-%d" % (i, j)
            entry = {"peer_access": False}
            RESULT["p2p"][key] = entry
            dev_i, ctx_i = ctxs[i]
            dev_j, ctx_j = ctxs[j]
            # 双向尽量启用 peer access
            for x, y in ((i, j), (j, i)):
                can = ctypes.c_int()
                try:
                    cu.chk(cu.cuDeviceCanAccessPeer(ctypes.byref(can), ctxs[x][0], ctxs[y][0]),
                           "cuDeviceCanAccessPeer(%d->%d)" % (x, y))
                    if can.value:
                        cu.chk(cu.cuCtxSetCurrent(ctxs[x][1]), "cuCtxSetCurrent(p2p %d)" % x)
                        cu.chk(cu.cuCtxEnablePeerAccess(ctxs[y][1], 0),
                               "cuCtxEnablePeerAccess(%d->%d)" % (x, y))
                        if x == i:
                            entry["peer_access"] = True
                except CudaError as e:
                    RESULT.setdefault("errors", {}).setdefault("p2p", []).append(
                        "%s(%d->%d): %s" % (key, x, y, e))
            stream = ctypes.c_void_p()
            try:
                cu.chk(cu.cuCtxSetCurrent(ctx_i), "cuCtxSetCurrent(p2p %s)" % key)
                cu.chk(cu.cuStreamCreate(ctypes.byref(stream), 0), "cuStreamCreate(p2p %s)" % key)
                for size, label in SIZES:
                    src = ctypes.c_uint64()
                    dst = ctypes.c_uint64()
                    try:
                        cu.chk(cu.cuMemAlloc(ctypes.byref(src), size),
                               "p2p alloc src(%s %s)" % (key, label))
                        cu.chk(cu.cuCtxSetCurrent(ctx_j), "cuCtxSetCurrent(p2p dst %s)" % key)
                        cu.chk(cu.cuMemAlloc(ctypes.byref(dst), size),
                               "p2p alloc dst(%s %s)" % (key, label))
                        cu.chk(cu.cuCtxSetCurrent(ctx_i), "cuCtxSetCurrent(p2p run %s)" % key)
                        t = timed(cu, stream,
                                  lambda: cu.cuMemcpyPeerAsync(dst, ctx_j, src, ctx_i,
                                                               size, stream),
                                  iters_for(size))
                        entry[label] = gbps(size, t, False)
                    except CudaError as e:
                        entry[label] = None
                        RESULT.setdefault("errors", {}).setdefault("p2p", []).append(
                            "%s %s: %s" % (key, label, e))
                    finally:
                        # 各自回到所属上下文释放，再恢复到发起方
                        try:
                            if src.value:
                                cu.cuCtxSetCurrent(ctx_i)
                                cu.cuMemFree(src)
                            if dst.value:
                                cu.cuCtxSetCurrent(ctx_j)
                                cu.cuMemFree(dst)
                            cu.cuCtxSetCurrent(ctx_i)
                        except Exception:
                            pass
            finally:
                try:
                    cu.cuStreamDestroy(stream)
                except Exception:
                    pass
    cu.cuCtxSetCurrent(None)


def main():
    cu = Cuda()
    cu.chk(cu.cuInit(0), "cuInit")
    drv = ctypes.c_int()
    cu.chk(cu.cuDriverGetVersion(ctypes.byref(drv)), "cuDriverGetVersion")
    RESULT["driver_version"] = "%d.%d" % (drv.value // 1000, (drv.value % 1000) // 10)

    n = ctypes.c_int()
    cu.chk(cu.cuDeviceGetCount(ctypes.byref(n)), "cuDeviceGetCount")
    RESULT["gpu_count"] = n.value
    if n.value == 0:
        RESULT["error"] = "未检测到 NVIDIA GPU"
        return

    host = ctypes.c_void_p()   # 页锁定主机缓冲（H2D 源），全局复用
    ctxs = {}                  # gpu index -> (dev, ctx)
    try:
        for i in range(n.value):
            try:
                measure_one_device(cu, i, ctxs, host)
            except CudaError as e:
                # 单卡失败不拖垮整个探针：记录错误，占位空矩阵
                RESULT.setdefault("errors", {}).setdefault("gpu%d" % i, []).append(str(e))
                RESULT["d2d_ce"].setdefault(str(i), {})
                RESULT["d2d_sm"].setdefault(str(i), {})
                RESULT["h2d"].setdefault(str(i), {})
        if len(ctxs) >= 2:
            p2p_all_pairs(cu, ctxs)
        RESULT["available"] = True
    finally:
        try:
            if host.value and ctxs:
                # 页锁定内存释放与上下文无关，但保险起见先落回任一有效上下文
                cu.cuCtxSetCurrent(list(ctxs.values())[0][1])
                cu.cuMemFreeHost(host)
        except Exception:
            pass
        for i, (dev, ctx) in ctxs.items():
            try:
                cu.cuDevicePrimaryCtxRelease(dev)
            except Exception:
                pass
        try:
            cu.cuCtxSetCurrent(None)
        except Exception:
            pass


try:
    main()
except Exception as e:
    import traceback
    RESULT["error"] = "%s: %s" % (type(e).__name__, e)
    RESULT["trace"] = traceback.format_exc(limit=8)
emit()
