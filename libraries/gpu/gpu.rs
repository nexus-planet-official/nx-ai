//! gpu — NX GPU: our own bridge to the graphics card, with no crate and no
//! cuBLAS/cuDNN. It loads `nvcuda.dll` at run time (Windows driver API) and
//! runs our own kernels from `src/nx_gpu.cu` (compiled to `nx_gpu.cubin`).
//!
//! How the GPU works with the CPU and RAM in one step:
//! * RAM keeps the master weights, AdamW state, gradients and the corpus.
//! * CPU threads train a few sequences per step on the NX Kernels.
//! * The GPU trains other sequences at the same time with our CUDA kernels.
//!   Weights go to the card through pinned RAM (`cuMemHostAlloc`), gradients
//!   come back the same way, and both are summed in RAM before one AdamW step.
//!
//! Batching (round 14): `forward_backward_batch` runs several sequences in ONE
//! set of kernel launches. The sequences are padded to the longest `T` in the
//! batch; padded rows have target -1, so they add no loss and no gradient, and
//! the causal mask keeps real tokens away from them. Token ids, targets and the
//! per-row loss scale go up with async copies on our stream.
//!
//! If there is no card or no driver, `GpuAttn::new` returns `None` and the
//! training runs on the CPU only. Nothing crashes.

use crate::attn::AttnConfig;
use std::collections::HashMap;
use std::ffi::c_void;

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    pub const CUDA_SUCCESS: i32 = 0;

    pub type CUresult = i32;
    pub type CUdevice = i32;
    pub type CUdeviceptr = u64;
    pub type CUmodule = *mut c_void;
    pub type CUfunction = *mut c_void;
    pub type CUstream = *mut c_void;
    pub type CUcontext = *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    pub fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Look up one function in a DLL. Returns `None` if the DLL lacks it.
    pub unsafe fn sym<T: Copy>(lib: *mut c_void, name: &str) -> Option<T> {
        let c = format!("{name}\0");
        let p = GetProcAddress(lib, c.as_ptr());
        if p.is_null() {
            return None;
        }
        let mut out = std::mem::MaybeUninit::<T>::uninit();
        // Safety: a function pointer and a data pointer have the same size.
        std::ptr::write(out.as_mut_ptr() as *mut *mut c_void, p);
        Some(out.assume_init())
    }

    pub type FnInit = unsafe extern "system" fn(u32) -> CUresult;
    pub type FnDeviceGet = unsafe extern "system" fn(*mut CUdevice, i32) -> CUresult;
    pub type FnDeviceGetName = unsafe extern "system" fn(*mut i8, i32, CUdevice) -> CUresult;
    pub type FnDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, CUdevice) -> CUresult;
    pub type FnPrimaryRetain = unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult;
    pub type FnCtxSetCurrent = unsafe extern "system" fn(CUcontext) -> CUresult;
    pub type FnModuleLoadData = unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult;
    pub type FnModuleGetFunction =
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const i8) -> CUresult;
    pub type FnMemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
    pub type FnMemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
    pub type FnMemcpyHtoD = unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    pub type FnMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
    pub type FnMemcpyDtoD = unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
    pub type FnMemcpyHtoDAsync =
        unsafe extern "system" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
    pub type FnMemcpyDtoHAsync =
        unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
    pub type FnLaunchKernel = unsafe extern "system" fn(
        CUfunction,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult;
    pub type FnStreamCreate = unsafe extern "system" fn(*mut CUstream, u32) -> CUresult;
    pub type FnStreamSync = unsafe extern "system" fn(CUstream) -> CUresult;
    pub type FnStreamDestroy = unsafe extern "system" fn(CUstream) -> CUresult;
    pub type FnHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> CUresult;
    pub type FnFreeHost = unsafe extern "system" fn(*mut c_void) -> CUresult;
    pub type FnMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult;

    /// Our own table of driver calls, loaded once from nvcuda.dll.
    pub struct Driver {
        pub ctx: CUcontext,
        pub dev: CUdevice,
        pub name: String,
        pub total_mem: usize,
        pub init: FnInit,
        pub device_get_name: FnDeviceGetName,
        pub ctx_set_current: FnCtxSetCurrent,
        pub module_load_data: FnModuleLoadData,
        pub module_get_function: FnModuleGetFunction,
        pub mem_alloc: FnMemAlloc,
        pub mem_free: FnMemFree,
        pub memcpy_h2d: FnMemcpyHtoD,
        pub memcpy_d2h: FnMemcpyDtoH,
        pub memcpy_d2d: FnMemcpyDtoD,
        pub memcpy_h2d_async: FnMemcpyHtoDAsync,
        pub memcpy_d2h_async: FnMemcpyDtoHAsync,
        pub launch: FnLaunchKernel,
        pub stream_create: FnStreamCreate,
        pub stream_sync: FnStreamSync,
        pub stream_destroy: FnStreamDestroy,
        pub host_alloc: FnHostAlloc,
        pub free_host: FnFreeHost,
        pub mem_get_info: FnMemGetInfo,
    }

    // Safety: the driver calls are thread-safe; a context is made current on
    // each thread that uses it.
    unsafe impl Send for Driver {}
    unsafe impl Sync for Driver {}

    static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();

    /// Load the driver, pick device 0 and make its context current.
    pub fn driver() -> Option<&'static Driver> {
        DRIVER
            .get_or_init(|| {
                unsafe {
                    let lib = LoadLibraryW(wide("nvcuda.dll").as_ptr());
                    if lib.is_null() {
                        return None;
                    }
                    macro_rules! get {
                        ($name:literal) => {
                            match sym(lib, $name) {
                                Some(f) => f,
                                None => return None,
                            }
                        };
                    }
                    let init: FnInit = get!("cuInit");
                    let device_get: FnDeviceGet = get!("cuDeviceGet");
                    let device_get_name: FnDeviceGetName = get!("cuDeviceGetName");
                    let primary: FnPrimaryRetain = get!("cuDevicePrimaryCtxRetain");
                    let ctx_set_current: FnCtxSetCurrent = get!("cuCtxSetCurrent");
                    let module_load_data: FnModuleLoadData = get!("cuModuleLoadData");
                    let module_get_function: FnModuleGetFunction = get!("cuModuleGetFunction");
                    let mem_alloc: FnMemAlloc = get!("cuMemAlloc_v2");
                    let mem_free: FnMemFree = get!("cuMemFree_v2");
                    let memcpy_h2d: FnMemcpyHtoD = get!("cuMemcpyHtoD_v2");
                    let memcpy_d2h: FnMemcpyDtoH = get!("cuMemcpyDtoH_v2");
                    let memcpy_d2d: FnMemcpyDtoD = get!("cuMemcpyDtoD_v2");
                    let memcpy_h2d_async: FnMemcpyHtoDAsync = get!("cuMemcpyHtoDAsync_v2");
                    let memcpy_d2h_async: FnMemcpyDtoHAsync = get!("cuMemcpyDtoHAsync_v2");
                    let launch: FnLaunchKernel = get!("cuLaunchKernel");
                    let stream_create: FnStreamCreate = get!("cuStreamCreate");
                    let stream_sync: FnStreamSync = get!("cuStreamSynchronize");
                    let stream_destroy: FnStreamDestroy = get!("cuStreamDestroy_v2");
                    let host_alloc: FnHostAlloc = get!("cuMemHostAlloc");
                    let free_host: FnFreeHost = get!("cuMemFreeHost");
                    let mem_get_info: FnMemGetInfo = get!("cuMemGetInfo_v2");
                    if init(0) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut dev: CUdevice = 0;
                    if device_get(&mut dev, 0) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut ctx: CUcontext = std::ptr::null_mut();
                    if primary(&mut ctx, dev) != CUDA_SUCCESS || ctx.is_null() {
                        return None;
                    }
                    if ctx_set_current(ctx) != CUDA_SUCCESS {
                        return None;
                    }
                    let mut nbuf = [0i8; 128];
                    let _ = device_get_name(nbuf.as_mut_ptr(), 128, dev);
                    let name = std::ffi::CStr::from_ptr(nbuf.as_ptr())
                        .to_string_lossy()
                        .into_owned();
                    let mut total: usize = 0;
                    let mut free: usize = 0;
                    // cuMemGetInfo gives (free, total) in that order.
                    let _ = mem_get_info(&mut free, &mut total);
                    Some(Driver {
                        ctx,
                        dev,
                        name,
                        total_mem: total,
                        init,
                        device_get_name,
                        ctx_set_current,
                        module_load_data,
                        module_get_function,
                        mem_alloc,
                        mem_free,
                        memcpy_h2d,
                        memcpy_d2h,
                        memcpy_d2d,
                        memcpy_h2d_async,
                        memcpy_d2h_async,
                        launch,
                        stream_create,
                        stream_sync,
                        stream_destroy,
                        host_alloc,
                        free_host,
                        mem_get_info,
                    })
                }
            })
            .as_ref()
    }
}

/// The card's name and memory, or `None` when there is no usable GPU.
pub fn gpu_summary() -> Option<String> {
    #[cfg(windows)]
    {
        let d = sys::driver()?;
        let mut total = 0usize;
        let mut free = 0usize;
        // Safety: driver is loaded and a context is current on this thread.
        unsafe {
            (d.ctx_set_current)(d.ctx);
            // cuMemGetInfo gives (free, total) in that order.
            let _ = (d.mem_get_info)(&mut free, &mut total);
        }
        Some(format!(
            "{}, {} MiB total, {} MiB free",
            d.name,
            total >> 20,
            free >> 20
        ))
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
mod imp {
    use super::sys;
    use super::*;

    /// A device buffer (freed on drop).
    struct DevBuf {
        d: &'static sys::Driver,
        ptr: u64,
        len: usize,
    }

    /// Page-locked host memory (RAM the card can read and write directly).
    struct Pinned {
        d: &'static sys::Driver,
        ptr: *mut f32,
        len: usize,
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            // Safety: we own this allocation; the context is current.
            unsafe {
                let _ = (self.d.mem_free)(self.ptr);
            }
        }
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            // Safety: we own this allocation; the context is current.
            unsafe {
                let _ = (self.d.free_host)(self.ptr as *mut c_void);
            }
        }
    }

    fn new_pinned(d: &'static sys::Driver, len: usize) -> Result<Pinned, String> {
        let bytes = len.max(1) * 4;
        let mut p: *mut c_void = std::ptr::null_mut();
        // Safety: valid out pointer and size.
        let r = unsafe { (d.host_alloc)(&mut p, bytes, 0) };
        if r != sys::CUDA_SUCCESS || p.is_null() {
            return Err(format!("cuMemHostAlloc failed: {r}"));
        }
        Ok(Pinned { d, ptr: p as *mut f32, len })
    }

    /// One GPU training worker for the NX Attention model.
    ///
    /// It keeps its own copy of the weights, a gradient buffer and all
    /// activation buffers for batches of up to `max_b` sequences, each up to
    /// `max_t` tokens. Call `begin_batch`, then `forward_backward_batch` (or
    /// `forward_backward` for one sequence), then `end_batch`.
    pub struct GpuAttn {
        d: &'static sys::Driver,
        #[allow(dead_code)]
        module: sys::CUmodule,
        funcs: HashMap<&'static str, sys::CUfunction>,
        stream: sys::CUstream,
        cfg: AttnConfig,
        params: usize,
        tmax: usize,
        bmax: usize,
        w_dev: DevBuf,
        g_dev: DevBuf,
        w_stage: Pinned,
        g_stage: Pinned,
        ids_in: DevBuf,
        ids_tgt: DevBuf,
        rowloss: DevBuf,
        rowinvt: DevBuf,
        /// a_x[0] is the embedding input, a_x[l+1] the output of layer l.
        a_x: Vec<DevBuf>,
        a_xn: Vec<DevBuf>,
        a_q: Vec<DevBuf>,
        a_k: Vec<DevBuf>,
        a_v: Vec<DevBuf>,
        a_probs: Vec<DevBuf>,
        a_o: Vec<DevBuf>,
        a_x2: Vec<DevBuf>,
        a_xn2: Vec<DevBuf>,
        a_pre: Vec<DevBuf>,
        a_h: Vec<DevBuf>,
        a_inv_attn: Vec<DevBuf>,
        a_inv_ffn: Vec<DevBuf>,
        xf: DevBuf,
        inv_final: DevBuf,
        logits: DevBuf,
        dlogit: DevBuf,
        dx: DevBuf,
        dx2: DevBuf,
        dh: DevBuf,
        dpre: DevBuf,
        dxn2: DevBuf,
        do_all: DevBuf,
        dq: DevBuf,
        dk: DevBuf,
        dv: DevBuf,
        dsbuf: DevBuf,
        dxn: DevBuf,
        dxf: DevBuf,
    }

    const KERNELS: &[&str] = &[
        "k_zero",
        "k_add_inplace",
        "k_copy",
        "k_gelu_fwd",
        "k_gelu_bwd",
        "k_embed_gather",
        "k_embed_scatter",
        "k_gemm_nt",
        "k_gemm_nn_acc",
        "k_gemm_tn_acc",
        "k_rmsnorm_fwd",
        "k_rmsnorm_bwd",
        "k_rope",
        "k_attn_fwd",
        "k_attn_bwd_ds",
        "k_attn_bwd_dkdv",
        "k_softmax_ce",
    ];

    fn cubin() -> &'static [u8] {
        include_bytes!("nx_gpu.cubin")
    }

    #[inline]
    fn ceil16(x: usize) -> u32 {
        ((x + 15) / 16) as u32
    }

    impl GpuAttn {
        /// Make a GPU worker for this model shape, batches up to `max_b`
        /// sequences of up to `max_t` tokens. `None` = no card / no driver / error.
        pub fn new(cfg: &AttnConfig, max_t: usize, max_b: usize) -> Option<GpuAttn> {
            let (t, b) = (max_t.max(4), max_b.max(1));
            Self::try_new(cfg, t, b)
                .map_err(|e| {
                    let mib = Self::needed_bytes(cfg, t, b) >> 20;
                    eprintln!("GPU disabled: {e} (T={t}, B={b} needs about {mib} MiB)");
                })
                .ok()
        }

        /// Card memory used by all buffers of this shape, in bytes.
        pub fn needed_bytes(cfg: &AttnConfig, tmax: usize, bmax: usize) -> usize {
            let rows = bmax * tmax;
            let td = rows * cfg.d;
            let tff = rows * cfg.ff;
            let probs = bmax * cfg.heads * tmax * tmax;
            let shared = 2 * cfg.n_params()
                + 5 * rows
                + 11 * td // ten scratch buffers and a_x[0]
                + 2 * rows * cfg.v
                + 2 * tff
                + probs;
            let per_layer = 8 * td + probs + 2 * tff + 2 * rows;
            (shared + cfg.layers * per_layer) * 4
        }

        fn try_new(cfg: &AttnConfig, tmax: usize, bmax: usize) -> Result<GpuAttn, String> {
            let d = sys::driver().ok_or("no CUDA driver or device")?;
            // Safety: driver is loaded; make its context current on this thread.
            unsafe {
                (d.ctx_set_current)(d.ctx);
            }
            let mut module: sys::CUmodule = std::ptr::null_mut();
            // Safety: the cubin bytes stay alive for the whole program.
            let r = unsafe { (d.module_load_data)(&mut module, cubin().as_ptr() as *const c_void) };
            if r != sys::CUDA_SUCCESS {
                return Err(format!("cuModuleLoadData failed: {r}"));
            }
            let mut funcs = HashMap::new();
            for &name in KERNELS {
                let cn = format!("{name}\0");
                let mut f: sys::CUfunction = std::ptr::null_mut();
                let r = unsafe { (d.module_get_function)(&mut f, module, cn.as_ptr() as *const i8) };
                if r != sys::CUDA_SUCCESS || f.is_null() {
                    return Err(format!("kernel {name} not found: {r}"));
                }
                funcs.insert(name, f);
            }
            let mut stream: sys::CUstream = std::ptr::null_mut();
            let r = unsafe { (d.stream_create)(&mut stream, 0) };
            if r != sys::CUDA_SUCCESS || stream.is_null() {
                return Err(format!("cuStreamCreate failed: {r}"));
            }
            let alloc = |n: usize| -> Result<DevBuf, String> {
                let bytes = n.max(1) * 4;
                let mut p: u64 = 0;
                // Safety: valid out pointer and size.
                let r = unsafe { (d.mem_alloc)(&mut p, bytes) };
                if r != sys::CUDA_SUCCESS || p == 0 {
                    return Err(format!("cuMemAlloc {bytes} bytes failed: {r}"));
                }
                Ok(DevBuf { d, ptr: p, len: n })
            };
            let params = cfg.n_params();
            let v = cfg.v;
            let dim = cfg.d;
            let ff = cfg.ff;
            let heads = cfg.heads;
            let layers = cfg.layers;
            // Biggest batch: bmax rows of tmax tokens = rows rows.
            let rows = bmax * tmax;
            let td = rows * dim;
            let tff = rows * ff;
            let probs = bmax * heads * tmax * tmax;
            let mut g = GpuAttn {
                d,
                module,
                funcs,
                stream,
                cfg: *cfg,
                params,
                tmax,
                bmax,
                w_dev: alloc(params)?,
                g_dev: alloc(params)?,
                w_stage: new_pinned(d, params)?,
                g_stage: new_pinned(d, params)?,
                ids_in: alloc(rows)?,
                ids_tgt: alloc(rows)?,
                rowloss: alloc(rows)?,
                rowinvt: alloc(rows)?,
                a_x: Vec::new(),
                a_xn: Vec::new(),
                a_q: Vec::new(),
                a_k: Vec::new(),
                a_v: Vec::new(),
                a_probs: Vec::new(),
                a_o: Vec::new(),
                a_x2: Vec::new(),
                a_xn2: Vec::new(),
                a_pre: Vec::new(),
                a_h: Vec::new(),
                a_inv_attn: Vec::new(),
                a_inv_ffn: Vec::new(),
                xf: alloc(td)?,
                inv_final: alloc(rows)?,
                logits: alloc(rows * v)?,
                dlogit: alloc(rows * v)?,
                dx: alloc(td)?,
                dx2: alloc(td)?,
                dh: alloc(tff)?,
                dpre: alloc(tff)?,
                dxn2: alloc(td)?,
                do_all: alloc(td)?,
                dq: alloc(td)?,
                dk: alloc(td)?,
                dv: alloc(td)?,
                dsbuf: alloc(probs)?,
                dxn: alloc(td)?,
                dxf: alloc(td)?,
            };
            for _ in 0..=layers {
                g.a_x.push(alloc(td)?);
            }
            for _ in 0..layers {
                g.a_xn.push(alloc(td)?);
                g.a_q.push(alloc(td)?);
                g.a_k.push(alloc(td)?);
                g.a_v.push(alloc(td)?);
                g.a_probs.push(alloc(probs)?);
                g.a_o.push(alloc(td)?);
                g.a_x2.push(alloc(td)?);
                g.a_xn2.push(alloc(td)?);
                g.a_pre.push(alloc(tff)?);
                g.a_h.push(alloc(tff)?);
                g.a_inv_attn.push(alloc(rows)?);
                g.a_inv_ffn.push(alloc(rows)?);
            }
            Ok(g)
        }

        /// Copy the host weights to the card and zero the card gradient.
        pub fn begin_batch(&mut self, w_host: &[f32]) -> Result<(), String> {
            if w_host.len() != self.params {
                return Err(format!("weights {} != params {}", w_host.len(), self.params));
            }
            let bytes = self.params * 4;
            // Safety: pinned buffer is `params` floats; w_host has `params` floats.
            unsafe {
                std::ptr::copy_nonoverlapping(w_host.as_ptr(), self.w_stage.ptr, self.params);
                let r = (self.d.memcpy_h2d_async)(
                    self.w_dev.ptr,
                    self.w_stage.ptr as *const c_void,
                    bytes,
                    self.stream,
                );
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("weights upload failed: {r}"));
                }
            }
            self.zero(self.g_dev.ptr, self.params)
        }

        /// Forward and backward for one sequence. Adds the gradient into the
        /// card gradient buffer. Returns the sum of negative log probabilities.
        pub fn forward_backward(&mut self, inputs: &[usize], targets: &[usize]) -> Result<f64, String> {
            self.forward_backward_batch(&[(inputs, targets)])
        }

        /// Forward and backward for several sequences in ONE set of launches.
        /// Each sequence uses its own 1/len scale; the loss is the sum of
        /// negative log probabilities over all real tokens.
        pub fn forward_backward_batch(&mut self, seqs: &[(&[usize], &[usize])]) -> Result<f64, String> {
            if seqs.is_empty() {
                return Ok(0.0);
            }
            let b = seqs.len();
            if b > self.bmax {
                return Err(format!("gpu batch {b} is more than max {}", self.bmax));
            }
            let mut lens = vec![0usize; b];
            let mut longest = 0usize;
            for (i, (inp, tgt)) in seqs.iter().enumerate() {
                let len = inp.len().min(tgt.len());
                lens[i] = len;
                if len > longest {
                    longest = len;
                }
            }
            if longest == 0 {
                return Ok(0.0);
            }
            if longest > self.tmax {
                return Err(format!("sequence {longest} longer than GPU max {}", self.tmax));
            }
            self.forward_backward_b(&lens, seqs, longest)
        }

        /// `lens[s]` = real tokens of sequence `s`; `t` = padded length of all.
        fn forward_backward_b(
            &mut self,
            lens: &[usize],
            seqs: &[(&[usize], &[usize])],
            t: usize,
        ) -> Result<f64, String> {
            let cfg = self.cfg;
            let v = cfg.v;
            let d = cfg.d;
            let ff = cfg.ff;
            let heads = cfg.heads;
            let dh = cfg.dh();
            let scale = 1.0 / (dh as f32).sqrt();
            let b = seqs.len();
            let rows = b * t;
            let rowsd = rows * d;
            let rowsff = rows * ff;
            let attn_blocks = (b * heads * t) as u32;
            // Threads per attention block: a power of two, at most 128 (the
            // kernels reserve 128 floats of shared memory for the reduction).
            // NX_ATTN_TPB overrides it for benchmarking.
            let attn_tpb = std::env::var("NX_ATTN_TPB")
                .ok()
                .and_then(|x| x.parse::<u32>().ok())
                .filter(|n| n.is_power_of_two() && *n <= 128)
                .unwrap_or_else(|| dh.next_power_of_two().clamp(32, 128) as u32);
            let rows32 = rows as i32;
            let di32 = d as i32;
            let v32 = v as i32;
            let heads32 = heads as i32;
            let dh32 = dh as i32;
            let t32 = rowsff as i32;

            // Host staging: ids (pad 0), targets (pad -1), per-row 1/len.
            let mut h_in = vec![0i32; rows];
            let mut h_tgt = vec![-1i32; rows];
            let mut h_invt = vec![0.0f32; rows];
            for (s, ((inp, tgt), &len)) in seqs.iter().zip(lens.iter()).enumerate() {
                let base = s * t;
                for i in 0..len {
                    h_in[base + i] = (inp[i] % v) as i32;
                    h_tgt[base + i] = (tgt[i] % v) as i32;
                    h_invt[base + i] = 1.0 / len as f32;
                }
            }
            // Async copies on our stream: the kernels below run after them.
            unsafe {
                let r = (self.d.memcpy_h2d_async)(
                    self.ids_in.ptr,
                    h_in.as_ptr() as *const c_void,
                    rows * 4,
                    self.stream,
                );
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("ids upload failed: {r}"));
                }
                let r = (self.d.memcpy_h2d_async)(
                    self.ids_tgt.ptr,
                    h_tgt.as_ptr() as *const c_void,
                    rows * 4,
                    self.stream,
                );
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("targets upload failed: {r}"));
                }
                let r = (self.d.memcpy_h2d_async)(
                    self.rowinvt.ptr,
                    h_invt.as_ptr() as *const c_void,
                    rows * 4,
                    self.stream,
                );
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("scale upload failed: {r}"));
                }
            }
            let w = self.w_dev.ptr;
            let g = self.g_dev.ptr;
            let emb = w;

            // ---- forward ----
            let mut p_ids = self.ids_in.ptr;
            let mut p_gembsrc = emb;
            let mut p_x = self.a_x[0].ptr;
            let mut a_tt = rows32;
            let mut a_dd = di32;
            self.launch("k_embed_gather", ceil16(rowsd), 1, 1, 128, 1, 1, 0, &mut [
                arg(&mut p_gembsrc), arg(&mut p_ids), arg(&mut p_x), arg(&mut a_tt), arg(&mut a_dd),
            ])?;

            for l in 0..cfg.layers {
                let base = cfg.layer_base(l) as u64;
                let r_attn = w + (base + cfg.o_attn_norm() as u64) * 4;
                let wq = w + (base + cfg.o_wq() as u64) * 4;
                let wk = w + (base + cfg.o_wk() as u64) * 4;
                let wv = w + (base + cfg.o_wv() as u64) * 4;
                let wo = w + (base + cfg.o_wo() as u64) * 4;
                let r_ffn = w + (base + cfg.o_ffn_norm() as u64) * 4;
                let w1 = w + (base + cfg.o_w1() as u64) * 4;
                let w2 = w + (base + cfg.o_w2() as u64) * 4;
                let x_in = self.a_x[l].ptr;
                // RMSNorm before attention.
                self.rmsnorm_fwd(x_in, r_attn, self.a_xn[l].ptr, self.a_inv_attn[l].ptr, rows)?;
                // Q, K, V for all rows.
                self.gemm_nt(self.a_xn[l].ptr, wq, self.a_q[l].ptr, rows, d, d)?;
                self.gemm_nt(self.a_xn[l].ptr, wk, self.a_k[l].ptr, rows, d, d)?;
                self.gemm_nt(self.a_xn[l].ptr, wv, self.a_v[l].ptr, rows, d, d)?;
                self.rope(self.a_q[l].ptr, rows, t, false)?;
                self.rope(self.a_k[l].ptr, rows, t, false)?;
                // Causal attention, one block per (sequence, head, query).
                let mut p_q = self.a_q[l].ptr;
                let mut p_k = self.a_k[l].ptr;
                let mut p_v = self.a_v[l].ptr;
                let mut p_probs = self.a_probs[l].ptr;
                let mut p_o = self.a_o[l].ptr;
                let mut a_sc = scale;
                let mut a_t = t as i32;
                let sh = ((t + 128) * 4) as u32;
                self.launch("k_attn_fwd", attn_blocks, 1, 1, attn_tpb, 1, 1, sh, &mut [
                    arg(&mut p_q), arg(&mut p_k), arg(&mut p_v), arg(&mut p_probs), arg(&mut p_o),
                    arg(&mut a_t), arg(&mut a_dd), arg(&mut heads32.clone()), arg(&mut dh32.clone()),
                    arg(&mut a_sc),
                ])?;
                // Output mix + residual.
                self.gemm_nt(self.a_o[l].ptr, wo, self.a_x2[l].ptr, rows, d, d)?;
                self.add_inplace(self.a_x2[l].ptr, x_in, rowsd)?;
                // Feed-forward.
                self.rmsnorm_fwd(self.a_x2[l].ptr, r_ffn, self.a_xn2[l].ptr, self.a_inv_ffn[l].ptr, rows)?;
                self.gemm_nt(self.a_xn2[l].ptr, w1, self.a_pre[l].ptr, rows, ff, d)?;
                let mut p_h = self.a_h[l].ptr;
                let mut p_pre = self.a_pre[l].ptr;
                let mut a_n = t32;
                self.launch("k_gelu_fwd", div_up(rowsff, 128) as u32, 1, 1, 128, 1, 1, 0, &mut [
                    arg(&mut p_h), arg(&mut p_pre), arg(&mut a_n),
                ])?;
                self.gemm_nt(self.a_h[l].ptr, w2, self.a_x[l + 1].ptr, rows, d, ff)?;
                self.add_inplace(self.a_x[l + 1].ptr, self.a_x2[l].ptr, rowsd)?;
            }
            // Final norm and logits.
            let r_final = w + (cfg.o_final_norm() as u64) * 4;
            self.rmsnorm_fwd(self.a_x[cfg.layers].ptr, r_final, self.xf.ptr, self.inv_final.ptr, rows)?;
            self.gemm_nt(self.xf.ptr, emb, self.logits.ptr, rows, v, d)?;
            let mut p_logits = self.logits.ptr;
            let mut p_tgt = self.ids_tgt.ptr;
            let mut p_invt = self.rowinvt.ptr;
            let mut p_dlogit = self.dlogit.ptr;
            let mut p_rowloss = self.rowloss.ptr;
            let mut a_rows = rows32;
            let mut a_vv = v32;
            self.launch("k_softmax_ce", rows as u32, 1, 1, 128, 1, 1, 128 * 4, &mut [
                arg(&mut p_logits), arg(&mut p_tgt), arg(&mut p_invt), arg(&mut p_dlogit),
                arg(&mut p_rowloss), arg(&mut a_rows), arg(&mut a_vv),
            ])?;

            // ---- backward ----
            self.zero(self.dxf.ptr, rowsd)?;
            self.gemm_nn_acc(self.dlogit.ptr, emb, self.dxf.ptr, rows, v, d)?;
            self.gemm_tn_acc(self.dlogit.ptr, self.xf.ptr, g, rows, v, d)?;
            self.zero(self.dx.ptr, rowsd)?;
            let inv_final = self.inv_final.ptr;
            self.rmsnorm_bwd(self.a_x[cfg.layers].ptr, r_final, inv_final, self.dxf.ptr, self.dx.ptr, g + cfg.o_final_norm() as u64 * 4, rows)?;

            for l in (0..cfg.layers).rev() {
                let base = cfg.layer_base(l) as u64;
                let r_attn = w + (base + cfg.o_attn_norm() as u64) * 4;
                let wq = w + (base + cfg.o_wq() as u64) * 4;
                let wk = w + (base + cfg.o_wk() as u64) * 4;
                let wv = w + (base + cfg.o_wv() as u64) * 4;
                let wo = w + (base + cfg.o_wo() as u64) * 4;
                let r_ffn = w + (base + cfg.o_ffn_norm() as u64) * 4;
                let w1 = w + (base + cfg.o_w1() as u64) * 4;
                let w2 = w + (base + cfg.o_w2() as u64) * 4;
                // dx holds the gradient of the layer output.
                self.copy(self.dx2.ptr, self.dx.ptr, rowsd)?;
                // Feed-forward backward.
                self.zero(self.dh.ptr, rowsff)?;
                self.gemm_nn_acc(self.dx.ptr, w2, self.dh.ptr, rows, d, ff)?;
                let mut p_dpre = self.dpre.ptr;
                let mut p_dh = self.dh.ptr;
                let mut p_pre = self.a_pre[l].ptr;
                let mut a_n = t32;
                self.launch("k_gelu_bwd", div_up(rowsff, 128) as u32, 1, 1, 128, 1, 1, 0, &mut [
                    arg(&mut p_dpre), arg(&mut p_dh), arg(&mut p_pre), arg(&mut a_n),
                ])?;
                self.gemm_tn_acc(self.dx.ptr, self.a_h[l].ptr, g + (base + cfg.o_w2() as u64) * 4, rows, d, ff)?;
                self.gemm_tn_acc(self.dpre.ptr, self.a_xn2[l].ptr, g + (base + cfg.o_w1() as u64) * 4, rows, ff, d)?;
                self.zero(self.dxn2.ptr, rowsd)?;
                self.gemm_nn_acc(self.dpre.ptr, w1, self.dxn2.ptr, rows, ff, d)?;
                let inv_ffn = self.a_inv_ffn[l].ptr;
                self.rmsnorm_bwd(self.a_x2[l].ptr, r_ffn, inv_ffn, self.dxn2.ptr, self.dx2.ptr, g + (base + cfg.o_ffn_norm() as u64) * 4, rows)?;
                // Attention backward.
                self.zero(self.do_all.ptr, rowsd)?;
                self.gemm_nn_acc(self.dx2.ptr, wo, self.do_all.ptr, rows, d, d)?;
                self.gemm_tn_acc(self.dx2.ptr, self.a_o[l].ptr, g + (base + cfg.o_wo() as u64) * 4, rows, d, d)?;
                let mut p_do = self.do_all.ptr;
                let mut p_probs = self.a_probs[l].ptr;
                let p_v = self.a_v[l].ptr;
                let p_k = self.a_k[l].ptr;
                let mut p_q = self.a_q[l].ptr;
                let mut p_dq = self.dq.ptr;
                let mut p_ds = self.dsbuf.ptr;
                let a_sc = scale;
                let a_t = t as i32;
                let sh_ds = ((2 * t + 128) * 4) as u32;
                self.launch("k_attn_bwd_ds", attn_blocks, 1, 1, attn_tpb, 1, 1, sh_ds, &mut [
                    arg(&mut p_do.clone()), arg(&mut p_probs.clone()), arg(&mut p_v.clone()),
                    arg(&mut p_k.clone()), arg(&mut p_dq), arg(&mut p_ds.clone()),
                    arg(&mut a_t.clone()), arg(&mut a_dd.clone()), arg(&mut heads32.clone()),
                    arg(&mut dh32.clone()), arg(&mut a_sc.clone()),
                ])?;
                let mut p_dk = self.dk.ptr;
                let mut p_dv = self.dv.ptr;
                self.launch("k_attn_bwd_dkdv", attn_blocks, 1, 1, attn_tpb, 1, 1, 0, &mut [
                    arg(&mut p_do), arg(&mut p_probs), arg(&mut p_ds), arg(&mut p_q),
                    arg(&mut p_dk), arg(&mut p_dv), arg(&mut a_t.clone()), arg(&mut a_dd.clone()),
                    arg(&mut heads32.clone()), arg(&mut dh32.clone()), arg(&mut a_sc.clone()),
                ])?;
                self.rope(self.dq.ptr, rows, t, true)?;
                self.rope(self.dk.ptr, rows, t, true)?;
                self.zero(self.dxn.ptr, rowsd)?;
                self.gemm_nn_acc(self.dq.ptr, wq, self.dxn.ptr, rows, d, d)?;
                self.gemm_nn_acc(self.dk.ptr, wk, self.dxn.ptr, rows, d, d)?;
                self.gemm_nn_acc(self.dv.ptr, wv, self.dxn.ptr, rows, d, d)?;
                self.gemm_tn_acc(self.dq.ptr, self.a_xn[l].ptr, g + (base + cfg.o_wq() as u64) * 4, rows, d, d)?;
                self.gemm_tn_acc(self.dk.ptr, self.a_xn[l].ptr, g + (base + cfg.o_wk() as u64) * 4, rows, d, d)?;
                self.gemm_tn_acc(self.dv.ptr, self.a_xn[l].ptr, g + (base + cfg.o_wv() as u64) * 4, rows, d, d)?;
                let inv_attn = self.a_inv_attn[l].ptr;
                self.rmsnorm_bwd(self.a_x[l].ptr, r_attn, inv_attn, self.dxn.ptr, self.dx2.ptr, g + (base + cfg.o_attn_norm() as u64) * 4, rows)?;
                self.copy(self.dx.ptr, self.dx2.ptr, rowsd)?;
            }
            // Token table gradient of the input tokens.
            let mut p_dx = self.dx.ptr;
            let mut p_ids = self.ids_in.ptr;
            let mut p_emb = g;
            let mut a_tt = rows32;
            let mut a_dd = di32;
            self.launch("k_embed_scatter", div_up(rowsd, 128) as u32, 1, 1, 128, 1, 1, 0, &mut [
                arg(&mut p_dx), arg(&mut p_ids), arg(&mut p_emb), arg(&mut a_tt), arg(&mut a_dd),
            ])?;

            // Read the per-row losses and sum them on the host.
            let mut rowloss = vec![0.0f32; rows];
            // Safety: buffer holds `rows` floats; rowloss has `rows` floats.
            let r = unsafe {
                (self.d.memcpy_d2h)(
                    rowloss.as_mut_ptr() as *mut c_void,
                    self.rowloss.ptr,
                    rows * 4,
                )
            };
            if r != sys::CUDA_SUCCESS {
                return Err(format!("loss download failed: {r}"));
            }
            Ok(rowloss.iter().map(|&x| x as f64).sum())
        }

        /// Wait for the card and copy the accumulated gradient to `g_host`.
        pub fn end_batch(&mut self, g_host: &mut [f32]) -> Result<(), String> {
            if g_host.len() != self.params {
                return Err(format!("grad {} != params {}", g_host.len(), self.params));
            }
            let bytes = self.params * 4;
            // Safety: buffers are `params` floats and the stream is ours.
            unsafe {
                let r = (self.d.memcpy_d2h_async)(
                    self.g_stage.ptr as *mut c_void,
                    self.g_dev.ptr,
                    bytes,
                    self.stream,
                );
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("grad download failed: {r}"));
                }
                let r = (self.d.stream_sync)(self.stream);
                if r != sys::CUDA_SUCCESS {
                    return Err(format!("stream sync failed: {r}"));
                }
                std::ptr::copy_nonoverlapping(self.g_stage.ptr, g_host.as_mut_ptr(), self.params);
            }
            Ok(())
        }

        /// One complete update for one sequence: weights in, gradient out.
        pub fn step(&mut self, w: &[f32], inputs: &[usize], targets: &[usize], g: &mut [f32]) -> Result<f64, String> {
            self.begin_batch(w)?;
            let loss = self.forward_backward(inputs, targets)?;
            self.end_batch(g)?;
            Ok(loss)
        }

        // ---- small launch helpers ----

        fn launch(&self, name: &str, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, sh: u32, args: &mut [*mut c_void]) -> Result<(), String> {
            let f = *self.funcs.get(name).ok_or_else(|| format!("kernel {name} missing"))?;
            // Safety: grid/block fit, args point to live locals, stream is ours.
            let r = unsafe {
                (self.d.launch)(f, gx, gy, gz, bx, by, bz, sh, self.stream, args.as_mut_ptr(), std::ptr::null_mut())
            };
            if r != sys::CUDA_SUCCESS {
                return Err(format!("launch {name} failed: {r}"));
            }
            Ok(())
        }

        fn zero(&self, p: u64, n: usize) -> Result<(), String> {
            let mut a = p;
            let mut n32 = n as i32;
            self.launch("k_zero", div_up(n, 128).max(1) as u32, 1, 1, 128, 1, 1, 0, &mut [arg(&mut a), arg(&mut n32)])
        }

        fn add_inplace(&self, a: u64, b: u64, n: usize) -> Result<(), String> {
            let mut pa = a;
            let mut pb = b;
            let mut n32 = n as i32;
            self.launch("k_add_inplace", div_up(n, 128).max(1) as u32, 1, 1, 128, 1, 1, 0, &mut [arg(&mut pa), arg(&mut pb), arg(&mut n32)])
        }

        fn copy(&self, dst: u64, src: u64, n: usize) -> Result<(), String> {
            let mut pd = dst;
            let mut ps = src;
            let mut n32 = n as i32;
            self.launch("k_copy", div_up(n, 128).max(1) as u32, 1, 1, 128, 1, 1, 0, &mut [arg(&mut pd), arg(&mut ps), arg(&mut n32)])
        }

        fn gemm_nt(&self, a: u64, w: u64, c: u64, t: usize, out_n: usize, in_n: usize) -> Result<(), String> {
            let mut pa = a;
            let mut pw = w;
            let mut pc = c;
            let mut pt = t as i32;
            let mut po = out_n as i32;
            let mut pi = in_n as i32;
            self.launch("k_gemm_nt", ceil16(out_n), ceil16(t), 1, 16, 16, 1, 0, &mut [
                arg(&mut pa), arg(&mut pw), arg(&mut pc), arg(&mut pt), arg(&mut po), arg(&mut pi),
            ])
        }

        fn gemm_nn_acc(&self, a: u64, w: u64, c: u64, t: usize, out_n: usize, in_n: usize) -> Result<(), String> {
            let mut pa = a;
            let mut pw = w;
            let mut pc = c;
            let mut pt = t as i32;
            let mut po = out_n as i32;
            let mut pi = in_n as i32;
            self.launch("k_gemm_nn_acc", ceil16(in_n), ceil16(t), 1, 16, 16, 1, 0, &mut [
                arg(&mut pa), arg(&mut pw), arg(&mut pc), arg(&mut pt), arg(&mut po), arg(&mut pi),
            ])
        }

        fn gemm_tn_acc(&self, dy: u64, x: u64, gw: u64, t: usize, out_n: usize, in_n: usize) -> Result<(), String> {
            let mut pdy = dy;
            let mut px = x;
            let mut pgw = gw;
            let mut pt = t as i32;
            let mut po = out_n as i32;
            let mut pi = in_n as i32;
            self.launch("k_gemm_tn_acc", ceil16(in_n), ceil16(out_n), 1, 16, 16, 1, 0, &mut [
                arg(&mut pdy), arg(&mut px), arg(&mut pgw), arg(&mut pt), arg(&mut po), arg(&mut pi),
            ])
        }

        fn rmsnorm_fwd(&self, x: u64, r: u64, y: u64, inv: u64, t: usize) -> Result<(), String> {
            let mut px = x;
            let mut pr = r;
            let mut py = y;
            let mut pinv = inv;
            let mut pt = t as i32;
            let mut pd = self.cfg.d as i32;
            let mut peps = self.cfg.eps;
            self.launch("k_rmsnorm_fwd", t as u32, 1, 1, 128, 1, 1, 128 * 4, &mut [
                arg(&mut px), arg(&mut pr), arg(&mut py), arg(&mut pinv), arg(&mut pt), arg(&mut pd), arg(&mut peps),
            ])
        }

        fn rmsnorm_bwd(&self, x: u64, r: u64, inv: u64, dy: u64, dx: u64, dr: u64, t: usize) -> Result<(), String> {
            let mut px = x;
            let mut pr = r;
            let mut pinv = inv;
            let mut pdy = dy;
            let mut pdx = dx;
            let mut pdr = dr;
            let mut pt = t as i32;
            let mut pd = self.cfg.d as i32;
            self.launch("k_rmsnorm_bwd", t as u32, 1, 1, 128, 1, 1, 128 * 4, &mut [
                arg(&mut px), arg(&mut pr), arg(&mut pinv), arg(&mut pdy), arg(&mut pdx), arg(&mut pdr), arg(&mut pt), arg(&mut pd),
            ])
        }

        /// RoPE over `rows` rows; the position resets every `seqlen` rows.
        fn rope(&self, x: u64, rows: usize, seqlen: usize, reverse: bool) -> Result<(), String> {
            let cfg = self.cfg;
            let dh = cfg.dh();
            let total = rows * cfg.heads * (dh / 2);
            let mut px = x;
            let mut prows = rows as i32;
            let mut pt = seqlen as i32;
            let mut pd = cfg.d as i32;
            let mut ph = cfg.heads as i32;
            let mut pdh = dh as i32;
            let mut pbase = cfg.rope_base;
            let mut prev = if reverse { 1i32 } else { 0i32 };
            self.launch("k_rope", div_up(total, 128).max(1) as u32, 1, 1, 128, 1, 1, 0, &mut [
                arg(&mut px), arg(&mut prows), arg(&mut pt), arg(&mut pd), arg(&mut ph), arg(&mut pdh), arg(&mut pbase), arg(&mut prev),
            ])
        }
    }

    impl Drop for GpuAttn {
        fn drop(&mut self) {
            // Safety: free our own device buffers, stream and pinned memory.
            unsafe {
                (self.d.ctx_set_current)(self.d.ctx);
                let _ = (self.d.stream_sync)(self.stream);
                let _ = (self.d.stream_destroy)(self.stream);
                // Buffers free themselves after this (the stream is idle now).
            }
        }
    }

    #[inline]
    fn arg<T>(v: &mut T) -> *mut c_void {
        v as *mut T as *mut c_void
    }

    #[inline]
    fn div_up(a: usize, b: usize) -> usize {
        (a + b - 1) / b
    }
}

#[cfg(windows)]
pub use imp::GpuAttn;

#[cfg(not(windows))]
pub struct GpuAttn;

#[cfg(not(windows))]
impl GpuAttn {
    pub fn new(_cfg: &AttnConfig, _max_t: usize, _max_b: usize) -> Option<GpuAttn> {
        None
    }
}
