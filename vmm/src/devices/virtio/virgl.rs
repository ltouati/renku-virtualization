// SPDX-License-Identifier: MIT
//! Runtime `dlopen` wrapper around `libvirglrenderer.so` for VirtIO-GPU 3D (VirGL).
//!
//! Loading `libvirglrenderer.so` dynamically keeps `vmm` and CI builds free of a hard
//! link-time dependency on `virglrenderer` while automatically enabling full OpenGL /
//! Gallium 3D acceleration whenever `libvirglrenderer.so` is present on the RenkuOS host.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

pub const VIRGL_RENDERER_USE_EGL: c_int = 1 << 0;
pub const VIRGL_RENDERER_USE_SURFACELESS: c_int = 1 << 3;
pub const VIRGL_RENDERER_USE_GLES: c_int = 1 << 4;

pub const VIRGL_CAPSET_VIRGL: u32 = 1;
pub const VIRGL_CAPSET_VIRGL2: u32 = 2;

pub const PIPE_TEXTURE_2D: u32 = 2;
pub const VIRGL_RES_BIND_SAMPLER_VIEW: u32 = 1 << 3;
pub const VIRGL_RES_BIND_SCANOUT: u32 = 1 << 18;

// Gallium/VirGL pixel formats matching VirtIO-GPU 2D formats
pub const VIRGL_FORMAT_B8G8R8A8_UNORM: u32 = 1;
pub const VIRGL_FORMAT_B8G8R8X8_UNORM: u32 = 2;
pub const VIRGL_FORMAT_R8G8B8A8_UNORM: u32 = 67;
pub const VIRGL_FORMAT_R8G8B8X8_UNORM: u32 = 68;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VirglResourceCreateArgs {
    pub handle: u32,
    pub target: u32,
    pub format: u32,
    pub bind: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_size: u32,
    pub last_level: u32,
    pub nr_samples: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VirglBox {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub w: u32,
    pub h: u32,
    pub d: u32,
}

#[repr(C)]
struct VirglRendererCallbacks {
    version: c_int,
    write_fence: Option<unsafe extern "C" fn(*mut c_void, u32)>,
    create_gl_context: Option<unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> *mut c_void>,
    destroy_gl_context: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    make_current: Option<unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> c_int>,
    get_drm_fd: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    write_context_fence: Option<unsafe extern "C" fn(*mut c_void, u32, u32, u64)>,
    get_server_fd: Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>,
    get_egl_display: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
}

/// Abstract 3D VirGL backend (implemented by `DynVirglBackend` via `dlopen` and mocked in tests).
pub trait VirglBackend: Send {
    fn get_capset_info(&mut self, capset_id: u32) -> (u32, u32);
    fn fill_caps(&mut self, capset_id: u32, version: u32, out: &mut [u8]);
    fn resource_create(&mut self, args: VirglResourceCreateArgs) -> Result<(), i32>;
    fn resource_unref(&mut self, res_id: u32);
    fn resource_attach_iov(&mut self, res_id: u32, iovs: &[libc::iovec]) -> Result<(), i32>;
    fn resource_detach_iov(&mut self, res_id: u32);
    fn context_create(&mut self, ctx_id: u32, name: &[u8]) -> Result<(), i32>;
    fn context_destroy(&mut self, ctx_id: u32);
    fn ctx_attach_resource(&mut self, ctx_id: u32, res_id: u32);
    fn ctx_detach_resource(&mut self, ctx_id: u32, res_id: u32);
    #[allow(clippy::too_many_arguments)]
    fn transfer_write_iov(
        &mut self,
        res_id: u32,
        ctx_id: u32,
        level: u32,
        stride: u32,
        layer_stride: u32,
        bx: VirglBox,
        offset: u64,
    ) -> Result<(), i32>;
    #[allow(clippy::too_many_arguments)]
    fn transfer_read_iov(
        &mut self,
        res_id: u32,
        ctx_id: u32,
        level: u32,
        stride: u32,
        layer_stride: u32,
        bx: VirglBox,
        offset: u64,
    ) -> Result<(), i32>;
    fn submit_cmd(&mut self, ctx_id: u32, cmd: &mut [u32]) -> Result<(), i32>;
    fn create_fence(&mut self, fence_id: u32, ctx_id: u32) -> Result<(), i32>;
    fn poll(&mut self);
}

type FnInit = unsafe extern "C" fn(*mut c_void, c_int, *mut VirglRendererCallbacks) -> c_int;
type FnCleanup = unsafe extern "C" fn(*mut c_void);
type FnPoll = unsafe extern "C" fn();
type FnGetCapSet = unsafe extern "C" fn(u32, *mut u32, *mut u32);
type FnFillCaps = unsafe extern "C" fn(u32, u32, *mut c_void);
type FnResourceCreate =
    unsafe extern "C" fn(*mut VirglResourceCreateArgs, *mut libc::iovec, u32) -> c_int;
type FnResourceUnref = unsafe extern "C" fn(u32);
type FnResourceAttachIov = unsafe extern "C" fn(c_int, *mut libc::iovec, c_int) -> c_int;
type FnResourceDetachIov = unsafe extern "C" fn(c_int, *mut *mut libc::iovec, *mut c_int);
type FnContextCreate = unsafe extern "C" fn(u32, u32, *const c_char) -> c_int;
type FnContextDestroy = unsafe extern "C" fn(u32);
type FnCtxAttachResource = unsafe extern "C" fn(c_int, c_int);
type FnCtxDetachResource = unsafe extern "C" fn(c_int, c_int);
type FnTransferWriteIov = unsafe extern "C" fn(
    u32,
    u32,
    c_int,
    u32,
    u32,
    *mut VirglBox,
    u64,
    *mut libc::iovec,
    u32,
) -> c_int;
type FnTransferReadIov = unsafe extern "C" fn(
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut VirglBox,
    u64,
    *mut libc::iovec,
    c_int,
) -> c_int;
type FnSubmitCmd = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type FnCreateFence = unsafe extern "C" fn(c_int, u32) -> c_int;

struct VirglFns {
    init: FnInit,
    cleanup: Option<FnCleanup>,
    poll: FnPoll,
    get_cap_set: FnGetCapSet,
    fill_caps: FnFillCaps,
    resource_create: FnResourceCreate,
    resource_unref: FnResourceUnref,
    resource_attach_iov: FnResourceAttachIov,
    resource_detach_iov: FnResourceDetachIov,
    context_create: FnContextCreate,
    context_destroy: FnContextDestroy,
    ctx_attach_resource: FnCtxAttachResource,
    ctx_detach_resource: FnCtxDetachResource,
    transfer_write_iov: FnTransferWriteIov,
    transfer_read_iov: FnTransferReadIov,
    submit_cmd: FnSubmitCmd,
    create_fence: FnCreateFence,
}

#[repr(C)]
struct VirglRendererGlCtxParam {
    version: c_int,
    shared: bool,
    major_ver: c_int,
    minor_ver: c_int,
    compat_ctx: c_int,
}

const EGL_DEFAULT_DISPLAY: *mut c_void = ptr::null_mut();
const EGL_NO_DISPLAY: *mut c_void = ptr::null_mut();
const EGL_NO_CONTEXT: *mut c_void = ptr::null_mut();
const EGL_NO_SURFACE: *mut c_void = ptr::null_mut();
const EGL_PLATFORM_SURFACELESS_MESA: u32 = 0x31DD;
const EGL_NONE: i32 = 0x3038;
const EGL_WIDTH: i32 = 0x3057;
const EGL_HEIGHT: i32 = 0x3056;
const EGL_SURFACE_TYPE: i32 = 0x3033;
const EGL_PBUFFER_BIT: i32 = 0x0001;
const EGL_RENDERABLE_TYPE: i32 = 0x3040;
const EGL_OPENGL_ES2_BIT: i32 = 0x0004;
const EGL_OPENGL_BIT: i32 = 0x0008;
const EGL_OPENGL_ES_API: u32 = 0x30A0;
const EGL_OPENGL_API: u32 = 0x30A2;
const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x0000_0001;
const EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT: i32 = 0x0000_0002;

type FnEglGetDisplay = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnEglGetPlatformDisplay = unsafe extern "C" fn(u32, *mut c_void, *const isize) -> *mut c_void;
type FnEglInitialize = unsafe extern "C" fn(*mut c_void, *mut i32, *mut i32) -> u32;
type FnEglTerminate = unsafe extern "C" fn(*mut c_void) -> u32;
type FnEglBindApi = unsafe extern "C" fn(u32) -> u32;
type FnEglChooseConfig =
    unsafe extern "C" fn(*mut c_void, *const i32, *mut *mut c_void, i32, *mut i32) -> u32;
type FnEglCreateContext =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *const i32) -> *mut c_void;
type FnEglDestroyContext = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
type FnEglCreatePbufferSurface =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const i32) -> *mut c_void;
type FnEglDestroySurface = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;
type FnEglMakeCurrent =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> u32;

struct EglWinsys {
    egl_handle: *mut c_void,
    display: *mut c_void,
    config: *mut c_void,
    pbuffer: *mut c_void,
    root_ctx: *mut c_void,
    is_gles: bool,
    bind_api: FnEglBindApi,
    create_context: FnEglCreateContext,
    destroy_context: FnEglDestroyContext,
    destroy_surface: FnEglDestroySurface,
    make_current: FnEglMakeCurrent,
    terminate: FnEglTerminate,
}

/// Mesa's full Vulkan 1.4 VirtIO-Venus ICD backed by `renku-venus`'s `vn_renderer_renku.c`.
/// Prefer this over the lightweight `renku_venus_icd.json` shim so Mesa Zink gets full
/// Vulkan 1.3/1.4 support when `VK_ICD_FILENAMES` is not explicitly set by the user.
const RENKU_VENUS_ICD_PATH: &str = "/boot/system/add-ons/vulkan/icd.d/virtio_icd.x86_64.json";

/// `VENUS_FEAT_VIRGL_VENUS` from `renku-venus/include/graphics/venus/venus_protocol.h`.
const VENUS_FEAT_VIRGL_VENUS: u32 = 1 << 0;

/// Wire-compatible layout of `struct venus_rsp_hello` (`venus_protocol.h`).
#[repr(C)]
struct VenusRspHello {
    protocol_version: u32,
    server_features: u32,
    max_contexts: u32,
    vk_api_version: u32,
    vk_driver_version: u32,
    vk_vendor_id: u32,
    vk_device_id: u32,
    vk_device_type: u32,
    device_name: [u8; 128],
    backend_name: [u8; 32],
}

const _: () = {
    assert!(std::mem::size_of::<VenusRspHello>() == 192);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VirglInitStrategy {
    callback_version: c_int,
    use_egl_display_cb: bool,
    flags: c_int,
    label: &'static str,
}

/// Ordered `virgl_renderer_init` strategies.
///
/// Strategy 1 uses `version = 1` with caller-supplied GL context callbacks (`create_gl_context`,
/// `destroy_gl_context`, `make_current`) and no `get_egl_display`, which works even when
/// `libvirglrenderer.so` is built without internal EGL support (as on RenkuOS) while still
/// running on our EGL/Zink/Venus context.
/// Strategy 2 falls back to `version = 4` + `VIRGL_RENDERER_USE_EGL | VIRGL_RENDERER_USE_SURFACELESS`
/// when `has_egl` is true.
fn virgl_init_strategies(has_egl: bool, is_gles: bool) -> Vec<VirglInitStrategy> {
    let gles_flag = if is_gles { VIRGL_RENDERER_USE_GLES } else { 0 };
    let mut strategies = vec![VirglInitStrategy {
        callback_version: 1,
        use_egl_display_cb: false,
        flags: gles_flag,
        label: "caller GL winsys (v1)",
    }];
    if has_egl {
        strategies.push(VirglInitStrategy {
            callback_version: 4,
            use_egl_display_cb: true,
            flags: VIRGL_RENDERER_USE_EGL | VIRGL_RENDERER_USE_SURFACELESS | gles_flag,
            label: "surfaceless EGL (v4)",
        });
    }
    strategies
}

#[derive(Debug, Default, PartialEq, Eq)]
struct VirglEnvPlan {
    vk_icd_filenames: Option<&'static str>,
    renku_venus_socket: Option<String>,
    gallium_driver: Option<&'static str>,
}

fn decide_virgl_env(
    existing_vk_icd: Option<&str>,
    existing_venus_sock: Option<&str>,
    existing_gallium: Option<&str>,
    icd_exists: bool,
    probed_venus_socket: Option<&str>,
) -> VirglEnvPlan {
    let mut plan = VirglEnvPlan::default();
    let has_vk_icd = existing_vk_icd.is_some_and(|v| !v.is_empty());
    let has_venus_sock = existing_venus_sock.is_some_and(|v| !v.is_empty());
    let has_gallium = existing_gallium.is_some_and(|v| !v.is_empty());

    if let Some(sock) = probed_venus_socket {
        if icd_exists && !has_vk_icd {
            plan.vk_icd_filenames = Some(RENKU_VENUS_ICD_PATH);
        }
        if !has_venus_sock {
            plan.renku_venus_socket = Some(sock.to_string());
        }
    } else if !has_gallium {
        // On RenkuOS Mesa 26.x, letting EGL default to Zink when no Venus/Vulkan
        // physical device is available aborts in libEGL_mesa.so (__pthread_mutex_lock
        // mutex->owner == -1). Force llvmpipe so EGL initializes or falls back cleanly.
        plan.gallium_driver = Some("llvmpipe");
    }
    plan
}

/// Probe `libvenus_transport.so` to check whether a live `gpu_microvm` advertises
/// `VENUS_FEAT_VIRGL_VENUS` (required by Mesa's `libvulkan_virtio.so` for Zink).
/// Returns the working Venus socket path if available.
fn probe_venus_virgl_support(existing_venus_sock: Option<&str>) -> Option<String> {
    type FnConnect =
        unsafe extern "C" fn(*const c_char, *const c_char, *mut *mut c_void) -> c_int;
    type FnDisconnect = unsafe extern "C" fn(*mut c_void);
    type FnInfo = unsafe extern "C" fn(*mut c_void) -> *const VenusRspHello;

    let lib_candidates = [
        "libvenus_transport.so",
        "/boot/system/lib/libvenus_transport.so",
    ];
    let mut handle: *mut c_void = ptr::null_mut();
    for lib in lib_candidates {
        if let Ok(cpath) = CString::new(lib) {
            let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
    }
    if handle.is_null() {
        return None;
    }

    let connect_sym = unsafe { libc::dlsym(handle, c"venus_client_connect".as_ptr()) };
    let disconnect_sym = unsafe { libc::dlsym(handle, c"venus_client_disconnect".as_ptr()) };
    let info_sym = unsafe { libc::dlsym(handle, c"venus_client_info".as_ptr()) };
    if connect_sym.is_null() || disconnect_sym.is_null() || info_sym.is_null() {
        unsafe { libc::dlclose(handle) };
        return None;
    }

    let connect: FnConnect = unsafe { std::mem::transmute(connect_sym) };
    let disconnect: FnDisconnect = unsafe { std::mem::transmute(disconnect_sym) };
    let info: FnInfo = unsafe { std::mem::transmute(info_sym) };

    let mut sock_candidates: Vec<String> = Vec::new();
    if let Some(s) = existing_venus_sock
        && !s.is_empty()
    {
        sock_candidates.push(s.to_string());
    }
    for default_sock in ["/var/run/venus/renku-venus.sock", "/tmp/renku-venus.sock"] {
        if !sock_candidates.iter().any(|s| s == default_sock) {
            sock_candidates.push(default_sock.to_string());
        }
    }

    let mut result = None;
    for sock in sock_candidates {
        if !std::path::Path::new(&sock).exists() {
            continue;
        }
        let Ok(csock) = CString::new(sock.as_str()) else {
            continue;
        };
        let mut client: *mut c_void = ptr::null_mut();
        let rc = unsafe { connect(csock.as_ptr(), c"vmm-virgl-probe".as_ptr(), &mut client) };
        if rc != 0 || client.is_null() {
            continue;
        }
        let hello = unsafe { info(client) };
        let has_virgl_venus = if !hello.is_null() {
            let features = unsafe { (*hello).server_features };
            (features & VENUS_FEAT_VIRGL_VENUS) != 0
        } else {
            false
        };
        unsafe { disconnect(client) };
        if has_virgl_venus {
            result = Some(sock);
            break;
        }
        log::info!(
            "VirtIO-GPU 3D: Venus daemon at {sock} does not advertise VENUS_FEAT_VIRGL_VENUS; avoiding Zink"
        );
    }

    unsafe { libc::dlclose(handle) };
    result
}

/// Configure `VK_ICD_FILENAMES`, `RENKU_VENUS_SOCKET`, and `GALLIUM_DRIVER` before EGL init.
///
/// When `gpu_microvm` advertises `VENUS_FEAT_VIRGL_VENUS`, points Mesa Zink at Mesa's
/// VirtIO-Venus Vulkan ICD and the live Venus socket. Otherwise forces `GALLIUM_DRIVER=llvmpipe`
/// (if unset) so RenkuOS Mesa's Zink teardown does not abort on missing Vulkan physical devices.
///
/// # Safety
/// Must be called while the process is single-threaded (before spawning VMM worker threads).
pub unsafe fn configure_venus_zink_env() {
    let existing_vk_icd = std::env::var("VK_ICD_FILENAMES").ok();
    let existing_venus_sock = std::env::var("RENKU_VENUS_SOCKET").ok();
    let existing_gallium = std::env::var("GALLIUM_DRIVER").ok();
    let icd_exists = std::path::Path::new(RENKU_VENUS_ICD_PATH).is_file();
    let probed_sock = probe_venus_virgl_support(existing_venus_sock.as_deref());

    let plan = decide_virgl_env(
        existing_vk_icd.as_deref(),
        existing_venus_sock.as_deref(),
        existing_gallium.as_deref(),
        icd_exists,
        probed_sock.as_deref(),
    );

    // SAFETY: Caller guarantees single-threaded execution before worker thread spawn.
    unsafe {
        if let Some(icd) = plan.vk_icd_filenames {
            std::env::set_var("VK_ICD_FILENAMES", icd);
            log::info!("VirtIO-GPU 3D: configured VK_ICD_FILENAMES={icd}");
        }
        if let Some(sock) = plan.renku_venus_socket {
            std::env::set_var("RENKU_VENUS_SOCKET", &sock);
            log::info!("VirtIO-GPU 3D: configured RENKU_VENUS_SOCKET={sock}");
        }
        if let Some(drv) = plan.gallium_driver {
            std::env::set_var("GALLIUM_DRIVER", drv);
            log::info!(
                "VirtIO-GPU 3D: Venus VirGL unavailable, configured GALLIUM_DRIVER={drv}"
            );
        }
    }
}

impl EglWinsys {
    fn try_init() -> Result<Box<Self>, String> {
        let candidates = [
            "libEGL.so.1",
            "libEGL.so",
            "/boot/system/lib/libEGL.so.1",
            "/boot/system/lib/libEGL.so",
        ];
        let mut egl_handle: *mut c_void = ptr::null_mut();
        for path in candidates {
            if let Ok(cpath) = CString::new(path) {
                let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
                if !h.is_null() {
                    egl_handle = h;
                    break;
                }
            }
        }
        if egl_handle.is_null() {
            return Err("libEGL.so.1 not found".into());
        }

        unsafe fn load<T>(h: *mut c_void, name: &CStr) -> Result<T, String> {
            let p = unsafe { libc::dlsym(h, name.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing EGL symbol {}", name.to_string_lossy()));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }

        let (
            get_display,
            get_platform_display,
            initialize,
            terminate,
            bind_api,
            choose_config,
            create_context,
            destroy_context,
            create_pbuffer,
            destroy_surface,
            make_current,
        ) = match (|| -> Result<_, String> {
            unsafe {
                let get_display: FnEglGetDisplay = load(egl_handle, c"eglGetDisplay")?;
                let get_platform_display: Option<FnEglGetPlatformDisplay> =
                    load(egl_handle, c"eglGetPlatformDisplay").ok();
                let initialize: FnEglInitialize = load(egl_handle, c"eglInitialize")?;
                let terminate: FnEglTerminate = load(egl_handle, c"eglTerminate")?;
                let bind_api: FnEglBindApi = load(egl_handle, c"eglBindAPI")?;
                let choose_config: FnEglChooseConfig = load(egl_handle, c"eglChooseConfig")?;
                let create_context: FnEglCreateContext = load(egl_handle, c"eglCreateContext")?;
                let destroy_context: FnEglDestroyContext = load(egl_handle, c"eglDestroyContext")?;
                let create_pbuffer: FnEglCreatePbufferSurface =
                    load(egl_handle, c"eglCreatePbufferSurface")?;
                let destroy_surface: FnEglDestroySurface = load(egl_handle, c"eglDestroySurface")?;
                let make_current: FnEglMakeCurrent = load(egl_handle, c"eglMakeCurrent")?;
                Ok((
                    get_display,
                    get_platform_display,
                    initialize,
                    terminate,
                    bind_api,
                    choose_config,
                    create_context,
                    destroy_context,
                    create_pbuffer,
                    destroy_surface,
                    make_current,
                ))
            }
        })() {
            Ok(syms) => syms,
            Err(e) => {
                unsafe { libc::dlclose(egl_handle) };
                return Err(e);
            }
        };

        let mut major = 0i32;
        let mut minor = 0i32;
        let mut display = EGL_NO_DISPLAY;
        if let Some(gpd) = get_platform_display {
            let d = unsafe { gpd(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, ptr::null()) };
            if d != EGL_NO_DISPLAY && unsafe { initialize(d, &mut major, &mut minor) } != 0 {
                display = d;
            }
        }
        if display == EGL_NO_DISPLAY {
            let d = unsafe { get_display(EGL_DEFAULT_DISPLAY) };
            if d != EGL_NO_DISPLAY && unsafe { initialize(d, &mut major, &mut minor) } != 0 {
                display = d;
            }
        }
        if display == EGL_NO_DISPLAY {
            unsafe { libc::dlclose(egl_handle) };
            return Err("eglInitialize failed on both surfaceless and default EGL displays".into());
        }

        let mut config: *mut c_void = ptr::null_mut();
        let mut num_cfg = 0i32;
        let mut is_gles = false;
        let gl_attrs = [
            EGL_SURFACE_TYPE,
            EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_NONE,
        ];
        if unsafe { choose_config(display, gl_attrs.as_ptr(), &mut config, 1, &mut num_cfg) } == 0
            || num_cfg < 1
        {
            let gles_attrs = [
                EGL_SURFACE_TYPE,
                EGL_PBUFFER_BIT,
                EGL_RENDERABLE_TYPE,
                EGL_OPENGL_ES2_BIT,
                EGL_NONE,
            ];
            if unsafe { choose_config(display, gles_attrs.as_ptr(), &mut config, 1, &mut num_cfg) }
                == 0
                || num_cfg < 1
            {
                unsafe {
                    terminate(display);
                    libc::dlclose(egl_handle);
                }
                return Err("eglChooseConfig failed for both GL and GLES2".into());
            }
            is_gles = true;
        }

        let pb_attrs = [EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE];
        let pbuffer = unsafe { create_pbuffer(display, config, pb_attrs.as_ptr()) };

        log::info!(
            "VirtIO-GPU 3D: EGL {major}.{minor} initialized (gles={is_gles}, pbuffer={})",
            !pbuffer.is_null()
        );

        Ok(Box::new(Self {
            egl_handle,
            display,
            config,
            pbuffer,
            root_ctx: EGL_NO_CONTEXT,
            is_gles,
            bind_api,
            create_context,
            destroy_context,
            destroy_surface,
            make_current,
            terminate,
        }))
    }
}

impl Drop for EglWinsys {
    fn drop(&mut self) {
        if self.display != EGL_NO_DISPLAY {
            unsafe {
                (self.make_current)(self.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
                if self.pbuffer != EGL_NO_SURFACE {
                    (self.destroy_surface)(self.display, self.pbuffer);
                }
                (self.terminate)(self.display);
            }
            self.pbuffer = EGL_NO_SURFACE;
            self.display = EGL_NO_DISPLAY;
        }
        if !self.egl_handle.is_null() {
            unsafe { libc::dlclose(self.egl_handle) };
            self.egl_handle = ptr::null_mut();
        }
    }
}

const OSMESA_RGBA: u32 = 0x1908;
const OSMESA_FORMAT: i32 = 0x22;
const OSMESA_DEPTH_BITS: i32 = 0x30;
const OSMESA_STENCIL_BITS: i32 = 0x31;
const OSMESA_PROFILE: i32 = 0x33;
const OSMESA_CORE_PROFILE: i32 = 0x34;
const OSMESA_COMPAT_PROFILE: i32 = 0x35;
const OSMESA_CONTEXT_MAJOR_VERSION: i32 = 0x36;
const OSMESA_CONTEXT_MINOR_VERSION: i32 = 0x37;
const GL_UNSIGNED_BYTE: u32 = 0x1401;

type FnOsMesaCreateContextAttribs =
    unsafe extern "C" fn(*const i32, *mut c_void) -> *mut c_void;
type FnOsMesaCreateContextExt =
    unsafe extern "C" fn(u32, i32, i32, i32, *mut c_void) -> *mut c_void;
type FnOsMesaDestroyContext = unsafe extern "C" fn(*mut c_void);
type FnOsMesaMakeCurrent =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, i32, i32) -> u8;

struct OsMesaWinsys {
    handle: *mut c_void,
    root_ctx: *mut c_void,
    dummy_fb: Vec<u8>,
    create_attribs: Option<FnOsMesaCreateContextAttribs>,
    create_ext: FnOsMesaCreateContextExt,
    destroy_ctx: FnOsMesaDestroyContext,
    make_current: FnOsMesaMakeCurrent,
}

impl OsMesaWinsys {
    fn try_init() -> Result<Self, String> {
        let candidates = [
            "libOSMesa.so.8",
            "libOSMesa.so",
            "/boot/system/lib/libOSMesa.so.8",
            "/boot/system/lib/libOSMesa.so",
        ];
        let mut handle: *mut c_void = ptr::null_mut();
        for path in candidates {
            if let Ok(cpath) = CString::new(path) {
                let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
                if !h.is_null() {
                    handle = h;
                    break;
                }
            }
        }
        if handle.is_null() {
            return Err("libOSMesa.so.8 not found".into());
        }

        unsafe fn load<T>(h: *mut c_void, name: &CStr) -> Result<T, String> {
            let p = unsafe { libc::dlsym(h, name.as_ptr()) };
            if p.is_null() {
                return Err(format!("missing OSMesa symbol {}", name.to_string_lossy()));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
        }

        let (create_attribs, create_ext, destroy_ctx, make_current) = match (|| -> Result<_, String> {
            unsafe {
                let create_attribs: Option<FnOsMesaCreateContextAttribs> =
                    load(handle, c"OSMesaCreateContextAttribs").ok();
                let create_ext: FnOsMesaCreateContextExt = load(handle, c"OSMesaCreateContextExt")?;
                let destroy_ctx: FnOsMesaDestroyContext = load(handle, c"OSMesaDestroyContext")?;
                let make_current: FnOsMesaMakeCurrent = load(handle, c"OSMesaMakeCurrent")?;
                Ok((create_attribs, create_ext, destroy_ctx, make_current))
            }
        })() {
            Ok(syms) => syms,
            Err(e) => {
                unsafe { libc::dlclose(handle) };
                return Err(e);
            }
        };

        log::info!("VirtIO-GPU 3D: OSMesa OpenGL 4.5 winsys initialized (EGL fallback)");
        Ok(Self {
            handle,
            root_ctx: ptr::null_mut(),
            dummy_fb: vec![0u8; 16 * 16 * 4],
            create_attribs,
            create_ext,
            destroy_ctx,
            make_current,
        })
    }
}

impl Drop for OsMesaWinsys {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

enum GlWinsysInner {
    Egl(EglWinsys),
    OsMesa(OsMesaWinsys),
}

struct GlWinsys {
    inner: GlWinsysInner,
    last_fence: AtomicU64,
}

impl GlWinsys {
    fn try_init() -> Result<Box<Self>, String> {
        match EglWinsys::try_init() {
            Ok(egl) => Ok(Box::new(Self {
                inner: GlWinsysInner::Egl(*egl),
                last_fence: AtomicU64::new(0),
            })),
            Err(egl_err) => match OsMesaWinsys::try_init() {
                Ok(osmesa) => Ok(Box::new(Self {
                    inner: GlWinsysInner::OsMesa(osmesa),
                    last_fence: AtomicU64::new(0),
                })),
                Err(osmesa_err) => Err(format!("EGL: {egl_err}; OSMesa: {osmesa_err}")),
            },
        }
    }

    fn is_gles(&self) -> bool {
        matches!(&self.inner, GlWinsysInner::Egl(e) if e.is_gles)
    }
}

unsafe extern "C" fn virgl_write_fence_cb(cookie: *mut c_void, fence: u32) {
    if !cookie.is_null() {
        let ws = unsafe { &*(cookie as *const GlWinsys) };
        ws.last_fence.store(u64::from(fence), Ordering::Release);
    }
}

unsafe extern "C" fn virgl_create_gl_ctx_cb(
    cookie: *mut c_void,
    _scanout_idx: c_int,
    param: *mut c_void,
) -> *mut c_void {
    if cookie.is_null() || param.is_null() {
        return EGL_NO_CONTEXT;
    }
    let ws = unsafe { &mut *(cookie as *mut GlWinsys) };
    let p = unsafe { &*(param as *const VirglRendererGlCtxParam) };
    match &mut ws.inner {
        GlWinsysInner::Egl(egl) => {
            let api = if egl.is_gles {
                EGL_OPENGL_ES_API
            } else {
                EGL_OPENGL_API
            };
            unsafe { (egl.bind_api)(api) };
            let share = if p.shared {
                egl.root_ctx
            } else {
                EGL_NO_CONTEXT
            };
            let mut attrs = Vec::with_capacity(8);
            if p.major_ver > 0 {
                attrs.push(EGL_CONTEXT_MAJOR_VERSION);
                attrs.push(p.major_ver);
                attrs.push(EGL_CONTEXT_MINOR_VERSION);
                attrs.push(p.minor_ver);
            }
            if !egl.is_gles && p.major_ver >= 3 {
                attrs.push(EGL_CONTEXT_OPENGL_PROFILE_MASK);
                attrs.push(if p.compat_ctx != 0 {
                    EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT
                } else {
                    EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT
                });
            }
            attrs.push(EGL_NONE);
            let mut ctx =
                unsafe { (egl.create_context)(egl.display, egl.config, share, attrs.as_ptr()) };
            if ctx == EGL_NO_CONTEXT {
                let fallback = [EGL_NONE];
                ctx = unsafe {
                    (egl.create_context)(egl.display, egl.config, share, fallback.as_ptr())
                };
            }
            if ctx != EGL_NO_CONTEXT && egl.root_ctx == EGL_NO_CONTEXT {
                egl.root_ctx = ctx;
            }
            ctx
        }
        GlWinsysInner::OsMesa(om) => {
            let share = if p.shared {
                om.root_ctx
            } else {
                ptr::null_mut()
            };
            let mut ctx = if let Some(create_attribs) = om.create_attribs {
                let mut attrs = vec![
                    OSMESA_FORMAT,
                    OSMESA_RGBA as i32,
                    OSMESA_DEPTH_BITS,
                    24,
                    OSMESA_STENCIL_BITS,
                    8,
                ];
                if p.major_ver > 0 {
                    attrs.push(OSMESA_CONTEXT_MAJOR_VERSION);
                    attrs.push(p.major_ver);
                    attrs.push(OSMESA_CONTEXT_MINOR_VERSION);
                    attrs.push(p.minor_ver);
                }
                if p.major_ver >= 3 {
                    attrs.push(OSMESA_PROFILE);
                    attrs.push(if p.compat_ctx != 0 {
                        OSMESA_COMPAT_PROFILE
                    } else {
                        OSMESA_CORE_PROFILE
                    });
                }
                attrs.push(0);
                unsafe { create_attribs(attrs.as_ptr(), share) }
            } else {
                ptr::null_mut()
            };
            if ctx.is_null() {
                ctx = unsafe { (om.create_ext)(OSMESA_RGBA, 24, 8, 0, share) };
            }
            if !ctx.is_null() && om.root_ctx.is_null() {
                om.root_ctx = ctx;
            }
            ctx
        }
    }
}

unsafe extern "C" fn virgl_destroy_gl_ctx_cb(cookie: *mut c_void, ctx: *mut c_void) {
    if cookie.is_null() || ctx.is_null() {
        return;
    }
    let ws = unsafe { &mut *(cookie as *mut GlWinsys) };
    match &mut ws.inner {
        GlWinsysInner::Egl(egl) => {
            if egl.root_ctx == ctx {
                egl.root_ctx = EGL_NO_CONTEXT;
            }
            unsafe { (egl.destroy_context)(egl.display, ctx) };
        }
        GlWinsysInner::OsMesa(om) => {
            if om.root_ctx == ctx {
                om.root_ctx = ptr::null_mut();
            }
            unsafe { (om.destroy_ctx)(ctx) };
        }
    }
}

unsafe extern "C" fn virgl_make_current_cb(
    cookie: *mut c_void,
    _scanout_idx: c_int,
    ctx: *mut c_void,
) -> c_int {
    if cookie.is_null() {
        return -1;
    }
    let ws = unsafe { &mut *(cookie as *mut GlWinsys) };
    match &mut ws.inner {
        GlWinsysInner::Egl(egl) => {
            let surf = if ctx == EGL_NO_CONTEXT {
                EGL_NO_SURFACE
            } else {
                egl.pbuffer
            };
            let ok = unsafe { (egl.make_current)(egl.display, surf, surf, ctx) };
            if ok != 0 {
                0
            } else {
                let ok2 =
                    unsafe { (egl.make_current)(egl.display, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx) };
                if ok2 != 0 { 0 } else { -1 }
            }
        }
        GlWinsysInner::OsMesa(om) => {
            if ctx.is_null() {
                return 0;
            }
            let ok = unsafe {
                (om.make_current)(
                    ctx,
                    om.dummy_fb.as_mut_ptr() as *mut c_void,
                    GL_UNSIGNED_BYTE,
                    16,
                    16,
                )
            };
            if ok != 0 { 0 } else { -1 }
        }
    }
}

unsafe extern "C" fn virgl_get_egl_display_cb(cookie: *mut c_void) -> *mut c_void {
    if cookie.is_null() {
        return EGL_NO_DISPLAY;
    }
    let ws = unsafe { &*(cookie as *const GlWinsys) };
    match &ws.inner {
        GlWinsysInner::Egl(egl) => egl.display,
        GlWinsysInner::OsMesa(_) => EGL_NO_DISPLAY,
    }
}

/// Dynamically loaded `libvirglrenderer.so` backend backed by EGL (preferred) or OSMesa.
/// Must be created and used on the same dedicated GPU worker thread (GL thread affinity).
pub struct DynVirglBackend {
    handle: *mut c_void,
    fns: VirglFns,
    _callbacks: Box<VirglRendererCallbacks>,
    _winsys: Box<GlWinsys>,
    /// Keep attached iovec arrays alive until detach/unref since virglrenderer stores the pointer.
    attached_iovs: std::collections::HashMap<u32, Box<[libc::iovec]>>,
}

// SAFETY: Created inside the dedicated GPU worker thread and never shared across threads.
unsafe impl Send for DynVirglBackend {}

impl DynVirglBackend {
    /// Attempt to load `libvirglrenderer.so` and initialize headless surfaceless EGL VirGL.
    pub fn try_load_and_init() -> Result<Self, String> {
        let candidates = [
            "libvirglrenderer.so.1",
            "libvirglrenderer.so",
            "/boot/system/lib/libvirglrenderer.so.1",
            "/boot/system/lib/libvirglrenderer.so",
            "/boot/system/data/rsl/libvirglrenderer.so",
            "/boot/system/non-packaged/lib/libvirglrenderer.so",
        ];

        let mut handle: *mut c_void = ptr::null_mut();
        for path in candidates {
            if let Ok(cpath) = CString::new(path) {
                let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if !h.is_null() {
                    handle = h;
                    log::info!("VirtIO-GPU 3D: loaded '{path}'");
                    break;
                }
            }
        }
        if handle.is_null() {
            return Err("libvirglrenderer.so not found".into());
        }

        unsafe fn load_sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
            let sym = unsafe { libc::dlsym(handle, name.as_ptr()) };
            if sym.is_null() {
                return Err(format!(
                    "missing symbol '{}' in libvirglrenderer",
                    name.to_string_lossy()
                ));
            }
            Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
        }

        let fns = unsafe {
            match (|| -> Result<VirglFns, String> {
                Ok(VirglFns {
                    init: load_sym(handle, c"virgl_renderer_init")?,
                    cleanup: load_sym(handle, c"virgl_renderer_cleanup").ok(),
                    poll: load_sym(handle, c"virgl_renderer_poll")?,
                    get_cap_set: load_sym(handle, c"virgl_renderer_get_cap_set")?,
                    fill_caps: load_sym(handle, c"virgl_renderer_fill_caps")?,
                    resource_create: load_sym(handle, c"virgl_renderer_resource_create")?,
                    resource_unref: load_sym(handle, c"virgl_renderer_resource_unref")?,
                    resource_attach_iov: load_sym(handle, c"virgl_renderer_resource_attach_iov")?,
                    resource_detach_iov: load_sym(handle, c"virgl_renderer_resource_detach_iov")?,
                    context_create: load_sym(handle, c"virgl_renderer_context_create")?,
                    context_destroy: load_sym(handle, c"virgl_renderer_context_destroy")?,
                    ctx_attach_resource: load_sym(handle, c"virgl_renderer_ctx_attach_resource")?,
                    ctx_detach_resource: load_sym(handle, c"virgl_renderer_ctx_detach_resource")?,
                    transfer_write_iov: load_sym(handle, c"virgl_renderer_transfer_write_iov")?,
                    transfer_read_iov: load_sym(handle, c"virgl_renderer_transfer_read_iov")?,
                    submit_cmd: load_sym(handle, c"virgl_renderer_submit_cmd")?,
                    create_fence: load_sym(handle, c"virgl_renderer_create_fence")?,
                })
            })() {
                Ok(f) => f,
                Err(e) => {
                    libc::dlclose(handle);
                    return Err(e);
                }
            }
        };

        let mut winsys = match GlWinsys::try_init() {
            Ok(w) => w,
            Err(e) => {
                unsafe { libc::dlclose(handle) };
                return Err(e);
            }
        };

        let has_egl = matches!(winsys.inner, GlWinsysInner::Egl(_));
        let cookie = (&mut *winsys as *mut GlWinsys) as *mut c_void;
        let mut callbacks = Box::new(VirglRendererCallbacks {
            version: 1,
            write_fence: Some(virgl_write_fence_cb),
            create_gl_context: Some(virgl_create_gl_ctx_cb),
            destroy_gl_context: Some(virgl_destroy_gl_ctx_cb),
            make_current: Some(virgl_make_current_cb),
            get_drm_fd: None,
            write_context_fence: None,
            get_server_fd: None,
            get_egl_display: None,
        });

        let mut last_rc = -1;
        let mut chosen_label = "";
        for strat in virgl_init_strategies(has_egl, winsys.is_gles()) {
            callbacks.version = strat.callback_version;
            callbacks.get_egl_display = if strat.use_egl_display_cb {
                Some(virgl_get_egl_display_cb)
            } else {
                None
            };
            let rc = unsafe { (fns.init)(cookie, strat.flags, &mut *callbacks) };
            if rc == 0 {
                last_rc = 0;
                chosen_label = strat.label;
                break;
            }
            log::debug!(
                "VirtIO-GPU 3D: virgl_renderer_init ({}) returned {rc}",
                strat.label
            );
            last_rc = rc;
        }
        if last_rc != 0 {
            unsafe { libc::dlclose(handle) };
            return Err(format!("virgl_renderer_init failed with error {last_rc}"));
        }

        log::info!("VirtIO-GPU 3D: virglrenderer initialized via {chosen_label}");
        Ok(Self {
            handle,
            fns,
            _callbacks: callbacks,
            _winsys: winsys,
            attached_iovs: std::collections::HashMap::new(),
        })
    }
}

impl Drop for DynVirglBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(cleanup) = self.fns.cleanup {
                let cookie = (&mut *self._winsys as *mut GlWinsys) as *mut c_void;
                unsafe { cleanup(cookie) };
            }
            self.attached_iovs.clear();
            unsafe { libc::dlclose(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl VirglBackend for DynVirglBackend {
    fn get_capset_info(&mut self, capset_id: u32) -> (u32, u32) {
        let mut max_ver = 0u32;
        let mut max_size = 0u32;
        unsafe { (self.fns.get_cap_set)(capset_id, &mut max_ver, &mut max_size) };
        (max_ver, max_size)
    }

    fn fill_caps(&mut self, capset_id: u32, version: u32, out: &mut [u8]) {
        unsafe { (self.fns.fill_caps)(capset_id, version, out.as_mut_ptr() as *mut c_void) };
    }

    fn resource_create(&mut self, mut args: VirglResourceCreateArgs) -> Result<(), i32> {
        let rc = unsafe { (self.fns.resource_create)(&mut args, ptr::null_mut(), 0) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn resource_unref(&mut self, res_id: u32) {
        unsafe { (self.fns.resource_unref)(res_id) };
        self.attached_iovs.remove(&res_id);
    }

    fn resource_attach_iov(&mut self, res_id: u32, iovs: &[libc::iovec]) -> Result<(), i32> {
        let mut boxed: Box<[libc::iovec]> = iovs.to_vec().into_boxed_slice();
        let rc = unsafe {
            (self.fns.resource_attach_iov)(
                res_id as c_int,
                boxed.as_mut_ptr(),
                boxed.len() as c_int,
            )
        };
        if rc == 0 {
            self.attached_iovs.insert(res_id, boxed);
            Ok(())
        } else {
            Err(rc)
        }
    }

    fn resource_detach_iov(&mut self, res_id: u32) {
        let mut old_iov: *mut libc::iovec = ptr::null_mut();
        let mut old_num: c_int = 0;
        unsafe {
            (self.fns.resource_detach_iov)(res_id as c_int, &mut old_iov, &mut old_num);
        }
        self.attached_iovs.remove(&res_id);
    }

    fn context_create(&mut self, ctx_id: u32, name: &[u8]) -> Result<(), i32> {
        let rc = unsafe {
            (self.fns.context_create)(ctx_id, name.len() as u32, name.as_ptr() as *const c_char)
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn context_destroy(&mut self, ctx_id: u32) {
        unsafe { (self.fns.context_destroy)(ctx_id) };
    }

    fn ctx_attach_resource(&mut self, ctx_id: u32, res_id: u32) {
        unsafe { (self.fns.ctx_attach_resource)(ctx_id as c_int, res_id as c_int) };
    }

    fn ctx_detach_resource(&mut self, ctx_id: u32, res_id: u32) {
        unsafe { (self.fns.ctx_detach_resource)(ctx_id as c_int, res_id as c_int) };
    }

    fn transfer_write_iov(
        &mut self,
        res_id: u32,
        ctx_id: u32,
        level: u32,
        stride: u32,
        layer_stride: u32,
        mut bx: VirglBox,
        offset: u64,
    ) -> Result<(), i32> {
        let rc = unsafe {
            (self.fns.transfer_write_iov)(
                res_id,
                ctx_id,
                level as c_int,
                stride,
                layer_stride,
                &mut bx,
                offset,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn transfer_read_iov(
        &mut self,
        res_id: u32,
        ctx_id: u32,
        level: u32,
        stride: u32,
        layer_stride: u32,
        mut bx: VirglBox,
        offset: u64,
    ) -> Result<(), i32> {
        let rc = unsafe {
            (self.fns.transfer_read_iov)(
                res_id,
                ctx_id,
                level,
                stride,
                layer_stride,
                &mut bx,
                offset,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn submit_cmd(&mut self, ctx_id: u32, cmd: &mut [u32]) -> Result<(), i32> {
        let rc = unsafe {
            (self.fns.submit_cmd)(
                cmd.as_mut_ptr() as *mut c_void,
                ctx_id as c_int,
                cmd.len() as c_int,
            )
        };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn create_fence(&mut self, fence_id: u32, ctx_id: u32) -> Result<(), i32> {
        let rc = unsafe { (self.fns.create_fence)(fence_id as c_int, ctx_id) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    fn poll(&mut self) {
        unsafe { (self.fns.poll)() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_virgl_init_strategies_prefers_caller_winsys_v1_before_egl_v4() {
        let egl_gl = virgl_init_strategies(true, false);
        assert_eq!(egl_gl.len(), 2);
        assert_eq!(egl_gl[0].callback_version, 1);
        assert!(!egl_gl[0].use_egl_display_cb);
        assert_eq!(egl_gl[0].flags, 0);
        assert_eq!(egl_gl[1].callback_version, 4);
        assert!(egl_gl[1].use_egl_display_cb);
        assert_eq!(
            egl_gl[1].flags,
            VIRGL_RENDERER_USE_EGL | VIRGL_RENDERER_USE_SURFACELESS
        );

        let egl_gles = virgl_init_strategies(true, true);
        assert_eq!(egl_gles[0].flags, VIRGL_RENDERER_USE_GLES);
        assert_eq!(
            egl_gles[1].flags,
            VIRGL_RENDERER_USE_EGL | VIRGL_RENDERER_USE_SURFACELESS | VIRGL_RENDERER_USE_GLES
        );

        let osmesa = virgl_init_strategies(false, false);
        assert_eq!(osmesa.len(), 1);
        assert_eq!(osmesa[0].callback_version, 1);
        assert!(!osmesa[0].use_egl_display_cb);
    }

    #[test]
    fn test_decide_virgl_env_with_live_venus_sets_icd_and_socket() {
        let plan = decide_virgl_env(
            None,
            None,
            None,
            true,
            Some("/var/run/venus/renku-venus.sock"),
        );
        assert_eq!(plan.vk_icd_filenames, Some(RENKU_VENUS_ICD_PATH));
        assert_eq!(
            plan.renku_venus_socket.as_deref(),
            Some("/var/run/venus/renku-venus.sock")
        );
        assert_eq!(plan.gallium_driver, None);
    }

    #[test]
    fn test_decide_virgl_env_respects_user_overrides() {
        let plan = decide_virgl_env(
            Some("/custom/icd.json"),
            Some("/custom/venus.sock"),
            None,
            true,
            Some("/var/run/venus/renku-venus.sock"),
        );
        assert_eq!(plan, VirglEnvPlan::default());

        let no_venus_custom = decide_virgl_env(None, None, Some("zink"), true, None);
        assert_eq!(no_venus_custom, VirglEnvPlan::default());
    }

    #[test]
    fn test_decide_virgl_env_without_venus_forces_llvmpipe_to_avoid_zink_abort() {
        let plan = decide_virgl_env(None, None, None, true, None);
        assert_eq!(plan.vk_icd_filenames, None);
        assert_eq!(plan.renku_venus_socket, None);
        assert_eq!(plan.gallium_driver, Some("llvmpipe"));
    }
}
