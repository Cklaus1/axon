//! Zero-ROCm, Zero-HIP, Zero-Vulkan Direct Linux `/dev/kfd` User-Mode AQL Queue & Doorbell Dispatcher
//! for AMD RDNA 3.5 (`gfx1151` / Strix Halo / Evo) and RDNA/CDNA GPUs.
//!
//! Talks directly to mainline Linux `amdgpu`/`kfd` ioctls (`include/uapi/linux/kfd_ioctl.h`) with ZERO
//! `libamdhip64`, ZERO `libhsa-runtime64`, and ZERO Vulkan/Mesa libraries:
//!   1. Discovers AMD GPU topology nodes from `/sys/class/kfd/kfd/topology/nodes/*/properties`.
//!   2. Opens `/dev/kfd` + `/dev/dri/renderD<minor>`, acquires VM (`AMDKFD_IOC_ACQUIRE_VM`).
//!   3. Allocates GPU-accessible executable/coherent memory (`AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` + `MAP_MEMORY_TO_GPU`).
//!   4. Creates a user-mode AQL compute queue (`AMDKFD_IOC_CREATE_QUEUE`, `KFD_IOC_QUEUE_TYPE_COMPUTE_AQL = 2`)
//!      and `mmap`s the 4 KB hardware doorbell register page.
//!   5. Submits 64-byte `HsaKernelDispatchPacket` AQL packets with ZERO syscalls via `Ordering::Release`
//!      + volatile hardware doorbell store, polling a 64-byte lock-free `HsaAmdSignal` in unified memory.

use std::fs;
use std::path::Path;
use std::sync::atomic::{fence, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{PolyglotError, Result};

// ============================================================================
// Exact Linux `/usr/include/linux/kfd_ioctl.h` ABI Constants & Structs
// ============================================================================

pub const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;

pub const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
pub const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
pub const KFD_IOC_ALLOC_MEM_FLAGS_USERPTR: u32 = 1 << 2;
pub const KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL: u32 = 1 << 3;
pub const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
pub const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
pub const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
pub const KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM: u32 = 1 << 27;
pub const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
pub const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;
pub const KFD_IOC_ALLOC_MEM_FLAGS_EXT_COHERENT: u32 = 1 << 24;

pub const KFD_IOC_CACHE_POLICY_COHERENT: u32 = 0;
pub const KFD_IOC_CACHE_POLICY_NONCOHERENT: u32 = 1;

/// Exact `libhsakmt` GTT flags for GFX11 / Linux 7.0 MES `wptr`/`rptr` page:
/// MUST be a dedicated GTT BO (NOT `AQL_QUEUE_MEM`, NOT `USERPTR`) with `WRITABLE | NO_SUBSTITUTE | COHERENT | UNCACHED`,
/// CPU-mapped via `MAP_SHARED | MAP_FIXED` on `drm_fd` AND GPUVM-mapped via `AMDKFD_IOC_MAP_MEMORY_TO_GPU` before `CREATE_QUEUE`
/// so `kfd_queue_acquire_buffers` pins it into GART and CPF never hits `GCVM_L2_PROTECTION_FAULT_STATUS PERMISSION_FAULTS=0x3`.
pub const KFD_GFX11_MES_WPTR_BO_FLAGS: u32 = KFD_IOC_ALLOC_MEM_FLAGS_GTT
    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
    | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

/// Exact `libhsakmt` flags for the 2x-aliased AQL ring buffer BO.
pub const KFD_GFX11_AQL_RING_BO_FLAGS: u32 = KFD_IOC_ALLOC_MEM_FLAGS_GTT
    | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
    | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
    | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
    | KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM
    | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT
    | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

// Linux _IO/_IOR/_IOW/_IOWR encoding for x86_64 (`AMDKFD_IOCTL_BASE = 'K' = 0x4B`)
const fn linux_ioc(dir: u64, ty: u64, nr: u64, size: usize) -> libc::c_ulong {
    ((dir << 30) | ((size as u64) << 16) | (ty << 8) | nr) as libc::c_ulong
}
const IOC_WRITE: u64 = 1;
const IOC_READ: u64 = 2;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetVersionArgs {
    pub major_version: u32,
    pub minor_version: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlCreateQueueArgs {
    pub ring_base_address: u64,
    pub write_pointer_address: u64,
    pub read_pointer_address: u64,
    pub doorbell_offset: u64,
    pub ring_size: u32,
    pub gpu_id: u32,
    pub queue_type: u32,
    pub queue_percentage: u32,
    pub queue_priority: u32,
    pub queue_id: u32,
    pub eop_buffer_address: u64,
    pub eop_buffer_size: u64,
    pub ctx_save_restore_address: u64,
    pub ctx_save_restore_size: u32,
    pub ctl_stack_size: u32,
    pub sdma_engine_id: u32,
    pub metadata_ring_size: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlDestroyQueueArgs {
    pub queue_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAcquireVmArgs {
    pub drm_fd: u32,
    pub gpu_id: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlAllocMemoryOfGpuArgs {
    pub va_addr: u64,
    pub size: u64,
    pub handle: u64,
    pub mmap_offset: u64,
    pub gpu_id: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlFreeMemoryOfGpuArgs {
    pub handle: u64,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlMapMemoryToGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlSetMemoryPolicyArgs {
    pub alternate_aperture_base: u64,
    pub alternate_aperture_size: u64,
    pub gpu_id: u32,
    pub default_policy: u32,
    pub alternate_policy: u32,
    pub misc_process_flag: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdProcessDeviceApertures {
    pub lds_base: u64,
    pub lds_limit: u64,
    pub scratch_base: u64,
    pub scratch_limit: u64,
    pub gpuvm_base: u64,
    pub gpuvm_limit: u64,
    pub gpu_id: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlGetProcessAperturesNewArgs {
    pub kfd_process_device_apertures_ptr: u64,
    pub num_of_nodes: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlUnmapMemoryFromGpuArgs {
    pub handle: u64,
    pub device_ids_array_ptr: u64,
    pub n_devices: u32,
    pub n_success: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct KfdIoctlRuntimeEnableArgs {
    pub r_debug: u64,
    pub mode_mask: u32,
    pub capabilities_mask: u32,
}

// Compile-time ABI size assertions matching Linux `/usr/include/linux/kfd_ioctl.h`
const _: () = assert!(std::mem::size_of::<KfdIoctlGetVersionArgs>() == 8);
const _: () = assert!(std::mem::size_of::<KfdIoctlRuntimeEnableArgs>() == 16);
const _: () = assert!(std::mem::size_of::<KfdIoctlCreateQueueArgs>() == 96);
const _: () = assert!(std::mem::size_of::<KfdIoctlDestroyQueueArgs>() == 8);
const _: () = assert!(std::mem::size_of::<KfdIoctlSetMemoryPolicyArgs>() == 32);
const _: () = assert!(std::mem::size_of::<KfdProcessDeviceApertures>() == 56);
const _: () = assert!(std::mem::size_of::<KfdIoctlGetProcessAperturesNewArgs>() == 16);
const _: () = assert!(std::mem::size_of::<KfdIoctlAcquireVmArgs>() == 8);
const _: () = assert!(std::mem::size_of::<KfdIoctlAllocMemoryOfGpuArgs>() == 40);
const _: () = assert!(std::mem::size_of::<KfdIoctlFreeMemoryOfGpuArgs>() == 8);
const _: () = assert!(std::mem::size_of::<KfdIoctlMapMemoryToGpuArgs>() == 24);
const _: () = assert!(std::mem::size_of::<KfdIoctlUnmapMemoryFromGpuArgs>() == 24);

pub const AMDKFD_IOC_GET_VERSION: libc::c_ulong =
    linux_ioc(IOC_READ, b'K' as u64, 0x01, std::mem::size_of::<KfdIoctlGetVersionArgs>());
pub const AMDKFD_IOC_CREATE_QUEUE: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x02, std::mem::size_of::<KfdIoctlCreateQueueArgs>());
pub const AMDKFD_IOC_DESTROY_QUEUE: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x03, std::mem::size_of::<KfdIoctlDestroyQueueArgs>());
pub const AMDKFD_IOC_SET_MEMORY_POLICY: libc::c_ulong =
    linux_ioc(IOC_WRITE, b'K' as u64, 0x04, std::mem::size_of::<KfdIoctlSetMemoryPolicyArgs>());
pub const AMDKFD_IOC_GET_PROCESS_APERTURES_NEW: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x14, std::mem::size_of::<KfdIoctlGetProcessAperturesNewArgs>());
pub const AMDKFD_IOC_ACQUIRE_VM: libc::c_ulong =
    linux_ioc(IOC_WRITE, b'K' as u64, 0x15, std::mem::size_of::<KfdIoctlAcquireVmArgs>());
pub const AMDKFD_IOC_ALLOC_MEMORY_OF_GPU: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x16, std::mem::size_of::<KfdIoctlAllocMemoryOfGpuArgs>());
pub const AMDKFD_IOC_FREE_MEMORY_OF_GPU: libc::c_ulong =
    linux_ioc(IOC_WRITE, b'K' as u64, 0x17, std::mem::size_of::<KfdIoctlFreeMemoryOfGpuArgs>());
pub const AMDKFD_IOC_MAP_MEMORY_TO_GPU: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x18, std::mem::size_of::<KfdIoctlMapMemoryToGpuArgs>());
pub const AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x19, std::mem::size_of::<KfdIoctlUnmapMemoryFromGpuArgs>());
pub const AMDKFD_IOC_SET_XNACK_MODE: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x21, std::mem::size_of::<i32>());
pub const AMDKFD_IOC_RUNTIME_ENABLE: libc::c_ulong =
    linux_ioc(IOC_READ | IOC_WRITE, b'K' as u64, 0x25, std::mem::size_of::<KfdIoctlRuntimeEnableArgs>());

// Exact x86_64 Linux UAPI ioctl number verification against `/usr/include/linux/kfd_ioctl.h`
const _: () = assert!(AMDKFD_IOC_GET_VERSION == 0x8008_4B01);
const _: () = assert!(AMDKFD_IOC_CREATE_QUEUE == 0xC060_4B02);
const _: () = assert!(AMDKFD_IOC_DESTROY_QUEUE == 0xC008_4B03);
const _: () = assert!(AMDKFD_IOC_SET_MEMORY_POLICY == 0x4020_4B04);
const _: () = assert!(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW == 0xC010_4B14);
const _: () = assert!(AMDKFD_IOC_ACQUIRE_VM == 0x4008_4B15);
const _: () = assert!(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU == 0xC028_4B16);
const _: () = assert!(AMDKFD_IOC_FREE_MEMORY_OF_GPU == 0x4008_4B17);
const _: () = assert!(AMDKFD_IOC_MAP_MEMORY_TO_GPU == 0xC018_4B18);
const _: () = assert!(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU == 0xC018_4B19);

// ============================================================================
// Exact 64-Byte HSA AQL Kernel Dispatch Packet & Completion Signal
// ============================================================================

pub const HSA_PACKET_TYPE_INVALID: u16 = 1;
pub const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
pub const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

/// Exact 64-byte HSA `hsa_kernel_dispatch_packet_t` pulled directly by AMD RDNA 3.5 CP firmware.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Default)]
pub struct HsaKernelDispatchPacket {
    pub header: u16,
    pub setup: u16,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub workgroup_size_z: u16,
    pub reserved0: u16,
    pub grid_size_x: u32,
    pub grid_size_y: u32,
    pub grid_size_z: u32,
    pub private_segment_size: u32,
    pub group_segment_size: u32,
    pub kernel_object: u64,
    pub kernarg_address: u64,
    pub reserved2: u64,
    pub completion_signal: u64,
}

const _: () = assert!(std::mem::size_of::<HsaKernelDispatchPacket>() == 64);

impl HsaKernelDispatchPacket {
    /// Build the HSA AQL packet header (`type=KERNEL_DISPATCH`, `barrier=1`, `acquire=SYSTEM`, `release=SYSTEM`).
    pub const fn kernel_dispatch_header() -> u16 {
        HSA_PACKET_TYPE_KERNEL_DISPATCH
            | (1u16 << 8)                        // barrier bit
            | (HSA_FENCE_SCOPE_SYSTEM << 9)      // acquire fence scope
            | (HSA_FENCE_SCOPE_SYSTEM << 11)     // release fence scope
    }

    pub fn new_1d(
        grid_x: u32,
        workgroup_x: u16,
        kernel_object_va: u64,
        kernarg_va: u64,
        completion_signal_va: u64,
        lds_bytes: u32,
    ) -> Self {
        Self {
            header: Self::kernel_dispatch_header(),
            setup: 1, // 1D dispatch dimensions
            workgroup_size_x: workgroup_x,
            workgroup_size_y: 1,
            workgroup_size_z: 1,
            reserved0: 0,
            grid_size_x: grid_x,
            grid_size_y: 1,
            grid_size_z: 1,
            private_segment_size: 0,
            group_segment_size: lds_bytes,
            kernel_object: kernel_object_va,
            kernarg_address: kernarg_va,
            reserved2: 0,
            completion_signal: completion_signal_va,
        }
    }
}

/// Exact 64-byte AMD HSA user-mode completion signal (`amd_signal_t`) decremented atomically by the CP.
#[repr(C, align(64))]
pub struct HsaAmdSignal {
    pub kind: i64, // AMD_SIGNAL_KIND_USER = 1
    pub value: AtomicI64,
    pub event_mailbox_ptr: u64,
    pub event_id: u32,
    pub reserved1: u32,
    pub start_ts: u64,
    pub end_ts: u64,
    pub queue_ptr: u64,
    pub reserved3: [u32; 2],
}

const _: () = assert!(std::mem::size_of::<HsaAmdSignal>() == 64);

impl HsaAmdSignal {
    pub fn new_pending(initial_value: i64) -> Self {
        Self {
            kind: 1,
            value: AtomicI64::new(initial_value),
            event_mailbox_ptr: 0,
            event_id: 0,
            reserved1: 0,
            start_ts: 0,
            end_ts: 0,
            queue_ptr: 0,
            reserved3: [0; 2],
        }
    }
}

/// Discovered AMD GPU node from mainline Linux `/sys/class/kfd/kfd/topology/nodes` (ZERO ROCm).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KfdGpuNode {
    pub node_id: u32,
    pub gpu_id: u32,
    pub gfx_target_version: u32,
    pub gfx_arch_name: String,
    pub simd_count: u32,
    pub cu_count: u32,
    pub simd_per_cu: u32,
    pub drm_render_minor: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Exact topology `cwsr_size` (e.g. `19_185_664` on Evo `gfx1151` Linux 7.0).
    pub cwsr_size: u32,
    /// Exact topology `ctl_stack_size` (e.g. `16_384` on Evo `gfx1151` Linux 7.0).
    pub ctl_stack_size: u32,
    /// Exact topology `debug_memory_size` (e.g. `24_576` on Evo `gfx1151` so backing GTT BO = `0x1256000`).
    pub debug_memory_size: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KfdProbeReport {
    pub kfd_device_present: bool,
    pub kfd_version: Option<(u32, u32)>,
    pub gpu_nodes: Vec<KfdGpuNode>,
}

/// Decode numeric `gfx_target_version` (e.g. `110501` -> `"gfx1151"`, `110000` -> `"gfx1100"`).
pub fn format_gfx_target_version(ver: u32) -> String {
    let major = ver / 10000;
    let minor = (ver / 100) % 100;
    let step = ver % 100;
    format!("gfx{major}{minor:x}{step:x}")
}

/// Parse one `/sys/class/kfd/kfd/topology/nodes/<id>` directory into a `KfdGpuNode` if it is a GPU.
pub fn parse_kfd_node_properties(node_id: u32, gpu_id: u32, props_text: &str) -> Option<KfdGpuNode> {
    let mut kv = std::collections::HashMap::new();
    for line in props_text.lines() {
        let mut it = line.split_whitespace();
        if let (Some(k), Some(v)) = (it.next(), it.next()) {
            if let Ok(num) = v.parse::<u64>() {
                kv.insert(k, num);
            }
        }
    }
    let simd_count = *kv.get("simd_count").unwrap_or(&0) as u32;
    let gfx_ver = *kv.get("gfx_target_version").unwrap_or(&0) as u32;
    if gpu_id == 0 || simd_count == 0 || gfx_ver == 0 {
        return None;
    }
    let simd_per_cu = (*kv.get("simd_per_cu").unwrap_or(&2) as u32).max(1);
    Some(KfdGpuNode {
        node_id,
        gpu_id,
        gfx_target_version: gfx_ver,
        gfx_arch_name: format_gfx_target_version(gfx_ver),
        simd_count,
        cu_count: simd_count / simd_per_cu,
        simd_per_cu,
        drm_render_minor: *kv.get("drm_render_minor").unwrap_or(&128) as u32,
        vendor_id: *kv.get("vendor_id").unwrap_or(&0) as u32,
        device_id: *kv.get("device_id").unwrap_or(&0) as u32,
        cwsr_size: *kv.get("cwsr_size").unwrap_or(&0) as u32,
        ctl_stack_size: *kv.get("ctl_stack_size").unwrap_or(&0) as u32,
        debug_memory_size: *kv.get("debug_memory_size").unwrap_or(&0) as u32,
    })
}

/// Probe mainline Linux `/dev/kfd` and `/sys/class/kfd/kfd/topology/nodes` in pure Rust (zero ROCm/HIP/Vulkan).
pub fn probe_kfd_gpus() -> KfdProbeReport {
    let kfd_present = Path::new("/dev/kfd").exists();
    let mut kfd_version = None;
    if kfd_present {
        unsafe {
            let fd = libc::open(c"/dev/kfd".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            if fd >= 0 {
                let mut ver = KfdIoctlGetVersionArgs::default();
                if libc::ioctl(fd, AMDKFD_IOC_GET_VERSION, &mut ver) == 0 {
                    kfd_version = Some((ver.major_version, ver.minor_version));
                }
                libc::close(fd);
            }
        }
    }

    let mut gpu_nodes = Vec::new();
    let topo = Path::new("/sys/class/kfd/kfd/topology/nodes");
    if let Ok(entries) = fs::read_dir(topo) {
        for ent in entries.flatten() {
            let p = ent.path();
            let node_id: u32 = match ent.file_name().to_string_lossy().parse() {
                Ok(n) => n,
                Err(_) => continue,
            };
            let gpu_id: u32 = fs::read_to_string(p.join("gpu_id"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            if let Ok(props) = fs::read_to_string(p.join("properties")) {
                if let Some(node) = parse_kfd_node_properties(node_id, gpu_id, &props) {
                    gpu_nodes.push(node);
                }
            }
        }
    }
    gpu_nodes.sort_by_key(|n| n.node_id);
    KfdProbeReport {
        kfd_device_present: kfd_present,
        kfd_version,
        gpu_nodes,
    }
}

/// Pre-fill all idle AQL ring slots with `HSA_PACKET_TYPE_INVALID = 1` per HSA AQL specification
/// so the GFX11 Command Processor (CPF) never executes stale zeroed (`RESERVED = 0`) slots.
///
/// # Safety
/// `ring_base` must point to at least `ring_len_packets` writable `HsaKernelDispatchPacket` slots.
pub unsafe fn preinit_aql_ring_invalid(
    ring_base: *mut HsaKernelDispatchPacket,
    ring_len_packets: usize,
) {
    for i in 0..ring_len_packets {
        let mut inv = HsaKernelDispatchPacket::default();
        inv.header = HSA_PACKET_TYPE_INVALID;
        std::ptr::write_volatile(ring_base.add(i), inv);
    }
    fence(Ordering::SeqCst);
}

/// Lock-free zero-syscall AQL packet submission helper for RDNA 3.5 (`gfx1151` / GFX11+ MES):
/// writes `pkt_idx + 1` (the new `wptr`) to the 64-bit hardware doorbell register so `mes_kiq_3.1.0`
/// immediately wakes the Radeon Command Processor (CPF).
///
/// # Safety
/// Caller must supply a valid mapped ring buffer (`ring_len_packets` power of 2, pre-initialized with
/// `preinit_aql_ring_invalid`), KFD write/read pointers, and mapped hardware doorbell VA.
pub unsafe fn submit_aql_packet_and_ring_doorbell(
    ring_base: *mut HsaKernelDispatchPacket,
    ring_len_packets: usize,
    write_ptr: &AtomicU64,
    read_ptr: &AtomicU64,
    doorbell_reg: *mut u64,
    packet: &HsaKernelDispatchPacket,
) -> Result<u64> {
    submit_aql_packet_and_ring_doorbell_with_mode(
        ring_base,
        ring_len_packets,
        write_ptr,
        read_ptr,
        doorbell_reg,
        packet,
        true,
    )
}

/// Architecture-aware AQL submission: when `doorbell_is_new_wptr` is `true` (GFX11+ / `gfx1151` MES),
/// rings the doorbell with `pkt_idx + 1` (new `wptr`); when `false` (legacy pre-GFX11 CP), writes `pkt_idx`.
///
/// # Safety
/// Same invariants as `submit_aql_packet_and_ring_doorbell`.
pub unsafe fn submit_aql_packet_and_ring_doorbell_with_mode(
    ring_base: *mut HsaKernelDispatchPacket,
    ring_len_packets: usize,
    write_ptr: &AtomicU64,
    read_ptr: &AtomicU64,
    doorbell_reg: *mut u64,
    packet: &HsaKernelDispatchPacket,
    doorbell_is_new_wptr: bool,
) -> Result<u64> {
    if !ring_len_packets.is_power_of_two() || ring_base.is_null() || doorbell_reg.is_null() {
        return Err(PolyglotError::CodegenError(
            "invalid AQL ring buffer or doorbell pointer".into(),
        ));
    }
    // Check ring capacity atomically via CAS so concurrent producers never overwrite in-flight packets
    let pkt_idx = loop {
        let cur_w = write_ptr.load(Ordering::Acquire);
        let cur_r = read_ptr.load(Ordering::Acquire);
        if cur_w.saturating_sub(cur_r) >= ring_len_packets as u64 {
            return Err(PolyglotError::CodegenError(format!(
                "AQL ring buffer full (write={cur_w}, read={cur_r}, cap={ring_len_packets})"
            )));
        }
        if write_ptr
            .compare_exchange_weak(cur_w, cur_w + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            break cur_w;
        }
    };
    let slot = (pkt_idx as usize) & (ring_len_packets - 1);
    let dst = ring_base.add(slot);

    // Copy packet body with header initially invalid, then publish header+setup together
    // via a single atomic 32-bit Release store so the CP never sees a partially-written packet
    // (per HSA AQL spec & Axon Metal v0.4 V11).
    let mut staged = *packet;
    let final_header = staged.header;
    let final_setup = staged.setup;
    staged.header = HSA_PACKET_TYPE_INVALID;
    staged.setup = 0;
    std::ptr::write_volatile(dst, staged);
    // Atomic 32-bit store: low 16 bits = header, high 16 bits = setup
    let hdr_setup_atomic = &*(dst as *const AtomicU32);
    hdr_setup_atomic.store(
        (final_header as u32) | ((final_setup as u32) << 16),
        Ordering::Release,
    );
    // Hardware store fence before MMIO doorbell so WC/coherent memory writes are globally visible to CP
    fence(Ordering::SeqCst);
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_sfence();
    }

    // Ring the RDNA 3.5 hardware doorbell directly in user space (ZERO syscalls!):
    // On GFX11+ MES (`gfx1151`, `mes_kiq_3.1.0`), `*doorbell = pkt_idx + 1` (new wptr) wakes CPF!
    let db_val = if doorbell_is_new_wptr {
        pkt_idx + 1
    } else {
        pkt_idx
    };
    std::ptr::write_volatile(doorbell_reg, db_val);
    // Flush write-combining doorbell MMIO immediately so the CP sees the ring update.
    fence(Ordering::SeqCst);
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::x86_64::_mm_sfence();
    }
    Ok(pkt_idx)
}

// ============================================================================
// Full Zero-ROCm Linux 7.0 MES / GFX11 (`gfx1151`) KFD AQL Queue Runtime
// Implements the exact `libhsakmt` GTT wptr/MES GART mapping sequence:
//   1. Open `/dev/kfd` + `/dev/dri/renderD<minor>`, `ACQUIRE_VM`, `GET_PROCESS_APERTURES_NEW`,
//      `SET_MEMORY_POLICY(COHERENT, COHERENT)`.
//   2. Reserve non-overlapping GPUVM VAs strictly inside `[gpuvm_base, gpuvm_limit]`
//      (reserving `2 * ring_size` for `AQL_QUEUE_MEM` so the 2nd ring alias half NEVER overlaps `wptr`!).
//   3. Allocate a dedicated 4 KB GTT `wptr/rptr` BO with `KFD_GFX11_MES_WPTR_BO_FLAGS`,
//      CPU-map it via `mmap(MAP_SHARED | MAP_FIXED, drm_fd, mmap_offset)` (required by Linux
//      `kfd_queue_acquire_buffers` -> `amdgpu_amdkfd_gpuvm_map_gtt_bo_to_gart`!), touch it,
//      and GPUVM-map it via `AMDKFD_IOC_MAP_MEMORY_TO_GPU` (`n_success == 1`) BEFORE `CREATE_QUEUE`.
//   4. Allocate & GPUVM-map GFX11 EOP (`4096 B`) and CWSR buffers, then `CREATE_QUEUE` and
//      page-aligned `mmap` the hardware doorbell on `/dev/kfd`.
// ============================================================================

/// Compute exact GFX11 (`gfx1100` / `gfx1151`) CWSR layout
/// `(ctx_save_restore_size, ctl_stack_size, backing_gtt_bo_bytes)` matching Evo Linux 7.0's strict
/// GFX11 CWSR contract (`cwsr_size` + `ctl_stack_size` + `debug_memory_size`, e.g. `0x1256000` on `gfx1151`).
pub fn gfx11_cwsr_layout(node: &KfdGpuNode) -> (u32, u32, usize) {
    if node.cwsr_size > 0 && node.ctl_stack_size > 0 {
        let debug_sz = if node.debug_memory_size > 0 {
            node.debug_memory_size
        } else {
            0x6000
        };
        let backing = ((node.cwsr_size as usize)
            .saturating_add(node.ctl_stack_size as usize)
            .saturating_add(debug_sz as usize))
        .div_ceil(4096)
            * 4096;
        return (node.cwsr_size, node.ctl_stack_size, backing);
    }
    let max_waves_per_simd = 16u32;
    let max_waves = (node.simd_count.max(1)).saturating_mul(max_waves_per_simd);
    let ctl_stack = ((max_waves.saturating_mul(12) + 8 + 4096).div_ceil(4096) * 4096).max(0x4000);
    let cwsr_size = (node.cu_count.max(1).saturating_mul(128 * 1024)).div_ceil(4096) * 4096;
    let backing = ((cwsr_size as usize) + (ctl_stack as usize) + 0x6000).div_ceil(4096) * 4096;
    (cwsr_size, ctl_stack, backing)
}

/// RAII owner of `/dev/kfd` and `/dev/dri/renderD*` descriptors so child queues/buffers never
/// run `ioctl` teardown against a closed FD regardless of drop order.
struct KfdFdGuard {
    kfd_fd: libc::c_int,
    drm_fd: libc::c_int,
}

impl Drop for KfdFdGuard {
    fn drop(&mut self) {
        unsafe {
            if self.drm_fd >= 0 {
                libc::close(self.drm_fd);
            }
            if self.kfd_fd >= 0 {
                libc::close(self.kfd_fd);
            }
        }
    }
}

/// GPU-visible + CPU-mapped KFD buffer object with RAII unmap/free cleanup.
pub struct KfdGpuBuffer {
    fds: Arc<KfdFdGuard>,
    gpu_id: u32,
    pub handle: u64,
    pub va_addr: u64,
    pub size: usize,
    /// Reserved virtual span (`2 * size` for `AQL_QUEUE_MEM`, else `size`).
    pub va_span: usize,
}

impl KfdGpuBuffer {
    pub fn as_mut_ptr<T>(&self) -> *mut T {
        self.va_addr as *mut T
    }

    pub fn as_ptr<T>(&self) -> *const T {
        self.va_addr as *const T
    }
}

impl Drop for KfdGpuBuffer {
    fn drop(&mut self) {
        unsafe {
            let mut gpu_id = self.gpu_id;
            let mut unmap = KfdIoctlUnmapMemoryFromGpuArgs {
                handle: self.handle,
                device_ids_array_ptr: (&mut gpu_id as *mut u32) as u64,
                n_devices: 1,
                n_success: 0,
            };
            let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &mut unmap);
            let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: self.handle };
            let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
            if self.va_addr != 0 && self.va_span > 0 {
                libc::munmap(self.va_addr as *mut libc::c_void, self.va_span);
            }
        }
    }
}

/// Direct zero-ROCm KFD device context holding `/dev/kfd`, `/dev/dri/renderD*`, and GPUVM VA bump allocator.
pub struct KfdAqlDevice {
    pub node: KfdGpuNode,
    fds: Arc<KfdFdGuard>,
    pub aperture: KfdProcessDeviceApertures,
    next_gpuvm_va: u64,
}

impl KfdAqlDevice {
    /// Open `/dev/kfd` + `/dev/dri/renderD<minor>`, acquire GPUVM, query process apertures,
    /// and configure coherent memory policy for GFX11 / `gfx1151` Linux 7.0 MES.
    pub fn open(node: KfdGpuNode) -> Result<Self> {
        unsafe {
            let kfd_fd = libc::open(c"/dev/kfd".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            if kfd_fd < 0 {
                return Err(PolyglotError::CodegenError("failed to open /dev/kfd".into()));
            }
            let drm_path = std::ffi::CString::new(format!("/dev/dri/renderD{}", node.drm_render_minor))
                .map_err(|_| PolyglotError::CodegenError("invalid render node path".into()))?;
            let drm_fd = libc::open(drm_path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
            if drm_fd < 0 {
                libc::close(kfd_fd);
                return Err(PolyglotError::CodegenError(format!(
                    "failed to open /dev/dri/renderD{}",
                    node.drm_render_minor
                )));
            }

            let mut acq = KfdIoctlAcquireVmArgs {
                drm_fd: drm_fd as u32,
                gpu_id: node.gpu_id,
            };
            if libc::ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &mut acq) != 0 {
                libc::close(drm_fd);
                libc::close(kfd_fd);
                return Err(PolyglotError::CodegenError("AMDKFD_IOC_ACQUIRE_VM failed".into()));
            }

            // Discover exact `[gpuvm_base, gpuvm_limit]` from kernel via the required 2-step protocol:
            // Step 1: query `num_of_nodes == 0` -> kernel writes exact node count; passing a larger
            // static buffer count directly returns EINVAL on Linux 7.0 KFD.
            let mut count_args = KfdIoctlGetProcessAperturesNewArgs {
                kfd_process_device_apertures_ptr: 0,
                num_of_nodes: 0,
                pad: 0,
            };
            if libc::ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &mut count_args) != 0
                || count_args.num_of_nodes == 0
            {
                libc::close(drm_fd);
                libc::close(kfd_fd);
                return Err(PolyglotError::CodegenError(
                    "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW count query failed".into(),
                ));
            }
            let mut aps = vec![KfdProcessDeviceApertures::default(); count_args.num_of_nodes as usize];
            let mut ap_args = KfdIoctlGetProcessAperturesNewArgs {
                kfd_process_device_apertures_ptr: aps.as_mut_ptr() as u64,
                num_of_nodes: aps.len() as u32,
                pad: 0,
            };
            if libc::ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &mut ap_args) != 0 {
                libc::close(drm_fd);
                libc::close(kfd_fd);
                return Err(PolyglotError::CodegenError(
                    "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW failed".into(),
                ));
            }
            let aperture = aps[..(ap_args.num_of_nodes as usize).min(aps.len())]
                .iter()
                .copied()
                .find(|a| a.gpu_id == node.gpu_id)
                .ok_or_else(|| {
                    libc::close(drm_fd);
                    libc::close(kfd_fd);
                    PolyglotError::CodegenError(format!(
                        "gpu_id {} missing from KFD process apertures",
                        node.gpu_id
                    ))
                })?;

            // Exact libhsakmt Linux 7.0 GFX11 memory policy + RUNTIME_ENABLE + XNACK=0
            let mut pol = KfdIoctlSetMemoryPolicyArgs {
                alternate_aperture_base: 0x20_0000,
                alternate_aperture_size: 0x7fff_ffe0_0000,
                gpu_id: node.gpu_id,
                default_policy: KFD_IOC_CACHE_POLICY_NONCOHERENT,
                alternate_policy: KFD_IOC_CACHE_POLICY_COHERENT,
                misc_process_flag: 0,
            };
            let _ = libc::ioctl(kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, &mut pol);
            let mut rt_en = KfdIoctlRuntimeEnableArgs {
                r_debug: 0,
                mode_mask: 1,
                capabilities_mask: 0,
            };
            let _ = libc::ioctl(kfd_fd, AMDKFD_IOC_RUNTIME_ENABLE, &mut rt_en);
            let mut xnack_mode: i32 = 0;
            let _ = libc::ioctl(kfd_fd, AMDKFD_IOC_SET_XNACK_MODE, &mut xnack_mode);

            // Start bump allocations 4 MiB above `gpuvm_base` (2 MiB aligned)
            let start_va = (aperture.gpuvm_base.saturating_add(0x40_0000) + 0x1F_FFFF) & !0x1F_FFFF;
            Ok(Self {
                node,
                fds: Arc::new(KfdFdGuard { kfd_fd, drm_fd }),
                aperture,
                next_gpuvm_va: start_va,
            })
        }
    }

    /// Allocate, CPU-map on `drm_fd` (`MAP_SHARED | MAP_FIXED`), fault-in, and GPUVM-map a KFD BO.
    /// When `is_aql_ring` is true, reserves `2 * size` VA and aliases both halves per `libhsakmt`.
    pub fn alloc_mapped_bo(
        &mut self,
        size_bytes: usize,
        flags: u32,
        is_aql_ring: bool,
    ) -> Result<KfdGpuBuffer> {
        if is_aql_ring != ((flags & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) != 0) {
            return Err(PolyglotError::CodegenError(
                "alloc_mapped_bo: is_aql_ring must match KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM"
                    .into(),
            ));
        }
        let size = size_bytes
            .max(4096)
            .checked_add(4095)
            .map(|v| v & !4095)
            .ok_or_else(|| PolyglotError::CodegenError("KFD BO size overflow".into()))?;
        let va_span = if is_aql_ring {
            size.checked_mul(2)
                .ok_or_else(|| PolyglotError::CodegenError("KFD AQL ring VA span overflow".into()))?
        } else {
            size
        };
        // Keep 64 KiB guard alignment between distinct BOs so AQL/wptr pages never share a region
        let va_hint = (self.next_gpuvm_va + 0xFFFF) & !0xFFFF;
        if va_hint.saturating_add(va_span as u64) > self.aperture.gpuvm_limit {
            return Err(PolyglotError::CodegenError(
                "exhausted KFD GPUVM aperture".into(),
            ));
        }

        unsafe {
            let guard_span = va_span + 8192;
            let reserved_base = libc::mmap(
                std::ptr::null_mut(),
                guard_span,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if reserved_base == libc::MAP_FAILED {
                return Err(PolyglotError::CodegenError("mmap VA reservation failed".into()));
            }
            let va_addr = (reserved_base as u64) + 4096;
            let reserved = reserved_base;
            let va_span_unmap = guard_span;
            if va_addr < self.aperture.gpuvm_base
                || va_addr.saturating_add(va_span as u64) > self.aperture.gpuvm_limit
            {
                libc::munmap(reserved, va_span_unmap);
                return Err(PolyglotError::CodegenError(format!(
                    "reserved VA 0x{va_addr:x} outside KFD GPUVM aperture [0x{:x}, 0x{:x}]",
                    self.aperture.gpuvm_base, self.aperture.gpuvm_limit
                )));
            }
            self.next_gpuvm_va = self.next_gpuvm_va.max(va_addr.saturating_add(va_span as u64));

            // For AQL_QUEUE_MEM, Linux `amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu` halves `alloc.size`
            // for backing pages (`size >>= 1`) and maps both contiguous halves across `va_span = 2 * ring_bytes`.
            let mut alloc = KfdIoctlAllocMemoryOfGpuArgs {
                va_addr,
                size: va_span as u64,
                handle: 0,
                mmap_offset: 0,
                gpu_id: self.node.gpu_id,
                flags,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut alloc) != 0 {
                libc::munmap(reserved, va_span);
                return Err(PolyglotError::CodegenError(format!(
                    "AMDKFD_IOC_ALLOC_MEMORY_OF_GPU failed (va=0x{va_addr:x}, size={size}, flags=0x{flags:x})"
                )));
            }

            // CPU-map onto `va_addr` via `drm_fd` with `MAP_SHARED | MAP_FIXED`
            // (CRITICAL for Linux 7.0 MES `kfd_queue_acquire_buffers` -> `vma->vm_file == drm_file`!)
            let cpu_map = libc::mmap(
                va_addr as *mut libc::c_void,
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.fds.drm_fd,
                alloc.mmap_offset as libc::off_t,
            );
            if cpu_map == libc::MAP_FAILED {
                let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                libc::munmap(reserved, va_span);
                return Err(PolyglotError::CodegenError(
                    "mmap(drm_fd, MAP_SHARED|MAP_FIXED) failed for KFD BO".into(),
                ));
            }
            if is_aql_ring {
                let cpu_map2 = libc::mmap(
                    (va_addr + size as u64) as *mut libc::c_void,
                    size,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    self.fds.drm_fd,
                    alloc.mmap_offset as libc::off_t,
                );
                if cpu_map2 == libc::MAP_FAILED {
                    let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                    let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                    libc::munmap(reserved, va_span);
                    return Err(PolyglotError::CodegenError(
                        "mmap 2nd alias half failed for AQL ring BO".into(),
                    ));
                }
            }

            // Fault in the first page on CPU so backing GTT pages are resident before GPUVM map
            std::ptr::write_volatile(va_addr as *mut u64, 0);

            // Map into process GPUVM and verify `n_success == 1` (prevents GCVM L2 fault 0x3!)
            let mut gpu_id = self.node.gpu_id;
            let mut map = KfdIoctlMapMemoryToGpuArgs {
                handle: alloc.handle,
                device_ids_array_ptr: (&mut gpu_id as *mut u32) as u64,
                n_devices: 1,
                n_success: 0,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map) != 0
                || map.n_success != 1
            {
                let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                libc::munmap(reserved, va_span);
                return Err(PolyglotError::CodegenError(format!(
                    "AMDKFD_IOC_MAP_MEMORY_TO_GPU failed (va=0x{va_addr:x}, n_success={})",
                    map.n_success
                )));
            }

            Ok(KfdGpuBuffer {
                fds: Arc::clone(&self.fds),
                gpu_id: self.node.gpu_id,
                handle: alloc.handle,
                va_addr,
                size,
                va_span,
            })
        }
    }

    /// Create a live GFX11 / Linux 7.0 MES AQL compute queue with dedicated GTT `wptr/rptr` BO,
    /// 2x-aliased AQL ring, EOP buffer, CWSR buffer, and page-aligned hardware doorbell `mmap`.
    pub fn create_aql_queue(&mut self, ring_packets: usize) -> Result<KfdAqlQueue> {
        if !ring_packets.is_power_of_two() || ring_packets < 64 {
            return Err(PolyglotError::CodegenError(
                "AQL ring_packets must be a power of 2 >= 64".into(),
            ));
        }
        let ring_bytes = ring_packets * std::mem::size_of::<HsaKernelDispatchPacket>();
        // Match verified Linux 7.0 GFX11 (`gfx1151`) ROCr/KFD queue BO layout:
        //  - AQL ring: 2x-aliased GTT (`KFD_GFX11_AQL_RING_BO_FLAGS`, `AQL_QUEUE_MEM`)
        //  - wptr/rptr page: dedicated GTT BO (`KFD_GFX11_MES_WPTR_BO_FLAGS`), wptr at +0x38, rptr at +0x80
        //  - EOP buffer: VRAM executable (`0xd0000001`), CWSR: GTT (`0x90000002`)
        //  - Doorbell BO: allocated & GPUVM-mapped (`0x94000008`) after CREATE_QUEUE!
        let ring_bo = self.alloc_mapped_bo(ring_bytes, KFD_GFX11_AQL_RING_BO_FLAGS, true)?;
        let wptr_rptr_bo = self.alloc_mapped_bo(4096, KFD_GFX11_MES_WPTR_BO_FLAGS, false)?;
        let eop_flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let eop_bo = self.alloc_gpu_only_bo(4096, eop_flags)?;
        let (cwsr_size, ctl_stack_size, cwsr_backing_bytes) = gfx11_cwsr_layout(&self.node);
        let cwsr_flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        let cwsr_bo = self.alloc_mapped_bo(cwsr_backing_bytes, cwsr_flags, false)?;

        // Pre-fill idle AQL ring slots with HSA_PACKET_TYPE_INVALID = 1 and zero amd_queue_t page
        let wptr_va = wptr_rptr_bo.va_addr + 0x38;
        let rptr_va = wptr_rptr_bo.va_addr + 0x80;
        unsafe {
            preinit_aql_ring_invalid(
                ring_bo.as_mut_ptr::<HsaKernelDispatchPacket>(),
                ring_packets,
            );
            std::ptr::write_bytes(wptr_rptr_bo.as_mut_ptr::<u8>(), 0, 4096);
            fence(Ordering::SeqCst);
        }

        let mut create = KfdIoctlCreateQueueArgs {
            ring_base_address: ring_bo.va_addr,
            write_pointer_address: wptr_va,
            read_pointer_address: rptr_va,
            doorbell_offset: 0,
            ring_size: ring_bo.size as u32,
            gpu_id: self.node.gpu_id,
            queue_type: KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            queue_percentage: 100,
            queue_priority: 7,
            queue_id: 0,
            eop_buffer_address: eop_bo.va_addr,
            eop_buffer_size: eop_bo.size as u64,
            ctx_save_restore_address: cwsr_bo.va_addr,
            ctx_save_restore_size: cwsr_size,
            ctl_stack_size,
            sdma_engine_id: 0,
            metadata_ring_size: 0,
        };
        let page_size = unsafe { (libc::sysconf(libc::_SC_PAGESIZE).max(4096)) as u64 };
        let db_slice = if self.node.gfx_target_version >= 90_000 {
            page_size.saturating_mul(2)
        } else {
            page_size
        };
        let (doorbell_bo, doorbell_reg) = unsafe {
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &mut create) != 0 {
                return Err(PolyglotError::CodegenError(
                    "AMDKFD_IOC_CREATE_QUEUE failed".into(),
                ));
            }
            let db_page_off = create.doorbell_offset & !(db_slice - 1);
            let db_in_page = (create.doorbell_offset & (db_slice - 1)) as usize;
            let db_bo = self.alloc_doorbell_bo(db_slice as usize, db_page_off)?;
            let reg = (db_bo.va_addr as *mut u8).add(db_in_page) as *mut u64;
            (db_bo, reg)
        };

        Ok(KfdAqlQueue {
            fds: Arc::clone(&self.fds),
            gfx_target_version: self.node.gfx_target_version,
            queue_id: create.queue_id,
            ring_packets,
            ring_bo,
            wptr_rptr_bo,
            _eop_bo: eop_bo,
            _cwsr_bo: cwsr_bo,
            _doorbell_bo: doorbell_bo,
            doorbell_reg,
        })
    }

    /// Allocate a USERPTR KFD BO backed by anonymous shared CPU pages (zero-copy coherent on APU/GFX11).
    pub fn alloc_userptr_bo(&mut self, size_bytes: usize, flags: u32) -> Result<KfdGpuBuffer> {
        let size = size_bytes.max(4096).div_ceil(4096) * 4096;
        unsafe {
            let guard_span = size + 8192;
            let base = libc::mmap(
                std::ptr::null_mut(),
                guard_span,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if base == libc::MAP_FAILED {
                return Err(PolyglotError::CodegenError("mmap guard reserve failed".into()));
            }
            let va_addr = (base as u64) + 4096;
            let mapped = libc::mmap(
                va_addr as *mut libc::c_void,
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if mapped == libc::MAP_FAILED {
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("mmap USERPTR backing failed".into()));
            }
            std::ptr::write_volatile(va_addr as *mut u64, 0);
            let mut alloc = KfdIoctlAllocMemoryOfGpuArgs {
                va_addr,
                size: size as u64,
                handle: 0,
                mmap_offset: va_addr,
                gpu_id: self.node.gpu_id,
                flags,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut alloc) != 0 {
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("ALLOC USERPTR failed".into()));
            }
            let mut gpu_id = self.node.gpu_id;
            let mut map = KfdIoctlMapMemoryToGpuArgs {
                handle: alloc.handle,
                device_ids_array_ptr: (&mut gpu_id as *mut u32) as u64,
                n_devices: 1,
                n_success: 0,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map) != 0
                || map.n_success != 1
            {
                let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("MAP USERPTR failed".into()));
            }
            Ok(KfdGpuBuffer {
                fds: Arc::clone(&self.fds),
                gpu_id: self.node.gpu_id,
                handle: alloc.handle,
                va_addr,
                size,
                va_span: size,
            })
        }
    }

    /// Allocate a GPU-only BO (e.g. VRAM EOP buffer, no CPU mmap needed).
    pub fn alloc_gpu_only_bo(&mut self, size_bytes: usize, flags: u32) -> Result<KfdGpuBuffer> {
        let size = size_bytes.max(4096).div_ceil(4096) * 4096;
        unsafe {
            let guard_span = size + 8192;
            let base = libc::mmap(
                std::ptr::null_mut(),
                guard_span,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if base == libc::MAP_FAILED {
                return Err(PolyglotError::CodegenError("mmap VRAM reserve failed".into()));
            }
            let va_addr = (base as u64) + 4096;
            let mut alloc = KfdIoctlAllocMemoryOfGpuArgs {
                va_addr,
                size: size as u64,
                handle: 0,
                mmap_offset: 0,
                gpu_id: self.node.gpu_id,
                flags,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut alloc) != 0 {
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("ALLOC GPU-only BO failed".into()));
            }
            let mut gpu_id = self.node.gpu_id;
            let mut map = KfdIoctlMapMemoryToGpuArgs {
                handle: alloc.handle,
                device_ids_array_ptr: (&mut gpu_id as *mut u32) as u64,
                n_devices: 1,
                n_success: 0,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map) != 0
                || map.n_success != 1
            {
                let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("MAP GPU-only BO failed".into()));
            }
            Ok(KfdGpuBuffer {
                fds: Arc::clone(&self.fds),
                gpu_id: self.node.gpu_id,
                handle: alloc.handle,
                va_addr,
                size,
                va_span: size,
            })
        }
    }

    /// Allocate & GPUVM-map the KFD DOORBELL BO (`0x94000008`), required on Linux 7.0 GFX11 MES!
    fn alloc_doorbell_bo(&mut self, slice_bytes: usize, db_page_off: u64) -> Result<KfdGpuBuffer> {
        let flags = KFD_IOC_ALLOC_MEM_FLAGS_DOORBELL
            | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        unsafe {
            let guard_span = slice_bytes + 8192;
            let base = libc::mmap(
                std::ptr::null_mut(),
                guard_span,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            if base == libc::MAP_FAILED {
                return Err(PolyglotError::CodegenError("mmap doorbell reserve failed".into()));
            }
            let va_addr = (base as u64) + 4096;
            let mut alloc = KfdIoctlAllocMemoryOfGpuArgs {
                va_addr,
                size: slice_bytes as u64,
                handle: 0,
                mmap_offset: 0,
                gpu_id: self.node.gpu_id,
                flags,
            };
            if libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &mut alloc) != 0 {
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("ALLOC DOORBELL BO failed".into()));
            }
            let mapped = libc::mmap(
                va_addr as *mut libc::c_void,
                slice_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.fds.kfd_fd,
                db_page_off as libc::off_t,
            );
            if mapped == libc::MAP_FAILED {
                let mut free = KfdIoctlFreeMemoryOfGpuArgs { handle: alloc.handle };
                let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &mut free);
                libc::munmap(base, guard_span);
                return Err(PolyglotError::CodegenError("mmap DOORBELL BO on /dev/kfd failed".into()));
            }
            let mut gpu_id = self.node.gpu_id;
            let mut map = KfdIoctlMapMemoryToGpuArgs {
                handle: alloc.handle,
                device_ids_array_ptr: (&mut gpu_id as *mut u32) as u64,
                n_devices: 1,
                n_success: 0,
            };
            let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mut map);
            Ok(KfdGpuBuffer {
                fds: Arc::clone(&self.fds),
                gpu_id: self.node.gpu_id,
                handle: alloc.handle,
                va_addr,
                size: slice_bytes,
                va_span: slice_bytes,
            })
        }
    }
}

/// Live user-mode GFX11 AQL queue with hardware doorbell pointer and automatic cleanup.
pub struct KfdAqlQueue {
    fds: Arc<KfdFdGuard>,
    pub gfx_target_version: u32,
    pub queue_id: u32,
    pub ring_packets: usize,
    pub ring_bo: KfdGpuBuffer,
    pub wptr_rptr_bo: KfdGpuBuffer,
    _eop_bo: KfdGpuBuffer,
    _cwsr_bo: KfdGpuBuffer,
    _doorbell_bo: KfdGpuBuffer,
    pub doorbell_reg: *mut u64,
}

impl KfdAqlQueue {
    /// Submit a 1D AQL kernel dispatch packet and spin-wait on `signal` until the CP decrements it to 0.
    ///
    /// # Safety
    /// Caller must ensure `kernel_object_va` and `kernarg_va` are valid GPUVM-mapped addresses for
    /// this device, and that no other thread mutates `signal_bo` concurrently while this dispatch is in flight.
    pub unsafe fn dispatch_and_wait_1d(
        &self,
        grid_x: u32,
        workgroup_x: u16,
        kernel_object_va: u64,
        kernarg_va: u64,
        signal_bo: &KfdGpuBuffer,
        lds_bytes: u32,
        timeout_ms: u64,
    ) -> Result<u64> {
        if signal_bo.size < std::mem::size_of::<HsaAmdSignal>() || (signal_bo.va_addr & 63) != 0 {
            return Err(PolyglotError::CodegenError(
                "signal_bo must be 64-byte aligned and at least 64 bytes".into(),
            ));
        }
        // Initialize signal via raw volatile write (no `&mut` held across GPU concurrent writes)
        std::ptr::write_volatile(
            signal_bo.as_mut_ptr::<HsaAmdSignal>(),
            HsaAmdSignal::new_pending(1),
        );
        fence(Ordering::Release);
        let sig = &*signal_bo.as_ptr::<HsaAmdSignal>();
        let pkt = HsaKernelDispatchPacket::new_1d(
            grid_x,
            workgroup_x,
            kernel_object_va,
            kernarg_va,
            signal_bo.va_addr,
            lds_bytes,
        );
        let wptr = &*((self.wptr_rptr_bo.va_addr + 0x38) as *const AtomicU64);
        let rptr = &*((self.wptr_rptr_bo.va_addr + 0x80) as *const AtomicU64);
        let use_mes_wptr_doorbell = self.gfx_target_version >= 110_000;
        let idx = submit_aql_packet_and_ring_doorbell_with_mode(
            self.ring_bo.as_mut_ptr::<HsaKernelDispatchPacket>(),
            self.ring_packets,
            wptr,
            rptr,
            self.doorbell_reg,
            &pkt,
            use_mes_wptr_doorbell,
        )?;
        let t0 = std::time::Instant::now();
        while sig.value.load(Ordering::Acquire) > 0 {
            if t0.elapsed().as_millis() as u64 >= timeout_ms {
                return Err(PolyglotError::CodegenError(format!(
                    "KFD AQL dispatch timed out after {timeout_ms}ms (queue_id={}, pkt={idx}, rptr={})",
                    self.queue_id,
                    rptr.load(Ordering::Acquire)
                )));
            }
            std::hint::spin_loop();
        }
        Ok(idx)
    }
}

impl Drop for KfdAqlQueue {
    fn drop(&mut self) {
        unsafe {
            let mut dq = KfdIoctlDestroyQueueArgs {
                queue_id: self.queue_id,
                pad: 0,
            };
            let _ = libc::ioctl(self.fds.kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &mut dq);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kfd_strix_halo_gfx1151_topology_aql_and_doorbell_submission() {
        // 1. Verify exact `gfx1151` (Strix Halo / Evo Radeon 8060S: 40 CUs, 80 SIMDs, Linux 7.0 CWSR) topology parsing
        let evo_props = "\
cpu_cores_count 0\n\
simd_count 80\n\
simd_per_cu 2\n\
gfx_target_version 110501\n\
drm_render_minor 128\n\
vendor_id 4098\n\
device_id 5510\n\
cwsr_size 19185664\n\
ctl_stack_size 16384\n\
debug_memory_size 24576\n";
        let node = parse_kfd_node_properties(1, 54321, evo_props).expect("parse Evo gfx1151 node");
        assert_eq!(node.gfx_arch_name, "gfx1151");
        assert_eq!(node.cu_count, 40);
        assert_eq!(node.drm_render_minor, 128);
        assert_eq!(node.cwsr_size, 19_185_664);
        assert_eq!(node.ctl_stack_size, 16_384);
        assert_eq!(node.debug_memory_size, 24_576);

        // 2. Verify pre-init idle slots to HSA_PACKET_TYPE_INVALID=1, AQL packet publishing,
        //    ring overflow guard & GFX11 MES hardware doorbell write (`pkt_idx + 1 = new_wptr`)
        let mut ring = [HsaKernelDispatchPacket::default(); 4];
        unsafe {
            preinit_aql_ring_invalid(ring.as_mut_ptr(), ring.len());
        }
        assert!(ring.iter().all(|p| p.header == HSA_PACKET_TYPE_INVALID));
        let wptr = AtomicU64::new(0);
        let rptr = AtomicU64::new(0);
        let mut doorbell: u64 = 0xFFFF_FFFF;
        let sig = HsaAmdSignal::new_pending(1);
        let pkt = HsaKernelDispatchPacket::new_1d(
            1024,
            64,
            0x7F00_1000_0000,
            0x7F00_2000_0000,
            (&sig as *const HsaAmdSignal) as u64,
            0,
        );
        let idx = unsafe {
            submit_aql_packet_and_ring_doorbell(
                ring.as_mut_ptr(),
                ring.len(),
                &wptr,
                &rptr,
                &mut doorbell as *mut u64,
                &pkt,
            )
        }
        .expect("submit AQL");
        assert_eq!(idx, 0);
        assert_eq!(doorbell, 1, "GFX11 MES doorbell must receive pkt_idx + 1 (new wptr)");
        assert_eq!(ring[0].header, HsaKernelDispatchPacket::kernel_dispatch_header());
        assert_eq!(ring[1].header, HSA_PACKET_TYPE_INVALID);
        assert_eq!(ring[0].grid_size_x, 1024);
        assert_eq!(ring[0].workgroup_size_x, 64);
        assert_eq!(ring[0].kernel_object, 0x7F00_1000_0000);
        assert_eq!(sig.value.load(Ordering::Acquire), 1);

        // Ring overflow guard: filling 3 more slots succeeds, 5th fails cleanly without clobbering slot 0
        for expected in 1..4u64 {
            let i = unsafe {
                submit_aql_packet_and_ring_doorbell(
                    ring.as_mut_ptr(),
                    ring.len(),
                    &wptr,
                    &rptr,
                    &mut doorbell as *mut u64,
                    &pkt,
                )
            }
            .unwrap();
            assert_eq!(i, expected);
            assert_eq!(doorbell, expected + 1);
        }
        assert!(unsafe {
            submit_aql_packet_and_ring_doorbell(
                ring.as_mut_ptr(),
                ring.len(),
                &wptr,
                &rptr,
                &mut doorbell as *mut u64,
                &pkt,
            )
        }
        .is_err());

        // 3. Verify Evo Linux 7.0 strict GFX11 CWSR contract & wptr BO flags
        assert_ne!(KFD_GFX11_MES_WPTR_BO_FLAGS & KFD_IOC_ALLOC_MEM_FLAGS_GTT, 0);
        assert_ne!(KFD_GFX11_MES_WPTR_BO_FLAGS & KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE, 0);
        assert_ne!(KFD_GFX11_MES_WPTR_BO_FLAGS & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT, 0);
        assert_ne!(KFD_GFX11_MES_WPTR_BO_FLAGS & KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED, 0);
        assert_eq!(
            KFD_GFX11_MES_WPTR_BO_FLAGS & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM,
            0,
            "wptr BO must NOT set AQL_QUEUE_MEM (avoids GCVM L2 fault 0x3 on Linux 7.0 MES)"
        );
        let (cwsr_sz, ctl_sz, backing_sz) = gfx11_cwsr_layout(&node);
        assert_eq!(cwsr_sz, 19_185_664);
        assert_eq!(ctl_sz, 16_384);
        assert_eq!(backing_sz, 0x1256000);

        // 4. Probe host safely (gracefully reports 0 AMD GPUs on NVIDIA host without panicking)
        let rep = probe_kfd_gpus();
        assert_eq!(rep.kfd_device_present, Path::new("/dev/kfd").exists());
    }
}
