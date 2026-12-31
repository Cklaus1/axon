/* SPDX-License-Identifier: GPL-2.0 */
/* Minimal self-contained CO-RE BPF helper definitions (compiles with clang -target bpf
 * against bpftool-dumped vmlinux.h without requiring host libbpf-dev headers). */
#ifndef AXON_BPF_MINIMAL_H
#define AXON_BPF_MINIMAL_H

#define SEC(name) __attribute__((section(name), used))
#define __always_inline inline __attribute__((always_inline))

#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name

/* Standard BPF helper function IDs from UAPI linux/bpf.h */
static long (*const bpf_probe_read_kernel)(void *dst, __u32 size, const void *unsafe_ptr) =
    (void *)113;
static long (*const bpf_probe_read_kernel_str)(void *dst, __u32 size, const void *unsafe_ptr) =
    (void *)115;
static __u64 (*const bpf_get_current_pid_tgid)(void) = (void *)14;
static __u64 (*const bpf_get_current_uid_gid)(void) = (void *)15;
static long (*const bpf_get_current_comm)(void *buf, __u32 size_of_buf) = (void *)16;
static void *(*const bpf_ringbuf_reserve)(void *ringbuf, __u64 size, __u64 flags) = (void *)131;
static void (*const bpf_ringbuf_submit)(void *data, __u64 flags) = (void *)132;
static long (*const bpf_d_path)(const struct path *path, char *buf, __u32 sz) = (void *)147;

/* Verifier-safe CO-RE field read using clang's __builtin_preserve_access_index + bpf_probe_read_kernel */
#define AXON_CORE_READ_INTO(dst, src, field)                                                       \
    bpf_probe_read_kernel((dst), sizeof(*(dst)), __builtin_preserve_access_index(&((src)->field)))

#endif /* AXON_BPF_MINIMAL_H */
