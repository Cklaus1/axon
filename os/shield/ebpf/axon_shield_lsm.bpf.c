// SPDX-License-Identifier: GPL-2.0
// Axon Shield CO-RE BPF-LSM Kernel Policy Sensor (Tetragon-Class Synchronous Enforcement)
// Build with: bash os/shield/ebpf/build_bpf.sh --self-test
//
// Enforces synchronously inside the Linux kernel LSM hook path with ring-buffer event emission:
// 1. lsm/bprm_check_security: blocks fileless memfd_create / /dev/shm execution
// 2. lsm/ptrace_access_check: blocks unauthorized cross-UID ptrace attachment
// 3. lsm/file_open: resolves full VFS path via bpf_d_path and blocks write opens on /etc/shadow & /boot/*

#include "vmlinux.h"
#include "axon_bpf_minimal.h"

#ifndef EPERM
#define EPERM 1
#endif
#ifndef EACCES
#define EACCES 13
#endif
#ifndef O_WRONLY
#define O_WRONLY 01
#endif
#ifndef O_RDWR
#define O_RDWR 02
#endif

struct axon_lsm_event {
    __u32 pid;
    __u32 uid;
    __u32 hook_id; // 1=bprm, 2=ptrace, 3=file_open
    __u32 action;  // 0=allow, 1=deny
    char comm[16];
    char target[64];
};

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);
} axon_shield_events SEC(".maps");

static __always_inline int has_prefix(const char *s, const char *prefix, int n) {
    for (int i = 0; i < n; i++) {
        if (s[i] != prefix[i])
            return 0;
    }
    return 1;
}

static __always_inline void emit_event_buf(__u32 hook_id, __u32 action, const char target[64]) {
    struct axon_lsm_event *ev = bpf_ringbuf_reserve(&axon_shield_events, sizeof(*ev), 0);
    if (!ev)
        return;
    ev->pid = bpf_get_current_pid_tgid() >> 32;
    ev->uid = (__u32)bpf_get_current_uid_gid();
    ev->hook_id = hook_id;
    ev->action = action;
    bpf_get_current_comm(&ev->comm, sizeof(ev->comm));
    __builtin_memcpy(ev->target, target, 64);
    bpf_ringbuf_submit(ev, 0);
}

SEC("lsm/bprm_check_security")
int axon_lsm_bprm_check(unsigned long long *ctx) {
    struct linux_binprm *bprm = (struct linux_binprm *)ctx[0];
    if (!bprm)
        return 0;
    char fname[64] = {};
    const char *raw = 0;
    if (AXON_CORE_READ_INTO(&raw, bprm, filename) < 0 || !raw)
        return 0;
    if (bpf_probe_read_kernel_str(fname, sizeof(fname), raw) <= 0)
        return 0;
    if (has_prefix(fname, "memfd:", 6) || has_prefix(fname, "/dev/shm/", 9)) {
        emit_event_buf(1, 1, fname);
        return -EPERM;
    }
    return 0;
}

SEC("lsm/ptrace_access_check")
int axon_lsm_ptrace_check(unsigned long long *ctx) {
    struct task_struct *child = (struct task_struct *)ctx[0];
    if (!child)
        return 0;
    __u32 caller_uid = (__u32)bpf_get_current_uid_gid();
    const struct cred *rc = 0;
    if (AXON_CORE_READ_INTO(&rc, child, real_cred) < 0 || !rc)
        return 0;
    kuid_t kuid = {};
    if (AXON_CORE_READ_INTO(&kuid, rc, uid) < 0)
        return 0;
    if (caller_uid != 0 && caller_uid != kuid.val) {
        char tag[64] = "ptrace_cross_uid";
        emit_event_buf(2, 1, tag);
        return -EPERM;
    }
    return 0;
}

SEC("lsm/file_open")
int axon_lsm_file_open(unsigned long long *ctx) {
    struct file *file = (struct file *)ctx[0];
    if (!file)
        return 0;
    unsigned int flags = 0;
    if (AXON_CORE_READ_INTO(&flags, file, f_flags) < 0)
        return 0;
    if (!(flags & (O_WRONLY | O_RDWR)))
        return 0;
    char full_path[64] = {};
    if (bpf_d_path(__builtin_preserve_access_index(&file->f_path), full_path, sizeof(full_path)) < 0)
        return 0;
    if (has_prefix(full_path, "/etc/shadow", 11) || has_prefix(full_path, "/boot/", 6)) {
        emit_event_buf(3, 1, full_path);
        return -EACCES;
    }
    return 0;
}

char LICENSE[] SEC("license") = "GPL";
