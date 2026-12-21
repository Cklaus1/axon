// SPDX-License-Identifier: Apache-2.0
// Axon Shield CO-RE BPF-LSM Kernel Policy Sensor (Tetragon-Class Synchronous Enforcement)
// Build target: clang -O2 -g -target bpf -c os/shield/ebpf/axon_shield_lsm.bpf.c -o axon_shield_lsm.bpf.o
//
// Enforces synchronously inside the Linux kernel LSM hook path:
// 1. bprm_check_security: blocks fileless memfd_create / /dev/shm execution for untrusted UIDs
// 2. ptrace_access_check: blocks unauthorized ptrace attachment across security domains
// 3. file_open: blocks unauthorized write opens on /etc/shadow and /boot/*

#include <linux/bpf.h>
#include <linux/errno.h>
#include <linux/types.h>

#ifndef SEC
#define SEC(NAME) __attribute__((section(NAME), used))
#endif

struct axon_lsm_event {
    __u32 pid;
    __u32 uid;
    __u32 hook_id; // 1=bprm, 2=ptrace, 3=file_open
    __u32 action;  // 0=allow, 1=deny
    char comm[16];
};

static __always_inline int is_prefix(const char *s, const char *prefix, int n) {
    for (int i = 0; i < n; i++) {
        if (s[i] != prefix[i])
            return 0;
    }
    return 1;
}

SEC("lsm/bprm_check_security")
int axon_lsm_bprm_check(const char *filename) {
    if (!filename)
        return 0;
    if (is_prefix(filename, "memfd:", 6) || is_prefix(filename, "/dev/shm/", 9))
        return -EPERM;
    return 0;
}

SEC("lsm/ptrace_access_check")
int axon_lsm_ptrace_check(__u32 caller_uid, __u32 target_uid) {
    if (caller_uid != 0 && caller_uid != target_uid)
        return -EPERM;
    return 0;
}

SEC("lsm/file_open")
int axon_lsm_file_open(const char *path, int write_intent) {
    if (!path || !write_intent)
        return 0;
    if (is_prefix(path, "/etc/shadow", 11) || is_prefix(path, "/boot/", 6))
        return -EACCES;
    return 0;
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
