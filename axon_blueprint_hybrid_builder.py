#!/usr/bin/env python3
"""Hybrid builder helpers: INT4-g64 Hadamard-64 unpacking (CPU-only, numpy)."""
from __future__ import annotations
import numpy as np

def hadamard64():
    H=np.array([[1.0]],dtype=np.float32)
    while H.shape[0]<64:
        H=np.block([[H,H],[H,-H]])
    return H/np.sqrt(64.0)

_H=hadamard64()
def unpack_int4_g64_hadamard(packed, scales, shape=None, group_size=64):
    """packed: uint8 array, 2 int4 per byte, little-endian nibble order.
    scales: per-group float array. Returns float32 dequantized, Hadamard-rotated back."""
    packed=np.asarray(packed)
    lo=(packed & 0x0F).astype(np.int8); hi=((packed>>4)&0x0F).astype(np.int8)
    q=np.stack([lo,hi],axis=-1).reshape(-1).astype(np.float32)-8.0
    if shape is not None:
        q=q.reshape(shape)
    # group scales along last dim
    if scales is not None:
        s=np.asarray(scales,dtype=np.float32)
        # broadcast: reshape scales to (..., groups, 1) if needed
        try:
            q=q * s.reshape(*([1]*(q.ndim-1)), -1, 1) if s.size>1 else q*s
        except Exception:
            q=q*s
    # inverse Hadamard on last dim in blocks of 64
    if q.shape[-1]>=64:
        flat=q.reshape(*q.shape[:-1], -1, 64)
        flat=np.einsum('...ij,jk->...ik', flat, _H.T)
        q=flat.reshape(q.shape)
    return q.astype(np.float32)

def pack_int4_g64(values, group_size=64):
    v=np.asarray(values,dtype=np.float32)
    flat=v.reshape(-1, group_size) if v.size%group_size==0 else v.reshape(-1)
    scales=np.max(np.abs(flat),axis=-1,keepdims=True)/7.0+1e-12
    q=np.clip(np.round(flat/scales),-8,7).astype(np.int8)+8
    q=q.reshape(-1)
    lo=(q[0::2]&0x0F).astype(np.uint8)
    hi=np.zeros_like(lo)
    if q.size>1: hi[:len(q[1::2])]=(q[1::2]&0x0F).astype(np.uint8)
    packed=lo | (hi<<4)
    return packed, scales.reshape(-1).astype(np.float32)
