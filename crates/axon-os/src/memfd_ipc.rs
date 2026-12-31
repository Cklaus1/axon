//! Wave G4 (`OS-IPC-1`) — Linux zero-copy sealed `memfd` + `SCM_RIGHTS` FD-passing IPC.
//!
//! Large immutable payloads (tensors, ELF artifacts, DOM trees, coreutil slices) are sealed
//! via `memfd_create(MFD_CLOEXEC | MFD_ALLOW_SEALING)` + `F_ADD_SEALS` and passed by file
//! descriptor over `AF_UNIX` `SCM_RIGHTS` with zero byte copies.

use std::ffi::CString;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;

fn err_io(ctx: &str, e: std::io::Error) -> String {
    format!("{ctx}: {e}")
}

#[repr(C, align(8))]
struct AlignedCmsgBuf([u8; 64]);

/// Create a `memfd`, write `payload`, rewind to offset 0, and apply all immutability seals.
pub fn create_sealed_memfd(name: &str, payload: &[u8]) -> Result<OwnedFd, String> {
    let cname = CString::new(name).map_err(|e| format!("memfd_create name: {e}"))?;
    let raw_fd = unsafe {
        libc::memfd_create(
            cname.as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if raw_fd < 0 {
        return Err(err_io("memfd_create", std::io::Error::last_os_error()));
    }
    // Wrap immediately in OwnedFd so every early error return closes the fd cleanly.
    let owned = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    let fd = owned.as_raw_fd();

    let mut written = 0usize;
    while written < payload.len() {
        let n = unsafe {
            libc::write(
                fd,
                payload[written..].as_ptr() as *const libc::c_void,
                payload.len() - written,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err_io("memfd write", e));
        }
        if n == 0 {
            return Err("memfd write: zero progress".into());
        }
        written += n as usize;
    }

    if unsafe { libc::lseek(fd, 0, libc::SEEK_SET) } < 0 {
        return Err(err_io("memfd lseek", std::io::Error::last_os_error()));
    }

    let seals =
        libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } < 0 {
        return Err(err_io("memfd F_ADD_SEALS", std::io::Error::last_os_error()));
    }
    Ok(owned)
}

/// Verify that `fd` has all 4 immutability seals (`WRITE | SHRINK | GROW | SEAL`).
pub fn is_fully_sealed(fd: RawFd) -> Result<bool, String> {
    let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
    if seals < 0 {
        return Err(err_io("F_GET_SEALS", std::io::Error::last_os_error()));
    }
    let want =
        libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    Ok((seals & want) == want)
}

/// Rewind and read up to `max_bytes` from a `memfd`.
pub fn read_memfd_bytes(fd: RawFd, max_bytes: usize) -> Result<Vec<u8>, String> {
    if unsafe { libc::lseek(fd, 0, libc::SEEK_SET) } < 0 {
        return Err(err_io("memfd lseek", std::io::Error::last_os_error()));
    }
    let mut out = Vec::with_capacity(max_bytes.min(1 << 20));
    let mut buf = [0u8; 8192];
    while out.len() < max_bytes {
        let want = (max_bytes - out.len()).min(buf.len());
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, want) };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err_io("memfd read", e));
        }
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n as usize]);
    }
    Ok(out)
}

/// Send `fd` over `sock` via `SCM_RIGHTS` ancillary control message with a non-empty tag.
pub fn send_fd_over_unix(sock: &UnixStream, fd: RawFd, tag: &[u8]) -> Result<(), String> {
    let tag_bytes: &[u8] = if tag.is_empty() { b"M" } else { tag };
    let fd_len = std::mem::size_of::<libc::c_int>() as libc::c_uint;
    let space = unsafe { libc::CMSG_SPACE(fd_len) } as usize;
    let mut cmsg_buf = AlignedCmsgBuf([0u8; 64]);
    if space > cmsg_buf.0.len() {
        return Err(format!("send_fd: CMSG_SPACE {space} exceeds buffer"));
    }

    let mut iov = libc::iovec {
        iov_base: tag_bytes.as_ptr() as *mut libc::c_void,
        iov_len: tag_bytes.len(),
    };
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space;

    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    if cmsg.is_null() {
        return Err("send_fd: CMSG_FIRSTHDR null".into());
    }
    unsafe {
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(fd_len) as usize;
        std::ptr::write_unaligned(libc::CMSG_DATA(cmsg) as *mut libc::c_int, fd);
    }

    let sent = unsafe { libc::sendmsg(sock.as_raw_fd(), &msg, libc::MSG_NOSIGNAL) };
    if sent < 0 {
        return Err(err_io("sendmsg", std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Receive a single `SCM_RIGHTS` file descriptor and its accompanying tag over `sock`.
pub fn recv_fd_over_unix(sock: &UnixStream) -> Result<(OwnedFd, Vec<u8>), String> {
    let mut buf = [0u8; 4096];
    let fd_len = std::mem::size_of::<libc::c_int>() as libc::c_uint;
    let space = unsafe { libc::CMSG_SPACE(fd_len) } as usize;
    let mut cmsg_buf = AlignedCmsgBuf([0u8; 64]);
    if space > cmsg_buf.0.len() {
        return Err(format!("recv_fd: CMSG_SPACE {space} exceeds buffer"));
    }

    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr() as *mut libc::c_void,
        iov_len: buf.len(),
    };
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr() as *mut libc::c_void;
    msg.msg_controllen = space;

    let n = unsafe { libc::recvmsg(sock.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC) };
    if n < 0 {
        return Err(err_io("recvmsg", std::io::Error::last_os_error()));
    }
    if (msg.msg_flags & libc::MSG_CTRUNC) != 0 {
        return Err("recv_fd: ancillary control message truncated".into());
    }
    let tag = buf[..n as usize].to_vec();
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(&msg) };
    let expected_len = unsafe { libc::CMSG_LEN(fd_len) } as usize;
    if cmsg.is_null()
        || unsafe { (*cmsg).cmsg_level } != libc::SOL_SOCKET
        || unsafe { (*cmsg).cmsg_type } != libc::SCM_RIGHTS
        || unsafe { (*cmsg).cmsg_len } < expected_len
    {
        return Err("recv_fd: missing or invalid SCM_RIGHTS ancillary data".into());
    }
    let fd = unsafe { std::ptr::read_unaligned(libc::CMSG_DATA(cmsg) as *const libc::c_int) };
    if fd < 0 {
        return Err("recv_fd: invalid fd".into());
    }
    Ok((unsafe { OwnedFd::from_raw_fd(fd) }, tag))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hex_sha256(d: &[u8]) -> String {
        Sha256::digest(d).iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn test_sealed_memfd_immutability_rejects_write() {
        let payload = b"sealed-axon-os-payload";
        let fd = create_sealed_memfd("axon_seal_test", payload).unwrap();
        assert!(is_fully_sealed(fd.as_raw_fd()).unwrap());
        let n = unsafe {
            libc::write(fd.as_raw_fd(), b"x".as_ptr() as *const libc::c_void, 1)
        };
        assert_eq!(n, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
        assert_eq!(read_memfd_bytes(fd.as_raw_fd(), 1024).unwrap(), payload);
    }

    #[test]
    fn test_scm_rights_zero_copy_memfd_roundtrip() {
        let payload: Vec<u8> = (0..(64 * 1024)).map(|i| (i & 0xff) as u8).collect();
        let fd = create_sealed_memfd("axon_blob", &payload).unwrap();
        let (a, b) = UnixStream::pair().unwrap();
        send_fd_over_unix(&a, fd.as_raw_fd(), b"AXON_BLOB").unwrap();
        drop(fd);
        let (recv, tag) = recv_fd_over_unix(&b).unwrap();
        assert_eq!(tag, b"AXON_BLOB");
        assert!(is_fully_sealed(recv.as_raw_fd()).unwrap());
        let got = read_memfd_bytes(recv.as_raw_fd(), 1 << 20).unwrap();
        assert_eq!(got.len(), payload.len());
        assert_eq!(hex_sha256(&got), hex_sha256(&payload));
    }
}
