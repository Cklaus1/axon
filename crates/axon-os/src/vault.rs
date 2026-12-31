use crate::promote::TaintClass;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretHandle {
    pub handle: String,
    pub pinned_hosts: Vec<String>,
    pub header_name: String,
    pub secret_value_redacted: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultAdmission {
    pub handle: String,
    pub target_host: String,
    pub admitted: bool,
    pub header_name: String,
}
#[derive(Default)]
pub struct VaultStore {
    entries: HashMap<String, (SecretHandle, String)>,
}
impl VaultStore {
    pub fn new() -> Self { Self::default() }
    pub fn register(&mut self, handle: &str, secret_value: &str, pinned_hosts: Vec<String>, header_name: String) -> SecretHandle {
        let h = SecretHandle { handle: handle.to_string(), pinned_hosts, header_name, secret_value_redacted: true };
        self.entries.insert(handle.to_string(), (h.clone(), secret_value.to_string()));
        h
    }
    pub fn get_handle(&self, handle: &str) -> Option<SecretHandle> { self.entries.get(handle).map(|(h, _)| h.clone()) }
    pub fn admit(&self, session_granted: bool, handle: &str, target_host: &str, taint: TaintClass, human_approved: bool) -> Result<VaultAdmission, String> {
        if !session_granted { return Err("vault: no session grant for handle".into()); }
        let (h, _) = self.entries.get(handle).ok_or_else(|| "vault: unknown handle".to_string())?;
        if !h.pinned_hosts.iter().any(|x| x == target_host) { return Err("vault: host not pinned for handle".into()); }
        if taint == TaintClass::UntrustedExternal && !human_approved { return Err("vault: untrusted taint requires human approval".into()); }
        Ok(VaultAdmission { handle: handle.to_string(), target_host: target_host.to_string(), admitted: true, header_name: h.header_name.clone() })
    }
    /// Trusted egress proxy boundary only: returns real secret. Never serialize this.
    pub fn build_injected_headers(&self, handle: &str, target_host: &str) -> Result<HashMap<String, String>, String> {
        let (h, secret) = self.entries.get(handle).ok_or_else(|| "vault: unknown handle".to_string())?;
        if !h.pinned_hosts.iter().any(|x| x == target_host) { return Err("vault: host not pinned for handle".into()); }
        let mut m = HashMap::new(); m.insert(h.header_name.clone(), secret.clone()); Ok(m)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_wave_f1_vault_secret_broker_and_host_pinning() {
        let mut v = VaultStore::new();
        let h = v.register("secret://api", "s3cr3t-value", vec!["api.example.com".into()], "Authorization".into());
        assert!(h.secret_value_redacted);
        assert!(!serde_json::to_string(&h).unwrap().contains("s3cr3t"));
        assert!(v.admit(false, "secret://api", "api.example.com", TaintClass::Clean, false).is_err());
        assert!(v.admit(true, "secret://api", "evil.example.com", TaintClass::Clean, false).is_err());
        assert!(v.admit(true, "secret://api", "api.example.com", TaintClass::UntrustedExternal, false).is_err());
        assert!(v.admit(true, "secret://api", "api.example.com", TaintClass::UntrustedExternal, true).is_ok());
        assert!(v.admit(true, "secret://api", "api.example.com", TaintClass::Clean, false).is_ok());
        let headers = v.build_injected_headers("secret://api", "api.example.com").unwrap();
        assert_eq!(headers.get("Authorization").unwrap(), "s3cr3t-value");
        assert!(v.build_injected_headers("secret://api", "evil.example.com").is_err());
    }
}
