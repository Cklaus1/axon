//! Wave L5 — OOBE wizard, workstation RBAC / ephemeral guest worlds, SLSA release signing.
use serde::{Deserialize, Serialize};
use crate::ecosystem::{ct_eq, hmac_sha256_hex, sha256_hex};

pub const OOBE_SCHEMA: &str = "axon.os.oobe_profile/1";
pub const RBAC_SCHEMA: &str = "axon.os.rbac/1";
pub const SLSA_SCHEMA: &str = "axon.os.slsa_release/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OobeProfile {
    pub schema: String, pub hostname: String, pub username: String,
    pub install_mode: String, pub keymap: String, pub shield_level: String,
    pub luks2_tpm_pcrs: Vec<u32>,
}
impl OobeProfile {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != OOBE_SCHEMA { return Err("bad schema".into()); }
        if self.hostname.is_empty() || self.hostname.len() > 63 || !self.hostname.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') { return Err("invalid hostname".into()); }
        let chars = self.username.chars();
        if !chars.clone().next().map(|c| c.is_ascii_lowercase() || c == '_').unwrap_or(false) || !self.username.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') { return Err("invalid username".into()); }
        if !matches!(self.install_mode.as_str(), "ubuntu_overlay_rollback" | "clean_bare_metal") { return Err("invalid install_mode".into()); }
        if !matches!(self.keymap.as_str(), "ubuntu" | "vim") { return Err("invalid keymap".into()); }
        if !matches!(self.shield_level.as_str(), "standard" | "strict" | "paranoid") { return Err("invalid shield_level".into()); }
        if !self.luks2_tpm_pcrs.contains(&7) || self.luks2_tpm_pcrs.iter().any(|&p| p > 23) { return Err("luks2_tpm_pcrs must include 7 and stay in 0..=23".into()); }
        Ok(())
    }
    pub fn config_digest(&self) -> Result<String, String> {
        self.validate()?;
        let mut pcrs = self.luks2_tpm_pcrs.clone(); pcrs.sort_unstable(); pcrs.dedup();
        Ok(sha256_hex(format!("{}|{}|{}|{}|{}|{}", self.hostname, self.username, self.install_mode, self.keymap, self.shield_level, pcrs.iter().map(|p| p.to_string()).collect::<Vec<_>>().join("," )).as_bytes()))
    }
    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        self.validate()?;
        Ok(serde_json::json!({"schema":OOBE_SCHEMA,"hostname":self.hostname,"username":self.username,"install_mode":self.install_mode,"keymap":self.keymap,"shield_level":self.shield_level,"luks2_tpm_pcrs":self.luks2_tpm_pcrs,"config_digest":self.config_digest()?}))
    }
    pub fn from_params(p: &serde_json::Value) -> Result<Self, String> {
        let s = |k:&str| p.get(k).and_then(|v| v.as_str()).map(|v| v.to_string()).ok_or_else(|| format!("missing `{k}`"));
        let pcrs = p.get("luks2_tpm_pcrs").and_then(|v| v.as_array()).ok_or("missing `luks2_tpm_pcrs`")?.iter().map(|v| {
            let n = v.as_u64().ok_or("invalid pcr")?;
            let u = u32::try_from(n).map_err(|_| "pcr exceeds u32")?;
            if u > 23 { return Err("pcr out of TPM 2.0 0..=23 range"); }
            Ok(u)
        }).collect::<Result<Vec<_>,_>>()?;
        Ok(Self{schema:OOBE_SCHEMA.to_string(),hostname:s("hostname")?,username:s("username")?,install_mode:s("install_mode")?,keymap:s("keymap")?,shield_level:s("shield_level")?,luks2_tpm_pcrs:pcrs})
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role { Owner, StandardUser, EphemeralGuest, FleetAuditor }
impl Role {
    pub fn parse(s:&str)->Result<Self,String>{ match s {"Owner"=>Ok(Self::Owner),"StandardUser"=>Ok(Self::StandardUser),"EphemeralGuest"=>Ok(Self::EphemeralGuest),"FleetAuditor"=>Ok(Self::FleetAuditor),_=>Err(format!("unknown role `{s}`"))} }
    pub fn wipe_on_logout(&self)->bool{ matches!(self, Self::EphemeralGuest) }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Action { PromoteMorningDiff, QuarantinePeer, InstallSystemPkg, ReadOwnWorld, AccessOwnerVault, SpawnGuestWorld }
impl Action {
    pub fn parse(s:&str)->Result<Self,String>{ match s {"PromoteMorningDiff"=>Ok(Self::PromoteMorningDiff),"QuarantinePeer"=>Ok(Self::QuarantinePeer),"InstallSystemPkg"=>Ok(Self::InstallSystemPkg),"ReadOwnWorld"=>Ok(Self::ReadOwnWorld),"AccessOwnerVault"=>Ok(Self::AccessOwnerVault),"SpawnGuestWorld"=>Ok(Self::SpawnGuestWorld),_=>Err(format!("unknown action `{s}`"))} }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkstationRbac { pub schema: String, pub require_fido2_login: bool }
impl WorkstationRbac {
    pub fn new(require_fido2_login: bool) -> Self { Self{schema:RBAC_SCHEMA.to_string(), require_fido2_login} }
    pub fn check(&self, role: Role, action: Action, fido2_authenticated: bool) -> Result<bool, String> {
        if self.require_fido2_login && !fido2_authenticated { return Err("fido2 login required".into()); }
        Ok(match role {
            Role::Owner => true,
            Role::StandardUser => matches!(action, Action::ReadOwnWorld | Action::SpawnGuestWorld),
            Role::EphemeralGuest => matches!(action, Action::ReadOwnWorld),
            Role::FleetAuditor => matches!(action, Action::ReadOwnWorld | Action::QuarantinePeer),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact { pub name: String, pub sha256: String }
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlsaReleaseManifest { pub schema: String, pub version: String, pub artifacts: Vec<Artifact>, pub signature: String }
impl SlsaReleaseManifest {
    pub fn canonical(&self) -> String {
        let mut a = self.artifacts.clone(); a.sort_by(|x,y| x.name.cmp(&y.name));
        format!("{}|{}|{}", SLSA_SCHEMA, self.version, a.iter().map(|x| format!("{}:{}", x.name, x.sha256)).collect::<Vec<_>>().join(","))
    }
    pub fn sign(version: &str, artifacts: Vec<Artifact>, key: &[u8]) -> Result<Self, String> {
        if artifacts.is_empty() { return Err("no artifacts".into()); }
        for a in &artifacts {
            if a.sha256.len()!=64 || !a.sha256.bytes().all(|b| b.is_ascii_hexdigit()) { return Err(format!("bad sha256 for {}", a.name)); }
            if !matches!(a.name.rsplit('.').next(), Some("iso"|"deb"|"tar"|"zip"|"apk")) && !a.name.ends_with(".iso") && !a.name.ends_with(".deb") && !a.name.ends_with("wsl2.tar") && !a.name.ends_with("edge_appliance.zip") && !a.name.ends_with(".apk") { return Err(format!("unsupported artifact {}", a.name)); }
        }
        let m = Self{schema:SLSA_SCHEMA.to_string(), version:version.to_string(), artifacts, signature:String::new()};
        Ok(Self{signature: hmac_sha256_hex(key, m.canonical().as_bytes()), ..m})
    }
    pub fn verify(&self, key: &[u8]) -> bool {
        if self.schema != SLSA_SCHEMA { return false; }
        ct_eq(hmac_sha256_hex(key, self.canonical().as_bytes()).as_bytes(), self.signature.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> OobeProfile { OobeProfile{schema:OOBE_SCHEMA.into(),hostname:"axon-1".into(),username:"cklaus".into(),install_mode:"ubuntu_overlay_rollback".into(),keymap:"ubuntu".into(),shield_level:"strict".into(),luks2_tpm_pcrs:vec![7,11]} }
    #[test] fn oobe_valid_and_digest_deterministic() { let p=profile(); assert!(p.validate().is_ok()); assert_eq!(p.config_digest().unwrap(), p.config_digest().unwrap()); }
    #[test] fn oobe_rejects_bad_hostname_username_pcr() {
        let mut p=profile(); p.hostname="bad host!".into(); assert!(p.validate().is_err());
        let mut p=profile(); p.username="1Bad".into(); assert!(p.validate().is_err());
        let mut p=profile(); p.luks2_tpm_pcrs=vec![11]; assert!(p.validate().is_err());
    }
    #[test] fn rbac_matrix() {
        let r=WorkstationRbac::new(false);
        assert!(r.check(Role::Owner, Action::PromoteMorningDiff, false).unwrap());
        assert!(!r.check(Role::StandardUser, Action::InstallSystemPkg, false).unwrap());
        assert!(r.check(Role::FleetAuditor, Action::QuarantinePeer, false).unwrap());
        assert!(!r.check(Role::FleetAuditor, Action::AccessOwnerVault, false).unwrap());
    }
    #[test] fn guest_isolation() {
        let r=WorkstationRbac::new(false);
        assert!(Role::EphemeralGuest.wipe_on_logout());
        assert!(r.check(Role::EphemeralGuest, Action::ReadOwnWorld, false).unwrap());
        assert!(!r.check(Role::EphemeralGuest, Action::AccessOwnerVault, false).unwrap());
        assert!(!r.check(Role::EphemeralGuest, Action::PromoteMorningDiff, false).unwrap());
    }
    #[test] fn fido2_gate() {
        let r=WorkstationRbac::new(true);
        assert!(r.check(Role::Owner, Action::ReadOwnWorld, false).is_err());
        assert!(r.check(Role::Owner, Action::ReadOwnWorld, true).unwrap());
    }
    #[test] fn slsa_sign_verify_and_tamper() {
        let arts=vec![Artifact{name:"axon.iso".into(),sha256:sha256_hex(b"iso")},Artifact{name:"axon.deb".into(),sha256:sha256_hex(b"deb")},Artifact{name:"wsl2.tar".into(),sha256:sha256_hex(b"tar")},Artifact{name:"edge_appliance.zip".into(),sha256:sha256_hex(b"zip")},Artifact{name:"axon.apk".into(),sha256:sha256_hex(b"apk")}];
        let m=SlsaReleaseManifest::sign("1.0", arts, b"secret").unwrap();
        assert!(m.verify(b"secret")); assert!(!m.verify(b"wrong"));
        let mut t=m.clone(); t.artifacts[0].sha256=sha256_hex(b"evil"); assert!(!t.verify(b"secret"));
    }
}
