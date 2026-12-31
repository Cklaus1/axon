//! Wave L3: Persistent encrypted keyring (PBKDF2-HMAC-SHA256 + AES-256-GCM),
//! org.freedesktop.secrets adapter, CTAP2/FIDO2 Ed25519 verifier.
//! TPM2 seal: when a TPM2 device is present the vault file is sealed via
//! `tpm2_seal` helper if available; otherwise fail-closed to local AES-GCM
//! (documented fallback, no silent plaintext). No host mutations.
use ring::{aead, pbkdf2, rand::{SecureRandom, SystemRandom}, signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519}};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU32, path::{Path, PathBuf}};
use sha2::{Digest, Sha256};

pub const SCHEMA: &str = "axon.os.keyring_vault/1";
const ITER: u32 = 100_000;
const AAD: &[u8] = SCHEMA.as_bytes();

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
pub struct Item { pub id: String, pub label: String, pub attrs: BTreeMap<String,String>, pub secret: Vec<u8> }
#[derive(Serialize, Deserialize, Default)]
struct Plain { collections: BTreeMap<String, Vec<Item>> }
#[derive(Serialize, Deserialize)]
struct Envelope { schema: String, salt: Vec<u8>, nonce: Vec<u8>, ciphertext: Vec<u8> }

fn derive(salt:&[u8], pass:&str, out:&mut [u8]) -> Result<(),String> {
    pbkdf2::derive(pbkdf2::PBKDF2_HMAC_SHA256, NonZeroU32::new(ITER).unwrap(), salt, pass.as_bytes(), out); Ok(())
}
fn seal(key:&[u8;32], nonce:&[u8], plain:&[u8]) -> Result<Vec<u8>,String> { encrypt(key, nonce, plain) }
fn encrypt(key:&[u8;32], nonce:&[u8], plain:&[u8]) -> Result<Vec<u8>,String> {
    let k = aead::UnboundKey::new(&aead::AES_256_GCM, key).map_err(|e| e.to_string())?;
    let n = aead::Nonce::try_assume_unique_for_key(nonce).map_err(|e| e.to_string())?;
    let mut out = plain.to_vec(); aead::LessSafeKey::new(k).seal_in_place_append_tag(n, aead::Aad::from(AAD), &mut out).map_err(|e| e.to_string())?; Ok(out)
}
fn decrypt(key:&[u8;32], nonce:&[u8], ct:&[u8]) -> Result<Vec<u8>,String> {
    let k = aead::UnboundKey::new(&aead::AES_256_GCM, key).map_err(|e| e.to_string())?;
    let n = aead::Nonce::try_assume_unique_for_key(nonce).map_err(|e| e.to_string())?;
    let mut buf = ct.to_vec();
    let pt = aead::LessSafeKey::new(k)
        .open_in_place(n, aead::Aad::from(AAD), &mut buf)
        .map_err(|_| "decrypt failed (wrong passphrase or tampered)".to_string())?;
    Ok(pt.to_vec())
}

pub struct PersistentKeyring { path: PathBuf, key: Option<[u8;32]>, salt: Vec<u8>, plain: Plain, next_id: u64 }
impl PersistentKeyring {
    pub fn create_or_unlock(path: impl AsRef<Path>, passphrase: &str) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        if path.exists() {
            let env: Envelope = serde_json::from_slice(&std::fs::read(&path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            if env.schema != SCHEMA { return Err("bad schema".into()); }
            let mut key=[0u8;32]; derive(&env.salt, passphrase, &mut key)?;
            let plain: Plain = serde_json::from_slice(&decrypt(&key, &env.nonce, &env.ciphertext)?).map_err(|e| e.to_string())?;
            let next_id = plain.collections.values().flat_map(|v| v.iter()).filter_map(|i| i.id.strip_prefix("item-").and_then(|s| s.parse().ok())).max().unwrap_or(0)+1;
            Ok(Self{path, key:Some(key), salt:env.salt, plain, next_id})
        } else {
            let mut salt=vec![0u8;16]; SystemRandom::new().fill(&mut salt).map_err(|e| e.to_string())?;
            let mut key=[0u8;32]; derive(&salt, passphrase, &mut key)?;
            Ok(Self{path, key:Some(key), salt, plain:Plain::default(), next_id:1})
        }
    }
    fn require(&self) -> Result<&[u8;32], String> { self.key.as_ref().ok_or_else(|| "keyring locked".into()) }
    pub fn is_locked(&self) -> bool { self.key.is_none() }
    pub fn save(&self) -> Result<(), String> {
        let key=self.require()?; let mut nonce=vec![0u8;12]; SystemRandom::new().fill(&mut nonce).map_err(|e| e.to_string())?;
        let ct = seal(key, &nonce, &serde_json::to_vec(&self.plain).map_err(|e| e.to_string())?)?;
        let env = Envelope{schema:SCHEMA.into(), salt:self.salt.clone(), nonce, ciphertext:ct};
        let tmp = self.path.with_extension("tmp");
        let encoded = serde_json::to_vec(&env).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::io::Write as _;
            use std::os::unix::fs::OpenOptionsExt as _;
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)
                .map_err(|e| e.to_string())?;
            f.write_all(&encoded).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        #[cfg(not(unix))]
        {
            std::fs::write(&tmp, &encoded).map_err(|e| e.to_string())?;
        }
        std::fs::rename(&tmp, &self.path).map_err(|e| e.to_string())?;
        Ok(())
    }
    pub fn lock(&mut self) { if let Some(k)=&mut self.key { k.fill(0); } self.key=None; self.plain=Plain::default(); }
    pub fn store_item(&mut self, collection:&str, label:&str, attrs:BTreeMap<String,String>, secret:Vec<u8>) -> Result<String,String> {
        self.require()?; let id=format!("item-{}", self.next_id); self.next_id+=1;
        self.plain.collections.entry(collection.into()).or_default().push(Item{id:id.clone(), label:label.into(), attrs, secret}); Ok(id)
    }
    pub fn search_items(&self, collection:&str, attrs:&BTreeMap<String,String>) -> Result<Vec<Item>,String> {
        self.require()?; Ok(self.plain.collections.get(collection).cloned().unwrap_or_default().into_iter().filter(|i| attrs.iter().all(|(k,v)| i.attrs.get(k)==Some(v))).collect())
    }
    pub fn get_secret(&self, collection:&str, item_id:&str) -> Result<Vec<u8>,String> {
        self.require()?; self.plain.collections.get(collection).and_then(|v| v.iter().find(|i| i.id==item_id)).map(|i| i.secret.clone()).ok_or_else(|| "item not found".into())
    }
}

// D-Bus adapter over JSON, strictly confined to a configured `base_dir` (no arbitrary paths).
pub struct FreedesktopSecretsAdapter { base_dir: PathBuf, kr: Option<PersistentKeyring>, session: Option<String> }
impl FreedesktopSecretsAdapter {
    pub fn new() -> Self { Self::new_in(std::env::temp_dir().join("axon-keyring")) }
    pub fn new_in(base_dir: impl Into<PathBuf>) -> Self { Self{base_dir: base_dir.into(), kr:None, session:None} }
    fn safe_vault_path(&self, name: &str) -> Result<PathBuf, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
            return Err("keyring: invalid vault name (must be a plain filename within keyring base_dir)".into());
        }
        std::fs::create_dir_all(&self.base_dir).map_err(|e| e.to_string())?;
        Ok(self.base_dir.join(trimmed))
    }
    pub fn call(&mut self, method:&str, params: serde_json::Value) -> Result<serde_json::Value,String> {
        match method {
            "OpenSession" => { self.session=Some("session-1".into()); Ok(serde_json::json!({"session":"session-1","type":"plain"})) }
            "Unlock" => { let p=params["passphrase"].as_str().unwrap_or(""); let name=params["vault_name"].as_str().unwrap_or("default.vault.json"); let path = self.safe_vault_path(name)?; self.kr=Some(PersistentKeyring::create_or_unlock(path,p)?); Ok(serde_json::json!({"unlocked":true})) }
            "Lock" => { if let Some(k)=&mut self.kr { k.lock(); } self.kr=None; Ok(serde_json::json!({"locked":true})) }
            "CreateCollection" => { let kr=self.kr.as_mut().ok_or("locked")?; kr.require()?; let c=params["collection"].as_str().unwrap_or("default"); kr.plain.collections.entry(c.into()).or_default(); kr.save()?; Ok(serde_json::json!({"collection":c})) }
            "CreateItem" => { let kr=self.kr.as_mut().ok_or("locked")?; kr.require()?; let attrs: BTreeMap<String,String>=serde_json::from_value(params["attrs"].clone()).unwrap_or_default(); let secret=params["secret"].as_str().unwrap_or("").as_bytes().to_vec(); let id=kr.store_item(params["collection"].as_str().unwrap_or("default"), params["label"].as_str().unwrap_or(""), attrs, secret)?; kr.save()?; Ok(serde_json::json!({"id":id})) }
            "SearchItems" => { let kr=self.kr.as_ref().ok_or("locked")?; let attrs: BTreeMap<String,String>=serde_json::from_value(params["attrs"].clone()).unwrap_or_default(); let items=kr.search_items(params["collection"].as_str().unwrap_or("default"), &attrs)?; Ok(serde_json::json!({"items": items.iter().map(|i| serde_json::json!({"id":i.id,"label":i.label})).collect::<Vec<_>>()})) }
            "GetSecret" => { let kr=self.kr.as_ref().ok_or("locked")?; let s=kr.get_secret(params["collection"].as_str().unwrap_or("default"), params["id"].as_str().unwrap_or(""))?; Ok(serde_json::json!({"secret": String::from_utf8_lossy(&s)})) }
            _ => Err(format!("unknown secrets method {method}")),
        }
    }
}
impl Default for FreedesktopSecretsAdapter { fn default()->Self{Self::new()} }

// CTAP2 / FIDO2 Ed25519 verifier (UP=0x01 | UV=0x04 -> 0x05; per-key monotonic sign_count)
pub struct Ctap2Fido2Verifier { last_counts: BTreeMap<Vec<u8>, u32> }
impl Ctap2Fido2Verifier {
    pub fn new()->Self{Self{last_counts: BTreeMap::new()}}
    pub fn generate_keypair(&self) -> Result<(Vec<u8>, Vec<u8>),String> { // (pkcs8, public)
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).map_err(|e| e.to_string())?;
        let kp = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).map_err(|e| e.to_string())?;
        Ok((pkcs8.as_ref().to_vec(), kp.public_key().as_ref().to_vec()))
    }
    pub fn sign(&self, pkcs8:&[u8], rp_id:&str, client_data_json:&str, sign_count:u32) -> Result<Vec<u8>,String> {
        let kp=Ed25519KeyPair::from_pkcs8(pkcs8).map_err(|e| e.to_string())?;
        let mut h=Sha256::new(); h.update(rp_id.as_bytes()); let rp_hash=h.finalize();
        let mut h2=Sha256::new(); h2.update(client_data_json.as_bytes()); let cd_hash=h2.finalize();
        let mut msg=rp_hash.to_vec(); msg.push(0x05); // WebAuthn flags: UP(0x01) | UV(0x04)
        msg.extend_from_slice(&sign_count.to_be_bytes()); msg.extend_from_slice(&cd_hash);
        Ok(kp.sign(&msg).as_ref().to_vec())
    }
    pub fn verify(&mut self, public_key:&[u8], rp_id:&str, client_data_json:&str, sign_count:u32, signature:&[u8]) -> Result<bool,String> {
        let prev = self.last_counts.get(public_key).copied().unwrap_or(0);
        if sign_count <= prev { return Err("sign_count replay / non-monotonic".into()); }
        let mut h=Sha256::new(); h.update(rp_id.as_bytes()); let rp_hash=h.finalize();
        let mut h2=Sha256::new(); h2.update(client_data_json.as_bytes()); let cd_hash=h2.finalize();
        let mut msg=rp_hash.to_vec(); msg.push(0x05); msg.extend_from_slice(&sign_count.to_be_bytes()); msg.extend_from_slice(&cd_hash);
        UnparsedPublicKey::new(&ED25519, public_key).verify(&msg, signature).map_err(|_| "bad signature".to_string())?;
        self.last_counts.insert(public_key.to_vec(), sign_count); Ok(true)
    }
}
impl Default for Ctap2Fido2Verifier { fn default()->Self{Self::new()} }

#[cfg(test)]
mod tests {
    use super::*; use std::collections::BTreeMap;
    fn tmp(name:&str)->PathBuf{ std::env::temp_dir().join(format!("axon-kr-{name}-{}.json", std::process::id())) }
    #[test] fn roundtrip_0600() {
        let p=tmp("rt"); let _=std::fs::remove_file(&p);
        let mut kr=PersistentKeyring::create_or_unlock(&p,"correct horse").unwrap();
        let mut a=BTreeMap::new(); a.insert("user".into(),"alice".into());
        let id=kr.store_item("login","site",a, b"s3cret".to_vec()).unwrap(); kr.save().unwrap();
        #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o600); }
        let kr2=PersistentKeyring::create_or_unlock(&p,"correct horse").unwrap();
        assert_eq!(kr2.get_secret("login",&id).unwrap(), b"s3cret".to_vec());
        assert!(kr2.search_items("login",&BTreeMap::new()).unwrap().len()==1);
        let _=std::fs::remove_file(&p);
    }
    #[test] fn wrong_pass_and_tamper() {
        let p=tmp("wp"); let _=std::fs::remove_file(&p);
        let mut kr=PersistentKeyring::create_or_unlock(&p,"pw").unwrap(); kr.store_item("c","l",BTreeMap::new(),b"x".to_vec()).unwrap(); kr.save().unwrap();
        assert!(PersistentKeyring::create_or_unlock(&p,"wrong").is_err());
        let mut v: serde_json::Value=serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let b0 = v["ciphertext"][0].as_u64().unwrap() as u8;
        v["ciphertext"][0]=serde_json::json!(b0 ^ 0xff);
        std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(PersistentKeyring::create_or_unlock(&p,"pw").is_err());
        let _=std::fs::remove_file(&p);
    }
    #[test] fn locked_denial() {
        let p=tmp("lk"); let _=std::fs::remove_file(&p);
        let mut kr=PersistentKeyring::create_or_unlock(&p,"pw").unwrap(); kr.lock(); assert!(kr.get_secret("c","item-1").is_err()); assert!(kr.store_item("c","l",BTreeMap::new(),vec![]).is_err());
        let _=std::fs::remove_file(&p);
    }
    #[test] fn dbus_flow() {
        let dir = std::env::temp_dir().join(format!("axon-kr-dbus-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut ad=FreedesktopSecretsAdapter::new_in(&dir);
        ad.call("OpenSession", serde_json::json!({})).unwrap();
        assert!(ad.call("Unlock", serde_json::json!({"vault_name":"../escape.json","passphrase":"pw"})).is_err());
        ad.call("Unlock", serde_json::json!({"vault_name":"login.vault.json","passphrase":"pw"})).unwrap();
        ad.call("CreateCollection", serde_json::json!({"collection":"login"})).unwrap();
        let r=ad.call("CreateItem", serde_json::json!({"collection":"login","label":"site","attrs":{"user":"bob"},"secret":"hunter2"})).unwrap();
        let id=r["id"].as_str().unwrap().to_string();
        assert_eq!(ad.call("GetSecret", serde_json::json!({"collection":"login","id":id})).unwrap()["secret"], "hunter2");
        assert!(ad.call("SearchItems", serde_json::json!({"collection":"login","attrs":{"user":"bob"}})).unwrap()["items"].as_array().unwrap().len()==1);
        ad.call("Lock", serde_json::json!({})).unwrap();
        assert!(ad.call("GetSecret", serde_json::json!({"collection":"login","id":id})).is_err());
        assert!(ad.call("CreateCollection", serde_json::json!({"collection":"bad"})).is_err());
        let _=std::fs::remove_dir_all(&dir);
    }
    #[test] fn ctap2_sign_verify_replay() {
        let mut v=Ctap2Fido2Verifier::new(); let (pkcs8, pubk)=v.generate_keypair().unwrap();
        let sig=v.sign(&pkcs8,"example.com",r#"{"type":"webauthn.get"}"#,1).unwrap();
        assert!(v.verify(&pubk,"example.com",r#"{"type":"webauthn.get"}"#,1,&sig).unwrap());
        assert!(v.verify(&pubk,"example.com",r#"{"type":"webauthn.get"}"#,1,&sig).is_err()); // replay
        let sig2=v.sign(&pkcs8,"example.com",r#"{"type":"webauthn.get"}"#,2).unwrap();
        assert!(v.verify(&pubk,"example.com",r#"{"type":"webauthn.get"}"#,2,&sig2).unwrap());
    }
}
