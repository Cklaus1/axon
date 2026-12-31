
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
pub const FLEET_MESH_SCHEMA: &str = "axon.os.fleet_mesh/1";
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FleetPlatform { Linux, Wsl2, Macos, Windows, AndroidFold7 }
impl FleetPlatform {
    pub fn parse(s:&str)->Result<Self,String>{ match s { "linux"=>Ok(Self::Linux),"wsl2"=>Ok(Self::Wsl2),"macos"=>Ok(Self::Macos),"windows"=>Ok(Self::Windows),"android_fold7"=>Ok(Self::AndroidFold7), _=>Err(format!("unknown platform `{s}`")) } }
    pub fn as_str(&self)->&'static str { match self { Self::Linux=>"linux", Self::Wsl2=>"wsl2", Self::Macos=>"macos", Self::Windows=>"windows", Self::AndroidFold7=>"android_fold7" } }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetPeer { pub peer_id:String, pub tailscale_ip:String, pub platform:FleetPlatform, pub has_kvm:bool, pub quarantined:bool, pub siem_merkle_root:String, pub pending_diffs_count:u64 }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetDiff { pub owner_peer:String, pub diff_id:String, pub title:String }
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvmRoute { pub from_peer:String, pub target_peer:String, pub task_label:String }
#[derive(Debug, Clone, Default)]
pub struct FleetMeshController { peers: HashMap<String,FleetPeer>, diffs: Vec<FleetDiff>, broadcasts: Vec<crate::shield::RtrContainmentPlan> }
impl FleetMeshController {
    pub fn new()->Self{Self::default()}
    pub fn register_peer(&mut self, peer_id:&str, tailscale_ip:&str, platform:&str, has_kvm:bool, siem_merkle_root:&str)->Result<FleetPeer,String>{
        let ip=crate::appliance::validate_appliance_bind_address(tailscale_ip)?;
        let platform=FleetPlatform::parse(platform)?;
        let peer=FleetPeer{peer_id:peer_id.to_string(),tailscale_ip:ip,platform,has_kvm,quarantined:false,siem_merkle_root:siem_merkle_root.to_string(),pending_diffs_count:0};
        self.peers.insert(peer_id.to_string(),peer.clone()); Ok(peer)
    }
    pub fn peers(&self)->Vec<FleetPeer>{let mut v:Vec<_>=self.peers.values().cloned().collect(); v.sort_by(|a,b|a.peer_id.cmp(&b.peer_id)); v}
    pub fn get_peer(&self,id:&str)->Option<FleetPeer>{self.peers.get(id).cloned()}
    pub fn quarantine_mesh_wide(&mut self, offending_peer:&str, reason:&str)->Result<Vec<crate::shield::RtrContainmentPlan>,String>{
        if !self.peers.contains_key(offending_peer){return Err(format!("unknown peer `{offending_peer}`"));}
        self.peers.get_mut(offending_peer).unwrap().quarantined=true;
        let plan=crate::shield::build_rtr_containment_plan(offending_peer,&[],reason);
        let mut out=vec![plan.clone()];
        for peer in self.peers.values(){ if peer.peer_id!=offending_peer && !peer.quarantined { out.push(crate::shield::build_rtr_containment_plan(&peer.peer_id,&[],&format!("mesh-wide quarantine of {offending_peer}: {reason}"))); } }
        self.broadcasts.extend(out.clone()); Ok(out)
    }
    pub fn broadcasts(&self)->&[crate::shield::RtrContainmentPlan]{&self.broadcasts}
    pub fn route_remote_kvm(&self, from_peer:&str, task_label:&str)->Result<KvmRoute,String>{
        if !self.peers.contains_key(from_peer){return Err(format!("unknown peer `{from_peer}`"));}
        let mut candidates:Vec<_>=self.peers.values().filter(|p| p.peer_id!=from_peer && !p.quarantined && p.has_kvm && matches!(p.platform, FleetPlatform::Linux)).collect();
        candidates.sort_by(|a,b|a.peer_id.cmp(&b.peer_id));
        candidates.first().map(|t| KvmRoute{from_peer:from_peer.to_string(),target_peer:t.peer_id.clone(),task_label:task_label.to_string()}).ok_or_else(|| "FleetMeshDenied: no healthy non-quarantined Linux KVM peer available".to_string())
    }
    pub fn sync_morning_diff(&mut self, owner_peer:&str, diff_id:&str, title:&str)->Result<FleetDiff,String>{
        if !self.peers.contains_key(owner_peer){return Err(format!("unknown peer `{owner_peer}`"));}
        let d=FleetDiff{owner_peer:owner_peer.to_string(),diff_id:diff_id.to_string(),title:title.to_string()};
        if let Some(p)=self.peers.get_mut(owner_peer){p.pending_diffs_count=p.pending_diffs_count.saturating_add(1);}
        self.diffs.push(d.clone()); Ok(d)
    }
    pub fn list_fleet_diffs(&self)->Vec<FleetDiff>{self.diffs.clone()}
    pub fn schema(&self)->&'static str{FLEET_MESH_SCHEMA}
}
#[cfg(test)]
mod tests{
 use super::*;
 fn setup()->FleetMeshController{ let mut c=FleetMeshController::new(); c.register_peer("gpumaster","100.100.42.7","linux",true,"root1").unwrap(); c.register_peer("zfold7","100.100.1.2","android_fold7",false,"root2").unwrap(); c.register_peer("laptop","100.100.9.9","macos",false,"root3").unwrap(); c }
 #[test] fn cgnat_validation_accepts_tailscale_rejects_public_and_wildcard(){ let mut c=FleetMeshController::new(); assert!(c.register_peer("a","100.64.0.1","linux",true,"r").is_ok()); assert!(c.register_peer("b","8.8.8.8","linux",true,"r").is_err()); assert!(c.register_peer("c","0.0.0.0","linux",true,"r").is_err()); assert!(c.register_peer("d","192.168.1.1","linux",true,"r").is_err()); assert!(c.register_peer("e","127.0.0.1","linux",true,"r").is_ok()); }
 #[test] fn mesh_wide_quarantine_broadcasts_to_healthy(){ let mut c=setup(); let b=c.quarantine_mesh_wide("zfold7","compromise").unwrap(); assert!(c.get_peer("zfold7").unwrap().quarantined); assert!(b.len()>=2); assert!(b.iter().any(|p|p.peer_id=="gpumaster")); }
 #[test] fn remote_kvm_offload_zfold7_to_gpumaster(){ let c=setup(); let r=c.route_remote_kvm("zfold7","untrusted-task").unwrap(); assert_eq!(r.target_peer,"gpumaster"); }
 #[test] fn route_skips_quarantined_kvm_peers_and_fails_closed(){ let mut c=setup(); c.quarantine_mesh_wide("gpumaster","bad").unwrap(); assert!(c.route_remote_kvm("zfold7","t").is_err()); }
 #[test] fn fleet_morning_diff_sync(){ let mut c=setup(); c.sync_morning_diff("gpumaster","diff-1","Morning").unwrap(); assert_eq!(c.list_fleet_diffs().len(),1); assert_eq!(c.get_peer("gpumaster").unwrap().pending_diffs_count,1); }
 #[test] fn schema_is_v1(){ assert_eq!(FleetMeshController::new().schema(),"axon.os.fleet_mesh/1"); }
}
