use std::net::SocketAddr;
use std::path::Path;

use http::Uri;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub upstreams: Vec<UpstreamConfig>,
    #[serde(default)]
    pub failover: FailoverConfig,
    #[serde(default)]
    pub tap: TapConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: String,
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    #[serde(default = "default_true")]
    pub tcp_nodelay: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            connect_timeout_ms: default_connect_timeout_ms(),
            request_timeout_ms: default_request_timeout_ms(),
            tcp_nodelay: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpstreamConfig {
    pub name: String,
    pub url: String,
    #[serde(default = "default_priority")]
    pub priority: u32,
    #[serde(default = "default_health_path")]
    pub health_path: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FailoverConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_health_interval_ms")]
    pub health_interval_ms: u64,
    #[serde(default = "default_unhealthy_after")]
    pub unhealthy_after: u32,
    #[serde(default = "default_healthy_after")]
    pub healthy_after: u32,
    #[serde(default = "default_true")]
    pub retry_on_connect_error: bool,
}

impl Default for FailoverConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            health_interval_ms: default_health_interval_ms(),
            unhealthy_after: default_unhealthy_after(),
            healthy_after: default_healthy_after(),
            retry_on_connect_error: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TapMode {
    Jsonl,
    UnixDgram,
    Off,
}

impl Default for TapMode {
    fn default() -> Self {
        Self::Jsonl
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TapConfig {
    #[serde(default)]
    pub mode: TapMode,
    #[serde(default = "default_spool_path")]
    pub spool_path: String,
    #[serde(default)]
    pub unix_dgram_path: String,
    #[serde(default = "default_queue_capacity")]
    pub queue_capacity: usize,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default = "default_true")]
    pub parse_sse_async: bool,
}

impl Default for TapConfig {
    fn default() -> Self {
        Self {
            mode: TapMode::Jsonl,
            spool_path: default_spool_path(),
            unix_dgram_path: String::new(),
            queue_capacity: default_queue_capacity(),
            max_body_bytes: default_max_body_bytes(),
            parse_sse_async: true,
        }
    }
}

/// Option 1 reference config snippet (`direct-cered-tap.toml`) for direct-to-cered
/// out-of-band telemetry tap with 0% proxy overhead.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirectCeredConfig {
    pub telemetry: DirectTelemetrySection,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirectTelemetrySection {
    pub tap: DirectCeredTapConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DirectCeredTapConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub mode: TapMode,
    #[serde(default = "default_spool_path")]
    pub spool_path: String,
    #[serde(default)]
    pub unix_dgram_path: String,
    #[serde(default = "default_queue_capacity")]
    pub queue_capacity: usize,
    #[serde(default = "default_max_body_bytes")]
    pub max_body_bytes: usize,
    #[serde(default = "default_true")]
    pub parse_sse_async: bool,
    #[serde(default = "default_true")]
    pub drop_on_full: bool,
}

impl DirectCeredConfig {
    pub fn from_toml_str(s: &str) -> Result<Self, ConfigError> {
        let cfg: Self = toml::from_str(s)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p).map_err(|source| ConfigError::Io {
            path: p.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&raw)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let tap = &self.telemetry.tap;
        if tap.enabled && tap.mode != TapMode::Off {
            if tap.queue_capacity == 0 {
                return Err(ConfigError::Validation(
                    "telemetry.tap.queue_capacity must be >= 1".into(),
                ));
            }
            match tap.mode {
                TapMode::Jsonl if tap.spool_path.trim().is_empty() => {
                    return Err(ConfigError::Validation(
                        "telemetry.tap.spool_path must be non-empty when mode = \"jsonl\"".into(),
                    ));
                }
                TapMode::UnixDgram if tap.unix_dgram_path.trim().is_empty() => {
                    return Err(ConfigError::Validation(
                        "telemetry.tap.unix_dgram_path must be non-empty when mode = \"unix_dgram\""
                            .into(),
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl Config {
    pub fn from_toml_str(s: &str) -> Result<Self, ConfigError> {
        let cfg: Self = toml::from_str(s)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let p = path.as_ref();
        let raw = std::fs::read_to_string(p).map_err(|source| ConfigError::Io {
            path: p.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&raw)
    }

    pub fn default_template() -> Self {
        Self {
            server: ServerConfig::default(),
            upstreams: vec![
                UpstreamConfig {
                    name: "cere-t4-primary".to_string(),
                    url: "http://127.0.0.1:18307".to_string(),
                    priority: 10,
                    health_path: default_health_path(),
                    enabled: true,
                },
                UpstreamConfig {
                    name: "cere-swap-secondary".to_string(),
                    url: "http://127.0.0.1:18317".to_string(),
                    priority: 20,
                    health_path: default_health_path(),
                    enabled: false,
                },
            ],
            failover: FailoverConfig::default(),
            tap: TapConfig::default(),
        }
    }

    pub fn bind_addr(&self) -> Result<SocketAddr, ConfigError> {
        self.server.bind.parse::<SocketAddr>().map_err(|e| {
            ConfigError::Validation(format!(
                "invalid server.bind '{}': {}",
                self.server.bind, e
            ))
        })
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let _ = self.bind_addr()?;

        if self.server.connect_timeout_ms == 0 {
            return Err(ConfigError::Validation(
                "server.connect_timeout_ms must be > 0".into(),
            ));
        }
        if self.server.request_timeout_ms == 0 {
            return Err(ConfigError::Validation(
                "server.request_timeout_ms must be > 0".into(),
            ));
        }

        let enabled_count = self.upstreams.iter().filter(|u| u.enabled).count();
        if enabled_count == 0 {
            return Err(ConfigError::Validation(
                "at least one enabled [[upstreams]] entry is required".into(),
            ));
        }

        let mut seen_names = std::collections::HashSet::new();
        for u in &self.upstreams {
            if u.name.trim().is_empty() {
                return Err(ConfigError::Validation(
                    "upstream.name must not be empty".into(),
                ));
            }
            if !seen_names.insert(u.name.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate upstream.name '{}'",
                    u.name
                )));
            }
            let uri: Uri = u.url.parse().map_err(|e| {
                ConfigError::Validation(format!(
                    "upstream '{}' has invalid url '{}': {}",
                    u.name, u.url, e
                ))
            })?;
            match uri.scheme_str() {
                Some("http") => {}
                other => {
                    return Err(ConfigError::Validation(format!(
                        "upstream '{}' url '{}' must use http:// scheme (got {:?})",
                        u.name, u.url, other
                    )));
                }
            }
            if uri.authority().is_none() {
                return Err(ConfigError::Validation(format!(
                    "upstream '{}' url '{}' missing host:port authority",
                    u.name, u.url
                )));
            }
            if !u.health_path.starts_with('/') {
                return Err(ConfigError::Validation(format!(
                    "upstream '{}' health_path '{}' must start with '/'",
                    u.name, u.health_path
                )));
            }
        }

        if self.failover.enabled {
            if self.failover.unhealthy_after == 0 {
                return Err(ConfigError::Validation(
                    "failover.unhealthy_after must be >= 1".into(),
                ));
            }
            if self.failover.healthy_after == 0 {
                return Err(ConfigError::Validation(
                    "failover.healthy_after must be >= 1".into(),
                ));
            }
        }

        match self.tap.mode {
            TapMode::Off => {}
            TapMode::Jsonl => {
                if self.tap.queue_capacity == 0 {
                    return Err(ConfigError::Validation(
                        "tap.queue_capacity must be >= 1 when tap.mode != \"off\"".into(),
                    ));
                }
                if self.tap.spool_path.trim().is_empty() {
                    return Err(ConfigError::Validation(
                        "tap.spool_path must be non-empty when tap.mode = \"jsonl\"".into(),
                    ));
                }
            }
            TapMode::UnixDgram => {
                if self.tap.queue_capacity == 0 {
                    return Err(ConfigError::Validation(
                        "tap.queue_capacity must be >= 1 when tap.mode != \"off\"".into(),
                    ));
                }
                if self.tap.unix_dgram_path.trim().is_empty() {
                    return Err(ConfigError::Validation(
                        "tap.unix_dgram_path must be non-empty when tap.mode = \"unix_dgram\""
                            .into(),
                    ));
                }
            }
        }

        Ok(())
    }
}

fn default_bind() -> String {
    "0.0.0.0:3456".to_string()
}

fn default_connect_timeout_ms() -> u64 {
    2000
}

fn default_request_timeout_ms() -> u64 {
    900_000
}

fn default_true() -> bool {
    true
}

fn default_priority() -> u32 {
    100
}

fn default_health_path() -> String {
    "/readyz".to_string()
}

fn default_health_interval_ms() -> u64 {
    5000
}

fn default_unhealthy_after() -> u32 {
    3
}

fn default_healthy_after() -> u32 {
    2
}

fn default_spool_path() -> String {
    "/var/lib/loopgate/tap/trajectories.jsonl".to_string()
}

fn default_queue_capacity() -> usize {
    4096
}

fn default_max_body_bytes() -> usize {
    262_144
}
