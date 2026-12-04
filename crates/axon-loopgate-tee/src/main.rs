use std::path::PathBuf;
use std::process::ExitCode;

use axon_loopgate_tee::{start_proxy, Config};
use clap::Parser;

#[derive(Debug, Parser)]
#[command(
    name = "axon-loopgate-tee",
    version,
    about = "Zero-copy bytes::Bytes streaming HTTP/1.1 tee proxy with upstream failover and async trajectory tap"
)]
struct Cli {
    /// Path to TOML configuration file
    #[arg(short, long, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Validate configuration and exit without binding sockets
    #[arg(long)]
    check_config: bool,

    /// Print a default TOML configuration template to stdout and exit
    #[arg(long)]
    print_default_config: bool,
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();

    if cli.print_default_config {
        let cfg = Config::default_template();
        match toml::to_string_pretty(&cfg) {
            Ok(s) => {
                print!("{}", s);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("[axon-loopgate-tee] failed to render default config: {}", e);
                return ExitCode::FAILURE;
            }
        }
    }

    let config = match &cli.config {
        Some(path) => match Config::from_file(path) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[axon-loopgate-tee] config error: {}", e);
                return ExitCode::FAILURE;
            }
        },
        None => {
            let cfg = Config::default_template();
            if let Err(e) = cfg.validate() {
                eprintln!("[axon-loopgate-tee] default config error: {}", e);
                return ExitCode::FAILURE;
            }
            cfg
        }
    };

    if cli.check_config {
        println!(
            "config ok: bind={} upstreams={} tap_mode={:?}",
            config.server.bind,
            config.upstreams.len(),
            config.tap.mode
        );
        return ExitCode::SUCCESS;
    }

    let running = match start_proxy(config.clone()).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[axon-loopgate-tee] failed to start proxy: {}", e);
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "[axon-loopgate-tee] listening on http://{} (tap_mode={:?}, upstreams={})",
        running.local_addr,
        config.tap.mode,
        running.pool.enabled_count()
    );

    wait_for_shutdown_signal().await;

    eprintln!("[axon-loopgate-tee] shutting down gracefully and flushing tap...");
    running.shutdown().await;
    eprintln!("[axon-loopgate-tee] shutdown complete");
    ExitCode::SUCCESS
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm =
            signal(SignalKind::terminate()).expect("failed to install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
