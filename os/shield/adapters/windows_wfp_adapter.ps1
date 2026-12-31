<#
.SYNOPSIS
  Axon Shield Windows Adapter — Tailscale CGNAT + WFP / ETW Dry-Run Policy Generator.
.DESCRIPTION
  Generates Windows Filtering Platform (WFP) rules restricting inbound mesh control traffic
  to loopback and Tailscale CGNAT (100.64.0.0/10) without mutating host state in -DryRun mode.
#>
param(
    [switch]$DryRun = $true,
    [string[]]$QuarantinedPeers = @()
)
$Policy = [ordered]@{
    schema = "axon.os.shield_windows_wfp/1"
    dry_run = [bool]$DryRun
    allowed_cidrs = @("127.0.0.0/8", "100.64.0.0/10")
    quarantined_peers = $QuarantinedPeers
    etw_providers = @("Microsoft-Windows-Kernel-Process", "Microsoft-Windows-DNS-Client", "Microsoft-Windows-Threat-Intelligence")
}
$Policy | ConvertTo-Json -Depth 4
