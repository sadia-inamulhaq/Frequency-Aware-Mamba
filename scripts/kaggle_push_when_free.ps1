# Claim a Kaggle batch GPU slot as soon as one frees.
#
# Kaggle allows two concurrent batch GPU sessions per account and this one is
# shared with another project, so the push is rejected until a slot opens.
# Retrying on a timer is the difference between the Electricity cells landing
# overnight and not landing at all.

param(
    [int] $IntervalSeconds = 420,
    [int] $MaxAttempts = 70
)

$kernelDir = Join-Path $PSScriptRoot "..\kaggle"
$log = Join-Path $PSScriptRoot "..\logs\kpush.log"

for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
    $stamp = Get-Date -Format "HH:mm:ss"
    $output = & kaggle kernels push -p $kernelDir 2>&1 | Out-String
    $output = $output.Trim()
    Add-Content -Path $log -Value "[$stamp] attempt $attempt : $output"

    if ($output -notmatch "Maximum batch GPU session count") {
        Add-Content -Path $log -Value "[$stamp] push accepted; stopping retries"
        break
    }
    Start-Sleep -Seconds $IntervalSeconds
}
