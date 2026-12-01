<#
.SYNOPSIS
  FloraMind TPU — Google Cloud TPU VM & Cloud Run Deployment Script for Windows PowerShell.
  Target GCP Project: my-project-45563-tpusprint
#>

param(
    [string]$ProjectId = "my-project-45563-tpusprint",
    [string]$Zone = "us-central1-a",
    [string]$Region = "us-central1",
    [string]$TpuName = "floramind-tpu-v5e",
    [string]$AcceleratorType = "v5litepod-4",
    [string]$RuntimeVersion = "v2-alpha-tpuv5-lite",
    [switch]$Spot,
    [switch]$DeployCloudRun
)

$ErrorActionPreference = "Stop"
$BucketUri = "gs://$ProjectId-floramind"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " FloraMind TPU — Google Cloud Setup ($ProjectId)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

gcloud config set project $ProjectId

Write-Host "[1/4] Enabling required Google Cloud APIs (TPU, Storage, Cloud Run, Build)..." -ForegroundColor Green
gcloud services enable `
    tpu.googleapis.com `
    storage.googleapis.com `
    run.googleapis.com `
    cloudbuild.googleapis.com `
    artifactregistry.googleapis.com

Write-Host "[2/4] Ensuring GCS Artifact Bucket exists ($BucketUri)..." -ForegroundColor Green
gcloud storage buckets describe $BucketUri 2>$null
if ($LASTEXITCODE -ne 0) {
    gcloud storage buckets create $BucketUri --location=$Region
}

Write-Host "[3/4] Provisioning Cloud TPU VM ($TpuName | $AcceleratorType | $Zone)..." -ForegroundColor Green
$createArgs = @(
    "compute", "tpus", "tpu-vm", "create", $TpuName,
    "--project=$ProjectId",
    "--zone=$Zone",
    "--accelerator-type=$AcceleratorType",
    "--version=$RuntimeVersion"
)
if ($Spot) {
    $createArgs += "--spot"
}
gcloud @createArgs

Write-Host "[4/4] Uploading FloraMind TPU workspace to Cloud TPU VM..." -ForegroundColor Green
gcloud compute tpus tpu-vm scp --recurse `
    floramind_tpu frontend scripts .agents requirements.txt Dockerfile `
    "$($TpuName):~/FloraMindTPU" `
    --project=$ProjectId `
    --zone=$Zone

if ($DeployCloudRun) {
    Write-Host "[Bonus] Deploying FloraMind TPU 6-Studio Web/PWA to Google Cloud Run..." -ForegroundColor Cyan
    gcloud run deploy floramind-tpu `
        --project=$ProjectId `
        --source . `
        --region=$Region `
        --memory=4Gi `
        --cpu=2 `
        --allow-unauthenticated
}

Write-Host "Done! SSH into your TPU VM with port forwarding:" -ForegroundColor Green
Write-Host "  gcloud compute tpus tpu-vm ssh $TpuName --project=$ProjectId --zone=$Zone -- -L 8000:localhost:8000 -L 6006:localhost:6006" -ForegroundColor Yellow
