# Ouvre un tunnel prive vers le cluster. Laissez cette fenetre ouverte.
param(
    [Parameter(Mandatory)][string]$Instance,
    [string]$AwsProfile = "tp-aws",
    [string]$Region = "eu-north-1"
)
$ErrorActionPreference = "Stop"
$folder = Join-Path $HOME ".kube"
New-Item -ItemType Directory -Force $folder | Out-Null
$config = aws ssm get-parameter --name /visioparc/kubeconfig --with-decryption --query Parameter.Value --output text --profile $AwsProfile --region $Region
if ($LASTEXITCODE -ne 0) { throw "Lecture impossible. Lancez : aws login --profile $AwsProfile" }
[IO.File]::WriteAllLines((Join-Path $folder "visioparc.yaml"), $config)
Write-Host "Dans une autre fenetre : `$env:KUBECONFIG = `"$folder\visioparc.yaml`""
# --cli-input-json depuis un fichier evite les problemes de guillemets de PowerShell.
$request = Join-Path $env:TEMP "visioparc-tunnel.json"
$json = @{ Target = $Instance; DocumentName = "AWS-StartPortForwardingSession"; Parameters = @{ portNumber = @("6443"); localPortNumber = @("6443") } } | ConvertTo-Json -Depth 4
[IO.File]::WriteAllText($request, $json)
aws ssm start-session --cli-input-json "file://$request" --profile $AwsProfile --region $Region
