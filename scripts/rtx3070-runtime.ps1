# The RTX 3070 binary exports SDK version 614 and a directory relative to its executable.
# Run from the executable's folder. Existing installs of other SDK versions keep their files.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$sha = '8A23D826B25B4329522FF451CB52B7F2B34D7F2913CFEB878371CE8BD765FE2D'
$packageSha = '9880AA91602DD51DD6CF7911A2BCA7A2323513B15338573CDE014B3356EEAFF2'
function File-Sha256($path) {
    $hash = [Security.Cryptography.SHA256]::Create()
    $file = [IO.File]::OpenRead($path)
    try { [BitConverter]::ToString($hash.ComputeHash($file)).Replace('-', '') }
    finally { $file.Dispose(); $hash.Dispose() }
}
function Matches-Core($path) {
    [IO.File]::Exists($path) -and ((File-Sha256 $path) -eq $sha)
}
$folder = Join-Path (Get-Location) 'victory-d3d12-614'
$target = Join-Path $folder 'D3D12Core.dll'
if (Matches-Core $target) { return }
if (Test-Path -LiteralPath $target) { throw ('Unexpected Direct3D runtime in ' + $target) }
[void][IO.Directory]::CreateDirectory($folder)
$unique = [Guid]::NewGuid().ToString('N')
$stage = Join-Path $folder ($unique + '.dll.part')
$license = Join-Path $folder ($unique + '.license.part')
$package = Join-Path ([IO.Path]::GetTempPath()) ($unique + '.nupkg')
try {
    $local = Join-Path (Get-Location) 'D3D12'
    $localDll = Join-Path $local 'D3D12Core.dll'
    $localLicense = Join-Path $local 'microsoft-d3d12-license.txt'
    if ((Matches-Core $localDll) -and (Test-Path -LiteralPath $localLicense -PathType Leaf)) {
        [IO.File]::Copy($localDll, $stage)
        [IO.File]::Copy($localLicense, $license)
    } else {
        [Console]::WriteLine('Downloading Microsoft Direct3D 12 Agility SDK 1.614.1 from NuGet (first start).')
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $client = New-Object Net.WebClient
        try { $client.DownloadFile('https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.614.1/microsoft.direct3d.d3d12.1.614.1.nupkg', $package) }
        finally { $client.Dispose() }
        if ((File-Sha256 $package) -ne $packageSha) { throw 'Unexpected Microsoft NuGet package.' }
        [void][Reflection.Assembly]::Load('System.IO.Compression.FileSystem, Version=4.0.0.0, Culture=neutral, PublicKeyToken=b77a5c561934e089')
        $zip = [IO.Compression.ZipFile]::OpenRead($package)
        try {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('build/native/bin/x64/D3D12Core.dll'), $stage)
            [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry('LICENSE.txt'), $license)
        } finally { $zip.Dispose() }
    }
    if (!(Matches-Core $stage)) { throw 'The Microsoft runtime did not match its pinned SHA-256.' }
    $licenseTarget = Join-Path $folder 'microsoft-d3d12-license.txt'
    try { [IO.File]::Move($license, $licenseTarget) } catch [IO.IOException] {
        if (!(Test-Path -LiteralPath $licenseTarget -PathType Leaf)) { throw }
    }
    try { [IO.File]::Move($stage, $target) } catch [IO.IOException] {
        if (!(Matches-Core $target)) { throw }
    }
} finally {
    foreach ($temp in @($stage, $license, $package)) {
        if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
    }
}
