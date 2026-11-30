param(
    [Parameter(Mandatory=$true)][string]$Alias,
    [Parameter(Mandatory=$true)][string]$Target,
    [string]$LauncherRoot='C:\MoraiLauncher_Win',
    [string]$Receipt
)
$ErrorActionPreference='Stop'
if($Alias -notmatch '^[A-Za-z][A-Za-z0-9_-]{0,80}$'){
    throw 'Use a simple relative SDK directory name, without path components'
}
$destination=[IO.Path]::GetFullPath($Target).TrimEnd('\')
if($destination -notmatch '^[A-Za-z]:\\'){
    throw 'An absolute local Windows drive directory is required'
}
$roots=@($LauncherRoot,(Join-Path $LauncherRoot 'MoraiLauncher_Win_Data\SaveFile'))
$links=@($roots|ForEach-Object{Join-Path $_ $Alias})
# Camera/GPS exports and LiDAR exports resolve relative SDK file_dir from
# different roots in26R1. Both aliases must resolve to the same physical tree.
# Absolute drive paths can become an invalid SaveFile\G: path in one exporter.
foreach($link in $links){
    if(Test-Path -LiteralPath $link){
        $item=Get-Item -LiteralPath $link
        if($item.LinkType -ne 'Junction' -or @($item.Target).Count -ne1 -or
           -not[String]::Equals([IO.Path]::GetFullPath($item.Target[0]).TrimEnd('\'),
                               $destination,[StringComparison]::OrdinalIgnoreCase)){
            throw 'Preserve the existing nonmatching capture alias: '+$link
        }
    }
}
if($Receipt -and(Test-Path -LiteralPath $Receipt)){
    throw 'Preserve the previous alias receipt'
}
[void](New-Item -ItemType Directory -Path $destination -Force)
$created=@()
foreach($link in $links){
    if(-not(Test-Path -LiteralPath $link)){
        [void](New-Item -ItemType Junction -Path $link -Target $destination)
        $created+=$link
    }
}
$result=@{
    version='morai26R1-relative-capture-alias-1'
    utc=[DateTime]::UtcNow.ToString('o')
    SDK_file_dir=$Alias
    physical_target=$destination
    aliases=$links
    created=$created
    copied_sensor_files=0
    scope='Directory resolution only. No vehicle command, network or sensor setting change.'
}
if($Receipt){
    [void](New-Item -ItemType Directory -Path (Split-Path -Parent $Receipt) -Force)
    $result|ConvertTo-Json -Depth 5|Set-Content -Encoding UTF8 -LiteralPath $Receipt
}
$result|ConvertTo-Json -Depth 5
