param([switch]$AssetsOnly, [switch]$Studio)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE." }
}

function Get-ModelFile {
    param([string]$Url, [string]$Destination, [string]$Sha256)
    if (Test-Path -LiteralPath $Destination -PathType Leaf) { return }
    New-Item -ItemType Directory -Force (Split-Path -Parent $Destination) | Out-Null
    Invoke-Checked curl.exe @('--fail', '--location', '--silent', '--show-error', '--retry', '2',
        $Url, '--output', "$Destination.partial")
    if ($Sha256 -and (Get-FileHash -LiteralPath "$Destination.partial").Hash -ne $Sha256) {
        throw "Checksum mismatch for $Destination."
    }
    Move-Item -LiteralPath "$Destination.partial" -Destination $Destination -Force
}

function Get-HubSnapshot {
    param([string]$Repository, [string]$Revision, [string[]]$Files)
    $cacheName = 'models--' + $Repository.Replace('/', '--')
    $cache = Join-Path $PSScriptRoot ".cache/huggingface/hub/$cacheName"
    foreach ($file in $Files) {
        Get-ModelFile "https://huggingface.co/$Repository/resolve/$Revision/$file" `
            "$cache/snapshots/$Revision/$file"
    }
    New-Item -ItemType Directory -Force "$cache/refs" | Out-Null
    [IO.File]::WriteAllText("$cache/refs/main", $Revision)
}

Get-Command curl.exe -ErrorAction Stop | Out-Null
if (!$AssetsOnly) {
    Get-Command uv, git, ffmpeg -ErrorAction Stop | Out-Null
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.cache\uv'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.cache\python'
    $env:NLTK_DATA = Join-Path $PSScriptRoot '.cache\nltk'
    $env:UV_LINK_MODE = 'copy'
    $env:PYTHONUTF8 = '1'
    $python = '.venv\Scripts\python.exe'
    $melo = 'git+https://github.com/myshell-ai/MeloTTS.git@209145371cff8fc3bd60d7be902ea69cbdb7965a'
    $openvoice = 'git+https://github.com/myshell-ai/OpenVoice.git@74a1d147b17a8c3092dd5430504bd83ef6c7eb23'

    if (!(Test-Path -LiteralPath $python)) {
        Invoke-Checked uv @('venv', '--python', '3.10', '--seed', '.venv')
    }
    Invoke-Checked uv @('pip', 'install', '--python', $python, '--index-url',
        'https://download.pytorch.org/whl/cpu', 'torch==2.7.1', 'torchaudio==2.7.1')
    if ($Studio) {
        Invoke-Checked uv @('pip', 'install', '--python', $python, '-r', 'requirements-studio.txt',
            'numpy==1.23.5', 'numba==0.60.0', 'scipy==1.13.1', 'librosa==0.9.1',
            'soundfile==0.14.0', 'huggingface-hub==0.36.2', 'wavmark==0.0.3', 'setuptools==80.9.0',
            'eng-to-ipa==0.0.2', 'inflect==7.0.0', 'unidecode==1.3.7', 'pypinyin==0.50.0',
            'jieba==0.42.1', 'cn2an==0.5.22', 'pydub==0.25.1')
        $kokoroPython = '.cache\kokoro-venv\Scripts\python.exe'
        if (!(Test-Path -LiteralPath $kokoroPython)) {
            Invoke-Checked uv @('venv', '--python', $python, '.cache\kokoro-venv')
        }
        Invoke-Checked uv @('pip', 'install', '--python', $kokoroPython, 'kokoro-onnx==0.6.1')
    } else {
        Invoke-Checked uv @('pip', 'install', '--python', $python, $melo, 'numpy==1.23.5',
            'numba==0.60.0', 'scipy==1.13.1', 'huggingface-hub<1', 'nltk==3.9.2',
            'gradio==6.2.0', 'wavmark==0.0.3', 'setuptools==80.9.0')
        Invoke-Checked $python @('-m', 'nltk.downloader', '-d', $env:NLTK_DATA, 'cmudict',
            'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')
    }
    # Install only the converter's runtime dependencies listed above.
    Invoke-Checked uv @('pip', 'install', '--python', $python, '--no-deps', $openvoice)
}

$release = 'https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/fd98110'
$paths = @('converter/config.json', 'converter/checkpoint.pth')
if (!$Studio) { $paths += 'base_speakers/ses/en-us.pth', 'base_speakers/ses/en-br.pth' }
foreach ($path in $paths) {
    Get-ModelFile "$release/$path" "models/openvoice-v2/$path"
}
Get-HubSnapshot 'M4869/WavMark' '0ad3c7b74f641bddb61f6b85cdf2de0d93a5bfef' `
    'step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl'

if ($Studio) {
    $release = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1'
    Get-ModelFile "$release/kokoro-v1.0.onnx" 'models/kokoro-male/kokoro-v1.0.onnx' `
        'beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a'
    Get-ModelFile "$release/voices-v1.0.bin" 'models/kokoro-male/voices-v1.0.bin' `
        'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'
    return
}

$release = 'https://huggingface.co/myshell-ai/MeloTTS-English/resolve/bb4fb73'
foreach ($name in 'config.json', 'checkpoint.pth') {
    Get-ModelFile "$release/$name" "models/melo-en/$name"
}

# MeloTTS eagerly initializes these tokenizers even for an English run.
$tokenizer = @('config.json', 'tokenizer_config.json', 'vocab.txt')
$fastTokenizer = $tokenizer + 'tokenizer.json'
Get-HubSnapshot 'bert-base-uncased' '86b5e0934494bd15c9632b12f734a8a67f723594' `
    ($fastTokenizer + 'pytorch_model.bin')
Get-HubSnapshot 'bert-base-multilingual-uncased' '7cbf9a625e29989f6b9c6c2fa68234c304f7e38f' $fastTokenizer
Get-HubSnapshot 'tohoku-nlp/bert-base-japanese-v3' '65243d6e5629b969c77309f217bd7b1a79d43c7e' $tokenizer
Get-HubSnapshot 'kykim/bert-kor-base' '1779cc0982ada0216dd6de0dd4e86fb78201926d' $tokenizer
Get-HubSnapshot 'dbmdz/bert-base-french-europeana-cased' 'b895c3cf291f7bf4c15639078a6bee0b3e272c5b' $tokenizer
Get-HubSnapshot 'dccuchile/bert-base-spanish-wwm-uncased' 'd1c9c4565c9d6731e57ed7f027b802697bad861e' `
    ($fastTokenizer + 'special_tokens_map.json')
