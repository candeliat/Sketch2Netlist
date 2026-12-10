# Proje ortamını açar: sanal ortamı etkinleştirir ve tüm önbellekleri D: diskine yönlendirir.
# Neden: C: diskinde ~0.6 GB boş yer var; model indirmeleri (PaddleOCR, EasyOCR, YOLO) oraya sığmaz.
# Kullanım (PowerShell, proje klasöründe):  . .\ortam.ps1
$Cache = Join-Path $PSScriptRoot ".cache"
$env:PIP_CACHE_DIR = "$Cache\pip"
$env:TMP = "$Cache\tmp"
$env:TEMP = $env:TMP
$env:PADDLE_PDX_CACHE_HOME = "$Cache\paddlex"      # PaddleOCR modelleri
$env:EASYOCR_MODULE_PATH = "$Cache\easyocr"        # EasyOCR modelleri
$env:HF_HOME = "$Cache\hf"                         # PaddleX'in kullandığı HuggingFace önbelleği
$env:MODELSCOPE_CACHE = "$Cache\modelscope"
$env:PYTHONIOENCODING = "utf-8"                    # Türkçe karakterler konsolda bozulmasın
& (Join-Path $PSScriptRoot ".venv\Scripts\Activate.ps1")
