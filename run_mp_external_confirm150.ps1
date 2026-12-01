param([switch]$NewTest)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$PythonMp = Join-Path $Root ".venv-mp\Scripts\python.exe"
$Data = Join-Path $Root "data\textedge_protocols\leakage_clean"
$Lockbox = Join-Path $Root "data\textedge_protocols\mp_current_external_strict_lockbox"
$RobocrysCache = Join-Path $Root "data\textedge_protocols\mp_current_external_strict_lockbox_500"
$OutputName = if ($NewTest) { "mp_external_conservative_test150" } else { "mp_external_confirm150" }
$EvaluationSplit = if ($NewTest) { "external_conservative_test150" } else { "external_confirm150" }
$WindowOffset = if ($NewTest) { 750 } else { 250 }
$Output = Join-Path $Root ("results\" + $OutputName)
$Results = Join-Path $Root "results"
$LlmProp = Join-Path $Root "external\LLM-Prop"
$Checkpoints = Join-Path $LlmProp "official_artifacts\extracted\checkpoints"
$FrozenSourcePolicy = Join-Path $Results "ood_router\composition_ood\router_policy.json"
$FrozenSourceModel = Join-Path $Results "ood_router\composition_ood\router_model.joblib"
Set-Location -LiteralPath $Root

if (-not (Test-Path -LiteralPath $Python)) { throw ".venv bulunamadi." }
if (-not (Test-Path -LiteralPath $PythonMp)) { throw ".venv-mp bulunamadi." }
New-Item -ItemType Directory -Force -Path $Output | Out-Null

function Invoke-Python {
    param([string]$Executable, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python adimi hata koduyla durdu: $LASTEXITCODE" }
}

function Test-CsvRows {
    param([string]$Path, [int]$Rows)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    try { return @((Import-Csv -LiteralPath $Path)).Count -eq $Rows } catch { return $false }
}

function Invoke-CsvStage {
    param([string]$Name, [string]$Path, [int]$Rows, [scriptblock]$Action)
    $Manifest = "$Path.manifest.json"
    if ((Test-CsvRows -Path $Path -Rows $Rows) -and (Test-Path -LiteralPath $Manifest)) {
        Write-Host "[hazir] $Name"
        return
    }
    Write-Host "[calisiyor] $Name"
    & $Action
    if (-not (Test-CsvRows -Path $Path -Rows $Rows)) {
        throw "$Name beklenen $Rows satiri uretmedi: $Path"
    }
}

function Ensure-Ollama {
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
    } catch {
        $Ollama = Get-Command ollama -ErrorAction SilentlyContinue
        if ($null -eq $Ollama) { throw "HyDE icin Ollama bulunamadi." }
        Start-Process -FilePath $Ollama.Source -ArgumentList "serve" -WindowStyle Hidden
        $Ready = $false
        for ($Attempt = 0; $Attempt -lt 20; $Attempt++) {
            Start-Sleep -Seconds 1
            try {
                $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
                $Ready = $true
                break
            } catch {}
        }
        if (-not $Ready) { throw "Ollama servisi baslatilamadi." }
    }
    $Tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5
    if (-not ($Tags.models.name -contains "qwen3:4b")) {
        $Ollama = Get-Command ollama -ErrorAction Stop
        & $Ollama.Source pull qwen3:4b
        if ($LASTEXITCODE -ne 0) { throw "qwen3:4b indirilemedi." }
    }
}

Write-Host "1/13 150 kristal icin Robocrys aciklamalari ($OutputName)"
Invoke-Python $PythonMp -m textedge_router.mp_robocrys_enrichment `
    --features (Join-Path $Lockbox "external_features.csv") `
    --structure-cache (Join-Path $RobocrysCache "structure_cache.jsonl") `
    --description-cache (Join-Path $RobocrysCache "robocrys_description_cache.jsonl") `
    --output (Join-Path $Output "external_features_robocrys.csv") `
    --manifest (Join-Path $Output "robocrys_manifest.json") `
    --offset $WindowOffset --limit 500 --output-limit 150 --minimum-coverage 0.30 `
    --per-structure-timeout 35 --parallel-workers 3 --finalize-limit

Write-Host "2/12 Etiketsiz girdi ve cakisma denetimi"
Invoke-Python $Python -m textedge_router.blind_external `
    --features (Join-Path $Output "external_features_robocrys.csv") `
    --output (Join-Path $Output "blind_input.csv")
Invoke-Python $Python -m textedge_router.confirmation_audit `
    --input (Join-Path $Output "blind_input.csv") `
    --prior-predictions (Join-Path $Results "mp_external_249\router_blind_predictions.csv") `
    --expected-rows 150 `
    --output (Join-Path $Output "confirmation_input_audit.json")
if ($NewTest) {
    Invoke-Python $Python -m textedge_router.confirmation_audit `
        --input (Join-Path $Output "blind_input.csv") `
        --prior-predictions (Join-Path $Results "mp_external_249\router_blind_predictions.csv") `
        --prior-predictions (Join-Path $Results "mp_external_confirm150\confirmation_router_blind_predictions.csv") `
        --expected-rows 150 `
        --output (Join-Path $Output "confirmation_input_audit.json")
}

Write-Host "3/12 LLM-Prop resmi checkpoint tahminleri"
foreach ($Property in @("band_gap", "volume", "is_gap_direct")) {
    $OutFile = Join-Path $Output "llmprop_test_${Property}_full.csv"
    $Checkpoint = Join-Path $Checkpoints "llmprop_${Property}_prediction_best_checkpoint.pt"
    Invoke-CsvStage "LLM-Prop $Property" $OutFile 150 {
        Invoke-Python $Python -m textedge_router.llmprop_inference `
            --llmprop-root $LlmProp --train (Join-Path $Data "train.csv") `
            --evaluation (Join-Path $Output "blind_input.csv") `
            --checkpoint $Checkpoint --property $Property --output $OutFile `
            --batch-size 16 --max-length 888 --pooling cls --preprocessing all --normalizer z_norm
    }
}

Write-Host "4/13 Yeni 150 kristalin dense sorgu vektorleri"
$BandCheckpoint = Join-Path $Checkpoints "llmprop_band_gap_prediction_best_checkpoint.pt"
Invoke-Python $Python -m textedge_router.dense_retriever `
    --build-index --llmprop-root $LlmProp --checkpoint $BandCheckpoint `
    --train (Join-Path $Data "train.csv") `
    --external (Join-Path $Output "blind_input.csv") `
    --external-split $EvaluationSplit `
    --index-uri (Join-Path $Data "dense_index") `
    --batch-size 32 --max-length 256 --chunk-size 1024

Write-Host "5/13 Vector RAG"
$Vector4 = Join-Path $Output "vector_knn_test_full_k4.csv"
Invoke-CsvStage "Vector k=4" $Vector4 150 {
    Invoke-Python $Python -m textedge_router.vector_predictor `
        --index-uri (Join-Path $Data "dense_index") --evaluation (Join-Path $Output "blind_input.csv") `
        --output $Vector4 --evaluation-split $EvaluationSplit --neighbors 4 --nprobes 32 --refine-factor 10
}
$Vector16 = Join-Path $Output "vector_knn_test_full_k16.csv"
Invoke-CsvStage "Vector k=16" $Vector16 150 {
    Invoke-Python $Python -m textedge_router.vector_predictor `
        --index-uri (Join-Path $Data "dense_index") --evaluation (Join-Path $Output "blind_input.csv") `
        --output $Vector16 --evaluation-split $EvaluationSplit --neighbors 16 --nprobes 32 --refine-factor 10
}

Write-Host "6/13 Lexical ve Hybrid RAG girdisi"
$Lexical = Join-Path $Output "lexical_knn_test_full.csv"
Invoke-CsvStage "Lexical retrieval" $Lexical 150 {
    Invoke-Python $Python -m textedge_router.lexical_predictor `
        --database (Join-Path $Data "textedge.sqlite") --evaluation (Join-Path $Output "blind_input.csv") `
        --output $Lexical --neighbors 8
}

Write-Host "7/13 Relation-Graph"
$Graph = Join-Path $Output "graph_knn_test_full.csv"
Invoke-CsvStage "Relation-Graph" $Graph 150 {
    Invoke-Python $Python -m textedge_router.graph_predictor `
        --database (Join-Path $Data "textedge.sqlite") --evaluation (Join-Path $Output "blind_input.csv") `
        --output $Graph --neighbors 8 --candidate-limit 128
}

Write-Host "8/13 Structured uzman"
$Structured = Join-Path $Output "structured_test_full.csv"
Invoke-CsvStage "Structured" $Structured 150 {
    Invoke-Python $Python -m textedge_router.structured_predictor `
        --train (Join-Path $Data "train.csv") --evaluation (Join-Path $Output "blind_input.csv") `
        --output $Structured --model-input (Join-Path $Results "structured_prediction_model.joblib") `
        --evaluation-split $EvaluationSplit
}

Write-Host "9/13 Kosullu HyDE"
Ensure-Ollama
$HydeJsonl = Join-Path $Output "hyde_test_conditional.jsonl"
Invoke-Python $Python -m textedge_router.hyde_predictor generate `
    --evaluation (Join-Path $Output "blind_input.csv") --dense $Vector4 --lexical $Lexical `
    --trigger-policy (Join-Path $Results "hyde_trigger_policy.json") `
    --output $HydeJsonl --model qwen3:4b --max-tokens 128
$HydeCsv = Join-Path $Output "hyde_test_conditional.csv"
Invoke-Python $Python -m textedge_router.hyde_predictor predict `
    --index-uri (Join-Path $Data "dense_index") --evaluation (Join-Path $Output "blind_input.csv") `
    --cache $HydeJsonl --output $HydeCsv --llmprop-root $LlmProp `
    --checkpoint $BandCheckpoint --neighbors 8

Write-Host "10/13 Bes uzmanli kaynak router kor tahmini"
$SourcePredictions = Join-Path $Output "source_router_blind_predictions.csv"
Invoke-Python $Python -m textedge_router.prediction_router_v2 evaluate `
    --results-dir $Output --policy $FrozenSourcePolicy `
    --model $FrozenSourceModel `
    --old-policy (Join-Path $Results "textedge_prediction_router_policy_frozen.json") `
    --output $SourcePredictions --blind

Write-Host "11/13 Dondurulmus nihai politika"
$CanonicalPolicy = Join-Path $Results "mp_external_confirm25\confirmation_router_policy.json"
$Policy = Join-Path $Output "confirmation_router_policy.json"
if (-not (Test-Path -LiteralPath $Policy)) {
    Copy-Item -LiteralPath $CanonicalPolicy -Destination $Policy
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $CanonicalPolicy).Hash -ne `
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Policy).Hash) {
    throw "150 kristallik politika daha once dondurulan V/S/S politikasi ile ayni degil."
}
$FrozenPredictions = Join-Path $Output "confirmation_router_blind_predictions.csv"
if ($NewTest) {
    Invoke-Python $Python -m textedge_router.conservative_router apply `
        --predictions $SourcePredictions `
        --policy (Join-Path $Results "conservative_router_policy_frozen.json") `
        --output $FrozenPredictions
} else {
    Invoke-Python $Python -m textedge_router.confirmation_router apply `
        --predictions $SourcePredictions --policy $Policy --output $FrozenPredictions
}
if (-not (Test-CsvRows -Path $FrozenPredictions -Rows 150)) {
    throw "Dondurulmus router 150 tahmin uretmedi."
}

Write-Host "12/13 Tahmin dosyasi donduruldu; etiketler simdi ilk kez aciliyor"
$Evaluation = Join-Path $Output "confirmation_evaluation.json"
Invoke-Python $Python -m textedge_router.external_lockbox_evaluate `
    --predictions $FrozenPredictions `
    --sealed-labels (Join-Path $Lockbox "external_labels_sealed.csv") `
    --output $Evaluation

Write-Host "13/13 Tamamlandi"
$Summary = Get-Content -Raw -LiteralPath $Evaluation | ConvertFrom-Json
foreach ($Property in @("band_gap", "volume", "is_gap_direct")) {
    $Item = $Summary.properties.$Property
    Write-Host ("{0}: taban={1:N5}, router={2:N5}, fark={3:N5}" -f `
        $Property, [double]$Item.safe_baseline, [double]$Item.five_expert_router, [double]$Item.improvement)
}
Write-Host "Sonuc: $Evaluation"
