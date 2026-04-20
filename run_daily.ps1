# run_daily.ps1
# Automates the Market GNN-LSTM prediction pipeline daily

Set-Location $PSScriptRoot

# Activate the conda environment
Write-Host "Activating aiml_cuda conda environment..."
conda activate aiml_cuda

# If conda activate fails because conda is not in PATH, use the full path to anaconda's activate.bat
# You can uncomment and modify this line if the above fails in Task Scheduler:
# & "C:\Users\rames\anaconda3\Scripts\activate.bat" aiml_cuda

Write-Host "Starting Market GNN-LSTM daily run..."
# Run the pipeline. We use --bulk-news to avoid hitting API rate limits over time,
# and --predict to output tomorrow's forecast!
python main.py --bulk-news --predict

if ($LASTEXITCODE -eq 0) {
    Write-Host "Pipeline completed successfully." -ForegroundColor Green
} else {
    Write-Host "Pipeline encountered an error." -ForegroundColor Red
}

Start-Sleep -Seconds 10
