# Example PowerShell requests against Wintermute Remote REST & MCP Server (Port 8082)
$Token = "YOUR_API_BEARER_TOKEN_FROM_ENV"
$Headers = @{
    "Authorization" = "Bearer $Token"
    "Content-Type"  = "application/json"
}

# 1. Health check
Invoke-RestMethod -Uri "http://127.0.0.1:8082/health" -Method Get -Headers $Headers

# 2. Non-streaming chat with RAG
$ChatBody = @{
    messages = @(@{ role = "user"; content = "Erkläre kurz die Architektur von Wintermute." })
    mode     = "auto"
    use_rag  = $true
    stream   = $false
} | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri "http://127.0.0.1:8082/api/chat" -Method Post -Headers $Headers -Body $ChatBody

# 3. Hybrid RAG Query
$RagBody = @{ query = "Haftung Vertrag"; top_k = 5 } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8082/api/rag/query" -Method Post -Headers $Headers -Body $RagBody

# 4. Trigger CPU Document Ingestion
$IngestBody = @{ gpu_embed = $false } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8082/api/rag/ingest" -Method Post -Headers $Headers -Body $IngestBody

# 5. Store a web page to local RAG
$WebBody = @{ url = "https://example.com" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8082/api/rag/store-web" -Method Post -Headers $Headers -Body $WebBody

# 6. curl.exe SSE streaming chat example:
# curl.exe -N -X POST http://127.0.0.1:8082/api/chat `
#   -H "Authorization: Bearer $Token" `
#   -H "Content-Type: application/json" `
#   -d '{"messages":[{"role":"user","content":"Hallo Wintermute"}],"stream":true}'
