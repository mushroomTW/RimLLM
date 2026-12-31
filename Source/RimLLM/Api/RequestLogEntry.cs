using System;

namespace RimLLM;

/// <summary>
/// 使用量統計日誌實體，保持結構以相容 Scribe 序列化。
/// </summary>
internal class RequestLogEntry
{
    public DateTime Timestamp { get; set; } = DateTime.Now;
    public string? ModId { get; set; }
    public string? Provider { get; set; }
    public string? Model { get; set; }
    public bool Success { get; set; }
    public string? ErrorMessage { get; set; }
    public long LatencyMs { get; set; }
    /// <summary>本次請求的輸入 token（供應商有回報才有值，否則為 0）。</summary>
    public int PromptTokens { get; set; }
    /// <summary>本次請求的輸出 token（供應商有回報才有值，否則為 0）。</summary>
    public int CompletionTokens { get; set; }
}
