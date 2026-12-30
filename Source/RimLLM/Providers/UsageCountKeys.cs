namespace RimLLM.Providers;

/// <summary>供應商轉接層寫入 <c>UsageDetails.AdditionalCounts</c>、由用量記帳讀回的鍵。</summary>
internal static class UsageCountKeys
{
    /// <summary>MEAI 10.11.0 的 UsageDetails 沒有快取寫入欄位，由供應商轉接層以此鍵補上。</summary>
    internal const string CacheWriteTokens = "rimllm_cache_write_tokens";
}
