namespace RimLLM;

internal static class ApiTimeouts
{
    // 推理模型首個 token 就要 10–17 秒，30 秒會誤殺長回覆。
    internal const float DefaultSeconds = 100f;

    internal const float MinSeconds = 5f;

    internal const float MaxSeconds = 120f;

    // 非串流看不到生成進度，沿用閒置時間會切斷仍在輸出的長回覆；代價是連線真的卡死時也要等這麼久。
    internal const float DefaultNonStreamingSeconds = 300f;

    internal const float MinNonStreamingSeconds = 30f;

    internal const float MaxNonStreamingSeconds = 600f;

    /// <summary>非串流聊天整次請求的總時限。</summary>
    internal static float ResolveNonStreaming(float configuredSeconds)
    {
        return configuredSeconds > 0f ? configuredSeconds : DefaultNonStreamingSeconds;
    }

    internal static float Resolve(float configuredSeconds)
    {
        return configuredSeconds > 0f ? configuredSeconds : DefaultSeconds;
    }
}
