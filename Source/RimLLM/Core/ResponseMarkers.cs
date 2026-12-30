namespace RimLLM.Core;

/// <summary>框架寫在回應 <c>AdditionalProperties</c> 上的標記鍵。</summary>
internal static class ResponseMarkers
{
    /// <summary>本次請求的 Tools 因實際回答的供應商不支援工具呼叫而被框架移除。</summary>
    internal const string ToolsStripped = "rimllm_tools_stripped";
}
