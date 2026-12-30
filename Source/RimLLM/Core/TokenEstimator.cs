using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Microsoft.Extensions.AI;

namespace RimLLM.Core;

/// <summary>以字元數估算 token，供預算保留與供應商未回報用量時使用。</summary>
internal static class TokenEstimator
{
    /// <summary>
    /// 供應商沒回報用量時的字元估算：CJK 字元約 1 token／字，其餘（拉丁字母、標點、空白）
    /// 約 4 字元／token。
    /// </summary>
    internal static int EstimateTokens(string text)
    {
        return ToTokenCount(EstimateTokensRaw(text));
    }

    /// <summary>估算值轉成至少 1 的整數 token 數；極大的串流封頂在 int.MaxValue 而非溢位。</summary>
    internal static int ToTokenCount(double estimate)
    {
        return (int)Math.Min(int.MaxValue, Math.Max(1, Math.Ceiling(estimate)));
    }

    private const double ImageTokenEstimate = 1000;

    /// <summary>請求的輸入估算：訊息文字、推理、工具呼叫、工具結果、圖片，以及每次都會送出的工具定義。</summary>
    internal static double EstimatePromptRaw(IEnumerable<ChatMessage>? messages, ChatOptions? options)
    {
        double estimate = 0;
        foreach (AIContent content in (messages ?? []).Where(m => m?.Contents != null).SelectMany(m => m.Contents))
        {
            estimate += content switch
            {
                TextContent text => EstimateTokensRaw(text.Text),
                TextReasoningContent reasoning => EstimateTokensRaw(reasoning.Text),
                FunctionCallContent call => EstimateTokensRaw(call.Name) +
                    (call.Arguments?.Sum(a => EstimateTokensRaw(a.Key) + EstimateTokensRaw(a.Value?.ToString() ?? string.Empty)) ?? 0),
                FunctionResultContent result => EstimateTokensRaw(result.Result?.ToString() ?? string.Empty),
                DataContent or UriContent => ImageTokenEstimate,
                _ => 0
            };
        }

        estimate += EstimateTokensRaw(options?.Instructions ?? string.Empty);
        foreach (AITool tool in options?.Tools ?? [])
        {
            estimate += EstimateTokensRaw(tool.Name) + EstimateTokensRaw(tool.Description);
            if (tool is AIFunctionDeclaration function && function.JsonSchema.ValueKind != JsonValueKind.Undefined)
            {
                estimate += EstimateTokensRaw(function.JsonSchema.GetRawText());
            }
        }
        return estimate;
    }

    internal static double EstimateTokensRaw(string text)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        double tokens = 0;
        foreach (char c in text)
        {
            tokens += IsCjkChar(c) ? 1.0 : 0.25;
        }
        return tokens;
    }

    private static bool IsCjkChar(char c)
    {
        return (c >= 0x2E80 && c <= 0x9FFF) ||   // CJK 部首、符號、假名、統一漢字
               (c >= 0xAC00 && c <= 0xD7AF) ||   // 諺文音節
               (c >= 0xF900 && c <= 0xFAFF) ||   // CJK 相容漢字
               (c >= 0xFF00 && c <= 0xFFEF);     // 全形字元
    }
}
