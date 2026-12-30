using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net.Http;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace RimLLM.Providers;

/// <summary>查詢各供應商原生（非 OpenAI 相容）模型清單端點的共用 HTTP 與 JSON 輔助。</summary>
internal static class NativeModelListClient
{
    /// <summary>
    /// 原生清單端點共用的 HttpClient。逾時由呼叫端的 CancellationToken 控制；關閉自動轉址避免外洩自訂金鑰標頭。
    /// </summary>
    // SDK 豁免：Ollama／LM Studio 的原生 /api/... 端點不屬於 OpenAI 相容 API，OpenAI SDK 無法呼叫。
#pragma warning disable RS0030
    private static readonly HttpClient ModelListHttp = new(
        new SocketsHttpHandler
        {
            AllowAutoRedirect = false,
            PooledConnectionLifetime = TimeSpan.FromMinutes(5)
        })
    {
        Timeout = Timeout.InfiniteTimeSpan
    };
#pragma warning restore RS0030

    /// <summary>
    /// 逐頁列舉 Google 原生 <c>/models</c> 的每個模型，供 embedding 模型過濾與 Gemini 上下文上限共用。
    /// 回傳 false 代表回應沒有 <c>models</c> 陣列，也就是自訂端點不是 Google 本身（例如相容代理）。
    /// </summary>
    internal static async Task<bool> ForEachGoogleNativeModelAsync(
        string compatRoot, string apiKey, Action<JsonElement> onModel, CancellationToken cancellationToken)
    {
        string nativeRoot = TrimSuffix(compatRoot, "/openai");
        string? pageToken = null;
        HashSet<string>? seenTokens = null;
        const int maxPages = 100;
        for (int page = 0; page < maxPages; page++)
        {
            string url = nativeRoot + "/models?pageSize=1000" +
                (pageToken == null ? string.Empty : "&pageToken=" + Uri.EscapeDataString(pageToken));
            using var request = new HttpRequestMessage(HttpMethod.Get, url);
            if (!string.IsNullOrEmpty(apiKey))
            {
                request.Headers.TryAddWithoutValidation("x-goog-api-key", apiKey);
            }
            using JsonDocument doc = await SendForJsonAsync(request, cancellationToken).ConfigureAwait(false);
            if (!doc.RootElement.TryGetProperty("models", out JsonElement models) || models.ValueKind != JsonValueKind.Array)
            {
                return false;
            }
            foreach (JsonElement model in models.EnumerateArray())
            {
                onModel(model);
            }
            pageToken = GetString(doc.RootElement, "nextPageToken");
            if (string.IsNullOrEmpty(pageToken))
            {
                break;
            }
            seenTokens ??= new HashSet<string>(StringComparer.Ordinal);
            if (!seenTokens.Add(pageToken))
            {
                break;
            }
        }

        return true;
    }

    internal static async Task<JsonDocument> SendForJsonAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        using HttpResponseMessage response = await ModelListHttp.SendAsync(request, cancellationToken).ConfigureAwait(false);
        string body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
        {
            throw LLMErrorMapper.CreateException(
                (int)response.StatusCode,
                string.Create(CultureInfo.InvariantCulture, $"{request.RequestUri?.AbsolutePath} responded {(int)response.StatusCode}: {Core.RimLLMLog.SanitizeForLog(body, 200)}"),
                detectionText: body);
        }
        return JsonDocument.Parse(body);
    }

    internal static string? GetString(JsonElement element, string property)
    {
        return element.TryGetProperty(property, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;
    }

    internal static bool ArrayContains(JsonElement element, string property, string expected)
    {
        if (!element.TryGetProperty(property, out JsonElement array) || array.ValueKind != JsonValueKind.Array)
        {
            return false;
        }
        foreach (JsonElement item in array.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.String && string.Equals(item.GetString(), expected, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    internal static string TrimSuffix(string value, string suffix)
    {
        return value.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)
            ? value.Substring(0, value.Length - suffix.Length)
            : value;
    }
}
