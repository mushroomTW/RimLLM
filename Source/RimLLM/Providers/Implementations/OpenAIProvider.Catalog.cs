using System;
using System.ClientModel;
using System.ClientModel.Primitives;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;
using OpenAI.Models;
using OpenAI.Responses;
using RimLLM.Core;
using ChatMessage = Microsoft.Extensions.AI.ChatMessage;

namespace RimLLM.Providers;

internal partial class OpenAIProvider
{
    /// <summary>透過官方 SDK 的 /models 端點取得可用模型清單。</summary>
    public virtual async Task<List<string>> FetchAvailableModelsAsync()
    {
        return (await FetchModelCatalogAsync().ConfigureAwait(false)).Models;
    }

    private static OpenAIClientOptions CreateModelListOptions(string? endpoint)
    {
        var options = new OpenAIClientOptions();
        if (ParseEndpoint(endpoint) is { } uri)
        {
            options.Endpoint = uri;
        }
        ConfigurePipeline(options, options.Endpoint);
        return options;
    }

    /// <summary>取得模型清單，並從同一份 /models 回應讀出上下文上限（SDK 只解析 <c>id</c>，上限欄位要從原始 JSON 取）。</summary>
    internal virtual async Task<ModelCatalog> FetchModelCatalogAsync()
    {
        string apiKey = Settings.GetActiveApiKey(ProviderId);
        string? endpoint = Settings.GetEndpoint(ProviderId, DefaultEndpoint);
        float timeoutSeconds = ApiTimeouts.Resolve(Settings.ApiTimeout);
        using var timeoutCts = new System.Threading.CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));

        var list = new List<string>();
        Dictionary<string, int> contextWindows;
        Dictionary<string, bool>? visionSupport = null;
        Dictionary<string, int>? outputLimits = null;
        try
        {
            OpenAIClientOptions options = CreateModelListOptions(endpoint);

            // 本地相容伺服器多半不驗證金鑰，但 SDK 不接受空憑證。
            var credential = new ApiKeyCredential(
                string.IsNullOrEmpty(apiKey) ? PlaceholderApiKey : apiKey);

            // SDK 豁免：僅作模型清單查詢，已透過 ConfigurePipeline 設定 RetryPolicy=0、NetworkTimeout 與 OpenRouter 歸屬。
#pragma warning disable RS0030
            ClientResult<OpenAIModelCollection> result = await new OpenAIClient(credential, options)
#pragma warning restore RS0030
                .GetOpenAIModelClient()
                .GetModelsAsync(timeoutCts.Token)
                .ConfigureAwait(false);

            foreach (OpenAIModel model in System.Linq.Enumerable.Where(result.Value, m => !string.IsNullOrEmpty(m?.Id)))
            {
                list.Add(model.Id);
            }
            string? rawJson = result.GetRawResponse()?.Content?.ToString();
            contextWindows = ParseContextWindows(rawJson);
            visionSupport = ParseVisionSupport(rawJson);
            outputLimits = ParseOutputLimits(rawJson);
        }
        catch (RimLLMException)
        {
            throw;
        }
        catch (ClientResultException ex)
        {
            throw LLMErrorMapper.FromClientResultException(ex, $"Failed to fetch {ProviderId} models list: ");
        }
        catch (OperationCanceledException ex) when (timeoutCts.IsCancellationRequested)
        {
            throw new RimLLMException(
                LLMError.Timeout,
                string.Create(CultureInfo.InvariantCulture, $"Fetching {ProviderId} models list timed out after {timeoutSeconds} seconds."),
                ex);
        }
        catch (Exception ex)
        {
            throw new RimLLMException(
                LLMError.InvalidResponse,
                $"Failed to fetch {ProviderId} models list: {RimLLMLog.SanitizeForLog(ex.Message, 200)}", ex);
        }
        return new ModelCatalog(list, contextWindows, visionSupport, outputLimits);
    }

    /// <summary>從 /models 原始 JSON 讀出「模型 id → 輸出上限」。目前只有 OpenRouter 回報（<c>top_provider.max_completion_tokens</c>，可能為 null）；沒回報的不收錄，格式不符回傳空集合。</summary>
    internal static Dictionary<string, int> ParseOutputLimits(string? json) =>
        ParseModelField(json, static model =>
            model.TryGetProperty("top_provider", out JsonElement top)
            && top.ValueKind == JsonValueKind.Object
            && top.TryGetProperty("max_completion_tokens", out JsonElement value)
            && value.ValueKind == JsonValueKind.Number
            && value.TryGetInt32(out int tokens)
            && tokens > 0
                ? (true, tokens)
                : (false, 0));

    /// <summary>從 /models 原始 JSON 讀出「模型 id → 是否支援圖片輸入」。目前只有 OpenRouter 回報（<c>architecture.input_modalities</c>）；沒回報的不收錄，格式不符回傳空集合。</summary>
    internal static Dictionary<string, bool> ParseVisionSupport(string? json) =>
        ParseModelField(json, static model =>
            model.TryGetProperty("architecture", out JsonElement arch)
            && arch.ValueKind == JsonValueKind.Object
            && arch.TryGetProperty("input_modalities", out JsonElement input)
            && input.ValueKind == JsonValueKind.Array
                ? (true, input.EnumerateArray().Any(m => m.ValueKind == JsonValueKind.String && m.GetString() == "image"))
                : (false, false));

    /// <summary>
    /// /models 回應中各家表示上下文上限的欄位名稱：
    /// OpenRouter 用 <c>context_length</c>、Groq 用 <c>context_window</c>、vLLM 用 <c>max_model_len</c>。
    /// OpenAI 官方不回報，這類供應商的結果為空。
    /// </summary>
    private static readonly string[] ContextWindowFields = ["context_length", "context_window", "max_model_len"];

    /// <summary>從 /models 原始 JSON 讀出「模型 id → 上下文上限」；格式不符時回傳空集合。</summary>
    internal static Dictionary<string, int> ParseContextWindows(string? json) =>
        ParseModelField(json, static model =>
        {
            int tokens = TryReadContextWindowTokens(model);
            return tokens > 0 ? (true, tokens) : (false, 0);
        });

    private static Dictionary<string, TValue> ParseModelField<TValue>(
        string? json,
        Func<JsonElement, (bool Found, TValue Value)> readValue)
    {
        var result = new Dictionary<string, TValue>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrEmpty(json)) return result;

        try
        {
            using JsonDocument doc = JsonDocument.Parse(json);
            if (doc.RootElement.ValueKind != JsonValueKind.Object
                || !doc.RootElement.TryGetProperty("data", out JsonElement data)
                || data.ValueKind != JsonValueKind.Array)
            {
                return result;
            }

            foreach (JsonElement model in data.EnumerateArray())
            {
                if (model.ValueKind != JsonValueKind.Object
                    || !model.TryGetProperty("id", out JsonElement idElement)
                    || idElement.ValueKind != JsonValueKind.String)
                {
                    continue;
                }
                string? id = idElement.GetString();
                if (string.IsNullOrEmpty(id)) continue;

                (bool found, TValue value) = readValue(model);
                if (found)
                {
                    result[id] = value;
                }
            }
        }
        catch (JsonException)
        {
            result.Clear();
        }
        return result;
    }

    private static int TryReadContextWindowTokens(JsonElement model)
    {
        foreach (string field in ContextWindowFields)
        {
            if (model.TryGetProperty(field, out JsonElement value)
                && value.ValueKind == JsonValueKind.Number
                && value.TryGetInt32(out int tokens)
                && tokens > 0)
            {
                return tokens;
            }
        }
        return 0;
    }
}
