using System;
using System.ClientModel;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using OpenAI;
using OpenAI.Models;
using RimLLM.Providers;

namespace RimLLM.Manager;

/// <summary>探索各供應商可用的 embedding 模型；例外原樣上拋，由 <see cref="RimLLMEmbeddingService"/> 統一轉譯。</summary>
internal static class EmbeddingModelCatalog
{
    internal static async Task<RimLLMEmbeddingModelList> FetchModelsForProviderAsync(
        string provider, string root, string apiKey, CancellationToken cancellationToken)
    {
        switch (provider)
        {
            case "Google":
                return await FetchGoogleEmbeddingModelsAsync(root, apiKey, cancellationToken).ConfigureAwait(false);
            case "LocalAPI_Ollama":
                return await FetchOllamaEmbeddingModelsAsync(root, cancellationToken).ConfigureAwait(false);
            case "LocalAPI_OpenAI":
                return await FetchLocalEmbeddingModelsAsync(root, apiKey, cancellationToken).ConfigureAwait(false);
            case EmbeddingConnection.OpenRouterProvider:
                // OpenRouter 的 /models 有數百個對話模型；/embeddings/models 只列 embedding 模型，不必再靠名稱猜。
                return new RimLLMEmbeddingModelList(
                    await FetchOpenAiCompatibleModelsAsync(apiKey, root + "/embeddings", cancellationToken).ConfigureAwait(false),
                    filtered: true);
            default:
                List<string> ids = await FetchOpenAiCompatibleModelsAsync(apiKey, root, cancellationToken).ConfigureAwait(false);
                return new RimLLMEmbeddingModelList(ids.FindAll(LooksLikeEmbeddingModel), filtered: true);
        }
    }

    /// <summary>
    /// Google 原生 <c>/models</c> 端點回報每個模型支援的方法，只留下支援 <c>embedContent</c> 的。
    /// OpenAI 相容根位址以 <c>/openai</c> 結尾，去掉即為原生 API 根位址；
    /// 回傳的 <c>models/</c> 前綴一併去除，與預設清單和模型欄位的寫法一致。
    /// 自訂端點若是非 Google 的相容代理，回應不會有 <c>models</c> 陣列，此時退回通用清單。
    /// </summary>
    private static async Task<RimLLMEmbeddingModelList> FetchGoogleEmbeddingModelsAsync(
        string root, string apiKey, CancellationToken cancellationToken)
    {
        var ids = new List<string>();
        bool isGoogle = await NativeModelListClient.ForEachGoogleNativeModelAsync(root, apiKey, model =>
        {
            string? name = NativeModelListClient.GetString(model, "name");
            if (!string.IsNullOrEmpty(name) &&
                NativeModelListClient.ArrayContains(model, "supportedGenerationMethods", "embedContent"))
            {
                ids.Add(TrimPrefix(name, "models/"));
            }
        }, cancellationToken).ConfigureAwait(false);

        if (!isGoogle)
        {
            List<string> generic = await FetchOpenAiCompatibleModelsAsync(apiKey, root, cancellationToken).ConfigureAwait(false);
            return new RimLLMEmbeddingModelList(OrderEmbeddingCandidatesFirst(generic), filtered: false);
        }
        return new RimLLMEmbeddingModelList(ids, filtered: true);
    }

    /// <summary>
    /// Ollama 的 <c>/api/tags</c> 只列名稱，能力要逐一向 <c>/api/show</c> 查。
    /// 舊版 Ollama 沒有 <c>capabilities</c> 欄位；那種情況無從判斷，退回只排序不過濾。
    /// 模型很多時以固定 worker pool 限流，避免一次開出與模型數相同的連線。
    /// </summary>
    private static async Task<RimLLMEmbeddingModelList> FetchOllamaEmbeddingModelsAsync(
        string root, CancellationToken cancellationToken)
    {
        string nativeRoot = NativeModelListClient.TrimSuffix(root, "/v1");
        List<string> names = await FetchOllamaTagNamesAsync(nativeRoot, cancellationToken).ConfigureAwait(false);
        bool?[] verdicts = await ProbeOllamaModelsAsync(nativeRoot, names, cancellationToken).ConfigureAwait(false);

        var ids = new List<string>();
        bool allKnown = true;
        for (int i = 0; i < names.Count; i++)
        {
            if (verdicts[i] == null) allKnown = false;
            if (verdicts[i] != false) ids.Add(names[i]);
        }
        return allKnown
            ? new RimLLMEmbeddingModelList(ids, filtered: true)
            : new RimLLMEmbeddingModelList(OrderEmbeddingCandidatesFirst(ids), filtered: false);
    }

    private static async Task<List<string>> FetchOllamaTagNamesAsync(string nativeRoot, CancellationToken cancellationToken)
    {
        var names = new List<string>();
        using (var request = new HttpRequestMessage(HttpMethod.Get, nativeRoot + "/api/tags"))
        using (JsonDocument doc = await NativeModelListClient.SendForJsonAsync(request, cancellationToken).ConfigureAwait(false))
        {
            if (doc.RootElement.TryGetProperty("models", out JsonElement models) && models.ValueKind == JsonValueKind.Array)
            {
                int totalModels = models.GetArrayLength();
                var seen = new HashSet<string>(StringComparer.Ordinal);
                foreach (JsonElement model in models.EnumerateArray())
                {
                    string? name = NativeModelListClient.GetString(model, "name");
                    if (string.IsNullOrEmpty(name) || !seen.Add(name)) continue;
                    names.Add(name);
                    if (names.Count >= MaxOllamaModelsToProbe)
                    {
                        break;
                    }
                }
                if (totalModels > names.Count)
                {
                    Core.RimLLMLog.Warning(
                        string.Create(CultureInfo.InvariantCulture, $"[RimLLM] Ollama model library has {totalModels} entries; only the first {names.Count} were probed (MaxOllamaModelsToProbe={MaxOllamaModelsToProbe}). Models beyond this limit will not appear in the list."));
                }
            }
        }
        return names;
    }

    private static async Task<bool?[]> ProbeOllamaModelsAsync(string nativeRoot, List<string> names, CancellationToken cancellationToken)
    {
        var verdicts = new bool?[names.Count];
        int nextIndex = -1;
        var workers = new List<Task>(MaxOllamaProbeConcurrency);
        for (int w = 0; w < MaxOllamaProbeConcurrency; w++)
        {
            workers.Add(Task.Run(async () =>
            {
                while (true)
                {
                    int i = Interlocked.Increment(ref nextIndex);
                    if (i >= names.Count) return;
                    bool? verdict = await IsOllamaEmbeddingModelAsync(nativeRoot, names[i], cancellationToken).ConfigureAwait(false);
                    verdicts[i] = verdict;
                }
            }, cancellationToken));
        }
        await Task.WhenAll(workers).ConfigureAwait(false);
        return verdicts;
    }

    /// <summary>Ollama 模型清單最多探測的模型數，避免異常大的本地模型庫造成連線尖峰。超過時只取前 N 個並寫警告日誌。</summary>
    internal const int MaxOllamaModelsToProbe = 128;

    internal const int MaxOllamaProbeConcurrency = 8;

    /// <summary>
    /// 回傳 null 代表無從判斷：伺服器沒有回報能力資訊，或這一個模型的查詢失敗。
    /// 單一模型失敗（中途被刪、暫時 500）不該讓整份清單抓不到，因此在這裡吞掉。
    /// </summary>
    private static async Task<bool?> IsOllamaEmbeddingModelAsync(string nativeRoot, string name, CancellationToken cancellationToken)
    {
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Post, nativeRoot + "/api/show");
            request.Content = new StringContent(
                RimLLMJsonHelper.Serialize(new Dictionary<string, string>(StringComparer.Ordinal) { { "model", name } }),
                Encoding.UTF8, "application/json");
            using JsonDocument doc = await NativeModelListClient.SendForJsonAsync(request, cancellationToken).ConfigureAwait(false);
            if (!doc.RootElement.TryGetProperty("capabilities", out JsonElement caps) || caps.ValueKind != JsonValueKind.Array)
            {
                return null;
            }
            return NativeModelListClient.ArrayContains(doc.RootElement, "capabilities", "embedding");
        }
        catch (Exception ex) when (ex is HttpRequestException || ex is RimLLMException || ex is JsonException)
        {
            return null;
        }
    }

    /// <summary>
    /// OpenAI 相容分頁的目標可能是 LM Studio、Ollama 或任何相容伺服器。
    /// 先探 LM Studio 原生的 <c>/api/v0/models</c>（有 <c>type</c> 欄位），
    /// 再探 Ollama；兩者都不是才退回無能力資訊的 <c>/v1/models</c>。
    /// </summary>
    private static async Task<RimLLMEmbeddingModelList> FetchLocalEmbeddingModelsAsync(
        string root, string apiKey, CancellationToken cancellationToken)
    {
        RimLLMEmbeddingModelList? lmStudio = await TryFetchLmStudioEmbeddingModelsAsync(root, cancellationToken).ConfigureAwait(false);
        if (lmStudio != null) return lmStudio;

        try
        {
            return await FetchOllamaEmbeddingModelsAsync(root, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is HttpRequestException || ex is RimLLMException || ex is JsonException)
        {
            // 不是 Ollama，繼續退回通用路徑
        }

        List<string> ids = await FetchOpenAiCompatibleModelsAsync(apiKey, root, cancellationToken).ConfigureAwait(false);
        return new RimLLMEmbeddingModelList(OrderEmbeddingCandidatesFirst(ids), filtered: false);
    }

    /// <summary>LM Studio 的原生清單以 <c>type</c> 區分 llm / vlm / embeddings。不是 LM Studio 時回傳 null。</summary>
    private static async Task<RimLLMEmbeddingModelList?> TryFetchLmStudioEmbeddingModelsAsync(
        string root, CancellationToken cancellationToken)
    {
        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, NativeModelListClient.TrimSuffix(root, "/v1") + "/api/v0/models");
            using JsonDocument doc = await NativeModelListClient.SendForJsonAsync(request, cancellationToken).ConfigureAwait(false);
            if (!doc.RootElement.TryGetProperty("data", out JsonElement data) || data.ValueKind != JsonValueKind.Array)
            {
                return null;
            }
            var ids = new List<string>();
            bool anyTyped = false;
            foreach (JsonElement model in data.EnumerateArray())
            {
                string? type = NativeModelListClient.GetString(model, "type");
                if (type == null) continue;
                anyTyped = true;
                string? id = NativeModelListClient.GetString(model, "id");
                if (!string.IsNullOrEmpty(id) && string.Equals(type, "embeddings", StringComparison.OrdinalIgnoreCase))
                {
                    ids.Add(id);
                }
            }
            // 沒有任何 type 欄位：不是 LM Studio 的格式，交給後續路徑。
            return anyTyped ? new RimLLMEmbeddingModelList(ids, filtered: true) : null;
        }
        catch (Exception ex) when (ex is HttpRequestException || ex is RimLLMException || ex is JsonException)
        {
            return null;
        }
    }

    /// <summary>
    /// 沒有能力資訊的通用 <c>/v1/models</c>。<paramref name="root"/> 已正規化並套用過預設值。
    /// </summary>
    private static async Task<List<string>> FetchOpenAiCompatibleModelsAsync(string apiKey, string root, CancellationToken cancellationToken)
    {
        // 模型清單是玩家在設定頁手動觸發，失敗直接回報比在逾時內默默重試三次清楚。
        OpenAIClientOptions options = EmbeddingConnection.CreateClientOptions(root);
        options.NetworkTimeout = TimeSpan.FromSeconds(180);
        ApiKeyCredential credential = EmbeddingConnection.CreateCredential(apiKey);

        // SDK 豁免：僅作模型清單查詢，已經設定 RetryPolicy=0 與 OpenRouterAttributionPolicy。
#pragma warning disable RS0030
        OpenAIModelCollection models = await new OpenAIClient(credential, options)
#pragma warning restore RS0030
            .GetOpenAIModelClient()
            .GetModelsAsync(cancellationToken)
            .ConfigureAwait(false);

        var ids = models.Where(m => !string.IsNullOrEmpty(m?.Id)).Select(m => m.Id).ToList();
        return ids;
    }

    /// <summary>
    /// 常見的 embedding 模型命名片段。伺服器沒有能力資訊時只用來排序不過濾 ——
    /// 本地伺服器的模型名由使用者自訂，過濾會把合法選項藏起來。
    /// OpenAI 官方型錄命名固定，才用它直接過濾。
    /// </summary>
    private static readonly string[] EmbeddingNameHints =
    [
        "embed", "bge", "gte", "e5-", "nomic", "minilm", "mxbai", "jina", "qwen3-emb"
    ];

    internal static List<string> OrderEmbeddingCandidatesFirst(IEnumerable<string> modelIds)
    {
        var likely = new List<string>();
        var others = new List<string>();
        if (modelIds != null)
        {
            foreach (string id in modelIds)
            {
                if (string.IsNullOrEmpty(id)) continue;
                (LooksLikeEmbeddingModel(id) ? likely : others).Add(id);
            }
        }
        likely.AddRange(others);
        return likely;
    }

    internal static bool LooksLikeEmbeddingModel(string modelId)
    {
        if (string.IsNullOrEmpty(modelId)) return false;
        string lower = modelId.ToLowerInvariant();
        return Array.Exists(EmbeddingNameHints, hint => lower.Contains(hint, StringComparison.Ordinal));
    }

    private static string TrimPrefix(string value, string prefix)
    {
        return value.StartsWith(prefix, StringComparison.Ordinal) ? value.Substring(prefix.Length) : value;
    }
}
