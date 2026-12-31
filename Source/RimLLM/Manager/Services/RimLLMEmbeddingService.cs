using System;
using System.ClientModel;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.AI;
using OpenAI.Embeddings;
using RimLLM.Providers;

namespace RimLLM.Manager;

/// <summary>
/// Embedding 向量運算服務。線上供應商一律透過 OpenAI SDK 呼叫
/// （Google 走官方 OpenAI 相容端點，Ollama 與自架服務走 OpenAI 相容的 EmbeddingClient）。
/// </summary>
internal class RimLLMEmbeddingService
{
    /// <summary>
    /// 代表「尚未設定 Embedding 供應商」的代號，選用時向量運算一律擲回例外。
    /// </summary>
    public const string DisabledProviderId = "Disabled";

    /// <summary>
    /// 同一張表的不擲例外版本，供設定頁顯示預設端點提示；不支援的供應商回傳空字串。
    /// </summary>
    public static string GetDefaultEndpointOrEmpty(string? provider)
    {
        return EmbeddingConnection.GetDefaultEndpointOrEmpty(provider);
    }

    /// <summary>
    /// 把 SDK 與 HTTP 層之外的未預期例外收斂為 Unknown。
    /// ClientResultException（帶狀態碼）由呼叫端先行以 FromClientResultException 精細映射，
    /// 落到這裡的代表真的無從分類。
    /// </summary>
    private static RimLLMException WrapUnknownEmbeddingError(string operation, Exception ex)
    {
        return new RimLLMException(
            LLMError.Unknown,
            $"{operation}: {Core.RimLLMLog.SanitizeForLog(ex.Message, 300)}",
            innerException: ex);
    }

    private readonly IRimLLMSettings _settings;

    public RimLLMEmbeddingService(IRimLLMSettings settings)
    {
        _settings = settings ?? throw new ArgumentNullException(nameof(settings));
    }

    /// <summary>
    /// 計算單筆文字的 embedding 向量，並帶回供應商回報的輸入 token 數。
    /// </summary>
    /// <exception cref="RimLLMException">
    /// 當 EmbeddingProvider 尚未設定、供應商不支援或 API 回傳錯誤時拋出。
    /// </exception>
    public async Task<RimLLMEmbeddingResult> ComputeEmbeddingAsync(string text, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrEmpty(text))
        {
            throw new ArgumentException("Text to embed cannot be empty.", nameof(text));
        }

        IReadOnlyList<RimLLMEmbeddingResult> results =
            await ComputeEmbeddingsAsync([text], cancellationToken).ConfigureAwait(false);
        return results[0];
    }

    /// <summary>
    /// 單一批次送往 OpenAI 相容端點的最大筆數。OpenAI 官方上限為 2048，
    /// Gemini 的 OpenAI 相容端點與本地伺服器保守得多，100 是各家都吃得下的數字。
    /// </summary>
    internal const int MaxEmbeddingBatchSize = 100;

    /// <summary>
    /// 批次計算多筆文字的 embedding 向量。同一批文字合成一次 API 呼叫（超過
    /// <see cref="MaxEmbeddingBatchSize"/> 時分批）。
    /// 供應商回報的用量是整批的總和，這裡平均分攤到每一筆，加總後仍等於供應商回報的值。
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="texts"/> 為 null。</exception>
    /// <exception cref="ArgumentException">任一筆文字為空。</exception>
    /// <exception cref="RimLLMException">
    /// 當 EmbeddingProvider 尚未設定、供應商不支援或 API 回傳錯誤時拋出。
    /// </exception>
    public Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeEmbeddingsAsync(IEnumerable<string> texts, CancellationToken cancellationToken = default)
    {
        return ComputeEmbeddingsCoreAsync(texts, generationOptions: null, onBatchCompleted: null, cancellationToken);
    }

    internal Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeEmbeddingsAsync(
        IEnumerable<string> texts,
        Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions,
        CancellationToken cancellationToken = default)
    {
        return ComputeEmbeddingsCoreAsync(texts, generationOptions, onBatchCompleted: null, cancellationToken);
    }

    internal Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeEmbeddingsAsync(
        IEnumerable<string> texts,
        Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions,
        Action<IReadOnlyList<RimLLMEmbeddingResult>>? onBatchCompleted,
        CancellationToken cancellationToken = default)
    {
        return ComputeEmbeddingsCoreAsync(texts, generationOptions, onBatchCompleted, cancellationToken);
    }

    #pragma warning disable VSTHRD202 // 保留 async：參數驗證與設定錯誤的例外要放進 Task，不在呼叫當下同步拋出。
    private async Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeEmbeddingsCoreAsync(
        IEnumerable<string> texts,
        Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions,
        Action<IReadOnlyList<RimLLMEmbeddingResult>>? onBatchCompleted,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(texts);
        cancellationToken.ThrowIfCancellationRequested();

        var inputs = new List<string>(texts);
        var results = new List<RimLLMEmbeddingResult>(inputs.Count);
        if (inputs.Count == 0) return results;

        if (inputs.Exists(string.IsNullOrEmpty))
            throw new ArgumentException("Text to embed cannot be empty.", nameof(texts));

        string provider = _settings.EmbeddingProvider;
        if (string.IsNullOrEmpty(provider) || provider == DisabledProviderId)
        {
            throw new RimLLMException(
                LLMError.Unknown,
                "No embedding provider is configured; select one in the RimLLM settings first.");
        }

        (string model, string apiKey) = ResolveModelAndApiKey(provider, generationOptions);
        string endpoint = _settings.EmbeddingEndpoint;
        string defaultEndpoint = EmbeddingConnection.ResolveDefaultEndpoint(provider);

        // 逾時以單一批次（一次 API 呼叫）為單位，在 ComputeBatchAsync 建立。
        float timeoutSeconds = ApiTimeouts.Resolve(_settings.ApiTimeout);
        var primaryContext = new EmbeddingBatchContext(model, provider, apiKey, endpoint, defaultEndpoint, timeoutSeconds, generationOptions?.Clone());

        // 備援鏈：主供應商失敗時整次請求改交給下一家重算。整次重來而不是逐批換家，
        // 因為不同模型的向量落在不同語意空間，同一次呼叫的結果不能混著兩個模型。
        List<string> candidates = ServiceProviderFailover.BuildCandidates(
            provider, _settings.EmbeddingFallbackChain, DisabledProviderId);
        var contexts = new List<EmbeddingBatchContext> { primaryContext };
        AddBackupContexts(contexts, candidates, timeoutSeconds, generationOptions);

        return await ServiceProviderFailover.RunAsync(
            contexts,
            (context, isLast) =>
            {
                if (string.IsNullOrEmpty(context.ApiKey) && RequiresApiKey(context.Provider))
                {
                    context = context.WithApiKey(_settings.GetActiveApiKey(GetMainProviderIdForEmbedding(context.Provider)));
                }
                return ComputeAllBatchesAsync(inputs, context, onBatchCompleted, !isLast, cancellationToken);
            },
            (context, ex) =>
            {
                if (Core.RimLLMLog.Enabled)
                {
                    Core.RimLLMLog.Warning(
                        $"[RimLLM] Embedding provider '{context.Provider}' failed ({Core.RimLLMLog.SanitizeForLog(ex.Message, 200)}); trying the next fallback provider.");
                }
            }).ConfigureAwait(false);
    }
    #pragma warning restore VSTHRD202

    private (string Model, string ApiKey) ResolveModelAndApiKey(string provider, Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions)
    {
        string model = !string.IsNullOrWhiteSpace(generationOptions?.ModelId)
            ? generationOptions.ModelId
            : _settings.EmbeddingModel;
        if (string.IsNullOrWhiteSpace(model))
        {
            throw new RimLLMException(
                LLMError.Unknown,
                "No embedding model is selected; pick one in the RimLLM Embedding settings first.");
        }
        string apiKey = string.IsNullOrEmpty(_settings.EmbeddingApiKey)
            ? _settings.GetActiveApiKey(GetMainProviderIdForEmbedding(provider))
            : _settings.EmbeddingApiKey;
        if (RequiresApiKey(provider) && string.IsNullOrEmpty(apiKey))
        {
            throw new RimLLMException(
                LLMError.InvalidKey,
                $"Embedding provider '{provider}' requires an API key.");
        }
        return (model, apiKey);
    }

    /// <summary>本機供應商（LocalAPI_*）是玩家自架的服務，可以不填金鑰；雲端供應商少了金鑰就送不出去。</summary>
    private static bool RequiresApiKey(string provider)
    {
        return !provider.StartsWith("LocalAPI_", StringComparison.Ordinal);
    }

    /// <summary>
    /// 備援供應商的連線參數：模型、端點與金鑰都取自該供應商自己保存的設定。
    /// 呼叫端指定的模型名稱（<see cref="Microsoft.Extensions.AI.EmbeddingGenerationOptions.ModelId"/>）
    /// 是針對主供應商的，備援供應商不認得，所以不沿用。
    /// </summary>
    private EmbeddingBatchContext CreateBackupContext(
        string provider, float timeoutSeconds, Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions, out bool hasKey)
    {
        // 先以不推進輪替索引的 GetApiKey 檢查是否可用，真正切換到該備援時才呼叫 GetActiveApiKey。
        string explicitKey = _settings.GetEmbeddingApiKey(provider);
        string fallbackKey = string.IsNullOrEmpty(explicitKey)
            ? _settings.GetApiKey(GetMainProviderIdForEmbedding(provider))
            : explicitKey;
        hasKey = !string.IsNullOrEmpty(fallbackKey);

        Microsoft.Extensions.AI.EmbeddingGenerationOptions? options = generationOptions?.Clone();
        if (options != null)
        {
            options.ModelId = null;
        }
        return new EmbeddingBatchContext(
            _settings.GetEmbeddingModel(provider),
            provider,
            explicitKey,
            _settings.GetEmbeddingEndpoint(provider),
            EmbeddingConnection.ResolveDefaultEndpoint(provider),
            timeoutSeconds,
            options);
    }

    private void AddBackupContexts(
        List<EmbeddingBatchContext> contexts,
        List<string> candidates,
        float timeoutSeconds,
        Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions)
    {
        // 先濾掉用不了的備援（模型不明、需要金鑰卻沒有、已不被支援），主供應商永遠在最前面：
        // 打過去只會得到「尚未設定」的錯誤，還會蓋掉主供應商真正的失敗原因。
        for (int i = 1; i < candidates.Count; i++)
        {
            try
            {
                EmbeddingBatchContext backup = CreateBackupContext(candidates[i], timeoutSeconds, generationOptions, out bool hasKey);
                if (!string.IsNullOrWhiteSpace(backup.Model) &&
                    (hasKey || !RequiresApiKey(backup.Provider)))
                {
                    contexts.Add(backup);
                }
            }
            catch (RimLLMException)
            {
                // 備援名單裡的供應商已不被支援（例如存檔來自較新的版本）：略過這一家。
            }
        }
    }

    /// <param name="deferUsage">
    /// 後面還有備援可換時為 true：先把各批結果留著，整次成功才回報用量。
    /// 失敗就整次作廢重算，已完成的批次若先回報，預算會被重複計入，用量也會記到沒產出結果的供應商。
    /// </param>
    private static async Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeAllBatchesAsync(
        List<string> inputs,
        EmbeddingBatchContext context,
        Action<IReadOnlyList<RimLLMEmbeddingResult>>? onBatchCompleted,
        bool deferUsage,
        CancellationToken cancellationToken)
    {
        var results = new List<RimLLMEmbeddingResult>(inputs.Count);
        var deferred = deferUsage ? new List<IReadOnlyList<RimLLMEmbeddingResult>>() : null;
        for (int offset = 0; offset < inputs.Count; offset += MaxEmbeddingBatchSize)
        {
            List<string> batch = inputs.GetRange(offset, Math.Min(MaxEmbeddingBatchSize, inputs.Count - offset));
            var batchResults = await ComputeBatchAsync(batch, context, cancellationToken).ConfigureAwait(false);
            results.AddRange(batchResults);
            if (deferred != null) deferred.Add(batchResults);
            else onBatchCompleted?.Invoke(batchResults);
        }
        if (deferred != null)
        {
            foreach (var batchResults in deferred) onBatchCompleted?.Invoke(batchResults);
        }
        return results;
    }

    private readonly struct EmbeddingBatchContext
    {
        public string Model { get; }
        public string Provider { get; }
        public string ApiKey { get; }
        public string? Endpoint { get; }
        public string DefaultEndpoint { get; }
        public float TimeoutSeconds { get; }
        public Microsoft.Extensions.AI.EmbeddingGenerationOptions? GenerationOptions { get; }

        public EmbeddingBatchContext(
            string model,
            string provider,
            string apiKey,
            string? endpoint,
            string defaultEndpoint,
            float timeoutSeconds,
            Microsoft.Extensions.AI.EmbeddingGenerationOptions? generationOptions)
        {
            Model = model;
            Provider = provider;
            ApiKey = apiKey;
            Endpoint = endpoint;
            DefaultEndpoint = defaultEndpoint;
            TimeoutSeconds = timeoutSeconds;
            GenerationOptions = generationOptions;
        }

        public EmbeddingBatchContext WithApiKey(string apiKey)
        {
            return new EmbeddingBatchContext(Model, Provider, apiKey, Endpoint, DefaultEndpoint, TimeoutSeconds, GenerationOptions);
        }
    }

    private static async Task<IReadOnlyList<RimLLMEmbeddingResult>> ComputeBatchAsync(
        List<string> batch, EmbeddingBatchContext ctx, CancellationToken cancellationToken)
    {
        using var timeoutCts = new CancellationTokenSource(TimeSpan.FromSeconds(ctx.TimeoutSeconds));
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(timeoutCts.Token, cancellationToken);
        try
        {
            return await ComputeOpenAiCompatibleEmbeddingsAsync(
                ctx, batch, linkedCts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            // 呼叫端沒有取消，代表是 ApiTimeout 觸發的逾時。
            throw new RimLLMException(LLMError.Timeout, string.Create(CultureInfo.InvariantCulture, $"Embedding request timed out after {ctx.TimeoutSeconds} seconds."), ex);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (ClientResultException ex)
        {
            throw LLMErrorMapper.FromClientResultException(ex, "Embedding API: ");
        }
        catch (RimLLMException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw WrapUnknownEmbeddingError("Embedding API", ex);
        }
    }

    /// <summary>
    /// 取得目前 Embedding 供應商可用的模型清單。
    /// </summary>
    public Task<RimLLMEmbeddingModelList> FetchAvailableModelsAsync(CancellationToken cancellationToken = default)
    {
        string provider = _settings.EmbeddingProvider;
        string apiKey = _settings.EmbeddingApiKey;
        string endpoint = _settings.EmbeddingEndpoint;
        return FetchAvailableModelsAsync(provider, endpoint, apiKey, cancellationToken);
    }

    /// <summary>
    /// 取得指定 Embedding 供應商可用的模型清單，並盡可能只留下真正的 embedding 模型。
    ///
    /// OpenAI 相容的 <c>/v1/models</c> 不回傳能力資訊，因此改走各供應商的原生清單：
    /// Google 看 <c>supportedGenerationMethods</c>、Ollama 看 <c>/api/show</c> 的 <c>capabilities</c>、
    /// LM Studio 看 <c>/api/v0/models</c> 的 <c>type</c>；OpenAI 官方型錄的 embedding 模型一律以
    /// <c>text-embedding-</c> 命名，依名稱過濾即可。只有兩者皆不可得的通用相容伺服器
    /// 才退回「只排序不過濾」，並以 <see cref="RimLLMEmbeddingModelList.Filtered"/> 告知呼叫端。
    /// </summary>
    public async Task<RimLLMEmbeddingModelList> FetchAvailableModelsAsync(
        string provider, string endpoint, string apiKey, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrEmpty(provider) || provider == DisabledProviderId)
        {
            throw new RimLLMException(LLMError.Unknown, "No embedding provider is configured; cannot fetch the model list.");
        }
        cancellationToken.ThrowIfCancellationRequested();

        string effectiveApiKey = string.IsNullOrEmpty(apiKey)
            ? _settings.GetActiveApiKey(GetMainProviderIdForEmbedding(provider))
            : apiKey;
        string root = EmbeddingConnection.NormalizeEmbeddingEndpoint(endpoint) ?? EmbeddingConnection.ResolveDefaultEndpoint(provider);

        float timeoutSeconds = ApiTimeouts.Resolve(_settings.ApiTimeout);
        using var timeoutCts = new CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(timeoutCts.Token, cancellationToken);
        try
        {
            return await EmbeddingModelCatalog.FetchModelsForProviderAsync(provider, root, effectiveApiKey, linkedCts.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            throw new RimLLMException(LLMError.Timeout, string.Create(CultureInfo.InvariantCulture, $"Embedding model list request timed out after {timeoutSeconds} seconds."), ex);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (ClientResultException ex)
        {
            throw LLMErrorMapper.FromClientResultException(ex, "Embedding model list: ");
        }
        catch (HttpRequestException ex)
        {
            throw new RimLLMException(
                LLMError.ProviderOffline,
                $"Embedding model list: {Core.RimLLMLog.SanitizeForLog(ex.Message, 300)}",
                innerException: ex);
        }
        catch (RimLLMException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw WrapUnknownEmbeddingError("Embedding model list", ex);
        }
    }

    /// <summary>
    /// 測試指定供應商的連線與向量生成能力。
    /// </summary>
    public async Task<RimLLMEmbeddingResult> TestEmbeddingAsync(
        string provider, string model, string endpoint, string apiKey, string text = "RimWorld LLM Embedding Test", CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrEmpty(provider) || provider == DisabledProviderId)
        {
            throw new RimLLMException(LLMError.Unknown, "Select an embedding provider first.");
        }

        if (string.IsNullOrEmpty(model))
        {
            throw new RimLLMException(LLMError.Unknown, "Specify an embedding model name first.");
        }
        cancellationToken.ThrowIfCancellationRequested();

        string effectiveApiKey = string.IsNullOrEmpty(apiKey)
            ? _settings.GetActiveApiKey(GetMainProviderIdForEmbedding(provider))
            : apiKey;

        float timeoutSeconds = ApiTimeouts.Resolve(_settings.ApiTimeout);
        using var timeoutCts = new CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(timeoutCts.Token, cancellationToken);
        try
        {
            List<RimLLMEmbeddingResult> results = await ComputeOpenAiCompatibleEmbeddingsAsync(
                new EmbeddingBatchContext(model, provider, effectiveApiKey, endpoint, EmbeddingConnection.ResolveDefaultEndpoint(provider), timeoutSeconds, generationOptions: null),
                [text], linkedCts.Token).ConfigureAwait(false);
            return results[0];
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            throw new RimLLMException(LLMError.Timeout, string.Create(CultureInfo.InvariantCulture, $"Embedding connection test timed out after {timeoutSeconds} seconds."), ex);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (ClientResultException ex)
        {
            throw LLMErrorMapper.FromClientResultException(ex, "Embedding test failed: ");
        }
        catch (RimLLMException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw WrapUnknownEmbeddingError("Embedding test", ex);
        }
    }

    /// <summary>
    /// 設定中快取此 Embedding 供應商模型清單所用的鍵。
    /// 與對話供應商共用同一份持久化字典，因此加上前綴避免與 providerId 相撞。
    /// </summary>
    public static string GetModelListKey(string embeddingProvider)
    {
        return "Embedding:" + (embeddingProvider ?? string.Empty);
    }

    /// <summary>
    /// 一批文字一次 API 呼叫。usage 掛在整個集合上（不分筆），因此平均分攤到每一筆：
    /// 各筆的 <see cref="RimLLMEmbeddingResult.InputTokenCount"/> 加總即為供應商回報的總量。
    /// </summary>
    private static async Task<List<RimLLMEmbeddingResult>> ComputeOpenAiCompatibleEmbeddingsAsync(
        EmbeddingBatchContext ctx,
        List<string> texts,
        CancellationToken cancellationToken)
    {
        string root = EmbeddingConnection.NormalizeEmbeddingEndpoint(ctx.Endpoint) ?? ctx.DefaultEndpoint;
        var client = new EmbeddingClient(
            ctx.Model, EmbeddingConnection.CreateCredential(ctx.ApiKey), EmbeddingConnection.CreateClientOptions(root));

        using IEmbeddingGenerator<string, Embedding<float>> generator = client.AsIEmbeddingGenerator();
        GeneratedEmbeddings<Embedding<float>> embeddings = await generator
            .GenerateAsync(texts, ctx.GenerationOptions?.Clone(), cancellationToken)
            .ConfigureAwait(false);

        if (embeddings == null || embeddings.Count != texts.Count)
        {
            throw new RimLLMException(
                LLMError.InvalidResponse,
                string.Create(CultureInfo.InvariantCulture, $"The OpenAI-compatible embedding response contained {embeddings?.Count ?? 0} vector(s) for {texts.Count} input(s)."));
        }

        var vectors = new List<float[]>(embeddings.Count);
        foreach (Embedding<float> embedding in embeddings)
        {
            vectors.Add(embedding.Vector.ToArray());
        }

        return DistributeUsage(vectors, embeddings.Usage?.InputTokenCount, ctx.Model, ctx.Provider);
    }

    /// <summary>
    /// 把整批的輸入 token 數平均分攤到每一筆（餘數給前幾筆），沒回報用量時每筆都是 null。
    /// 每一筆都帶上實際使用的模型與供應商（由請求開始時捕捉，見 <see cref="ComputeEmbeddingsAsync(IEnumerable{string}, CancellationToken)"/>）。
    /// </summary>
    private static List<RimLLMEmbeddingResult> DistributeUsage(IEnumerable<float[]> vectors, long? totalInputTokens, string modelId, string providerId)
    {
        var vectorList = vectors.ToList();
        var results = new List<RimLLMEmbeddingResult>(vectorList.Count);
        long share = totalInputTokens.HasValue ? totalInputTokens.Value / vectorList.Count : 0;
        long remainder = totalInputTokens.HasValue ? totalInputTokens.Value % vectorList.Count : 0;
        for (int i = 0; i < vectorList.Count; i++)
        {
            long? perItem = null;
            if (totalInputTokens.HasValue)
            {
                long extra = i < remainder ? 1 : 0;
                perItem = share + extra;
            }
            results.Add(new RimLLMEmbeddingResult(vectorList[i], perItem, modelId, providerId));
        }
        return results;
    }

    /// <summary>
    /// 將 Embedding 服務識別碼轉換為對話主要供應商的識別碼（用於沿用金鑰與用量統計）。
    /// </summary>
    public static string GetMainProviderIdForEmbedding(string? embeddingProvider)
    {
        return embeddingProvider switch
        {
            "Google" => ProviderIds.Gemini,
            "OpenAI" => ProviderIds.OpenAI,
            EmbeddingConnection.OpenRouterProvider => ProviderIds.OpenRouter,
            "LocalAPI_OpenAI" => ProviderIds.OpenAICompatible,
            "LocalAPI_Ollama" => ProviderIds.OpenAICompatible,
            _ => ProviderIds.OpenAI,
        };
    }
}
