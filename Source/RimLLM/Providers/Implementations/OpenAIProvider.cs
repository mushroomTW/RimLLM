using System;
using System.ClientModel;
using System.ClientModel.Primitives;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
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

/// <summary>
/// OpenAI API 供應商，支援 Chat Completion 與 SSE 串流。
/// </summary>
internal partial class OpenAIProvider : ILLMProvider
{
    protected readonly IRimLLMSettings Settings;
    private readonly string _providerId;
    private readonly string _defaultEndpoint;

    public virtual string ProviderId => _providerId;
    protected virtual string DefaultEndpoint => _defaultEndpoint;

    /// <summary>
    /// 此供應商是否必須提供 API Key 才能使用。預設為 true，本地相容介面可覆寫為 false。
    /// </summary>
    public virtual bool RequiresApiKey => true;

    /// <summary>
    /// 衍生 provider 是否支援 OpenAI 相容的 <c>response_format: json_schema</c> 欄位。
    /// 預設為 true（OpenAI 官方支援 strict JSON Schema）；不支援的服務端應覆寫為 false，讓框架改走提示式 JSON fallback。
    /// </summary>
    protected virtual bool SupportsNativeJsonSchemaPayload => true;

    // 延遲建立：SupportsNativeJsonSchemaPayload 為虛擬屬性，子類覆寫在建構子期間尚不可靠。
    private LLMProviderCapabilities? _capabilities;

    public virtual LLMProviderCapabilities Capabilities => _capabilities ?? (_capabilities = new LLMProviderCapabilities
    {
        SupportsNativeStructuredOutput = SupportsNativeJsonSchemaPayload,
        SupportsStreaming = true,
        SupportsUsageMetadata = true,
        // 官方 OpenAI SDK 的 IChatClient 會把 ChatOptions.Tools 轉成 tools 欄位送出，
        // OpenAI 相容端點（DeepSeek / Grok / Qwen 等子類）同樣支援。
        SupportsFunctionCalling = true
    });

    public OpenAIProvider(IRimLLMSettings settings)
        : this(settings, ProviderIds.OpenAI, "https://api.openai.com/v1/chat/completions")
    {
    }

    protected OpenAIProvider(IRimLLMSettings settings, string providerId, string defaultEndpoint)
    {
        Settings = settings;
        _providerId = providerId;
        _defaultEndpoint = defaultEndpoint;
    }

    public virtual IChatClient CreateChatClient(string model)
    {
        string apiKey = Settings.GetActiveApiKey(ProviderId);
        if (string.IsNullOrEmpty(apiKey) && !RequiresApiKey)
        {
            apiKey = PlaceholderApiKey;
        }
        string? endpoint = Settings.GetEndpoint(ProviderId, DefaultEndpoint);
        IChatClient rawClient = CreateOpenAiChatClient(apiKey, model, endpoint);
        IChatClient? responsesClient = PrefersResponsesApi(model)
            ? CreateOpenAiResponsesChatClient(apiKey, model, endpoint)
            : null;
        return new OpenAIChatClientAdapter(rawClient, this, model, responsesClient);
    }

    /// <summary>
    /// 預設全部供應商優先走 Responses API；端點或模型不支援時由轉接層自動退回 Chat Completions 並記住降級。
    /// </summary>
    internal virtual bool PrefersResponsesApi(string model) => true;

    /// <summary>官方預設端點確定提供 /responses 的供應商；404 視為暫時路由錯誤而不永久降級。</summary>
    internal virtual bool HasGuaranteedResponsesDefaultEndpoint => ProviderId == ProviderIds.OpenAI;

    /// <summary>Chat Completions 的推理內容是否送回同一個模型。只列供應商文件要求或明載支援者，其餘端點可能拒收未知欄位。</summary>
    internal virtual bool ReplaysChatReasoning => false;

    internal virtual bool RequiresThoughtSignatures(string model) => false;

    private bool UsesDefaultEndpoint => string.Equals(
        NormalizeEndpoint(Settings.GetEndpoint(ProviderId, DefaultEndpoint)) ?? NormalizeEndpoint(DefaultEndpoint),
        NormalizeEndpoint(DefaultEndpoint), StringComparison.OrdinalIgnoreCase);

    /// <summary>同一供應商可指向不同端點，是否有 /responses 與加密推理支援度以正規化端點為準。</summary>
    internal string ResponsesKey =>
        ProviderId + "@" + (NormalizeEndpoint(Settings.GetEndpoint(ProviderId, DefaultEndpoint)) ?? NormalizeEndpoint(DefaultEndpoint));

    /// <summary>
    /// SDK 的單次請求網路逾時。實際逾時由 ApiTimeout 與 NonStreamingTimeout 掌控，
    /// 這裡只是略高於非串流總時限上限的安全網；SDK 預設的 100 秒會先切斷較長的設定。
    /// </summary>
    private static readonly TimeSpan SdkNetworkTimeout = TimeSpan.FromSeconds(ApiTimeouts.MaxNonStreamingSeconds + 60f);

    public static IChatClient CreateOpenAiChatClient(string apiKey, string model, string? endpoint = null)
    {
        if (string.IsNullOrWhiteSpace(apiKey))
            throw new ArgumentException("OpenAI API key 不得為空。", nameof(apiKey));
        if (string.IsNullOrWhiteSpace(model))
            throw new ArgumentException("OpenAI model 不得為空。", nameof(model));

        var options = new OpenAIClientOptions();
        if (ParseEndpoint(endpoint) is { } uri) options.Endpoint = uri;
        ConfigurePipeline(options, options.Endpoint);

        // SDK 豁免：唯一允許的建立點，確保 RetryPolicy=0 與網路逾時設定一致。
#pragma warning disable RS0030
        var client = new ChatClient(model, new ApiKeyCredential(apiKey), options);
#pragma warning restore RS0030
        return client.AsIChatClient();
    }

    internal static IChatClient CreateOpenAiResponsesChatClient(string apiKey, string model, string? endpoint = null)
    {
        if (string.IsNullOrWhiteSpace(apiKey))
            throw new ArgumentException("OpenAI API key 不得為空。", nameof(apiKey));
        if (string.IsNullOrWhiteSpace(model))
            throw new ArgumentException("OpenAI model 不得為空。", nameof(model));

        var options = new ResponsesClientOptions();
        if (ParseEndpoint(endpoint) is { } uri) options.Endpoint = uri;
        ConfigurePipeline(options, options.Endpoint);

        // SDK 豁免：唯一允許的建立點，理由同 CreateOpenAiChatClient。
#pragma warning disable RS0030
        var client = new ResponsesClient(new ApiKeyCredential(apiKey), options);
#pragma warning restore RS0030
        return client.AsIChatClient(model);
    }

    private static Uri? ParseEndpoint(string? endpoint)
    {
        string? normalized = NormalizeEndpoint(endpoint);
        if (string.IsNullOrEmpty(normalized)) return null;
        if (!Uri.TryCreate(normalized, UriKind.Absolute, out Uri? uri))
        {
            throw new RimLLMException(LLMError.InvalidResponse, $"Invalid endpoint URL: '{RimLLMLog.SanitizeForLog(endpoint, 200)}'.");
        }
        return uri;
    }

    private static void ConfigurePipeline(ClientPipelineOptions options, Uri? endpoint)
    {
        // 重試由 RimLLMFailoverChatClient 統一負責。SDK 預設的 3 次內建重試會把每次嘗試
        // 放大成 4 個請求，還會在占著併發名額時等待 Retry-After，拖慢備援切換。
        options.RetryPolicy = new ClientRetryPolicy(0);
        options.NetworkTimeout = SdkNetworkTimeout;
        // 依主機而非供應商類別判斷：玩家把 OpenAI 相容供應商指向 openrouter.ai 時，
        // 對話也要和 embedding／決策一樣帶上應用歸屬標頭。
        if (OpenRouterAttributionPolicy.Targets(endpoint))
        {
            options.AddPolicy(OpenRouterAttributionPolicy.Instance, PipelinePosition.PerCall);
        }
        if (TransportOverride != null)
        {
            options.Transport = TransportOverride;
        }
    }

    /// <summary>單元測試用：以假的 HTTP 傳輸攔截對話請求；正式環境為 null，走 SDK 預設傳輸。</summary>
    internal static PipelineTransport? TransportOverride { get; set; }

    private static readonly char[] SlashChars = ['/'];
    private static readonly string[] EndpointSuffixes = ["/chat/completions", "/responses"];

    public static string? NormalizeEndpoint(string? endpoint)
    {
        if (string.IsNullOrWhiteSpace(endpoint)) return null;
        string normalized = endpoint.Trim().TrimEnd(SlashChars);
        string? suffix = Array.Find(EndpointSuffixes, s => normalized.EndsWith(s, StringComparison.OrdinalIgnoreCase));
        if (suffix != null)
        {
            normalized = normalized.Substring(0, normalized.Length - suffix.Length).TrimEnd(SlashChars);
        }
        return normalized.Length == 0 ? null : normalized;
    }

    /// <summary>
    /// 依模型類型調整 MEAI ChatOptions：推理模型清空 temperature 並對應 reasoning effort，
    /// 其餘維持 executor 已設定的基礎選項。
    /// </summary>
    protected virtual void BuildChatOptions(ChatOptions? requestOptions, string model, ChatOptions options)
    {
        bool strict = false;
        if (requestOptions?.AdditionalProperties != null &&
            requestOptions.AdditionalProperties.TryGetValue("strict", out object? strictVal) && strictVal is bool strictBool)
        {
            strict = strictBool;
            (options.AdditionalProperties ??= [])["strict"] = strictBool;
        }

        // response_format 一律以 Patch 寫入原始 JSON，並確保 MEAI 這一側維持 null。
        // OpenAI SDK 的 ChatCompletionOptions.ResponseFormat 是 JsonPatch 支撐的屬性：
        // 只要框架動過同一個模型的 Patch（max_tokens／reasoning／model），
        // 還原該屬性時會拿到基底 ChatResponseFormat，送出請求時序列化就會拋
        // "The WriteCore method should be invoked on an overriding type derived from ChatResponseFormat."
        options.ResponseFormat = null;
        string? responseFormatJson = BuildResponseFormatJson(requestOptions, strict);

        ApplyReasoningAndSampling(requestOptions, model, options, responseFormatJson);

        // prompt_cache_key 是 OpenAI 的欄位，其他 Chat Completions 相容端點不一定接受。
        if (ProviderId == ProviderIds.OpenAI && UsesDefaultEndpoint && RimLLMChatOptions.GetPromptCacheKey(requestOptions) is { } cacheKey)
        {
            options.RawRepresentationFactory = OpenAIPatchExtensions.ChainPatch(
                options.RawRepresentationFactory,
                chat => chat.Patch.Set(OpenAIPatchPaths.PromptCacheKey, cacheKey));
        }
    }

    /// <summary>不存回應（store=false）：推理以加密內容續傳，對話由呼叫端完整帶上。</summary>
    private void BuildResponsesOptions(ChatOptions? requestOptions, string model, ChatOptions options, bool includeEncryptedReasoning)
    {
        string? effortLiteral = ResolveOutgoingEffortLiteral(requestOptions, model);
        (options.AdditionalProperties ??= [])[SentEffortLiteralKey] = effortLiteral;
        options.Reasoning = null;
        options.ConversationId = null;

        if (IsOpenAiReasoningModel(model) || RimLLMReasoningSupport.IsTemperatureUnsupported(ProviderId, model))
        {
            options.Temperature = null;
        }

        bool include = includeEncryptedReasoning && !IsKnownNonReasoningModel(model) &&
                       !RimLLMReasoningSupport.IsEncryptedReasoningUnsupported(ResponsesKey, model);
        bool officialOpenAi = ProviderId == ProviderIds.OpenAI && UsesDefaultEndpoint;
        string? cacheKey = officialOpenAi ? RimLLMChatOptions.GetPromptCacheKey(requestOptions) : null;
        // 非推理模型收到 reasoning 物件會回 400，所以跟強度一樣避開已知不支援推理的模型。
        RimLLMReasoningContext? context = officialOpenAi && !IsKnownNonReasoningModel(model) &&
                                          !RimLLMReasoningSupport.IsReasoningUnsupported(ProviderId, model)
            ? RimLLMChatOptions.GetReasoningContext(requestOptions)
            : null;
        ReasoningOutput? reasoningOutput = requestOptions?.Reasoning?.Output;
        options.RawRepresentationFactory = _ => CreateResponseOptions(include, effortLiteral, reasoningOutput, context, cacheKey);
    }

    private static CreateResponseOptions CreateResponseOptions(bool include, string? effortLiteral, ReasoningOutput? reasoningOutput, RimLLMReasoningContext? context, string? cacheKey)
    {
        var responses = new CreateResponseOptions { StoredOutputEnabled = false };
        if (include) responses.IncludedProperties.Add(IncludedResponseProperty.ReasoningEncryptedContent);
        ResponseReasoningSummaryVerbosity? summary = reasoningOutput switch
        {
            ReasoningOutput.Summary => ResponseReasoningSummaryVerbosity.Concise,
            ReasoningOutput.Full => ResponseReasoningSummaryVerbosity.Detailed,
            _ => (ResponseReasoningSummaryVerbosity?)null
        };
        if (effortLiteral != null || summary != null || context != null)
        {
            responses.ReasoningOptions = new ResponseReasoningOptions
            {
                ReasoningEffortLevel = effortLiteral == null ? (ResponseReasoningEffortLevel?)null : new ResponseReasoningEffortLevel(effortLiteral),
                ReasoningSummaryVerbosity = summary,
                Context = context switch
                {
                    RimLLMReasoningContext.Auto => ResponseReasoningContext.Auto,
                    RimLLMReasoningContext.CurrentTurn => ResponseReasoningContext.CurrentTurn,
                    RimLLMReasoningContext.AllTurns => ResponseReasoningContext.AllTurns,
                    _ => (ResponseReasoningContext?)null
                }
            };
        }
        if (cacheKey != null) responses.Patch.Set(OpenAIPatchPaths.PromptCacheKey, cacheKey);
        return responses;
    }

    private static string? BuildResponseFormatJson(ChatOptions? requestOptions, bool strict)
    {
        if (requestOptions?.ResponseFormat is not ChatResponseFormatJson jsonFormat)
        {
            return null;
        }

        if (!jsonFormat.Schema.HasValue)
        {
            // 呼叫端要求 JSON 模式但沒有 schema 時仍要送 json_object，否則選項會被靜默丟棄。
            return "{\"type\":\"json_object\"}";
        }

        string schemaJson = jsonFormat.Schema.Value.GetRawText();
        string schemaName = string.IsNullOrWhiteSpace(jsonFormat.SchemaName) ? "custom_type" : jsonFormat.SchemaName;
        string schemaDescription = string.IsNullOrWhiteSpace(jsonFormat.SchemaDescription)
            ? "RimLLM structured response"
            : jsonFormat.SchemaDescription;
        return "{\"type\":\"json_schema\",\"json_schema\":{\"name\":" + JsonSerializer.Serialize(schemaName) +
               ",\"description\":" + JsonSerializer.Serialize(schemaDescription) +
               ",\"strict\":" + (strict ? "true" : "false") + "," +
               "\"schema\":" + schemaJson + "}}";
    }

    /// <summary>
    /// 此供應商表達思考強度的線上格式。預設為 OpenAI 的頂層 <c>reasoning_effort</c>，
    /// 格式不同的供應商覆寫這個屬性即可，不需要各自重寫請求組裝。
    /// </summary>
    protected virtual ReasoningWireFormat ReasoningFormat => ReasoningWireFormat.OpenAIEffort;

    /// <summary>
    /// 此供應商是否允許明確關閉思考。xAI 的推理模型無法關閉，送出關閉指令只會換來 400。
    /// </summary>
    protected virtual bool SupportsDisablingReasoning => true;

    /// <summary>
    /// 已知**不具備**思考能力的模型，對這些模型送思考參數只會白白換來一次 400。
    /// 刻意用否定表列：漏列的模型只會被樂觀送出參數，服務端不接受時框架記下並重打一次即可自癒，清單只是省一次來回。
    /// </summary>
    protected virtual bool IsKnownNonReasoningModel(string modelName)
    {
        string name = NormalizeModelName(modelName);
        return name.StartsWith("gpt-3.5", StringComparison.Ordinal) || name.StartsWith("gpt-4", StringComparison.Ordinal) || name.StartsWith("chatgpt-4", StringComparison.Ordinal);
    }

    private static string NormalizeModelName(string modelName)
    {
        if (string.IsNullOrEmpty(modelName)) return string.Empty;
        int commaIndex = modelName.IndexOf(',', StringComparison.Ordinal);
        string primary = (commaIndex >= 0 ? modelName.Substring(0, commaIndex) : modelName).Trim();
        string name = primary.Contains('/', StringComparison.Ordinal) ? primary.Substring(primary.LastIndexOf('/') + 1) : primary;
        return name.ToLowerInvariant();
    }

    /// <summary>
    /// 把框架的思考強度換成此供應商認得的字面值。
    /// 各家的詞彙不完全一致（例如 Kimi 只吃 low/high/max），詞彙不同的供應商覆寫這裡。
    /// </summary>
    protected virtual string? MapEffortLiteral(ReasoningEffort effort)
    {
        if (effort == ReasoningEffort.Low) return "low";
        if (effort == ReasoningEffort.Medium) return "medium";
        if (effort == ReasoningEffort.High) return "high";
        if (effort == ReasoningEffort.ExtraHigh) return "xhigh";
        return null;
    }

    /// <summary>掛在送出去的 ChatOptions 上，記錄這次請求實際送出的思考強度字面值（null 代表沒送）。</summary>
    private const string SentEffortLiteralKey = "rimllm_sent_effort_literal";

    /// <summary>掛在送出去的 ChatOptions 上，記錄這次請求是否實際改寫並送出 max_tokens。</summary>
    private const string SentMaxTokensRewriteKey = "rimllm_sent_max_tokens_rewrite";

    // 思考參數一律由 Patch 掌控，不交給 MEAI 的 ChatOptions.Reasoning：後者只會序列化成 OpenAI 的 reasoning_effort，表達不了其他家的方言。
    private void ApplyReasoningAndSampling(ChatOptions? requestOptions, string model, ChatOptions options, string? responseFormatJson)
    {
        string? effortLiteral = ResolveOutgoingEffortLiteral(requestOptions, model);
        bool thinkingEnabled = effortLiteral != null && effortLiteral != "none";
        // 把這次實際送出的字面值記在請求上。事後判讀 400 要看的是「送了什麼」，不能重算：
        // 並行請求可能已經改寫學習記憶，重算會得到另一個答案而記錯項目。
        (options.AdditionalProperties ??= [])[SentEffortLiteralKey] = effortLiteral;

        options.Reasoning = null;

        if (IsOpenAiReasoningModel(model) || RimLLMReasoningSupport.IsTemperatureUnsupported(ProviderId, model))
        {
            options.Temperature = null;
        }

        // 非 reasoning 模型走 max_tokens（OpenAI SDK 預設一律序列化為 max_completion_tokens），以 Patch 移除後改寫。
        int maxTokens = requestOptions?.MaxOutputTokens ?? 0;
        // 名單漏掉的新模型系列會以 400 拒絕 max_tokens，框架記下來後改回 SDK 預設欄位（見 MarkUnsupportedParameters）。
        bool rewriteMaxTokens = maxTokens > 0 && !IsOpenAiReasoningModel(model) &&
                                !RimLLMReasoningSupport.IsMaxTokensUnsupported(ProviderId, model);
        options.AdditionalProperties[SentMaxTokensRewriteKey] = rewriteMaxTokens;

        ReasoningWireFormat format = ReasoningFormat;
        Func<IChatClient, object?>? baseFactory = options.RawRepresentationFactory;
        options.RawRepresentationFactory = client =>
        {
            var chatCompletionOptions = OpenAIPatchExtensions.GetOrCreateOptions(baseFactory, client);

            if (responseFormatJson != null)
            {
                chatCompletionOptions.Patch.Set(
                    OpenAIPatchPaths.ResponseFormat,
                    Encoding.UTF8.GetBytes(responseFormatJson));
            }

            if (rewriteMaxTokens)
            {
                chatCompletionOptions.Patch.Remove(OpenAIPatchPaths.MaxCompletionTokens);
                chatCompletionOptions.Patch.Set(OpenAIPatchPaths.MaxTokens, maxTokens);
            }

            // 只有 OpenAIEffort 方言會自己寫回 reasoning_effort，其餘方言一律先清掉，
            // 避免 SDK 或上一層留下的欄位與方言欄位同時出現而互相矛盾。
            if (format != ReasoningWireFormat.OpenAIEffort || effortLiteral == null)
            {
                chatCompletionOptions.Patch.Remove(OpenAIPatchPaths.ReasoningEffort);
            }

            if (effortLiteral == null) return chatCompletionOptions;

            ApplyReasoningPatch(chatCompletionOptions, format, effortLiteral, thinkingEnabled);

            return chatCompletionOptions;
        };
    }

    private static void ApplyReasoningPatch(
        ChatCompletionOptions chatCompletionOptions,
        ReasoningWireFormat format,
        string effortLiteral,
        bool thinkingEnabled)
    {
        switch (format)
        {
            case ReasoningWireFormat.OpenAIEffort:
                chatCompletionOptions.Patch.Set(
                    OpenAIPatchPaths.ReasoningEffort,
                    JsonSerializer.SerializeToUtf8Bytes(effortLiteral));
                break;

            case ReasoningWireFormat.OpenRouterReasoning:
                chatCompletionOptions.Patch.Set(
                    OpenAIPatchPaths.Reasoning,
                    JsonSerializer.SerializeToUtf8Bytes(new Dictionary<string, string>(StringComparer.Ordinal) { { "effort", effortLiteral } }));
                break;

            case ReasoningWireFormat.ThinkingSwitch:
                chatCompletionOptions.Patch.Set(
                    OpenAIPatchPaths.Thinking,
                    JsonSerializer.SerializeToUtf8Bytes(
                        new Dictionary<string, string>(StringComparer.Ordinal) { { "type", thinkingEnabled ? "enabled" : "disabled" } }));
                if (thinkingEnabled)
                {
                    chatCompletionOptions.Patch.Set(
                        OpenAIPatchPaths.ReasoningEffort,
                        JsonSerializer.SerializeToUtf8Bytes(effortLiteral));
                }
                break;

            case ReasoningWireFormat.EnableThinkingFlag:
                chatCompletionOptions.Patch.Set(
                    OpenAIPatchPaths.EnableThinking, thinkingEnabled);
                if (thinkingEnabled)
                {
                    chatCompletionOptions.Patch.Set(
                        OpenAIPatchPaths.ThinkingBudget, ResolveThinkingBudget(effortLiteral));
                }
                break;
        }
    }

    private static bool ResolveDisableReasoning(ChatOptions? requestOptions)
    {
        if (requestOptions?.Reasoning?.Effort == ReasoningEffort.None) return true;

        return requestOptions is RimLLMChatOptions rimOptions
            ? rimOptions.DisableReasoning
            : RimLLMChatOptions.ReadAdditional(requestOptions, RimLLMChatOptions.DisableReasoningKey, fallback: false);
    }

    /// <summary>算出這次請求實際送出的強度字面值；null 代表不干預。組裝請求與事後判讀 400 共用本函式，兩邊對「送了什麼」才不會分歧。</summary>
    private string? ResolveOutgoingEffortLiteral(ChatOptions? requestOptions, string model)
    {
        // 「不吃思考參數」只在服務端拒絕整個參數時才記（單一等級被拒另記於 IsEffortUnsupported），
        // 這時連 none 也不送：對方多半同樣拒收，而回應不一定帶 reasoning 字樣讓框架學到後重打。
        if (ReasoningFormat == ReasoningWireFormat.None || IsKnownNonReasoningModel(model) ||
            RimLLMReasoningSupport.IsReasoningUnsupported(ProviderId, model))
        {
            return null;
        }

        if (ResolveDisableReasoning(requestOptions))
        {
            // 關不掉的模型（靜態宣告、服務端拒絕過或玩家停用）：沿用 Grok 的作法靜默忽略關閉指令，
            // 不送任何思考參數，也不改送強度。
            bool canDisable = SupportsDisablingReasoning &&
                              !RimLLMReasoningSupport.IsDisableUnsupported(ProviderId, model) &&
                              !Settings.IsReasoningEffortDisabled(ProviderId, model, ReasoningEffort.None);
            return canDisable ? "none" : null;
        }

        ReasoningEffort? effort = requestOptions?.Reasoning?.Effort;
        return effort.HasValue ? ResolveAllowedEffortLiteral(effort.Value, model) : null;
    }

    private static readonly ReasoningEffort[] EffortLadder =
        [ReasoningEffort.Low, ReasoningEffort.Medium, ReasoningEffort.High, ReasoningEffort.ExtraHigh];

    /// <summary>每個要求強度的候選順序：由近到遠，距離相同取較低者（成本較低）。</summary>
    private static readonly int[][] EffortSearchOrder =
    [
        .. Enumerable.Range(0, EffortLadder.Length).Select(index => Enumerable.Range(0, EffortLadder.Length)
            .OrderBy(i => Math.Abs(i - index)).ThenBy(i => i).ToArray())
    ];

    /// <summary>玩家停用或服務端拒絕的強度改送最接近的可用強度；全都不可用時不送。</summary>
    private string? ResolveAllowedEffortLiteral(ReasoningEffort requested, string model)
    {
        int index = Array.IndexOf(EffortLadder, requested);
        if (index < 0) return null;
        foreach (int i in EffortSearchOrder[index])
        {
            ReasoningEffort candidate = EffortLadder[i];
            if (Settings.IsReasoningEffortDisabled(ProviderId, model, candidate)) continue;
            string? literal = MapEffortLiteral(candidate);
            if (literal != null && !RimLLMReasoningSupport.IsEffortUnsupported(ProviderId, model, literal)) return literal;
        }
        return null;
    }

    private static int ResolveThinkingBudget(string effortLiteral) => effortLiteral switch
    {
        "low" => 1024,
        "medium" => 2048,
        "xhigh" => 8192,
        _ => 4096
    };

    private static ReadOnlySpan<byte> StreamingReasoningPath => "$.choices[0].delta.reasoning"u8;
    private static ReadOnlySpan<byte> ResponseReasoningPath => "$.choices[0].message.reasoning"u8;

    /// <summary>
    /// 把 <c>reasoning</c> 欄位補成 <see cref="TextReasoningContent"/>（串流 update）。
    /// </summary>
    /// <remarks>
    /// SDK 補救：Microsoft.Extensions.AI.OpenAI 10.11.0（11.0.0 亦同）只解析 DeepSeek 式的 <c>reasoning_content</c>，
    /// OpenRouter、Groq、Ollama、vLLM 回傳的 <c>reasoning</c> 欄位會被丟棄（僅留在 SDK 物件的 Patch 裡）。
    /// 重現：OpenRouter 串流送出 <c>delta.reasoning</c>，update.Contents 只有空的 TextContent。
    /// 已有推理內容時不再補，避免同時回傳兩個欄位的服務重複顯示。SDK 升級後需重新驗證是否仍需要。
    /// </remarks>
    internal static void PromoteReasoningField(ChatResponseUpdate update)
    {
        if (update?.RawRepresentation is not StreamingChatCompletionUpdate raw) return;
        if (update.Contents.Any(c => c is TextReasoningContent)) return;
        if (!raw.Patch.TryGetValue(StreamingReasoningPath, out string? reasoning) || string.IsNullOrEmpty(reasoning)) return;
        update.Contents.Insert(0, new TextReasoningContent(reasoning));
    }

    internal static void PromoteReasoningField(ChatResponse response)
    {
        if (response?.RawRepresentation is not ChatCompletion raw || response.Messages.Count == 0) return;
        if (response.Messages.Any(m => m.Contents.Any(c => c is TextReasoningContent))) return;
        if (!raw.Patch.TryGetValue(ResponseReasoningPath, out string? reasoning) || string.IsNullOrEmpty(reasoning)) return;
        response.Messages[response.Messages.Count - 1].Contents.Insert(0, new TextReasoningContent(reasoning));
    }

    /// <summary>
    /// 把 Responses 推理項目的 <c>content[].text</c>（reasoning_text）補進空的 <see cref="TextReasoningContent"/>（非串流）。
    /// </summary>
    /// <remarks>
    /// SDK 補救：OpenAI 2.15.0 的 ReasoningResponseItem 只解析 <c>summary</c>，<c>content</c> 留在 Patch；
    /// Microsoft.Extensions.AI.OpenAI 11.0.1 非串流只取 GetSummaryText()（串流有處理 reasoning_text.delta）。
    /// 重現：llama.cpp 非串流 /v1/responses 回傳 summary 為空、思考放在 content，Text 為空字串。SDK 升級後需重新驗證。
    /// 帶加密內容的項目不補：ReasoningReplay 會把 Text 當成 summary 連同加密內容送回，補上的完整思考會變成偽造的摘要。
    /// </remarks>
    internal static void PromoteReasoningText(ChatResponse response)
    {
        foreach (TextReasoningContent reasoning in response.Messages.SelectMany(m => m.Contents).OfType<TextReasoningContent>())
        {
            if (!string.IsNullOrEmpty(reasoning.Text) || reasoning.RawRepresentation is not ReasoningResponseItem item ||
                !string.IsNullOrEmpty(item.EncryptedContent) ||
                !item.Patch.TryGetJson("$.content"u8, out ReadOnlyMemory<byte> json) || json.IsEmpty)
            {
                continue;
            }
            using JsonDocument document = JsonDocument.Parse(json);
            if (document.RootElement.ValueKind != JsonValueKind.Array) continue;
            reasoning.Text = string.Concat(document.RootElement.EnumerateArray()
                .Select(part => part.ValueKind == JsonValueKind.Object &&
                                part.TryGetProperty("text", out JsonElement text) &&
                                text.ValueKind == JsonValueKind.String ? text.GetString() : null));
        }
    }

    private static void AddCacheWriteTokens(UsageDetails? usage, ResponseResult? response)
    {
        if (usage != null && response?.Usage?.InputTokenDetails is { } details &&
            details.Patch.TryGetValue("$.cache_write_tokens"u8, out int tokens) && tokens > 0)
        {
            (usage.AdditionalCounts ??= [])[UsageCountKeys.CacheWriteTokens] = tokens;
        }
    }


    /// <summary>服務端明確拒絕思考參數、temperature 或 max_tokens 時記下並回傳 true（值得去掉參數重打）；與這些參數無關、未送出該參數或先前已記錄過回傳 false。</summary>
    private bool MarkUnsupportedParameters(string model, RimLLMException exception, ChatOptions sentOptions)
    {
        // 並行請求可能已先記下同一件事，Mark 系列因此回傳 false；記下後這次送出的值不會再送，仍值得重打。
        bool retry = false;

        if (exception.IsReasoningRejection)
        {
            // 送出的是「關閉」指令時，學到的只是「這個模型關不掉」，不是「不吃思考參數」——
            // 兩者混記的話，連線測試（一律要求關閉）的一次 400 就會讓該模型整個 session
            // 都收不到玩家設定的強度；未送出任何思考參數時不學習。
            string? sentEffort = RimLLMChatOptions.ReadAdditional<string?>(sentOptions, SentEffortLiteralKey, fallback: null);
            if (sentEffort == "none")
            {
                if (RimLLMReasoningSupport.MarkDisableUnsupported(ProviderId, model))
                {
                    RimLLMLog.Warning($"[RimLLM] Model {model} on {ProviderId} rejected disabling reasoning; disable requests will be ignored for it from now on.");
                }
                retry = true;
            }
            else if (sentEffort != null)
            {
                MarkRejectedEffort(model, sentEffort, exception.RawDetectionText ?? exception.Message);
                retry = true;
            }
        }

        if (exception.IsTemperatureRejection && sentOptions.Temperature.HasValue)
        {
            if (RimLLMReasoningSupport.MarkTemperatureUnsupported(ProviderId, model))
            {
                RimLLMLog.Warning($"[RimLLM] Model {model} on {ProviderId} rejected temperature; it will no longer be sent to it.");
            }
            retry = true;
        }

        if (exception.IsMaxTokensRejection &&
            RimLLMChatOptions.ReadAdditional(sentOptions, SentMaxTokensRewriteKey, fallback: false))
        {
            if (RimLLMReasoningSupport.MarkMaxTokensUnsupported(ProviderId, model))
            {
                RimLLMLog.Warning($"[RimLLM] Model {model} on {ProviderId} rejected max_tokens; max_completion_tokens will be used from now on.");
            }
            retry = true;
        }

        return retry;
    }

    private static readonly string[] KnownEffortLiterals = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

    /// <summary>
    /// 只拒絕某個等級時（錯誤訊息列出支援等級，或以引號點名送出的等級）只記該等級，下次改送最接近的等級；
    /// 看不出是哪個等級時才當成整個模型不吃思考參數。要求引號是因為模型名稱（gpt-oss-20b-high）或
    /// 回顯的請求參數也會含等級字樣，誤判會讓一次請求連吃數個 400。
    /// </summary>
    private void MarkRejectedEffort(string model, string sentEffort, string detectionText)
    {
        // 偵測文字含原始 JSON，裡面的雙引號是跳脫過的。
        detectionText = detectionText.Replace("\\\"", "\"", StringComparison.Ordinal);
        HashSet<string>? supported = ParseSupportedEffortLiterals(detectionText, sentEffort);
        bool levelSpecific = supported != null || ContainsQuoted(detectionText, sentEffort);
        if (!levelSpecific)
        {
            if (RimLLMReasoningSupport.MarkReasoningUnsupported(ProviderId, model))
            {
                RimLLMLog.Warning($"[RimLLM] Model {model} on {ProviderId} rejected reasoning parameters; they will no longer be sent to it.");
            }
            return;
        }

        bool learned = RimLLMReasoningSupport.MarkEffortUnsupported(ProviderId, model, sentEffort);
        if (supported != null)
        {
            foreach (string literal in KnownEffortLiterals.Where(l => l != "none" && !supported.Contains(l)))
            {
                learned |= RimLLMReasoningSupport.MarkEffortUnsupported(ProviderId, model, literal);
            }
        }
        if (learned)
        {
            RimLLMLog.Warning($"[RimLLM] Model {model} on {ProviderId} rejected reasoning effort '{sentEffort}'; the nearest supported effort will be sent instead.");
        }
    }

    /// <summary>
    /// 從錯誤訊息由後往前逐一檢查 "support" 之後的片段，取第一個含等級的清單（結尾的 <c>unsupported_value</c> 代碼不含等級，會略過），例如 llama.cpp 的 <c>supported levels: low, high, xhigh</c>、
    /// OpenAI 的 <c>Supported values are: 'low', 'medium', and 'high'.</c>；沒有清單時回傳 null。
    /// 被拒的等級本身不算清單：<c>does not support 'medium' with this model</c> 的尾段只剩 medium，
    /// 若當成清單會把其他等級全記成不支援。
    /// </summary>
    internal static HashSet<string>? ParseSupportedEffortLiterals(string? text, string sentEffort)
    {
        if (string.IsNullOrEmpty(text)) return null;
        int end = text.Length;
        while (end > 0)
        {
            int index = text.LastIndexOf("support", end - 1, StringComparison.OrdinalIgnoreCase);
            if (index < 0) return null;
            int start = index + "support".Length;
            string segment = start < end ? text.Substring(start, end - start) : string.Empty;
            var found = new HashSet<string>(
                KnownEffortLiterals.Where(l => l != sentEffort && ContainsWord(segment, l)), StringComparer.Ordinal);
            if (found.Count > 0) return found;
            end = index;
        }
        return null;
    }

    private static bool ContainsQuoted(string text, string word) =>
        text.Contains("'" + word + "'", StringComparison.OrdinalIgnoreCase) ||
        text.Contains("\"" + word + "\"", StringComparison.OrdinalIgnoreCase) ||
        text.Contains("`" + word + "`", StringComparison.OrdinalIgnoreCase);

    /// <summary>連字號、底線、斜線視為字的一部分，模型名稱裡的 -high 才不會被當成等級。</summary>
    private static bool ContainsWord(string text, string word)
    {
        int start = 0;
        while ((start = text.IndexOf(word, start, StringComparison.OrdinalIgnoreCase)) >= 0)
        {
            int end = start + word.Length;
            bool leftOk = start == 0 || !IsWordChar(text[start - 1]);
            bool rightOk = end == text.Length || !IsWordChar(text[end]);
            if (leftOk && rightOk) return true;
            start = end;
        }
        return false;

        static bool IsWordChar(char c) => char.IsLetterOrDigit(c) || c is '-' or '_' or '/';
    }

    /// <summary>
    /// 判斷是否為 OpenAI 家的推理模型，用來決定要不要清掉 temperature（這些模型思考開啟時以 400 拒絕取樣參數）與是否改寫 max_tokens。
    /// 名稱前綴無法涵蓋各家與未來的模型；漏列時第一次請求收到 400，框架記下後自動重打，代價只是一次重試。
    /// </summary>
    protected static bool IsOpenAiReasoningModel(string modelName)
    {
        string name = NormalizeModelName(modelName);
        return name.StartsWith("o1", StringComparison.Ordinal) || name.StartsWith("o3", StringComparison.Ordinal) || name.StartsWith("o4", StringComparison.Ordinal) ||
               name.StartsWith("gpt-5", StringComparison.Ordinal);
    }

    /// <summary>
    /// 以玩家在備援鏈為此供應商選的第一個模型測試連線。沒有預設測試模型：還沒選模型就回報失敗。
    /// </summary>
    public virtual Task<TestResult> TestConnectionAsync()
    {
        return TestConnectionAsync(GetChosenModel(Settings, ProviderId));
    }

    /// <summary>以指定模型送一則極短訊息測試連線；設定精靈在模型加入備援鏈之前用這個驗證玩家選的模型。</summary>
    public virtual async Task<TestResult> TestConnectionAsync(string model)
    {
        if (string.IsNullOrWhiteSpace(model))
        {
            return new TestResult { Success = false, Provider = ProviderId, ErrorMessage = "No model selected; add one for this provider in the Model settings tab first.", ErrorCode = LLMError.Unknown };
        }

        string apiKey = Settings.GetActiveApiKey(ProviderId);
        if (string.IsNullOrEmpty(apiKey) && RequiresApiKey)
        {
            return new TestResult { Success = false, Provider = ProviderId, ErrorMessage = "API Key not configured", ErrorCode = LLMError.InvalidKey };
        }

        var result = new TestResult { Provider = ProviderId };
        var stopwatch = Stopwatch.StartNew();
        float timeoutSeconds = ApiTimeouts.Resolve(Settings.ApiTimeout);
        using var timeoutCts = new System.Threading.CancellationTokenSource(TimeSpan.FromSeconds(timeoutSeconds));

        try
        {
            string testModel = model.Trim();
            await PingAsync(testModel, timeoutCts.Token).ConfigureAwait(false);
            stopwatch.Stop();

            result.Success = true;
            result.Model = testModel;
            result.LatencyMs = stopwatch.ElapsedMilliseconds;
        }
        catch (RimLLMException ex)
        {
            MarkFailed(result, stopwatch, ex.Message, ex.Error);
        }
        catch (HttpRequestException ex)
        {
            MarkFailed(result, stopwatch, $"Network error: {RimLLMLog.SanitizeForLog(ex.Message, 200)}", LLMError.NetworkError);
        }
        catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested)
        {
            MarkFailed(result, stopwatch, string.Create(CultureInfo.InvariantCulture, $"Connection test timed out after {timeoutSeconds} seconds."), LLMError.Timeout);
        }
        catch (Exception ex)
        {
            MarkFailed(result, stopwatch, RimLLMLog.SanitizeForLog(ex.Message, 300), LLMError.Unknown);
        }

        return result;
    }

    private async Task PingAsync(string testModel, System.Threading.CancellationToken cancellationToken)
    {
        var messages = new List<ChatMessage> { new(ChatRole.User, "ping") };
        // 輸出上限不能壓到極低：思考型模型會先把額度花在內部推理上，
        // 額度用盡時回傳的 content 是空的，連線其實正常卻會被判成「回傳空白內容」。
        // 因此給足額度並明確要求關閉思考，讓測試只反映「連線與金鑰是否可用」。
        var options = new ChatOptions { MaxOutputTokens = 256 };
        options.AdditionalProperties = new AdditionalPropertiesDictionary
        {
            [RimLLMChatOptions.DisableReasoningKey] = true
        };

        using IChatClient client = CreateChatClient(testModel);
        await client.GetResponseAsync(messages, options, cancellationToken).ConfigureAwait(false);
    }

    private static void MarkFailed(TestResult result, Stopwatch stopwatch, string? message, LLMError error)
    {
        stopwatch.Stop();
        result.Success = false;
        result.ErrorMessage = message;
        result.ErrorCode = error;
        result.LatencyMs = stopwatch.ElapsedMilliseconds;
    }

    internal static string GetChosenModel(IRimLLMSettings settings, string providerId)
    {
        string prefix = providerId + ":";
        foreach (string entry in settings?.FallbackChain ?? [])
        {
            if (entry != null && entry.Length > prefix.Length && entry.StartsWith(prefix, StringComparison.Ordinal))
            {
                return entry.Substring(prefix.Length);
            }
        }
        return "";
    }


    private const string PlaceholderApiKey = "not-required";
}
