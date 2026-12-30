using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.AI;
using RimLLM.Core;

namespace RimLLM.Manager;

/// <summary>
/// 對話請求的入口，依序：套預設思考強度 → 防濫用 → 預留預算 → 標記來源 Mod → 標記快取鍵與串流，再交給備援路由。
/// 排在佇列之前：被擋下的請求不該佔用併發名額。
/// </summary>
/// <remarks>
/// 來源歸屬放在 AsyncLocal：只能在 async 方法內設定，才會隨該次呼叫往下游流動、返回時自動還原；
/// 在一般方法內設定會殘留在呼叫端的執行上下文。
/// </remarks>
internal sealed class RimLLMEntryChatClient : DelegatingChatClient
{
    private const int MaxCacheKeyLength = 64;

    private readonly IRimLLMSettings _settings;
    private readonly RimLLMThrottleStore _throttleStore;
    private readonly RimLLMUsageTracker _usageTracker;
    private readonly string _modId;
    private readonly RimLLMAppAttribution? _attribution;
    private readonly string _cacheKey;

    public RimLLMEntryChatClient(
        IChatClient innerClient,
        IRimLLMSettings settings,
        RimLLMThrottleStore throttleStore,
        string modId,
        RimLLMUsageTracker usageTracker,
        RimLLMAppAttribution? attribution = null)
        : base(innerClient)
    {
        _settings = settings ?? throw new ArgumentNullException(nameof(settings));
        _throttleStore = throttleStore ?? throw new ArgumentNullException(nameof(throttleStore));
        _modId = modId ?? throw new ArgumentNullException(nameof(modId));
        _usageTracker = usageTracker ?? throw new ArgumentNullException(nameof(usageTracker));
        _attribution = attribution;
        string key = "rimllm-" + modId;
        _cacheKey = key.Length > MaxCacheKeyLength ? key[..MaxCacheKeyLength] : key;
    }

    public override async Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        List<ChatMessage> bufferedMessages = [.. messages];
        ChatOptions prepared = Prepare(options);
        Guard(bufferedMessages);
        using RimLLMUsageTracker.BudgetReservation reservation = ReserveBudget(bufferedMessages, prepared);
        RimLLMAppAttribution.Current = _attribution;
        return await base.GetResponseAsync(bufferedMessages, prepared, cancellationToken).ConfigureAwait(false);
    }

    public override IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        List<ChatMessage> bufferedMessages = [.. messages];
        ChatOptions prepared = Prepare(options);
        prepared.AdditionalProperties![RimLLMFailoverChatClient.StreamingKey] = true;

        // 本方法不可標成 async，否則防濫用會延到第一次列舉才檢查。預算 reservation 延到第一次列舉，
        // 避免呼叫端建立串流後從未列舉，永久占住每日額度；若重複列舉則重跑防濫用檢查。
        Guard(bufferedMessages);
        int[] guardConsumed = [0];
        return StreamWithBudgetReservationAsync(bufferedMessages, prepared, guardConsumed, cancellationToken);
    }

    /// <summary>一律複製，不可就地修改呼叫端傳進來的物件；玩家的預設思考強度只補在呼叫端沒指定時。</summary>
    private ChatOptions Prepare(ChatOptions? options)
    {
        ChatOptions prepared = options?.Clone() ?? new ChatOptions();
        if (_settings.DefaultReasoningEffort != null
            && !RimLLMChatOptions.GetDisableReasoning(options)
            && options?.Reasoning?.Effort == null)
        {
            (prepared.Reasoning ??= new ReasoningOptions()).Effort = _settings.DefaultReasoningEffort;
        }
        (prepared.AdditionalProperties ??= [])[RimLLMChatOptions.PromptCacheKeyKey] = _cacheKey;
        return prepared;
    }

    private void Guard(IEnumerable<ChatMessage> messages)
    {
        _usageTracker.RecordCaller(_modId);

        if (_settings.EnableAntiAbuse)
        {
            _throttleStore.CheckAntiAbuse(_modId, countTowardWindow: !IsToolLoopContinuation(messages));
        }
    }

    private RimLLMUsageTracker.BudgetReservation ReserveBudget(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        return _usageTracker.ReserveBudgetOrThrow(EstimateBudgetTokens(messages, options));
    }

    private static long EstimateBudgetTokens(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        long estimate = (long)TokenEstimator.EstimatePromptRaw(messages, options);

        string? cachedContext = RimLLMChatOptions.GetCachedContext(options);
        if (!string.IsNullOrEmpty(cachedContext))
        {
            estimate = SaturatingMath.Add(estimate, TokenEstimator.EstimateTokens(cachedContext));
        }

        // BuildOptions supplies 1024 when the caller leaves MaxOutputTokens unset.
        estimate = SaturatingMath.Add(estimate, Math.Max(0, options?.MaxOutputTokens ?? 1024));
        return Math.Max(1, estimate);
    }

    private async IAsyncEnumerable<ChatResponseUpdate> StreamWithBudgetReservationAsync(
        List<ChatMessage> messages,
        ChatOptions options,
        int[] guardConsumed,
        CancellationToken cancellationToken,
        [EnumeratorCancellation] CancellationToken enumerationCancellationToken = default)
    {
        if (Interlocked.Exchange(ref guardConsumed[0], 1) != 0)
        {
            Guard(messages);
        }

        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, enumerationCancellationToken);
        using RimLLMUsageTracker.BudgetReservation reservation = ReserveBudget(messages, options);
        // HTTP 請求在第一次列舉時送出，此時值已就位。
        RimLLMAppAttribution.Current = _attribution;
        await foreach (ChatResponseUpdate update in base.GetStreamingResponseAsync(messages, options, linkedCts.Token)
            .WithCancellation(linkedCts.Token)
            .ConfigureAwait(false))
        {
            yield return update;
        }
    }

    /// <summary>
    /// 最後一則訊息是工具結果，代表這是工具迴圈的續輪而非新請求。
    /// 以訊息形狀判定而非依賴框架自己的包裝器，呼叫端直接使用 MEAI 的
    /// FunctionInvokingChatClient 時同樣適用。
    /// </summary>
    internal static bool IsToolLoopContinuation(IEnumerable<ChatMessage> messages)
    {
        if (messages == null) return false;

        ChatMessage? last = null;
        foreach (ChatMessage message in messages)
        {
            last = message;
        }

        if (last == null || last.Role != ChatRole.Tool) return false;

        return last.Contents != null && last.Contents.Any(content => content is FunctionResultContent);
    }
}
