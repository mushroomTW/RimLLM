using System;
using System.ClientModel;
using System.ClientModel.Primitives;
using System.Collections.Generic;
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
    protected sealed class OpenAIChatClientAdapter : DelegatingChatClient
    {
        private readonly OpenAIProvider _provider;
        private readonly string _model;
        private readonly IChatClient? _responsesClient;

        public OpenAIChatClientAdapter(IChatClient innerClient, OpenAIProvider provider, string model)
            : this(innerClient, provider, model, responsesClient: null)
        {
        }

        internal OpenAIChatClientAdapter(IChatClient innerClient, OpenAIProvider provider, string model, IChatClient? responsesClient)
            : base(innerClient)
        {
            _provider = provider;
            _model = model;
            _responsesClient = responsesClient;
        }

        public override async Task<ChatResponse> GetResponseAsync(
            IEnumerable<ChatMessage> messages,
            ChatOptions? options = null,
            System.Threading.CancellationToken cancellationToken = default)
        {
            List<ChatMessage> buffered = [.. messages];
            var state = new AttemptState();
            while (true)
            {
                WireAttempt attempt = Prepare(buffered, options, state);
                try
                {
                    ChatResponse response = await attempt.Client.GetResponseAsync(attempt.Messages, attempt.Options, cancellationToken).ConfigureAwait(false);
                    if (attempt.UsesResponses)
                    {
                        ThrowIfFailed(response.RawRepresentation, response.Messages.SelectMany(m => m.Contents));
                        PromoteReasoningText(response);
                        AddCacheWriteTokens(response.Usage, response.RawRepresentation as ResponseResult);
                        ReasoningReplay.CaptureResponses(response.Messages.SelectMany(m => m.Contents), attempt.Origin);
                    }
                    else
                    {
                        PromoteReasoningField(response);
                        ReasoningReplay.CaptureChat(response, attempt.Origin, _provider.ReplaysChatReasoning);
                    }
                    ConfirmFallback(state);
                    // 用量一律由 RimLLMChatClientExecutor 集中記帳，adapter 不另外記。
                    return response;
                }
                catch (ClientResultException ex)
                {
                    RimLLMException mapped = LLMErrorMapper.FromClientResultException(ex);
                    if (!TryRecover(attempt, state, mapped)) throw mapped;
                }
            }
        }

        public override IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
            IEnumerable<ChatMessage> messages,
            ChatOptions? options = null,
            System.Threading.CancellationToken cancellationToken = default)
        {
            return new OpenAiStreamEnumerable(this, [.. messages], options, cancellationToken);
        }

        internal sealed class AttemptState
        {
            public bool ForceChat;
            public bool RememberFallback;
            public bool DropEncryptedReasoning;
        }

        internal sealed record WireAttempt(
            IChatClient Client, List<ChatMessage> Messages, ChatOptions Options, bool UsesResponses, string Origin);

        internal WireAttempt Prepare(List<ChatMessage> messages, ChatOptions? options, AttemptState state)
        {
            var target = options?.Clone() ?? new ChatOptions();
            if (_responsesClient != null && !state.ForceChat && !NeedsChatCompletions(options) && !RimLLMReasoningSupport.IsResponsesUnsupported(_provider.ResponsesKey, _model))
            {
                string responsesOrigin = ReasoningReplay.Origin(_provider.ProviderId, _model, responses: true);
                _provider.BuildResponsesOptions(options, _model, target, !state.DropEncryptedReasoning);
                return new WireAttempt(
                    _responsesClient,
                    ReasoningReplay.PrepareResponses(messages, responsesOrigin, !state.DropEncryptedReasoning),
                    target, UsesResponses: true, responsesOrigin);
            }

            string origin = ReasoningReplay.Origin(_provider.ProviderId, _model, responses: false);
            _provider.BuildChatOptions(options, _model, target);
            return new WireAttempt(
                InnerClient,
                ReasoningReplay.PrepareChat(messages, origin, _provider.RequiresThoughtSignatures(_model)),
                target, UsesResponses: false, origin);
        }

        /// <summary>Responses API 沒有這些欄位，MEAI 10.11.0 會無聲丟棄；呼叫端給的 factory 產生的也是 Chat 選項。</summary>
        private static bool NeedsChatCompletions(ChatOptions? options) =>
            options != null && (options.StopSequences is { Count: > 0 } || options.Seed != null ||
                options.FrequencyPenalty != null || options.PresencePenalty != null || options.RawRepresentationFactory != null);

        internal bool TryRecover(WireAttempt attempt, AttemptState state, RimLLMException mapped)
        {
            string detectionText = mapped.RawDetectionText ?? mapped.Message;
            if (attempt.UsesResponses && !state.DropEncryptedReasoning && mapped.HttpStatusCode is 400 or 404 or 422 &&
                LLMErrorMapper.ContainsIgnoreCase(detectionText, "encrypted"))
            {
                state.DropEncryptedReasoning = true;
                if (LLMErrorMapper.ContainsIgnoreCase(detectionText, "support"))
                {
                    RimLLMReasoningSupport.MarkEncryptedReasoningUnsupported(_provider.ResponsesKey, _model);
                }
                return true;
            }
            if (attempt.UsesResponses && IsResponsesRejection(mapped))
            {
                state.ForceChat = true;
                state.RememberFallback = ShouldRememberFallback(mapped);
                return true;
            }
            if (_provider.MarkUnsupportedParameters(_model, mapped, attempt.Options)) return true;
            if (!attempt.UsesResponses || (_provider.UsesDefaultEndpoint && _provider.HasGuaranteedResponsesDefaultEndpoint) || mapped.Error == LLMError.ContextWindowExceeded ||
                mapped.HttpStatusCode is not (400 or 415 or 422))
            {
                return false;
            }
            // 非官方保證支援 /responses 的端點可能未實作或只實作一半，錯誤碼不一定是 404。
            state.ForceChat = true;
            state.RememberFallback = true;
            return true;
        }

        /// <summary>端點沒有 /responses（404、405、501），或服務端指名這個模型要走 chat/completions。</summary>
        private static bool IsResponsesRejection(RimLLMException mapped) =>
            mapped.HttpStatusCode is 404 or 405 or 501 ||
            (mapped.HttpStatusCode == 400 && LLMErrorMapper.ContainsIgnoreCase(mapped.RawDetectionText ?? mapped.Message, "chat/completions"));

        /// <summary>官方確定提供 /responses 的端點，404 多半是模型或路由暫時找不到（OpenRouter 的 No endpoints found），只退回這一次；其餘供應商端點則記住降級。</summary>
        private bool ShouldRememberFallback(RimLLMException mapped) =>
            mapped.HttpStatusCode != 404 || !(_provider.UsesDefaultEndpoint && _provider.HasGuaranteedResponsesDefaultEndpoint) ||
            LLMErrorMapper.ContainsIgnoreCase(mapped.RawDetectionText ?? mapped.Message, "chat/completions");

        /// <summary>Chat Completions 成功才記住：模型名稱打錯同樣回 404，那不代表端點不支援 Responses。</summary>
        internal void ConfirmFallback(AttemptState state)
        {
            if (state.ForceChat && state.RememberFallback && RimLLMReasoningSupport.MarkResponsesUnsupported(_provider.ResponsesKey, _model))
            {
                RimLLMLog.Warning($"[RimLLM] Model {_model} on {_provider.ProviderId} does not support the Responses API; Chat Completions will be used for it.");
            }
        }

        /// <summary>
        /// Responses API 的生成失敗以 HTTP 200 回報，MEAI 10.11.0 轉成 <see cref="ErrorContent"/> 而不擲例外；
        /// 不轉回例外的話會被當成成功而不備援。拒答（Refusal）是模型的回答，不在此列。
        /// </summary>
        internal static void ThrowIfFailed(object? raw, IEnumerable<AIContent> contents)
        {
            ResponseError? failure = raw switch
            {
                StreamingResponseFailedUpdate failed => failed.Response?.Error,
                ResponseResult { Status: ResponseStatus.Failed } result => result.Error,
                _ => null
            };
            ErrorContent? error = contents.OfType<ErrorContent>()
                .FirstOrDefault(e => !string.Equals(e.ErrorCode, "Refusal", StringComparison.Ordinal));
            if (failure == null && error == null && raw is not StreamingResponseFailedUpdate) return;

            string code = failure?.Code.ToString() ?? error?.ErrorCode ?? string.Empty;
            string message = failure?.Message ?? error?.Message ?? "The response failed.";
            string detail = RimLLMLog.SanitizeForLog(code + " " + message, 300) ?? string.Empty;
            LLMError kind = LLMError.ProviderOffline;
            if (LLMErrorMapper.ContainsIgnoreCase(code, "rate_limit")) kind = LLMError.RateLimit;
            else if (LLMErrorMapper.LooksLikeContextWindowRejection(code + " " + message)) kind = LLMError.ContextWindowExceeded;
            else if (LLMErrorMapper.ContainsIgnoreCase(code, "invalid")) kind = LLMError.InvalidResponse;
            throw new RimLLMException(kind, "The provider failed to generate a response: " + detail);
        }

        internal bool ReplaysReasoning => _provider.ReplaysChatReasoning;

        protected override void Dispose(bool disposing)
        {
            if (disposing) _responsesClient?.Dispose();
            base.Dispose(disposing);
        }
    }

    private sealed class OpenAiStreamEnumerable(
        OpenAIChatClientAdapter adapter,
        List<ChatMessage> messages,
        ChatOptions? options,
        System.Threading.CancellationToken requestToken) : IAsyncEnumerable<ChatResponseUpdate>
    {
        public IAsyncEnumerator<ChatResponseUpdate> GetAsyncEnumerator(
            System.Threading.CancellationToken cancellationToken = default)
        {
            System.Threading.CancellationTokenSource? linkedCts = null;
            System.Threading.CancellationToken effectiveToken;
            if (requestToken.CanBeCanceled && cancellationToken.CanBeCanceled && requestToken != cancellationToken)
            {
                linkedCts = System.Threading.CancellationTokenSource.CreateLinkedTokenSource(requestToken, cancellationToken);
                effectiveToken = linkedCts.Token;
            }
            else
            {
                effectiveToken = cancellationToken.CanBeCanceled ? cancellationToken : requestToken;
            }

            try
            {
                return new OpenAiStreamEnumerator(adapter, messages, options, effectiveToken, linkedCts);
            }
            catch
            {
                linkedCts?.Dispose();
                throw;
            }
        }
    }

    private sealed class OpenAiStreamEnumerator : IAsyncEnumerator<ChatResponseUpdate>
    {
        private readonly OpenAIChatClientAdapter _adapter;
        private readonly List<ChatMessage> _messages;
        private readonly ChatOptions? _options;
        private readonly System.Threading.CancellationToken _cancellationToken;
        private readonly System.Threading.CancellationTokenSource? _linkedCts;
        private readonly OpenAIChatClientAdapter.AttemptState _state = new();
        private OpenAIChatClientAdapter.WireAttempt _attempt;
        private IAsyncEnumerator<ChatResponseUpdate> _inner;
        private ReasoningReplay.ChatStreamCapture _capture;
        private bool _hasYieldedAny;

        public OpenAiStreamEnumerator(
            OpenAIChatClientAdapter adapter,
            List<ChatMessage> messages,
            ChatOptions? options,
            System.Threading.CancellationToken cancellationToken,
            System.Threading.CancellationTokenSource? linkedCts = null)
        {
            _adapter = adapter;
            _messages = messages;
            _options = options;
            _cancellationToken = cancellationToken;
            _linkedCts = linkedCts;
            (_attempt, _inner, _capture) = Start();
        }

        private (OpenAIChatClientAdapter.WireAttempt Attempt, IAsyncEnumerator<ChatResponseUpdate> Stream, ReasoningReplay.ChatStreamCapture Capture) Start()
        {
            OpenAIChatClientAdapter.WireAttempt attempt = _adapter.Prepare(_messages, _options, _state);
            return (
                attempt,
                attempt.Client.GetStreamingResponseAsync(attempt.Messages, attempt.Options, _cancellationToken).GetAsyncEnumerator(_cancellationToken),
                new ReasoningReplay.ChatStreamCapture(attempt.Origin, _adapter.ReplaysReasoning));
        }

        public ChatResponseUpdate Current => _inner.Current;

        public async ValueTask<bool> MoveNextAsync()
        {
            while (true)
            {
                try
                {
                    bool hasNext = await _inner.MoveNextAsync().ConfigureAwait(false);
                    if (hasNext)
                    {
                        Observe(_inner.Current);
                        _hasYieldedAny = true;
                    }
                    return hasNext;
                }
                catch (ClientResultException ex)
                {
                    RimLLMException mapped = LLMErrorMapper.FromClientResultException(ex);
                    if (_hasYieldedAny || !_adapter.TryRecover(_attempt, _state, mapped)) throw mapped;
                    await _inner.DisposeAsync().ConfigureAwait(false);
                    (_attempt, _inner, _capture) = Start();
                }
            }
        }

        private void Observe(ChatResponseUpdate update)
        {
            if (_attempt.UsesResponses)
            {
                OpenAIChatClientAdapter.ThrowIfFailed(update.RawRepresentation, update.Contents);
                ReasoningReplay.CaptureResponses(update.Contents, _attempt.Origin);
                foreach (UsageContent usage in update.Contents.OfType<UsageContent>())
                {
                    AddCacheWriteTokens(usage.Details, (update.RawRepresentation as StreamingResponseCompletedUpdate)?.Response);
                }
                return;
            }
            PromoteReasoningField(update);
            _capture.Observe(update);
            if (!_hasYieldedAny) _adapter.ConfirmFallback(_state);
        }

        public async ValueTask DisposeAsync()
        {
            try
            {
                await _inner.DisposeAsync().ConfigureAwait(false);
            }
            finally
            {
                _linkedCts?.Dispose();
            }
        }
    }
}
