using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.AI;
using NUnit.Framework;
using RimLLM.Compat;
using RimLLM.Core;
using RimLLM.Manager;
using RimLLM.Mod;
using RimLLM.Providers;

namespace RimLLM.Tests;

/// <summary>失敗路徑的回歸測試：備援、逾時、本機端點、設定與遙測存檔、主線程派遣器。</summary>
[TestFixture]
public sealed class ResilienceRegressionTests
{
    private string _dir;
    private Func<string> _previousTelemetryPath;

    [SetUp]
    public void SetUp()
    {
        _dir = Path.Combine(Path.GetTempPath(), "RimLLMResilience_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_dir);
        EncryptionUtility.ResetSecureKeyForTests();
        EncryptionUtility.SecureKeyPathResolver = () => Path.Combine(_dir, "key.dat");
        _previousTelemetryPath = RimLLMTelemetryStore.FilePathResolver;
        RimLLMTelemetryStore.FilePathResolver = () => Path.Combine(_dir, "telemetry.json");
    }

    [TearDown]
    public void TearDown()
    {
        RimLLMTelemetryStore.FilePathResolver = _previousTelemetryPath;
        EncryptionUtility.ResetSecureKeyForTests();
        Directory.Delete(_dir, recursive: true);
    }

    #region 串流備援與逾時

    [Test]
    public async Task StreamThatFailsBeforeAnyContentFallsBack()
    {
        var first = new FakeProvider("P1") { Stream = MetadataThenFailure };
        var second = new FakeProvider("P2") { Stream = Answer };

        List<ChatResponseUpdate> updates = await StreamAsync(first, second);

        Assert.That(string.Concat(updates.Select(u => u.Text)), Is.EqualTo("answer"));
        Assert.That(updates.Select(u => u.ResponseId), Has.None.EqualTo("failed"), "失敗候選的 update 不得混進備援的回覆");
        Assert.That(updates.Select(u => u.ResponseId), Has.Some.EqualTo("created"), "成功候選的中繼 update 仍要原樣轉發");
    }

    [Test]
    public async Task StreamThatFailsAfterContentIsNotRestarted()
    {
        var first = new FakeProvider("P1") { Stream = ContentThenFailure };
        var second = new FakeProvider("P2") { Stream = Answer };

        await Assert.ThrowsAsync<RimLLMException>(() => StreamAsync(first, second));

        Assert.That(second.Requests, Is.Zero);
    }

    [Test]
    public async Task NonStreamingTotalTimeoutMovesOnWithoutRetryingTheSameCandidate()
    {
        var stuck = new FakeProvider("P1") { Respond = async token => { await Task.Delay(Timeout.Infinite, token); return null; } };
        var healthy = new FakeProvider("P2");
        MockSettings settings = CreateSettings(maxRetries: 3);
        settings.NonStreamingTimeout = 0.1f;

        ChatResponse response = await CreateClient(settings, stuck, healthy).GetResponseAsync([new ChatMessage(ChatRole.User, "hi")]);

        Assert.That(response.Text, Is.EqualTo("P2"));
        Assert.That(stuck.Requests, Is.EqualTo(1));
    }

    [Test]
    public async Task TimeoutReportedByTheServerIsStillRetried()
    {
        int calls = 0;
        var flaky = new FakeProvider("P1")
        {
            Respond = _ => ++calls == 1
                ? throw new RimLLMException(LLMError.Timeout, "408")
                : Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, "recovered")))
        };

        ChatResponse response = await CreateClient(CreateSettings(maxRetries: 1), flaky).GetResponseAsync([new ChatMessage(ChatRole.User, "hi")]);

        Assert.That(response.Text, Is.EqualTo("recovered"));
    }

    private static MockSettings CreateSettings(int maxRetries) =>
        new() { MaxRetries = maxRetries, RetryDelay = 0f, RoutingStrategy = 0 };

    private static IChatClient CreateClient(MockSettings settings, params FakeProvider[] providers)
    {
        var manager = new RimLLMManager(settings);
        foreach (FakeProvider provider in providers)
        {
            settings.ApiKeys[provider.ProviderId] = "key";
            manager.RegisterProvider(provider);
        }
        settings.FallbackChain = [.. providers.Select(p => p.ProviderId + ":model")];
        return manager.CreateChatClient("test.mod");
    }

    private static async Task<List<ChatResponseUpdate>> StreamAsync(params FakeProvider[] providers)
    {
        var updates = new List<ChatResponseUpdate>();
        await foreach (ChatResponseUpdate update in CreateClient(CreateSettings(maxRetries: 0), providers)
            .GetStreamingResponseAsync([new ChatMessage(ChatRole.User, "hi")]))
        {
            updates.Add(update);
        }
        return updates;
    }

    private static async IAsyncEnumerable<ChatResponseUpdate> MetadataThenFailure([EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await Task.Yield();
        cancellationToken.ThrowIfCancellationRequested();
        yield return new ChatResponseUpdate { Role = ChatRole.Assistant, ResponseId = "failed" };
        throw new HttpRequestException("connection reset");
    }

    private static async IAsyncEnumerable<ChatResponseUpdate> ContentThenFailure([EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await Task.Yield();
        cancellationToken.ThrowIfCancellationRequested();
        yield return new ChatResponseUpdate(ChatRole.Assistant, "partial");
        throw new HttpRequestException("connection reset");
    }

    private static async IAsyncEnumerable<ChatResponseUpdate> Answer([EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await Task.Yield();
        cancellationToken.ThrowIfCancellationRequested();
        yield return new ChatResponseUpdate { Role = ChatRole.Assistant, ResponseId = "created" };
        yield return new ChatResponseUpdate(ChatRole.Assistant, "answer");
    }

    private sealed class FakeProvider(string providerId) : ILLMProvider, IChatClient
    {
        public string ProviderId { get; } = providerId;
        public bool RequiresApiKey => true;
        public LLMProviderCapabilities Capabilities { get; } = new() { SupportsStreaming = true, SupportsFunctionCalling = true };
        public Func<CancellationToken, Task<ChatResponse>> Respond { get; init; }
        public Func<CancellationToken, IAsyncEnumerable<ChatResponseUpdate>> Stream { get; init; }
        public int Requests { get; private set; }

        public IChatClient CreateChatClient(string model) => this;
        public Task<TestResult> TestConnectionAsync() => throw new NotSupportedException();
        public Task<List<string>> FetchAvailableModelsAsync() => throw new NotSupportedException();

        public Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions options = null, CancellationToken cancellationToken = default)
        {
            Requests++;
            return Respond != null ? Respond(cancellationToken) : Task.FromResult(new ChatResponse(new ChatMessage(ChatRole.Assistant, ProviderId)));
        }

        public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions options = null, CancellationToken cancellationToken = default)
        {
            Requests++;
            return Stream(cancellationToken);
        }

        public object GetService(Type serviceType, object serviceKey = null) => null;
        public void Dispose() { }
    }

    #endregion

    #region 本機相容端點

    [Test]
    public async Task AcceptLoopSurvivesATransientAcceptFailure()
    {
        int calls = 0;
        var accepted = new List<int>();

        await LocalOpenAIEndpoint.AcceptLoopAsync(
            () => accepted.Count == 0,
            () => ++calls == 1 ? throw new IOException("transient") : Task.FromResult(calls),
            accepted.Add).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.That(accepted, Is.EqualTo([2]), "仍在監聽時一次失敗不能讓端點永久失效");
    }

    [Test]
    public async Task AcceptLoopEndsWhenTheListenerIsClosed()
    {
        bool listening = true;

        await LocalOpenAIEndpoint.AcceptLoopAsync<int>(
            () => listening,
            () => { listening = false; throw new ObjectDisposedException("listener"); },
            _ => { }).WaitAsync(TimeSpan.FromSeconds(10));

        Assert.That(listening, Is.False);
    }

    [TestCase(true)]
    [TestCase(false)]
    public async Task TruncatedReplyIsReportedAsTruncated(bool chat)
    {
        var fake = new CapturingChatClient
        {
            ResponseFactory = () => new ChatResponse(new ChatMessage(ChatRole.Assistant, "partial")) { FinishReason = ChatFinishReason.Length }
        };
        string payload = chat ? "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" : "{\"input\":\"hi\"}";

        string json = await new OpenAICompatClient(fake).CompleteAsync(payload, chat, CancellationToken.None);
        string sse = LocalOpenAIEndpoint.BuildSseBody(json, chat);

        using JsonDocument doc = JsonDocument.Parse(json);
        if (chat)
        {
            Assert.That(doc.RootElement.GetProperty("choices")[0].GetProperty("finish_reason").GetString(), Is.EqualTo("length"));
            Assert.That(sse, Does.Contain("\"finish_reason\":\"length\"").And.Not.Contain("\"stop\""));
            return;
        }
        Assert.That(doc.RootElement.GetProperty("status").GetString(), Is.EqualTo("incomplete"));
        Assert.That(doc.RootElement.GetProperty("incomplete_details").GetProperty("reason").GetString(), Is.EqualTo("max_output_tokens"));
        Assert.That(sse, Does.Contain("event: response.incomplete").And.Not.Contain("response.completed"));
    }

    [Test]
    public void CompleteReplyKeepsTheNormalFinishInTheStream()
    {
        Assert.That(LocalOpenAIEndpoint.BuildSseBody(OpenAICompatClient.BuildSuccessJson("ok", chatProtocol: true), chat: true), Does.Contain("\"finish_reason\":\"stop\""));
        Assert.That(LocalOpenAIEndpoint.BuildSseBody(OpenAICompatClient.BuildSuccessJson("ok", chatProtocol: false), chat: false), Does.Contain("event: response.completed"));
    }

    #endregion

    #region 設定與遙測存檔

    [Test]
    public void TelemetryIsSavedEvenWhenChatHistoryCannotBeEncrypted()
    {
        var store = new RimLLMTelemetryStore();
        store.ChatHistory.Add("old");
        store.Save();
        string cipher = ReadTelemetry("EncryptedChatHistory").GetString();

        store.ChatHistory.Add("new");
        store.DailyAccumulatedTokens = 42;
        store.MarkDirty();
        EncryptionUtility.ResetSecureKeyForTests();
        EncryptionUtility.SecureKeyPathResolver = () => null;
        store.Save();

        Assert.That(ReadTelemetry("DailyAccumulatedTokens").GetInt64(), Is.EqualTo(42), "每日預算計數不能因為歷史加密失敗而存不下來");
        Assert.That(ReadTelemetry("EncryptedChatHistory").GetString(), Is.EqualTo(cipher), "保留上一份密文");
        Assert.That(store.IsDirty, Is.True, "歷史還沒寫出，關閉時要再試");

        store.ClearChatHistory();
        store.ChatHistory.Add("after clear");
        store.Save();
        Assert.That(ReadTelemetry("EncryptedChatHistory").ValueKind, Is.EqualTo(JsonValueKind.Null), "清空後不能再寫回舊密文");
    }

    private JsonElement ReadTelemetry(string property)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(_dir, "telemetry.json")));
        return doc.RootElement.TryGetProperty(property, out JsonElement value) ? value.Clone() : JsonDocument.Parse("null").RootElement.Clone();
    }

    [Test]
    public void UnreadableSettingsAreKeptWhenSettingsAreSavedAgain()
    {
        const string Broken = "{\"EncryptedApiKeys\":{\"OpenAI\":\"v3:precious\"},\"MaxRetries\":\"oops\"";

        RimLLMSettings settings = LoadSettings(LoadSettings(Broken).BuildSettingsJson());
        Assert.That(settings.BuildSettingsJson(), Does.Contain("v3:precious"), "讀不了的設定不能被預設值蓋掉，之後每次存檔都要帶著");

        settings.ResetAllSettingsToDefaults();
        Assert.That(settings.BuildSettingsJson(), Does.Not.Contain("v3:precious"), "玩家明確重設時不留舊金鑰密文");
    }

    private static RimLLMSettings LoadSettings(string json)
    {
        var settings = new RimLLMSettings();
        settings.ApplySettingsJson(json);
        return settings;
    }

    #endregion

    #region 主線程派遣器

    [Test]
    public void FullQueueDoesNotDropAsyncContinuations()
    {
        WithPump(() =>
        {
            Task<int> pending = RimLLMDispatcher.EnqueueOnMainThreadAsync(async () =>
            {
                await Task.Yield();
                return 7;
            });
            RimLLMDispatcher.DrainWithBudget(1, long.MaxValue);
            for (int i = 0; i < 5000; i++) RimLLMDispatcher.TryEnqueueBounded(() => { });
            RimLLMDispatcher.DrainWithBudget(int.MaxValue, long.MaxValue);

            Assert.That(pending.IsCompletedSuccessfully, Is.True, "佇列滿時丟掉 await 續行會讓等待端永久掛住");
        });
    }

    [Test]
    public void ContinuationsDoNotStarveQueuedActions()
    {
        WithPump(() =>
        {
            bool ran = false;
            bool stop = false;
            Task<int> polling = RimLLMDispatcher.EnqueueOnMainThreadAsync(async () =>
            {
                while (!stop) await Task.Yield();
                return 0;
            });
            RimLLMDispatcher.TryEnqueueBounded(() => ran = true);
            RimLLMDispatcher.DrainWithBudget(10, long.MaxValue);
            Assert.That(ran, Is.True);
            stop = true;
            RimLLMDispatcher.DrainWithBudget(10, long.MaxValue);
            Assert.That(polling.IsCompleted, Is.True);
        });
    }

    [Test]
    public async Task ShutdownCancelsWaitersWhoseWorkIsStillAwaiting()
    {
        Task<int> pending = null;
        WithPump(() =>
        {
            pending = RimLLMDispatcher.EnqueueOnMainThreadAsync(async () =>
            {
                await new TaskCompletionSource().Task;
                return 1;
            });
            RimLLMDispatcher.DrainWithBudget(1, long.MaxValue);
            Invoke(RuntimeHelpers.GetUninitializedObject(typeof(RimLLMDispatcher)), "OnDestroy");
        });

        await Assert.CatchAsync<OperationCanceledException>(() => pending.WaitAsync(TimeSpan.FromSeconds(5)));
    }

    /// <summary>測試執行緒沒有 SynchronizationContext，派遣器會像 Waylith 主線程一樣安裝自己的。</summary>
    private static void WithPump(Action body)
    {
        SynchronizationContext previous = SynchronizationContext.Current;
        SynchronizationContext.SetSynchronizationContext(null);
        RimLLMDispatcher.ResetQueueForTests();
        Invoke(target: null, "SetPumpActive", true);
        try
        {
            body();
        }
        finally
        {
            Invoke(target: null, "SetPumpActive", false);
            RimLLMDispatcher.ResetQueueForTests();
            SynchronizationContext.SetSynchronizationContext(previous);
        }
    }

    private static void Invoke(object target, string method, params object[] args)
    {
        BindingFlags flags = BindingFlags.NonPublic | (target == null ? BindingFlags.Static : BindingFlags.Instance);
        typeof(RimLLMDispatcher).GetMethod(method, flags).Invoke(target, args);
    }

    #endregion
}
