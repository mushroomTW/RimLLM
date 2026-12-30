using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.AI;
using NUnit.Framework;
using RimLLM.Core;
using RimLLM.Manager;

namespace RimLLM.Tests;

/// <summary>對話請求從入口到供應商要守住的行為；一律從 <see cref="RimLLMManager.CreateChatClient"/> 進入，不綁內部怎麼分層。</summary>
[TestFixture]
public sealed class ChatPipelineBehaviorTests
{
    private static readonly RimLLMAppAttribution ModAttribution = new("Some Mod", "https://example.com/some-mod");

    private static MockSettings NewSettings()
    {
        var settings = new MockSettings { FallbackChain = ["P:m"], MaxConcurrentRequests = 1, MaxRetries = 0 };
        settings.EnabledProviders["P"] = true;
        settings.ApiKeys["P"] = "k";
        return settings;
    }

    private static RimLLMManager NewManager(MockSettings settings, Func<string, Task<string>> reply)
    {
        var manager = new RimLLMManager(settings) { AttributionResolver = _ => ModAttribution };
        manager.RegisterProvider(new MockTestProvider
        {
            ProviderId = "P",
            GenerateHandler = (messages, _, _) => reply(messages.Last().Text)
        });
        return manager;
    }

    private static List<ChatMessage> Ask(string text) => [new(ChatRole.User, text)];

    private static async Task<string> ReadAsync(IAsyncEnumerable<ChatResponseUpdate> stream)
    {
        var text = new System.Text.StringBuilder();
        await foreach (ChatResponseUpdate update in stream) text.Append(update.Text);
        return text.ToString();
    }

    [Test]
    public async Task BlockedRequestsFailWithoutWaitingForASlot()
    {
        MockSettings settings = NewSettings();
        settings.EnableAntiAbuse = true;
        settings.MaxRequestsPerWindow = 1;
        settings.ThrottlingWindowSeconds = 60;
        settings.CoolDownDurationSeconds = 60;
        var release = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        IChatClient client = NewManager(settings, _ => release.Task).CreateChatClient("pipeline.blocked");
        Task<ChatResponse> occupying = client.GetResponseAsync(Ask("slow"));

        RimLLMException error = await Assert.ThrowsAsync<RimLLMException>(
            () => client.GetResponseAsync(Ask("again")).WaitAsync(TimeSpan.FromSeconds(5)));

        Assert.That(error.Error, Is.EqualTo(LLMError.RateLimit));
        Assert.That(occupying.IsCompleted, Is.False, "名額仍被第一個請求占住");
        release.SetResult("done");
        Assert.That((await occupying).Text, Is.EqualTo("done"));
    }

    [Test]
    public async Task OverBudgetRequestsFailWithoutWaitingForASlot()
    {
        MockSettings settings = NewSettings();
        settings.DailyTokenBudgetLimit = 100000;
        settings.DailyBudgetResetDate = DateTime.Today.ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture);
        var release = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        IChatClient client = NewManager(settings, _ => release.Task).CreateChatClient("pipeline.budget");
        Task<ChatResponse> occupying = client.GetResponseAsync(Ask("slow"));
        settings.DailyAccumulatedTokens = 100000;

        RimLLMException error = await Assert.ThrowsAsync<RimLLMException>(
            () => client.GetResponseAsync(Ask("again")).WaitAsync(TimeSpan.FromSeconds(5)));

        Assert.That(error.Error, Is.EqualTo(LLMError.QuotaExceeded));
        Assert.That(occupying.IsCompleted, Is.False, "名額仍被第一個請求占住");
        release.SetResult("done");
        await occupying;
    }

    [Test]
    public void StreamingChecksAntiAbuseAtTheCallItself()
    {
        MockSettings settings = NewSettings();
        settings.EnableAntiAbuse = true;
        settings.MaxRequestsPerWindow = 1;
        settings.ThrottlingWindowSeconds = 60;
        settings.CoolDownDurationSeconds = 60;
        IChatClient client = NewManager(settings, _ => Task.FromResult("ok")).CreateChatClient("pipeline.stream.guard");
        _ = client.GetStreamingResponseAsync(Ask("first"));

        RimLLMException error = Assert.Throws<RimLLMException>(() => client.GetStreamingResponseAsync(Ask("second")));

        Assert.That(error.Error, Is.EqualTo(LLMError.RateLimit));
    }

    [Test]
    public async Task StreamingReservesBudgetOnlyWhenEnumerated()
    {
        MockSettings settings = NewSettings();
        settings.DailyTokenBudgetLimit = 3000;
        settings.DailyBudgetResetDate = DateTime.Today.ToString("yyyy-MM-dd", System.Globalization.CultureInfo.InvariantCulture);
        IChatClient client = NewManager(settings, _ => Task.FromResult("ok")).CreateChatClient("pipeline.stream.budget");
        IAsyncEnumerable<ChatResponseUpdate>[] unread = [.. Enumerable.Range(0, 5).Select(_ => client.GetStreamingResponseAsync(Ask("never read")))];

        Assert.That(await ReadAsync(client.GetStreamingResponseAsync(Ask("read"))), Is.EqualTo("ok"), "沒列舉的串流不能占住額度");

        settings.DailyAccumulatedTokens = 3000;
        RimLLMException error = await Assert.ThrowsAsync<RimLLMException>(() => ReadAsync(unread[0]));
        Assert.That(error.Error, Is.EqualTo(LLMError.QuotaExceeded));
    }

    [TestCase(false)]
    [TestCase(true)]
    public async Task AttributionReachesTheProviderButNotTheCaller(bool streaming)
    {
        RimLLMAppAttribution seen = null;
        IChatClient client = NewManager(NewSettings(), _ =>
        {
            seen = RimLLMAppAttribution.Current;
            return Task.FromResult("ok");
        }).CreateChatClient("pipeline.attribution");

        if (streaming)
        {
            await using IAsyncEnumerator<ChatResponseUpdate> updates = client.GetStreamingResponseAsync(Ask("hi")).GetAsyncEnumerator();
            Assert.That(await updates.MoveNextAsync(), Is.True);
            Assert.That(RimLLMAppAttribution.Current, Is.SameAs(RimLLMAppAttribution.Self), "串流途中也不能外漏");
        }
        else
        {
            Task<ChatResponse> pending = client.GetResponseAsync(Ask("hi"));
            Assert.That(RimLLMAppAttribution.Current, Is.SameAs(RimLLMAppAttribution.Self));
            await pending;
        }

        Assert.That(seen, Is.SameAs(ModAttribution));
        Assert.That(RimLLMAppAttribution.Current, Is.SameAs(RimLLMAppAttribution.Self));
    }

    [TestCase(false)]
    [TestCase(true)]
    public async Task RecordedLatencyExcludesTheTimeSpentQueueing(bool streaming)
    {
        var release = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        RimLLMManager manager = NewManager(NewSettings(), text => text == "slow" ? release.Task : Task.FromResult("ok"));
        IChatClient client = manager.CreateChatClient("pipeline.latency");
        Task<ChatResponse> occupying = client.GetResponseAsync(Ask("slow"));
        Task queued = streaming ? ReadAsync(client.GetStreamingResponseAsync(Ask("quick"))) : client.GetResponseAsync(Ask("quick"));

        await Task.Delay(600);
        Assert.That(queued.IsCompleted, Is.False);
        release.SetResult("done");
        await Task.WhenAll(occupying, queued).WaitAsync(TimeSpan.FromSeconds(5));

        long[] latencies = [.. manager.UsageTracker.RequestLogs.Select(log => log.LatencyMs).Order()];
        Assert.That(latencies, Has.Length.EqualTo(2));
        Assert.That(latencies[0], Is.LessThan(400), "排隊的 600 毫秒不能算進供應商延遲");
        Assert.That(latencies[1], Is.GreaterThanOrEqualTo(500));
    }
}
