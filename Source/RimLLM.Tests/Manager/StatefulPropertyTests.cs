using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NUnit.Framework;
using RimLLM.Manager;

namespace RimLLM.Tests;

/// <summary>
/// 性質測試：以固定種子產生隨機操作序列，與簡化的參考模型逐步比對。
/// 單元測試只涵蓋手寫的幾條路徑；預算、節流與熔斷的錯誤通常出現在操作交錯的組合裡。
/// 失敗訊息帶種子與步數，可用同一個種子重現。
/// </summary>
[TestFixture]
public class StatefulPropertyTests
{
    private const int Seeds = 200;
    private const int StepsPerSeed = 60;

    [Test]
    public void BudgetReservationsMatchModel()
    {
        for (int seed = 0; seed < Seeds; seed++)
        {
            var random = new Random(seed);
            long limit = random.Next(100, 10_000);
            var settings = new MockSettings { DailyTokenBudgetLimit = limit, BudgetPolicy = 0 };
            var tracker = new RimLLMUsageTracker(settings);
            tracker.CheckDailyReset();
            settings.DailyAccumulatedTokens = 0;

            long accumulated = 0;
            var live = new List<(RimLLMUsageTracker.BudgetReservation Reservation, long Amount)>();
            var disposed = new List<RimLLMUsageTracker.BudgetReservation>();

            for (int step = 0; step < StepsPerSeed; step++)
            {
                string where = string.Create(CultureInfo.InvariantCulture, $"seed {seed} step {step}");
                switch (random.Next(5))
                {
                    case 0:
                    case 1:
                    {
                        long estimate = random.Next(0, (int)(limit * 3 / 2));
                        bool over = accumulated >= limit;
                        bool contended = !over && live.Sum(r => r.Amount) >= limit - accumulated;

                        bool ok = tracker.TryReserveBudget(estimate, out var reservation, out bool actualContended);

                        Assert.That(ok, Is.EqualTo(!over && !contended), where + "：預留結果");
                        Assert.That(actualContended, Is.EqualTo(contended), where + "：contended");
                        if (ok)
                        {
                            live.Add((reservation, Math.Min(Math.Max(1, estimate), limit)));
                        }
                        break;
                    }
                    case 2 when live.Count > 0:
                    {
                        int index = random.Next(live.Count);
                        live[index].Reservation.Dispose();
                        disposed.Add(live[index].Reservation);
                        live.RemoveAt(index);
                        break;
                    }
                    case 3 when disposed.Count > 0:
                        // 重複 Dispose 不得再釋放一次額度；要在仍有在途預留時做，多釋放才看得出來。
                        disposed[random.Next(disposed.Count)].Dispose();
                        break;
                    default:
                    {
                        int prompt = random.Next(0, (int)(limit / 3) + 1);
                        int completion = random.Next(0, (int)(limit / 3) + 1);
                        tracker.RecordUsage("unknown", "model", prompt, completion);
                        accumulated += prompt + completion;
                        Assert.That(settings.DailyAccumulatedTokens, Is.EqualTo(accumulated), where + "：累計用量");
                        break;
                    }
                }
            }
        }
    }

    [Test]
    public void HealthLedgerCooldownMatchesModel()
    {
        const string Target = "provider/model";
        for (int seed = 0; seed < Seeds; seed++)
        {
            RunHealthLedgerSeed(seed, Target);
        }
    }

    private static void RunHealthLedgerSeed(int seed, string target)
    {
        var random = new Random(seed);
        var ledger = new RimLLMHealthLedger();
        var model = new HealthLedgerModel();

        for (int step = 0; step < StepsPerSeed; step++)
        {
            string where = string.Create(CultureInfo.InvariantCulture, $"seed {seed} step {step}");
            int op = random.Next(3);
            if (op == 0)
            {
                VerifyHealthSuccess(random, ledger, model, target, where);
                continue;
            }
            VerifyHealthFailure(ledger, model, target, where, op == 1);
        }
    }

    private static void VerifyHealthSuccess(
        Random random, RimLLMHealthLedger ledger, HealthLedgerModel model, string target, string where)
    {
        long elapsed = random.Next(0, 500);
        ledger.RecordSuccess(target, elapsed);
        model.RecordSuccess(elapsed);

        Assert.That(ledger.IsInCooldown(target), Is.False, where + "：成功後應解除冷卻");
        Assert.That(ledger.GetAverageLatency(target), Is.EqualTo(model.AverageLatency).Within(0.001f), where + "：平均延遲");
    }

    private static void VerifyHealthFailure(
        RimLLMHealthLedger ledger, HealthLedgerModel model, string target, string where, bool retryable)
    {
        DateTime before = DateTime.UtcNow;
        ledger.RecordFailure(target, retryable);
        DateTime after = DateTime.UtcNow;

        ledger.IsInCooldown(target, before, out DateTime actualUntil, out int actualFailures);
        if (!retryable)
        {
            Assert.That(actualFailures, Is.EqualTo(model.Failures), where + "：不可重試的失敗不計入");
            Assert.That(actualUntil, Is.EqualTo(model.Until), where + "：不可重試的失敗不改冷卻");
            return;
        }

        double seconds = model.RecordRetryableFailure();
        Assert.That(actualFailures, Is.EqualTo(model.Failures), where + "：連續失敗次數");
        Assert.That(actualUntil, Is.GreaterThanOrEqualTo(before.AddSeconds(seconds)), where + "：冷卻下限");
        Assert.That(actualUntil, Is.LessThanOrEqualTo(Max(model.Until, after.AddSeconds(seconds))), where + "：冷卻上限");
        Assert.That(actualUntil, Is.GreaterThanOrEqualTo(model.Until), where + "：冷卻不得縮短");
        model.Until = actualUntil;
    }

    [Test]
    public void ThrottleStoreMatchesModel()
    {
        string[] mods = ["mod.a", "mod.b", "mod.c"];
        for (int seed = 0; seed < Seeds; seed++)
        {
            RunThrottleSeed(seed, mods);
        }
    }

    private static void RunThrottleSeed(int seed, string[] mods)
    {
        var random = new Random(seed);
        int perMod = random.Next(1, 6);
        var store = new RimLLMThrottleStore(new MockSettings
        {
            MaxRequestsPerWindow = perMod,
            ThrottlingWindowSeconds = 3600,
            CoolDownDurationSeconds = 3600,
        });
        var model = new ThrottleModel(mods, perMod);

        for (int step = 0; step < StepsPerSeed; step++)
        {
            string where = string.Create(CultureInfo.InvariantCulture, $"seed {seed} step {step}");
            string mod = mods[random.Next(mods.Length)];
            bool count = random.Next(3) != 0;
            bool expectThrow = model.AdvanceAndExpectThrottle(mod, count);

            RimLLMException thrown = null;
            try
            {
                store.CheckAntiAbuse(mod, count);
            }
            catch (RimLLMException ex)
            {
                thrown = ex;
            }

            Assert.That(thrown != null, Is.EqualTo(expectThrow), where + "：" + mod + " count=" + count);
            if (thrown != null)
            {
                Assert.That(thrown.Error, Is.EqualTo(LLMError.RateLimit), where);
            }
        }
    }

    private sealed class HealthLedgerModel
    {
        private readonly List<long> _latencies = [];

        public int Failures { get; private set; }
        public DateTime Until { get; set; } = DateTime.MinValue;
        public float AverageLatency => _latencies.Count == 0 ? 0f : (float)_latencies.Sum() / _latencies.Count;

        public void RecordSuccess(long elapsed)
        {
            Failures = 0;
            Until = DateTime.MinValue;
            if (elapsed <= 0) return;

            _latencies.Add(elapsed);
            if (_latencies.Count > 5) _latencies.RemoveAt(0);
        }

        public double RecordRetryableFailure()
        {
            Failures++;
            return Failures >= 3 ? 60.0 * Math.Pow(2, Math.Min(Failures - 3, 4)) : 15.0;
        }
    }

    private sealed class ThrottleModel(string[] mods, int perMod)
    {
        private readonly Dictionary<string, int> _modCounts = mods.ToDictionary(m => m, _ => 0);
        private readonly HashSet<string> _modCooling = [];
        private int _globalCount;
        private bool _globalCooling;

        public bool AdvanceAndExpectThrottle(string mod, bool count)
        {
            if (_modCooling.Contains(mod) || _globalCooling) return true;
            if (_globalCount >= perMod * 10)
            {
                _globalCooling = true;
                return true;
            }
            _globalCount++;
            if (count && ++_modCounts[mod] > perMod)
            {
                _modCooling.Add(mod);
                return true;
            }
            return false;
        }
    }

    private static DateTime Max(DateTime a, DateTime b) => a > b ? a : b;
}
