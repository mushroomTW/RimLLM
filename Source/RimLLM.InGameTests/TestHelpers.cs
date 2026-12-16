using System.Collections.Generic;
using DevTools.Testing;
using RimLLM.Mod;
using Verse;

namespace RimLLM.InGameTests;

internal static class TestHelpers
{
    private const string LogPrefix = "[RimLLM.InGameTests]";

    /// <summary>收集完所有失敗再一次回報給 DevTools，一次執行就能看到全部問題。</summary>
    public static void AssertNone(List<string> failures, string message)
    {
        if (failures.Count > 0)
        {
            string details = $"{message} ({failures.Count}):\n{string.Join('\n', failures)}";
            Test.Fail(details);
        }
    }

    /// <summary>
    /// 記錄跳過日誌。
    /// </summary>
    public static void LogSkipped(string test, string reason)
    {
        Log.Message($"{LogPrefix} skipped: {test}: {reason}");
    }

    /// <summary>RimLLM 自己的 ModContentPack。</summary>
    public static ModContentPack OwnContent =>
        LoadedModManager.GetMod<RimLLMMod>()?.Content
        ?? throw new System.InvalidOperationException("RimLLM mod not loaded (no RimLLMMod instance)");
}
