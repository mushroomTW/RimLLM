using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using RimLLM.Core;
using RimLLM.Manager;
using RimLLM.Manager.Services;

namespace RimLLM.Mod;

/// <summary>
/// 「連接 AI」精靈的流程控制：抓模型清單、實際測試、寫入設定。畫面由 <see cref="SetupWizardDrawer"/> 負責。
/// 網路動作在背景執行，狀態與設定只在主線程變更。
/// </summary>
internal static class SetupWizardFlow
{
    private const string SetupFailOtherKey = "RimLLM_SetupFail_Other";

    private static RimLLMSettings Settings => RimLLMMod.Settings;

    internal enum Outcome { None, Success, Failed }

    internal static bool Busy { get; private set; }
    internal static string? ProgressKey { get; private set; }
    internal static Outcome TestOutcome { get; private set; }
    internal static string? AddedEntry { get; private set; }
    internal static string? FailKey { get; private set; }
    internal static string? FailDetail { get; private set; }

    // 讓玩家回上一步後，舊的背景抓取結果不會蓋掉新的。
    private static int _fetchGeneration;
    internal static bool ModelsBusy { get; private set; }
    internal static List<string> ChatModels { get; private set; } = [];
    /// <summary><see cref="ChatModels"/> 所屬的供應商，供模型選擇視窗以廠商名篩選。</summary>
    internal static string? ChatModelsProvider { get; private set; }
    internal static string ChatModel { get; set; } = "";
    internal static string? ModelsFailKey { get; private set; }
    internal static string? ModelsFailDetail { get; private set; }

    /// <summary>能沿用對話金鑰、且目前沒開啟的 Embedding 供應商；null 代表不提供選擇。</summary>
    internal static string? EmbeddingPickProvider { get; private set; }
    internal static bool EmbeddingListBusy { get; private set; }
    internal static List<string> EmbeddingModels { get; private set; } = [];
    /// <summary>玩家選的 Embedding 模型；空字串代表不開啟。</summary>
    internal static string EmbeddingModel { get; set; } = "";
    internal static bool EmbeddingBusy { get; private set; }
    internal static Outcome EmbeddingOutcome { get; private set; }
    internal static string? EmbeddingFailDetail { get; private set; }

    internal static string? DecisionPickProvider { get; private set; }
    internal static bool DecisionListBusy { get; private set; }
    internal static List<string> DecisionModels { get; private set; } = [];
    internal static string DecisionModel { get; set; } = "";
    internal static bool DecisionBusy { get; private set; }
    internal static Outcome DecisionOutcome { get; private set; }
    internal static string? DecisionFailDetail { get; private set; }

    /// <summary>清掉上一次的結果；對話測試進行中時不重設並回傳 false。</summary>
    internal static bool TryReset()
    {
        // 只有對話測試進行中才擋：它的回呼會改結果。Embedding／決策的背景測試
        // 只更新自己那一列的狀態，玩家按「完成」時照常重設精靈。
        if (Busy) return false;
        _fetchGeneration++;
        ModelsBusy = EmbeddingListBusy = DecisionListBusy = false;
        TestOutcome = Outcome.None;
        EmbeddingOutcome = Outcome.None;
        DecisionOutcome = Outcome.None;
        return true;
    }

    internal static void ClearTestOutcome()
    {
        TestOutcome = Outcome.None;
    }

    /// <summary>
    /// 抓對話模型清單（本機 AI 先找伺服器）；同時替能沿用這把金鑰的 Embedding／決策模型抓清單。
    /// 網路動作在背景執行，結果回到主線程才寫入；回上一步再進來時舊結果會被丟掉。
    /// </summary>
    internal static void StartFetchModels(string providerId)
    {
        Settings.SetProviderEnabled(providerId, enabled: true);
        Settings.Write();

        int generation = ++_fetchGeneration;
        ModelsBusy = true;
        ChatModels = [];
        ChatModelsProvider = providerId;
        ChatModel = "";
        ModelsFailKey = null;
        ModelsFailDetail = null;
        ProgressKey = providerId == ProviderIds.OpenAICompatible ? "RimLLM_SetupProgressDetect" : "RimLLM_SetupProgressFetch";

        // 玩家已經自己開啟的服務不在這裡改。
        string? embedding = SetupStatus.OneClickEmbeddingProviderFor(providerId);
        EmbeddingPickProvider = embedding != null && Settings.EmbeddingProvider == RimLLMSettings.DisabledProvider ? embedding : null;
        string? decision = SetupStatus.OneClickDecisionProviderFor(providerId);
        DecisionPickProvider = decision != null && Settings.DecisionProvider == RimLLMDecisionProviderCatalog.Disabled ? decision : null;
        EmbeddingModel = "";
        DecisionModel = "";
        EmbeddingModels = [];
        DecisionModels = [];

        _ = Task.Run(() => FetchChatModelsAsync(providerId, generation));

        if (EmbeddingPickProvider != null) StartFetchEmbeddingList(EmbeddingPickProvider, generation);
        if (DecisionPickProvider != null) StartFetchDecisionList(DecisionPickProvider, generation);
    }

    private static async Task FetchChatModelsAsync(string providerId, int generation)
    {
        try
        {
            if (!RimLLMProvider.TryGetManager(out var manager))
            {
                await FinishFetch(generation, () => FailFetch(SetupFailOtherKey, "SDK not initialized")).ConfigureAwait(false);
                return;
            }

            if (providerId == ProviderIds.OpenAICompatible)
            {
                LocalEndpointProbe.Target? hit = await LocalEndpointProbe.FindReachableAsync(LocalEndpointProbe.LocalTargets).ConfigureAwait(false);
                if (hit == null)
                {
                    await FinishFetch(generation, () => FailFetch("RimLLM_SetupFail_LocalNotFound", detail: null)).ConfigureAwait(false);
                    return;
                }
                bool stillCurrent = await FinishFetch(generation, () =>
                {
                    Settings.SetEndpoint(providerId, hit.BaseUrl);
                    Settings.Write();
                    ProgressKey = "RimLLM_SetupProgressFetch";
                }).ConfigureAwait(false);
                if (!stillCurrent) return;
            }

            var catalog = await manager.FetchProviderModelCatalogAsync(providerId).ConfigureAwait(false);
            await FinishFetch(generation, () =>
            {
                if (catalog.Models != null && catalog.Models.Count > 0)
                {
                    Settings.SetModelList(providerId, catalog.Models);
                    Settings.SetProviderContextWindows(providerId, catalog.ContextWindows);
                    Settings.SetProviderVisionSupport(providerId, catalog.VisionSupport);
                    Settings.SetProviderOutputLimits(providerId, catalog.OutputLimits);
                    Settings.Write();
                    ChatModels = new List<string>(catalog.Models);
                }
                else
                {
                    ModelsFailKey = "RimLLM_SetupModelsEmpty";
                }
                ModelsBusy = false;
            }).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            RimLLMLog.Warning($"Setup wizard: fetching models for {providerId} failed: {RimLLMLog.SanitizeForLog(ex.Message, 220)}");
            string key = ex is RimLLMException llm ? SetupStatus.DescribeFailureKey(llm.Error) : SetupFailOtherKey;
            await FinishFetch(generation, () => FailFetch(key, ex.Message)).ConfigureAwait(false);
        }
    }

    private static void FailFetch(string key, string? detail)
    {
        ModelsFailKey = key;
        ModelsFailDetail = string.IsNullOrEmpty(detail) ? null : RimLLMLog.SanitizeForLog(detail, 220);
        ModelsBusy = false;
    }

    /// <summary>回到主線程執行；這段期間玩家若回上一步重新抓取，就丟掉這次的結果並回傳 false。</summary>
    private static async Task<bool> FinishFetch(int generation, Action action)
    {
        bool applied = false;
        await Finish(() =>
        {
            if (generation == _fetchGeneration)
            {
                action();
                applied = true;
            }
        }).ConfigureAwait(false);
        return applied;
    }

    /// <summary>Embedding 金鑰留空時服務會沿用對話金鑰，所以第二步貼的金鑰就能抓清單。</summary>
    private static void StartFetchEmbeddingList(string embeddingProviderId, int generation)
    {
        EmbeddingListBusy = true;
        string endpoint = Settings.GetEmbeddingEndpoint(embeddingProviderId);
        string apiKey = Settings.GetEmbeddingApiKey(embeddingProviderId);
        _ = Task.Run(async () =>
        {
            List<string> models = [];
            try
            {
                var result = await new RimLLMEmbeddingService(Settings).FetchAvailableModelsAsync(embeddingProviderId, endpoint, apiKey).ConfigureAwait(false);
                models = result?.Models ?? [];
            }
            catch (Exception ex)
            {
                RimLLMLog.Warning($"Setup wizard: fetching embedding models for {embeddingProviderId} failed: {RimLLMLog.SanitizeForLog(ex.Message, 220)}");
            }
            await FinishFetch(generation, () =>
            {
                if (models.Count > 0)
                {
                    Settings.SetModelList(RimLLMEmbeddingService.GetModelListKey(embeddingProviderId), models);
                    Settings.Write();
                }
                EmbeddingModels = models;
                EmbeddingListBusy = false;
            }).ConfigureAwait(false);
        });
    }

    /// <summary>決策金鑰留空時沿用對話金鑰（見 <see cref="RimLLMDecisionProvider.ChatKeyProviderId"/>）。</summary>
    private static void StartFetchDecisionList(string decisionProviderId, int generation)
    {
        DecisionListBusy = true;
        var service = new RimLLMDecisionService(Settings);
        DecisionPreviewArguments args = service.GetPreviewArguments(decisionProviderId);
        _ = Task.Run(async () =>
        {
            List<string> models = [];
            try
            {
                var fetched = await service.FetchModelsAsync(args.Endpoint, args.Model, args.ApiKey).ConfigureAwait(false);
                models = [.. fetched.Where(model => model != null && !string.IsNullOrEmpty(model.Name)).Select(model => model.Name)];
            }
            catch (Exception ex)
            {
                RimLLMLog.Warning($"Setup wizard: fetching decision models for {decisionProviderId} failed: {RimLLMLog.SanitizeForLog(ex.Message, 220)}");
            }
            await FinishFetch(generation, () =>
            {
                if (models.Count > 0)
                {
                    Settings.SetModelList(RimLLMDecisionService.GetModelListKey(decisionProviderId), models);
                    Settings.Write();
                }
                DecisionModels = models;
                DecisionListBusy = false;
            }).ConfigureAwait(false);
        });
    }

    /// <summary>
    /// 對話測試成功後，開啟玩家在第三步選了模型、能沿用同一把金鑰的 Embedding 與決策模型
    /// （例如 Gemini 三項全包），玩家只要貼一次金鑰。沒選模型的服務不開；玩家已經自己開啟的服務不覆蓋；
    /// 每項都實際測試，失敗就還原。
    /// </summary>
    private static void EnableChosenOptionalServices()
    {
        if (EmbeddingPickProvider != null && !string.IsNullOrEmpty(EmbeddingModel) &&
            Settings.EmbeddingProvider == RimLLMSettings.DisabledProvider)
        {
            Settings.SetEmbeddingModel(EmbeddingPickProvider, EmbeddingModel);
            StartEmbeddingOneClick(EmbeddingPickProvider);
        }

        if (DecisionPickProvider != null && !string.IsNullOrEmpty(DecisionModel) &&
            Settings.DecisionProvider == RimLLMDecisionProviderCatalog.Disabled)
        {
            Settings.SetDecisionModel(DecisionPickProvider, DecisionModel);
            StartDecisionOneClick(DecisionPickProvider);
        }
    }

    /// <summary>
    /// 開啟決策模型並馬上送一題真的決策驗證；失敗就還原，免得留下「顯示使用中、實際不能用」的設定。
    /// 決策金鑰留空，交給服務沿用對話金鑰。
    /// </summary>
    private static void StartDecisionOneClick(string decisionProviderId)
    {
        string previous = Settings.DecisionProvider;
        Settings.DecisionProvider = decisionProviderId;
        Settings.Write();

        DecisionBusy = true;
        DecisionOutcome = Outcome.None;

        var service = new RimLLMDecisionService(Settings);
        DecisionPreviewArguments args = service.GetPreviewArguments(decisionProviderId);

        _ = Task.Run(async () =>
        {
            string? error = null;
            try
            {
                await service.TestConnectionAsync(args.Endpoint, args.Model, args.ApiKey).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                error = RimLLMLog.SanitizeForLog(ex.Message, 220);
            }

            RimLLMDispatcher.EnqueueOnMainThread(() =>
            {
                DecisionBusy = false;
                if (error == null)
                {
                    DecisionOutcome = Outcome.Success;
                    return;
                }
                // 測試期間玩家可能已到決策頁改選別家；只有設定仍是這裡開的那一家才還原。
                if (Settings.DecisionProvider == decisionProviderId)
                {
                    Settings.DecisionProvider = previous;
                    Settings.Write();
                }
                DecisionOutcome = Outcome.Failed;
                DecisionFailDetail = error;
            });
        });
    }

    /// <summary>
    /// 開啟 Embedding 並馬上用真的一次向量請求驗證；失敗就還原成原本的設定，
    /// 免得留下一個「顯示使用中、實際不能用」的 Embedding。金鑰留空，交給服務沿用對話金鑰。
    /// </summary>
    private static void StartEmbeddingOneClick(string embeddingProviderId)
    {
        string previous = Settings.EmbeddingProvider;
        Settings.EmbeddingProvider = embeddingProviderId;
        Settings.Write();

        EmbeddingBusy = true;
        EmbeddingOutcome = Outcome.None;

        string model = Settings.GetEmbeddingModel(embeddingProviderId);
        string endpoint = Settings.GetEmbeddingEndpoint(embeddingProviderId);
        string apiKey = Settings.GetEmbeddingApiKey(embeddingProviderId);

        _ = Task.Run(async () =>
        {
            string? error = null;
            try
            {
                var service = new RimLLMEmbeddingService(Settings);
                await service.TestEmbeddingAsync(embeddingProviderId, model, endpoint, apiKey).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                error = RimLLMLog.SanitizeForLog(ex.Message, 220);
            }

            RimLLMDispatcher.EnqueueOnMainThread(() =>
            {
                EmbeddingBusy = false;
                if (error == null)
                {
                    EmbeddingOutcome = Outcome.Success;
                    return;
                }
                // 測試期間玩家可能已到 Embedding 頁改選別家；只有設定仍是這裡開的那一家才還原。
                if (Settings.EmbeddingProvider == embeddingProviderId)
                {
                    Settings.EmbeddingProvider = previous;
                    Settings.Write();
                }
                EmbeddingOutcome = Outcome.Failed;
                EmbeddingFailDetail = error;
            });
        });
    }

    /// <summary>
    /// 用第三步選好的模型送一則極短訊息測試；成功就把它加進備援鏈，
    /// 再開啟玩家在第三步選了模型的 Embedding／決策模型。網路動作在背景執行，設定寫入都回到主線程。
    /// </summary>
    internal static void StartSetup(string providerId)
    {
        string model = ChatModel;
        Busy = true;
        TestOutcome = Outcome.None;
        ProgressKey = "RimLLM_SetupProgressTest";

        _ = Task.Run(async () =>
        {
            try
            {
                if (!RimLLMProvider.TryGetManager(out var manager))
                {
                    await Finish(() => Fail(SetupFailOtherKey, "SDK not initialized")).ConfigureAwait(false);
                    return;
                }

                TestResult result = await manager.TestProviderAsync(providerId, model).ConfigureAwait(false);
                await Finish(() =>
                {
                    if (!result.Success)
                    {
                        Fail(SetupStatus.DescribeFailureKey(result.ErrorCode), result.ErrorMessage);
                        return;
                    }

                    string entry = $"{providerId}:{model}";
                    List<string> chain = Settings.FallbackChain;
                    if (!chain.Contains(entry))
                    {
                        chain.Add(entry);
                        Settings.FallbackChain = chain;
                        Settings.Write();
                    }
                    AddedEntry = entry;
                    TestOutcome = Outcome.Success;
                    Busy = false;
                    EnableChosenOptionalServices();
                }).ConfigureAwait(false);
            }
            catch (Exception ex)
            {
                string? message = RimLLMLog.SanitizeForLog(ex.Message, 220);
                await Finish(() => Fail(SetupFailOtherKey, message)).ConfigureAwait(false);
            }
        });
    }

    private static void Fail(string key, string? detail)
    {
        FailKey = key;
        // 日誌用的清理會把換行轉成字面的 \r\n；顯示給玩家時還原成空白，不然畫面上會出現一串反斜線
        FailDetail = string.IsNullOrEmpty(detail)
            ? null
            : (RimLLMLog.SanitizeForLog(detail, 400) ?? string.Empty).Replace("\\r\\n", " ", StringComparison.Ordinal).Replace("\\n", " ", StringComparison.Ordinal).Replace("\\r", " ", StringComparison.Ordinal);
        TestOutcome = Outcome.Failed;
        Busy = false;
    }

    /// <summary>把動作排到主線程執行，並等它跑完再繼續下一個階段。</summary>
    private static Task<bool> Finish(Action action)
    {
        var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        RimLLMDispatcher.EnqueueOnMainThread(() =>
        {
            try
            {
                action();
                tcs.SetResult(true);
            }
            catch (Exception ex)
            {
                Busy = false;
                ModelsBusy = false;
                EmbeddingListBusy = false;
                DecisionListBusy = false;
                tcs.SetException(ex);
            }
        });
        return tcs.Task;
    }
}
