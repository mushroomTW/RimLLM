using System.Collections.Generic;
using Microsoft.Extensions.AI;

namespace RimLLM;

internal interface IConcurrencySettings
{
    int MaxConcurrentRequests { get; }
}

internal interface IAntiAbuseSettings
{
    bool EnableAntiAbuse { get; set; }
    int MaxRequestsPerWindow { get; set; }
    int ThrottlingWindowSeconds { get; set; }
    int CoolDownDurationSeconds { get; set; }
}

internal interface IBudgetTelemetrySettings
{
    long TotalPromptTokens { get; set; }
    long TotalCompletionTokens { get; set; }
    long TotalCachedPromptTokens { get; set; }
    long TotalCacheWriteTokens { get; set; }
    long TotalReasoningTokens { get; set; }
    float TotalEstimatedCost { get; set; }
    long DailyTokenBudgetLimit { get; set; }
    long DailyAccumulatedTokens { get; set; }
    int BudgetPolicy { get; set; }
    float DailyAccumulatedCost { get; set; }
    string DailyBudgetResetDate { get; set; }
    List<RequestLogEntry> RequestLogs { get; set; }
    void MarkTelemetryDirty();
    void SaveTelemetry();
    void QueueTelemetrySave();
}

internal interface IRimLLMSettings :
    IConcurrencySettings,
    IAntiAbuseSettings,
    IBudgetTelemetrySettings
{
    List<string> FallbackChain { get; }
    float ApiTimeout { get; }
    float NonStreamingTimeout { get; }
    bool DetailedLogging { get; }
    ReasoningEffort? DefaultReasoningEffort { get; }
    int MaxRetries { get; }
    float RetryDelay { get; }
    string GetApiKey(string providerId);
    string GetActiveApiKey(string providerId);
    string? GetEndpoint(string providerId, string? defaultVal);
    bool IsProviderEnabled(string providerId);
    List<string> GetModelList(string providerId);
    string GetDefaultModel(string providerId, string defaultVal);
    void SetModelList(string providerId, List<string> models);
    int GetModelLevelOverride(string modelName);
    bool IsReasoningEffortDisabled(string providerId, string modelName, ReasoningEffort effort);
    int RoutingStrategy { get; set; }
    bool EnableNativeSchema { get; set; }
    bool EnableJsonRepair { get; set; }
    string EmbeddingProvider { get; set; }
    string EmbeddingModel { get; set; }
    string EmbeddingEndpoint { get; set; }
    string EmbeddingApiKey { get; set; }
    List<string> EmbeddingFallbackChain { get; }
    string GetEmbeddingModel(string providerId);
    string GetEmbeddingEndpoint(string providerId);
    string GetEmbeddingApiKey(string providerId);
    string DecisionProvider { get; set; }
    string DecisionModel { get; set; }
    string DecisionEndpoint { get; set; }
    string DecisionApiKey { get; set; }
    List<string> DecisionFallbackChain { get; }
    string GetDecisionApiKey(string providerId);
    string GetDecisionModel(string providerId);
    string GetDecisionEndpoint(string providerId);
    int? GetContextWindow(string providerId, string modelName);
    bool? GetVisionSupport(string providerId, string modelName);
    int? GetMaxOutputTokens(string providerId, string modelName) => null;
    void Write();
}
