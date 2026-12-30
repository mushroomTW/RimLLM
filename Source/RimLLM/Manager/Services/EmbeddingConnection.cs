using System;
using System.ClientModel;
using System.ClientModel.Primitives;
using System.Collections.Generic;
using System.Linq;
using OpenAI;
using RimLLM.Providers;

namespace RimLLM.Manager;

/// <summary>Embedding 供應商的端點解析與 OpenAI SDK 連線參數，向量運算與模型清單共用。</summary>
internal static class EmbeddingConnection
{
    private const string GoogleOpenAiCompatibleEndpoint = "https://generativelanguage.googleapis.com/v1beta/openai";

    /// <summary>
    /// 本地相容伺服器通常不驗證金鑰，但 OpenAI SDK 不接受空憑證，
    /// 因此在未設定金鑰時填入佔位字串。
    /// </summary>
    private const string PlaceholderApiKey = "not-required";

    internal const string OpenRouterProvider = "OpenRouter";

    /// <summary>
    /// 各 Embedding 供應商的 OpenAI 相容預設服務根位址。
    /// </summary>
    private static readonly Dictionary<string, string> OpenAiCompatibleDefaultEndpoints =
        new(StringComparer.Ordinal)
        {
            { "Google", GoogleOpenAiCompatibleEndpoint },
            { "OpenAI", "https://api.openai.com/v1" },
            { OpenRouterProvider, "https://" + OpenRouterAttributionPolicy.Host + "/api/v1" },
            { "LocalAPI_Ollama", "http://localhost:11434/v1" },
            { "LocalAPI_OpenAI", "http://localhost:1234/v1" },
        };

    internal static string ResolveDefaultEndpoint(string? provider)
    {
        string? defaultEndpoint;
        if (!OpenAiCompatibleDefaultEndpoints.TryGetValue(provider ?? string.Empty, out defaultEndpoint))
        {
            throw new RimLLMException(LLMError.Unknown, $"Unsupported embedding provider: {provider}");
        }
        return defaultEndpoint;
    }

    internal static string GetDefaultEndpointOrEmpty(string? provider)
    {
        return OpenAiCompatibleDefaultEndpoints.TryGetValue(provider ?? string.Empty, out string? defaultEndpoint)
            ? defaultEndpoint
            : string.Empty;
    }

    /// <summary><paramref name="root"/> 已正規化並套用過預設值。</summary>
    internal static OpenAIClientOptions CreateClientOptions(string root)
    {
        var options = new OpenAIClientOptions
        {
            Endpoint = new Uri(root, UriKind.Absolute),
            // 換家由備援鏈負責，不靠 SDK 重試。
            // SDK 預設的 3 次重試會在 ApiTimeout 內退避等待，429 可能被耗到逾時而回報成 Timeout，
            // 也延後切換到備援供應商。
            RetryPolicy = new ClientRetryPolicy(0)
        };
        if (OpenRouterAttributionPolicy.Targets(options.Endpoint))
        {
            options.AddPolicy(OpenRouterAttributionPolicy.Instance, PipelinePosition.PerCall);
        }
        if (TransportOverride != null)
        {
            options.Transport = TransportOverride;
        }
        return options;
    }

    internal static ApiKeyCredential CreateCredential(string apiKey)
    {
        return new ApiKeyCredential(string.IsNullOrEmpty(apiKey) ? PlaceholderApiKey : apiKey);
    }

    internal static PipelineTransport? TransportOverride { get; set; }

    private static readonly char[] SlashTrimChars = ['/'];

    /// <summary>使用者可能直接填入的 embeddings 完整路徑尾段，需收斂回服務根位址。</summary>
    private static readonly string[] EmbeddingPathSuffixes = ["/embeddings", "/api/embed"];

    /// <summary>
    /// SDK 需要的是服務根位址（如 http://localhost:11434/v1），
    /// 因此把使用者可能填入的完整 embeddings 路徑收斂回根位址。
    /// </summary>
    internal static string? NormalizeEmbeddingEndpoint(string? endpoint)
    {
        if (string.IsNullOrWhiteSpace(endpoint)) return null;

        string normalized = endpoint.Trim().TrimEnd(SlashTrimChars);
        string? suffix = EmbeddingPathSuffixes.FirstOrDefault(s => normalized.EndsWith(s, StringComparison.OrdinalIgnoreCase));
        if (suffix != null)
        {
            normalized = normalized.Substring(0, normalized.Length - suffix.Length).TrimEnd(SlashTrimChars);
        }
        return normalized.Length == 0 ? null : normalized;
    }
}
