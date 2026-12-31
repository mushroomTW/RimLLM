using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using NUnit.Framework;

namespace RimLLM.Tests;

/// <summary>
/// lint 測試：下層資料夾的程式碼不得引用上層宣告的型別，避免模組之間又長出循環相依。
/// </summary>
[TestFixture]
public partial class LayerDependencyTests
{
    // 逐字字串與原始字串要排在一般字串前面，否則會從中間切開。
    [GeneratedRegex("""
        //[^\n]*|/\*.*?\*/|\"{3}.*?\"{3}|\$?@\$?"(?:""|[^"])*"|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])+'
        """, RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture | RegexOptions.Singleline)]
    private static partial Regex CommentOrLiteral { get; }

    [GeneratedRegex(@"\b(?:class|struct|interface|enum|record(?:\s+(?:class|struct))?)\s+(?<name>[A-Z]\w+)",
        RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture)]
    private static partial Regex TypeDeclaration { get; }

    [GeneratedRegex(@"\b[A-Z]\w+", RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture)]
    private static partial Regex Identifier { get; }

    [TestCase("Core", "Providers", "Manager", "Compat", "Mod")]
    [TestCase("Providers", "Manager", "Compat", "Mod")]
    [TestCase("Api", "Compat", "Mod")]
    [TestCase("Manager", "Compat", "Mod")]
    [TestCase("Compat", "Mod")]
    public void LowerLayerDoesNotReferenceUpperLayers(string layer, params string[] forbiddenLayers)
    {
        string root = RimLLMLogLanguageTests.FindSourceRoot();
        var forbidden = forbiddenLayers
            .SelectMany(upper => ReadCode(root, upper))
            .SelectMany(file => TypeDeclaration.Matches(file.Code).Select(match => match.Groups["name"].Value))
            .ToHashSet(StringComparer.Ordinal);
        Assert.That(forbidden, Is.Not.Empty);

        List<(string File, string Code)> sources = [.. ReadCode(root, layer)];
        Assert.That(sources, Is.Not.Empty);
        var violations = sources
            .SelectMany(file => Identifier.Matches(file.Code)
                .Select(match => match.Value)
                .Where(forbidden.Contains)
                .Distinct(StringComparer.Ordinal)
                .Select(type => $"{file.File} -> {type}"))
            .ToList();

        Assert.That(violations, Is.Empty,
            $"{layer} 不得引用上層（{string.Join('、', forbiddenLayers)}）的型別；共用的部分移到 Core 或 Providers。");
    }

    /// <summary>Api 資料夾也放每一層共用的契約型別（錯誤、選項、設定介面），所以只擋對外門面。</summary>
    [Test]
    public void ManagerDoesNotKnowTheFacade()
    {
        string[] facade = ["RimLLMProvider", "RimLLMClientExtensions", "RimLLMEmbeddingClient", "RimLLMDecisionClient", "RimWorldFunctionInvoker"];

        var violations = ReadCode(RimLLMLogLanguageTests.FindSourceRoot(), "Manager")
            .SelectMany(file => Identifier.Matches(file.Code)
                .Select(match => match.Value)
                .Where(facade.Contains)
                .Select(type => $"{file.File} -> {type}"))
            .ToList();

        Assert.That(violations, Is.Empty, "門面負責建立給 Mod 用的 client，Manager 只提供執行能力。");
    }

    [Test]
    public void ManagerDoesNotReferenceGameApi()
    {
        var gameApi = new Regex(@"\busing\s+(static\s+)?(RimWorld|Verse|UnityEngine)\b|\b(RimWorld|Verse|UnityEngine)\.[A-Z]",
            RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture);

        var violations = ReadCode(RimLLMLogLanguageTests.FindSourceRoot(), "Manager")
            .Where(file => gameApi.IsMatch(file.Code))
            .Select(file => file.File)
            .ToList();

        Assert.That(violations, Is.Empty, "Manager 層不得直接呼叫遊戲 API，請改以回呼從 Mod 層注入。");
    }

    [Test]
    public void CommentsAndLiteralsAreIgnored()
    {
        string[] expected = ["Keep", "Tail", "End"];
        const string Source = "Keep(\"In \\\" string\"); // InComment\n/* InBlock */ Tail(@\"C:\\\"); End();";

        string code = CommentOrLiteral.Replace(Source, " ");

        Assert.That(Identifier.Matches(code).Select(match => match.Value), Is.EqualTo(expected));
    }

    private static IEnumerable<(string File, string Code)> ReadCode(string root, string layer)
    {
        return Directory.EnumerateFiles(Path.Combine(root, layer), "*.cs", SearchOption.AllDirectories)
            .Select(file => (Path.GetRelativePath(root, file), CommentOrLiteral.Replace(File.ReadAllText(file), " ")));
    }
}
