using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using NUnit.Framework;

namespace RimLLM_Framework.Tests;

/// <summary>
/// lint 測試：模型名稱不得當作 Translate(arg) 的參數。RimWorld 1.7 的 GenText.CapitalizeSentences 會把冒號後的字母大寫，
/// "OpenRouter:nvidia/x:free" 會顯示成 "OpenRouter:Nvidia/x:Free"；改用 RimLLMUIStyle.TranslateVerbatim。
/// </summary>
[TestFixture]
public partial class ModelIdTranslateLintTests
{
    [GeneratedRegex(@"\.Translate\(\s*(?:model(?:Id|Name|Display|BtnLabel)?|entry|_entry)\s*[,)]", RegexOptions.CultureInvariant)]
    private static partial Regex ModelArgumentTranslate { get; }

    [Test]
    public void ModelIdsAreNotPassedToTranslate()
    {
        string root = RimLLMLogLanguageTests.FindSourceRoot();
        var violations = new List<string>();
        foreach (string file in Directory.EnumerateFiles(root, "*.cs", SearchOption.AllDirectories))
        {
            string relative = Path.GetRelativePath(root, file);
            if (relative.StartsWith("obj" + Path.DirectorySeparatorChar) || relative.StartsWith("bin" + Path.DirectorySeparatorChar))
            {
                continue;
            }

            string source = File.ReadAllText(file);
            foreach (Match match in ModelArgumentTranslate.Matches(source))
            {
                int line = source.Substring(0, match.Index).Split('\n').Length;
                violations.Add(string.Create(CultureInfo.InvariantCulture, $"{relative}:{line}"));
            }
        }

        Assert.That(violations, Is.Empty, "模型名稱改用 RimLLMUIStyle.TranslateVerbatim，避免冒號後被改成大寫。");
    }
}
