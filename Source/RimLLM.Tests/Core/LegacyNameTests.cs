using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using NUnit.Framework;

namespace RimLLM.Tests;

/// <summary>lint 測試：專案已改名為 RimLLM，舊名稱不得再出現在原始碼、中繼資料與文件。</summary>
[TestFixture]
public partial class LegacyNameTests
{
    private static readonly string[] Extensions =
        [".cs", ".csproj", ".props", ".targets", ".slnx", ".xml", ".md", ".txt", ".ps1", ".sh"];

    [GeneratedRegex("RimLLM(?:[ _-]|%20)?Framework", RegexOptions.CultureInvariant | RegexOptions.IgnoreCase | RegexOptions.ExplicitCapture)]
    private static partial Regex LegacyName { get; }

    /// <summary>不能跟著改名的字串：既有金鑰的識別碼（見 SecureKeyStoreTests），以及 repo 改名前後都有效的網址。</summary>
    private static readonly string[] Allowed =
    [
        "\"GreenMushroom.RimLLMFramework\"",
        "\"RimLLM Framework secure storage v3\"u8",
        "https://github.com/mushroomTW/RimLLM-Framework"
    ];

    [TestCase("About")]
    [TestCase("Documentation")]
    [TestCase("Languages")]
    [TestCase("Source")]
    [TestCase(".githooks")]
    public void LegacyNameIsNotUsed(string folder)
    {
        string root = FindRepositoryRoot();
        AssertNoLegacyName(root, Directory.EnumerateFiles(Path.Combine(root, folder), "*", SearchOption.AllDirectories)
            .Select(file => Path.GetRelativePath(root, file))
            .Where(IsChecked));
    }

    [Test]
    public void LegacyNameIsNotUsedInRootFiles()
    {
        string root = FindRepositoryRoot();
        AssertNoLegacyName(root, Directory.EnumerateFiles(root).Select(file => Path.GetRelativePath(root, file)));
    }

    private static void AssertNoLegacyName(string root, IEnumerable<string> files)
    {
        List<string> violations = files
            .Where(relative => LegacyName.IsMatch(relative) || LegacyName.IsMatch(ReadWithoutAllowed(Path.Combine(root, relative))))
            .ToList();

        Assert.That(violations, Is.Empty, "專案名稱是 RimLLM，請移除舊名稱。");
    }

    private static string ReadWithoutAllowed(string file) =>
        Allowed.Aggregate(File.ReadAllText(file), (text, allowed) => text.Replace(allowed, string.Empty, System.StringComparison.Ordinal));

    private static bool IsChecked(string relative)
    {
        string[] parts = relative.Split(Path.DirectorySeparatorChar);
        // 建置產物含本機資料夾路徑；decisions.md 是歷史紀錄，須能寫出舊名稱。
        return !parts.Any(part => part is "obj" or "bin" or ".vs" or "Configs")
            && parts[^1] is not ("decisions.md" or "LegacyNameTests.cs")
            && (parts[0] == ".githooks" || Extensions.Contains(Path.GetExtension(relative)));
    }

    private static string FindRepositoryRoot([CallerFilePath] string thisFile = "") =>
        Path.GetFullPath(Path.Combine(Path.GetDirectoryName(thisFile), "..", "..", ".."));
}
