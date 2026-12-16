using System;
using System.Collections.Concurrent;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using NUnit.Framework;
using NUnit.Framework.Legacy;
using RimLLM.Core;

namespace RimLLM.Tests;

[TestFixture]
public sealed class SecureKeyStoreTests
{
    private string _directory;

    [SetUp]
    public void SetUp() => _directory = Directory.CreateTempSubdirectory("RimLLMKeyringTest_").FullName;

    [TearDown]
    public void TearDown() => Directory.Delete(_directory, recursive: true);

    [Test]
    public void KeyringKeySurvivesReloadWithoutWritingTheSecretToDisk()
    {
        var store = new MemorySecretStore();
        string path = Path.Combine(_directory, "key.dat");
        byte[] first = RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store);
        byte[] second = RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store);

        CollectionAssert.AreEqual(first, second);
        ClassicAssert.AreEqual(32, first.Length);
        ClassicAssert.AreEqual(1, store.Writes);
        string reference = File.ReadAllText(path);
        ClassicAssert.IsTrue(reference.StartsWith("keyring:", StringComparison.Ordinal));
        ClassicAssert.IsFalse(reference.Contains(Convert.ToBase64String(first), StringComparison.Ordinal));
        ClassicAssert.AreEqual(40, new FileInfo(path).Length);
    }

    /// <summary>專案改名前寫出的金鑰檔與密文必須仍能讀取；這些字串是儲存格式的一部分，不隨專案名稱變動。</summary>
    [Test]
    [Platform("Win")]
    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    public void KeyFileAndCiphertextWrittenBeforeTheRenameStillDecrypt()
    {
        byte[] key = RandomNumberGenerator.GetBytes(32);
        string path = Path.Combine(_directory, "key.dat");
        File.WriteAllBytes(path, ProtectedData.Protect(key, "GreenMushroom.RimLLMFramework"u8.ToArray(), DataProtectionScope.CurrentUser));

        using Aes aes = Aes.Create();
        aes.Key = key;
        byte[] payload = [.. aes.IV, .. aes.EncryptCbc("sk-before-rename"u8, aes.IV)];
        byte[] macKey = HMACSHA256.HashData(key, "RimLLM Framework secure storage v3"u8);
        string cipherText = "v3:" + Convert.ToBase64String([.. payload, .. HMACSHA256.HashData(macKey, payload)]);

        EncryptionUtility.ResetSecureKeyForTests();
        EncryptionUtility.SecureKeyPathResolver = () => path;
        try
        {
            ClassicAssert.AreEqual("sk-before-rename", EncryptionUtility.Decrypt(cipherText));
            ClassicAssert.AreEqual("sk-new", EncryptionUtility.Decrypt(EncryptionUtility.Encrypt("sk-new")));
        }
        finally
        {
            EncryptionUtility.ResetSecureKeyForTests();
        }
    }

    [Test]
    public void LostSecretIsNotReplacedWithAnUnrelatedKey()
    {
        var store = new MemorySecretStore();
        string path = Path.Combine(_directory, "key.dat");
        RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store);
        string reference = File.ReadAllText(path);
        store.Items.Clear();

        Assert.Throws<CryptographicException>(() => RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store));
        ClassicAssert.AreEqual(1, store.Writes);
        ClassicAssert.AreEqual(reference, File.ReadAllText(path));
    }

    [TestCase("invalid")]
    [TestCase("keyring:invalid")]
    public void InvalidReferenceIsRejectedWithoutCreatingAnotherSecret(string reference)
    {
        var store = new MemorySecretStore();
        string path = Path.Combine(_directory, "key.dat");
        File.WriteAllText(path, reference);

        Assert.Throws<CryptographicException>(() => RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store));
        ClassicAssert.AreEqual(0, store.Writes);
        ClassicAssert.AreEqual(reference, File.ReadAllText(path));
    }

    [Test]
    public void FailedKeyringWriteDoesNotPublishAReferenceOrPlaintextFallback()
    {
        var store = new MemorySecretStore { FailWrites = true };
        string path = Path.Combine(_directory, "key.dat");

        Assert.Throws<CryptographicException>(() => RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store));
        ClassicAssert.IsFalse(File.Exists(path));
        ClassicAssert.IsEmpty(Directory.GetFiles(_directory, "*.tmp"));
    }

    [Test]
    public async Task ConcurrentCreatorsPublishOneSecretAndUseTheSameKey()
    {
        var store = new MemorySecretStore();
        string path = Path.Combine(_directory, "key.dat");
        var results = await Task.WhenAll(Enumerable.Range(0, 8)
            .Select(_ => Task.Run(() => RimLLMSecureKeyStore.LoadOrCreateKeyring(path, store))));

        ClassicAssert.AreEqual(1, store.Writes);
        foreach (byte[] result in results) CollectionAssert.AreEqual(results[0], result);
    }

    private sealed class MemorySecretStore : ISecretStore
    {
        public ConcurrentDictionary<string, byte[]> Items { get; } = new();
        private int _writes;
        public int Writes => _writes;
        public bool FailWrites { get; init; }

        public byte[] Read(string account) => Items.TryGetValue(account, out byte[] value) ? [.. value] : null;
        public void Write(string account, byte[] key)
        {
            if (FailWrites) throw new CryptographicException("Simulated unavailable keyring.");
            Items[account] = [.. key];
            Interlocked.Increment(ref _writes);
        }
        public void Delete(string account) => Items.TryRemove(account, out _);
    }
}
