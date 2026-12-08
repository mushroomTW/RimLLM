using Microsoft.Extensions.AI;
using UnityEngine;
using Verse;

namespace RimLLM_Framework.Mod;

/// <summary>勾選某個模型允許送出的思考強度；取消勾選即停用，改送最接近的已勾選強度。</summary>
internal sealed class Dialog_ReasoningEfforts : Window
{
    private static readonly ReasoningEffort[] Efforts =
        [ReasoningEffort.None, ReasoningEffort.Low, ReasoningEffort.Medium, ReasoningEffort.High, ReasoningEffort.ExtraHigh];

    private readonly string _entry;
    private bool _changed;

    public override Vector2 InitialSize => new(460f, 280f);

    public Dialog_ReasoningEfforts(string entry)
    {
        _entry = entry;
        doCloseX = true;
        closeOnClickedOutside = true;
        absorbInputAroundWindow = true;
    }

    public override void DoWindowContents(Rect inRect)
    {
        var settings = RimLLMFrameworkMod.Settings;
        var listing = new Listing_Standard();
        listing.Begin(inRect);
        listing.Label(RimLLMUIStyle.TranslateVerbatim("RimLLM_EffortDialogTitle", _entry));
        RimLLMUIStyle.DrawHint(listing, "RimLLM_EffortFilterTooltip".Translate());
        listing.Gap(6f);

        int mask = settings.GetDisabledReasoningEffortMask(_entry);
        foreach (ReasoningEffort effort in Efforts)
        {
            bool allowed = (mask & (1 << (int)effort)) == 0;
            bool before = allowed;
            listing.CheckboxLabeled($"RimLLM_ReasoningEffort_{effort}".Translate(), ref allowed);
            if (allowed != before)
            {
                settings.SetReasoningEffortDisabled(_entry, effort, !allowed);
                _changed = true;
            }
        }
        listing.End();
    }

    public override void PostClose()
    {
        base.PostClose();
        if (_changed) RimLLMFrameworkMod.Settings.Write();
    }
}
