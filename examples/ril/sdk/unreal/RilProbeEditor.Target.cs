using UnrealBuildTool;
public class RilProbeEditorTarget : TargetRules {
    public RilProbeEditorTarget(TargetInfo target) : base(target) {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        ExtraModuleNames.Add("RilProbe");
    }
}
