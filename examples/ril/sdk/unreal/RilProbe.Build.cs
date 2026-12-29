using UnrealBuildTool;
public class RilProbe : ModuleRules {
    public RilProbe(ReadOnlyTargetRules target) : base(target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        bEnableExceptions = true;
        PublicDependencyModuleNames.AddRange(new[] {"Core", "CoreUObject", "Engine"});
        PrivateDependencyModuleNames.AddRange(new[] {"Json", "RenderCore", "RHI"});
        AddEngineThirdPartyPrivateStaticDependencies(target, "OpenSSL");
        if (target.bBuildEditor) PrivateDependencyModuleNames.Add("UnrealEd");
    }
}
