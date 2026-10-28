using System.IO;
using UnrealBuildTool;

public class NTEXEditor : ModuleRules
{
	public NTEXEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PrivateIncludePaths.Add(Path.Combine(ModuleDirectory, "..", "ThirdParty", "ntex"));
		PrivateDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine", "UnrealEd", "AssetRegistry", "NTEX" });
	}
}
