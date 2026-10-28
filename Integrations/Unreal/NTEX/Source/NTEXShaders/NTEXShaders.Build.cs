using UnrealBuildTool;

// Registers the plugin's Shaders folder as /Plugin/NTEX. It has to load at PostConfigInit, before
// shaders compile, so it holds no UObjects.
public class NTEXShaders : ModuleRules
{
	public NTEXShaders(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PrivateDependencyModuleNames.AddRange(new string[] { "Core", "Projects", "RenderCore" });
	}
}
