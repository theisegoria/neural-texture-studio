#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "ShaderCore.h"

class FNTEXShadersModule : public IModuleInterface
{
public:
	virtual void StartupModule() override
	{
		const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("NTEX"));
		if (Plugin.IsValid())
		{
			// Shaders include it as #include "/Plugin/NTEX/Private/NTEX.ush".
			AddShaderSourceDirectoryMapping(TEXT("/Plugin/NTEX"), FPaths::Combine(Plugin->GetBaseDir(), TEXT("Shaders")));
		}
	}
};

IMPLEMENT_MODULE(FNTEXShadersModule, NTEXShaders)
