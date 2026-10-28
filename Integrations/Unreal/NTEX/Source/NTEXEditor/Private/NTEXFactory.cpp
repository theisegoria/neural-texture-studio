#include "NTEXFactory.h"

#include "AssetRegistry/AssetRegistryModule.h"
#include "Async/ParallelFor.h"
#include "Editor.h"
#include "Engine/Texture2D.h"
#include "HAL/IConsoleManager.h"
#include "Misc/FeedbackContext.h"
#include "Misc/PackageName.h"
#include "Containers/StringConv.h"
#include "NTEXAsset.h"
#include "Subsystems/ImportSubsystem.h"
#include "UObject/Package.h"

THIRD_PARTY_INCLUDES_START
#include "ntex_decoder.h"
THIRD_PARTY_INCLUDES_END
#include "NTEXDecodeCore.h"

#include UE_INLINE_GENERATED_CPP_BY_NAME(NTEXFactory)

static TAutoConsoleVariable<int32> CVarNTEXFlipGreen(
	TEXT("ntex.FlipGreen"), 1,
	TEXT("1 (default): convert .ntex normals (OpenGL +Y) to Unreal's DirectX -Y convention on import. 0: keep +Y."));

static TAutoConsoleVariable<int32> CVarNTEXKeepFileBytes(
	TEXT("ntex.KeepFileBytes"), 0,
	TEXT("1: store the unchanged .ntex bytes in the imported UNTEXAsset, for sample-time decoding with NTEX.ush."));

namespace
{
const TCHAR* RoleName(int32 Role)
{
	static const TCHAR* Names[] = {TEXT("Albedo"), TEXT("Normal"), TEXT("Roughness"), TEXT("AmbientOcclusion"), TEXT("Height"),
		TEXT("Metallic"), TEXT("Emissive"), TEXT("BentNormal"), TEXT("Cavity")};
	return Role >= 0 && Role < static_cast<int32>(UE_ARRAY_COUNT(Names)) ? Names[Role] : TEXT("Unknown");
}

const TCHAR* ErrorText(int32 Error)
{
	switch (Error)
	{
	case NTEX_ERROR_MAGIC: return TEXT("not a .ntex file");
	case NTEX_ERROR_VERSION: return TEXT("unsupported major version");
	case NTEX_ERROR_TRUNCATED: return TEXT("file is truncated");
	case NTEX_ERROR_MALFORMED: return TEXT("file is malformed");
	case NTEX_ERROR_CHECKSUM: return TEXT("CRC-32 mismatch (damaged file)");
	case NTEX_ERROR_ALIGNMENT: return TEXT("buffer is not 4-byte aligned");
	default: return TEXT("unknown error");
	}
}
} // namespace

UNTEXFactory::UNTEXFactory()
{
	SupportedClass = UNTEXAsset::StaticClass();
	bCreateNew = false;
	bEditorImport = true;
	bText = false;
	Formats.Add(TEXT("ntex;NTEX neural texture"));
}

UObject* UNTEXFactory::FactoryCreateBinary(UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
	UObject* Context, const TCHAR* Type, const uint8*& Buffer, const uint8* BufferEnd, FFeedbackContext* Warn)
{
	UImportSubsystem* ImportSubsystem = GEditor->GetEditorSubsystem<UImportSubsystem>();
	ImportSubsystem->BroadcastAssetPreImport(this, InClass, InParent, InName, Type);

	// ntex_parse needs a 4-byte aligned buffer; TArray storage is at least 16-byte aligned.
	TArray<uint8> Bytes(Buffer, static_cast<int32>(BufferEnd - Buffer));
	ntex_model Model;
	const int Error = ntex_parse(Bytes.GetData(), static_cast<size_t>(Bytes.Num()), &Model);
	if (Error != NTEX_OK)
	{
		Warn->Logf(ELogVerbosity::Error, TEXT("NTEX import of %s failed: %s"), *InName.ToString(), ErrorText(Error));
		ImportSubsystem->BroadcastAssetPostImport(this, nullptr);
		return nullptr;
	}

	const std::vector<std::vector<float>> Chain = NTEXCore::DecodeChain(Model, [](int32 Rows, auto&& Body)
	{
		ParallelFor(Rows, [&Body](int32 Row) { Body(Row); });
	});

	UNTEXAsset* Asset = NewObject<UNTEXAsset>(InParent, InClass, InName, Flags);
	const FUTF8ToTCHAR Name(Model.name, static_cast<int32>(Model.name_length));
	Asset->MaterialName = FString(FStringView(Name.Get(), Name.Length()));
	Asset->Size = static_cast<int32>(Model.size);
	Asset->TrainedMips = static_cast<int32>(Model.mips);
	Asset->SourceFile = GetCurrentFilename();
	Asset->Channels.Reset();
	if (CVarNTEXKeepFileBytes.GetValueOnGameThread() != 0)
	{
		Asset->FileBytes = Bytes;
	}
	else
	{
		Asset->FileBytes.Reset();
	}

	const bool bFlipGreen = CVarNTEXFlipGreen.GetValueOnGameThread() != 0;
	const FString PackagePath = FPackageName::GetLongPackagePath(InParent->GetOutermost()->GetName());

	for (uint32 C = 0; C < Model.channel_count; ++C)
	{
		const ntex_channel& Channel = Model.channels[C];
		const NTEXCore::FChannelMips Mips = NTEXCore::BuildChannel(Model, Chain, Channel, bFlipGreen);

		const FString TextureName = FString::Printf(TEXT("%s_%s"), *InName.ToString(), RoleName(Channel.role));
		UPackage* Package = CreatePackage(*(PackagePath / TextureName));
		Package->FullyLoad();
		UTexture2D* Texture = FindObject<UTexture2D>(Package, *TextureName);
		const bool bCreated = Texture == nullptr;
		if (bCreated)
		{
			Texture = NewObject<UTexture2D>(Package, *TextureName, RF_Public | RF_Standalone | RF_Transactional);
		}
		Texture->PreEditChange(nullptr);

		const ETextureSourceFormat SourceFormat = Mips.Format == NTEXCore::EFormat::BGRA8 ? TSF_BGRA8
			: (Mips.Format == NTEXCore::EFormat::G16 ? TSF_G16 : TSF_G8);
		Texture->Source.Init(static_cast<int32>(Model.size), static_cast<int32>(Model.size), 1, Mips.NumMips, SourceFormat, Mips.Bytes.data());
		Texture->MipGenSettings = TMGS_LeaveExistingMips;   // keep the decoded mips
		Texture->AddressX = TA_Wrap;
		Texture->AddressY = TA_Wrap;
		if (Channel.encoding == NTEX_ENCODING_SRGB)
		{
			Texture->SRGB = true;
			Texture->CompressionSettings = TC_Default;
		}
		else if (Channel.encoding == NTEX_ENCODING_UNIT_VECTOR)
		{
			Texture->SRGB = false;
			Texture->CompressionSettings = TC_Normalmap;
			Texture->LODGroup = TEXTUREGROUP_WorldNormalMap;
		}
		else
		{
			Texture->SRGB = false;
			// Uncompressed G8 / G16. Switch to "Alpha (BC4)" in the texture editor to trade precision for memory.
			Texture->CompressionSettings = TC_Grayscale;
		}
		Texture->PostEditChange();
		Texture->MarkPackageDirty();
		if (bCreated)
		{
			FAssetRegistryModule::AssetCreated(Texture);
		}

		FNTEXChannelTexture Entry;
		Entry.Role = Channel.role;
		Entry.Components = Channel.components;
		Entry.FirstOutput = Channel.first_output;
		Entry.Encoding = Channel.encoding;
		Entry.Texture = Texture;
		Asset->Channels.Add(Entry);
	}

	ImportSubsystem->BroadcastAssetPostImport(this, Asset);
	return Asset;
}
