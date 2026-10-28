#pragma once

#include "CoreMinimal.h"
#include "Engine/Texture2D.h"
#include "UObject/Object.h"
#include "NTEXAsset.generated.h"

/** One channel of a .ntex file (see NTEX_FORMAT.md for the role and encoding codes). */
USTRUCT(BlueprintType)
struct NTEX_API FNTEXChannelTexture
{
	GENERATED_BODY()

	/** 0 albedo, 1 normal, 2 roughness, 3 ambient occlusion, 4 height, 5 metallic, 6 emissive, 7 bent normal, 8 cavity. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 Role = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 Components = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 FirstOutput = 0;

	/** 0 linear, 1 sRGB, 2 unit vector. */
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 Encoding = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	TObjectPtr<UTexture2D> Texture;
};

/** What importing a .ntex file produces: one ordinary UTexture2D per channel (saved as sibling
 *  assets named <File>_<Role>), plus optionally the unchanged file bytes for NTEX.ush. */
UCLASS(BlueprintType)
class NTEX_API UNTEXAsset : public UObject
{
	GENERATED_BODY()

public:
	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	FString MaterialName;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 Size = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	int32 TrainedMips = 0;

	UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "NTEX")
	TArray<FNTEXChannelTexture> Channels;

	/** The unchanged .ntex file, for upload as a ByteAddressBuffer read by NTEX.ush. Empty unless
	 *  the console variable ntex.KeepFileBytes was 1 at import time. */
	UPROPERTY()
	TArray<uint8> FileBytes;

	/** Original file, for reimport. */
	UPROPERTY(VisibleAnywhere, Category = "NTEX")
	FString SourceFile;

	UFUNCTION(BlueprintPure, Category = "NTEX")
	UTexture2D* GetTexture(int32 InRole) const
	{
		for (const FNTEXChannelTexture& Channel : Channels)
		{
			if (Channel.Role == InRole)
			{
				return Channel.Texture;
			}
		}
		return nullptr;
	}
};
