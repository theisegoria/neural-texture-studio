#pragma once

#include "CoreMinimal.h"
#include "Factories/Factory.h"
#include "NTEXFactory.generated.h"

/** Imports .ntex neural textures: decodes every texel on the CPU (all cores) into one UTexture2D
 *  per channel with the full mip chain, saved next to a UNTEXAsset that lists them. */
UCLASS()
class UNTEXFactory : public UFactory
{
	GENERATED_BODY()

public:
	UNTEXFactory();

	virtual UObject* FactoryCreateBinary(UClass* InClass, UObject* InParent, FName InName, EObjectFlags Flags,
		UObject* Context, const TCHAR* Type, const uint8*& Buffer, const uint8* BufferEnd, FFeedbackContext* Warn) override;
};
