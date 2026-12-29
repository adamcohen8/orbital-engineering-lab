#pragma once
// Experimental game-thread adapter. Use an isolated capture scene and owned actors.
#include "CoreMinimal.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Math/RotationMatrix.h"
#include "HAL/FileManager.h"
THIRD_PARTY_INCLUDES_START
#include <openssl/sha.h>
THIRD_PARTY_INCLUDES_END

class FOelInstrument {
    friend class FOelInstrumentPixelsTest;

    // Average each sensor pixel independently. Keep row order and hash only
    // the delivered RGB bytes, regardless of the render target resolution.
    static void AppendRGB(const TArray<FColor>& Pixels, int32 Width, int32 SamplesPerAxis,
                          TArray<uint8>& Data) {
        const int32 Count = SamplesPerAxis * SamplesPerAxis;
        Data.Reserve(Data.Num() + 3 * (Pixels.Num() / Count));
        if (SamplesPerAxis == 1) {
            for (const FColor& P : Pixels) {
                Data.Add(P.R); Data.Add(P.G); Data.Add(P.B);
            }
            return;
        }
        for (int32 Row = 0; Row < Pixels.Num(); Row += Width * SamplesPerAxis) {
            for (int32 X = 0; X < Width; X += SamplesPerAxis) {
                int32 Red = 0, Green = 0, Blue = 0;
                for (int32 J = 0; J < SamplesPerAxis; ++J) {
                    for (int32 I = 0; I < SamplesPerAxis; ++I) {
                        const FColor& P = Pixels[Row + J * Width + X + I];
                        Red += P.R; Green += P.G; Blue += P.B;
                    }
                }
                Data.Add(uint8(Red / Count)); Data.Add(uint8(Green / Count)); Data.Add(uint8(Blue / Count));
            }
        }
    }

    FString Directory;
    FString Scene;
    FString Path(const TCHAR* Name) const { return FPaths::Combine(Directory, Name); }
    bool Publish(const TCHAR* Name, const TArray<uint8>& Data) const {
        const FString File = Path(Name);
        const FString Tmp = File + TEXT(".tmp");
        return FFileHelper::SaveArrayToFile(Data, *Tmp) &&
               IFileManager::Get().Move(*File, *Tmp, false);
    }
public:
    // Directory must be the owner's new local mailbox. Only advertise a loaded scene.
    bool Open(const FString& InDirectory, const FString& LoadedScene) {
        if (InDirectory.IsEmpty() || LoadedScene.IsEmpty() || LoadedScene.Len() > 96) return false;
        for (TCHAR C : LoadedScene)
            if (!FChar::IsAlnum(C) && C != '_' && C != '-' && C != '.') return false;
        Directory = InDirectory;
        Scene = LoadedScene;
        FString Hello = FString::Printf(TEXT("{\"v\":\"oel.ril.instrument.v1\",\"provider\":\"unreal\",")
            TEXT("\"scenes\":[\"%s\"],\"encoding\":\"rgb8\",\"max_pixels\":76800}"), *Scene);
        FTCHARToUTF8 Text(*Hello);
        TArray<uint8> Data;
        Data.Append(reinterpret_cast<const uint8*>(Text.Get()), Text.Length());
        return Publish(TEXT("hello"), Data);
    }

    // False ends this channel. Poll once per game tick. Configure a fixed exposure,
    // RGB8 render target and matching clipping planes before opening the link.
    // For small landmarks use a 4x wider and taller target and pass 4.
    bool Poll(USceneCaptureComponent2D& Camera, USceneComponent& Target,
              USceneComponent& Shutter, double NearM, double FarM, int32 SamplesPerAxis = 1) {
        auto& Files = IFileManager::Get();
        if (!IsInGameThread() || Directory.IsEmpty() || Files.FileExists(*Path(TEXT("stop")))) return false;
        const FString File = Path(TEXT("request"));
        if (!Files.FileExists(*File)) return true;
        FString Text;
        if (Files.FileSize(*File) > 16384 || !FFileHelper::LoadFileToString(Text, *File) ||
            !Files.Delete(*File)) return false;
        TSharedPtr<FJsonObject> R;
        auto Reader = TJsonReaderFactory<>::Create(Text);
        if (!FJsonSerializer::Deserialize(Reader, R) || !R.IsValid()) return false;
        UTextureRenderTarget2D* Buffer = Camera.TextureTarget;
        if (!Buffer || (SamplesPerAxis != 1 && SamplesPerAxis != 4) ||
            Buffer->SizeX <= 0 || Buffer->SizeY <= 0 ||
            Buffer->SizeX % SamplesPerAxis || Buffer->SizeY % SamplesPerAxis) return false;
        const int32 Width = Buffer->SizeX / SamplesPerAxis;
        const int32 Height = Buffer->SizeY / SamplesPerAxis;
        if (int64(Width) * Height > 76800 ||
            R->GetStringField(TEXT("v")) != TEXT("oel.ril.instrument.v1") ||
            R->GetStringField(TEXT("encoding")) != TEXT("rgb8") ||
            R->GetStringField(TEXT("scene")) != Scene ||
            R->GetNumberField(TEXT("width")) != Width ||
            R->GetNumberField(TEXT("height")) != Height ||
            R->GetNumberField(TEXT("near_m")) != NearM || R->GetNumberField(TEXT("far_m")) != FarM)
            return false;
        const auto& M = R->GetArrayField(TEXT("matrix"));
        const FString Key = R->GetStringField(TEXT("key"));
        const double Focal = R->GetNumberField(TEXT("focal_px"));
        if (M.Num() != 12 || Key.Len() != 64 || Focal <= 0) return false;
        // Both the local model and sensor use Unreal forward/right/up in centimetres.
        auto Column = [&M](int32 I) {
            return FVector(M[8+I]->AsNumber(), M[I]->AsNumber(), -M[4+I]->AsNumber());
        };
        const FTransform Local(FRotationMatrix::MakeFromXY(Column(2), Column(0)).ToQuat(), Column(3)*100.);
        Target.SetWorldTransform(Local * Camera.GetComponentTransform());
        bool Covered = false;
        R->TryGetBoolField(TEXT("occluded"), Covered);
        Shutter.SetVisibility(Covered, true);
        Camera.FOVAngle = float(FMath::RadiansToDegrees(2.0 * FMath::Atan(Width / (2.0 * Focal))));
        Camera.bCaptureEveryFrame = false;
        Camera.bCaptureOnMovement = false;
        Camera.CaptureScene();
        TArray<FColor> Pixels;
        auto* Resource = Buffer->GameThread_GetRenderTargetResource();
        if (!Resource || !Resource->ReadPixels(Pixels) || Pixels.Num() != Buffer->SizeX * Buffer->SizeY)
            return false;
        TArray<uint8> Data;
        Data.SetNumUninitialized(128);
        AppendRGB(Pixels, Buffer->SizeX, SamplesPerAxis, Data);
        uint8 Hash[SHA256_DIGEST_LENGTH];
        SHA256(Data.GetData()+128, Data.Num()-128, Hash);
        FTCHARToUTF8 Header(*(Key + BytesToHex(Hash, SHA256_DIGEST_LENGTH).ToLower()));
        if (Header.Length() != 128) return false;
        FMemory::Memcpy(Data.GetData(), Header.Get(), 128);
        return Publish(TEXT("response"), Data);
    }
};
