#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RilProbe, "RilProbe");

#if PLATFORM_MAC && WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "Misc/AutomationTest.h"
#include "Private/unreal/OelInstrument.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FOelInstrumentPixelsTest, "OEL.RIL.InstrumentPixels",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FOelInstrumentPixelsTest::RunTest(const FString&) {
    TArray<FColor> Pixels;
    Pixels.Init(FColor::Black, 8 * 8);
    Pixels[0] = FColor::Red;
    Pixels[3 * 8 + 3] = FColor::Red;
    Pixels[4] = FColor::Green;
    Pixels[4 * 8] = FColor::Blue;
    Pixels.Last() = FColor::White;
    TArray<uint8> RGB;
    FOelInstrument::AppendRGB(Pixels, 8, 4, RGB);
    const TArray<uint8> Expected{31,0,0, 0,15,0, 0,0,15, 15,15,15};
    TestTrue(TEXT("Subpixel coverage stays in its own row and channel"), RGB == Expected);
    RGB.Reset();
    FOelInstrument::AppendRGB(Pixels, 8, 1, RGB);
    TestTrue(TEXT("Native sampling preserves RGB order and dimensions"),
             RGB.Num() == 192 && RGB[0] == 255 && RGB[13] == 255 && RGB[98] == 255 && RGB.Last() == 255);
    return true;
}
#endif
