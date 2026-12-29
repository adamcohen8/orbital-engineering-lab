#include "OelDockComponent.h"
#include "GameFramework/Actor.h"
#include "Async/Async.h"

#if PLATFORM_MAC
#include "../cpp/worker.hpp"
class FOelSession {
public:
    oel::Worker Game;
    explicit FOelSession(const FString& Path) : Game(TCHAR_TO_UTF8(*Path)) {}
};

static FTransform OelLocalPose(const oel::Frame& Sample) {
    const auto& P=Sample.m;
    const auto& Q=Sample.bn;
    // ECI +Y becomes local -Y. Reflect both bases, convert metres to cm.
    return FTransform(FQuat(-Q[1],Q[2],-Q[3],Q[0]), FVector(P[0],-P[1],P[2])*100.0);
}
#endif

#if PLATFORM_MAC
using FOelHandle = TSharedPtr<FOelSession, ESPMode::ThreadSafe>;

static void OelRetire(FOelHandle Handle) {
    // A final reference can close pipes and wait for a child to exit.
    if (Handle) {
        Async(EAsyncExecution::ThreadPool, [Old = MoveTemp(Handle)]() mutable { Old.Reset(); });
    }
}
#endif

bool UOelDockComponent::RequestAdvance(const FString& Action) {
#if PLATFORM_MAC
    if (!IsInGameThread() || Pending || Stopped || !GetOwner() || !GetOwner()->GetRootComponent()) return false;
    if (!Session && !Action.IsEmpty()) return false; // Require a fresh baseline after failure.
    Pending = true;
    TWeakObjectPtr<UOelDockComponent> Target(this);
    Async(EAsyncExecution::ThreadPool,
        [Target, Path = Worker.FilePath, Action, Handle = MoveTemp(Session)]() mutable {
            FTransform Pose = FTransform::Identity;
            FString Result;
            try {
                if (!Handle) Handle = MakeShared<FOelSession, ESPMode::ThreadSafe>(Path);
                const auto& Sample = Action.IsEmpty() ? Handle->Game.frame() : Handle->Game.step(TCHAR_TO_UTF8(*Action));
                Pose = OelLocalPose(Sample);
                Result = UTF8_TO_TCHAR(Sample.receipt.c_str());
            } catch (const std::exception&) {
                Handle.Reset();
                Result = TEXT("closed");
            }
            AsyncTask(ENamedThreads::GameThread, [Target, Handle = MoveTemp(Handle), Pose, Result]() mutable {
                auto* Component = Target.Get();
                if (!Component || Component->Stopped) {
                    OelRetire(MoveTemp(Handle));
                    return;
                }
                auto* Actor = Component->GetOwner();
                if (!IsValid(Actor) || !Actor->GetRootComponent()) {
                    OelRetire(MoveTemp(Handle));
                    Component->Receipt = TEXT("closed");
                } else {
                    Component->Session = MoveTemp(Handle);
                    Component->Receipt = Result;
                    if (Component->Session) Actor->SetActorRelativeTransform(Pose);
                }
                Component->Pending = false;
            });
        });
    return true;
#else
    return false;
#endif
}

bool UOelDockComponent::Advance(const FString& Action) {
#if PLATFORM_MAC
    try {
        if (!IsInGameThread() || Pending || Stopped || !GetOwner() || !GetOwner()->GetRootComponent()) return false;
        if (!Session) Session=MakeShared<FOelSession, ESPMode::ThreadSafe>(Worker.FilePath);
        const auto& Sample=Action.IsEmpty() ? Session->Game.frame() : Session->Game.step(TCHAR_TO_UTF8(*Action));
        GetOwner()->SetActorRelativeTransform(OelLocalPose(Sample));
        Receipt=UTF8_TO_TCHAR(Sample.receipt.c_str());
        return true;
    } catch (const std::exception&) {
        Session.Reset();
        Receipt=TEXT("closed");
    }
#endif
    return false;
}

void UOelDockComponent::EndPlay(const EEndPlayReason::Type Reason) {
    Stopped = true;
    Pending = false;
#if PLATFORM_MAC
    OelRetire(MoveTemp(Session));
#endif
    Super::EndPlay(Reason);
}

#if PLATFORM_MAC && WITH_EDITOR && WITH_DEV_AUTOMATION_TESTS
#include "../cpp/reference.hpp"
#include "Editor.h"
#include "Engine/World.h"
#include "Components/SceneComponent.h"
#include "Misc/AutomationTest.h"
#include "Misc/Paths.h"
#include "Misc/ScopeExit.h"

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FOelDockTest, "OEL.RIL.Docking",
    EAutomationTestFlags::EditorContext | EAutomationTestFlags::EngineFilter)

bool FOelDockTest::RunTest(const FString& Parameters) {
    UWorld* World = GEditor->GetEditorWorldContext().World();
    if (!World) return false;
    FActorSpawnParameters Params;
    Params.ObjectFlags |= RF_Transient;
    AActor* Actor = World->SpawnActor<AActor>(Params);
    if (!Actor) return false;
    USceneComponent* Root = NewObject<USceneComponent>(Actor);
    Actor->SetRootComponent(Root);
    Root->RegisterComponent();
    UOelDockComponent* Probe = NewObject<UOelDockComponent>(Actor);
    Probe->RegisterComponent();
    ON_SCOPE_EXIT { Probe->Session.Reset(); Actor->Destroy(); };
    Probe->Worker.FilePath = FPlatformMisc::GetEnvironmentVariable(TEXT("OEL_WORKER"));
    const FString Dir = FPaths::ConvertRelativePathToFull(FPaths::ProjectDir() / TEXT("Fixtures"));
    try {
        std::ifstream Axes(TCHAR_TO_UTF8(*(Dir / TEXT("axes.json"))));
        const auto Axis = oel::next_frame(Axes);
        oel::require(Axis.tick=="9007199254740993" && Axis.time_ns=="18446744073709551615");
        const auto Pose = OelLocalPose(Axis);
        oel::require(Pose.GetLocation().Equals(FVector(100,-200,300),1e-4));
        oel::require(Pose.GetRotation().GetAxisX().Equals(FVector(0,-1,0),1e-6));
        std::ifstream Trace(TCHAR_TO_UTF8(*(Dir / TEXT("golden.jsonl"))));
        for (int Tick=0; Tick<=160; ++Tick) {
            const auto Action = Tick ? oel::reference_action(Tick) : std::string();
            oel::require(Probe->Advance(UTF8_TO_TCHAR(Action.c_str())));
            const auto Expected = oel::next_frame(Trace);
            oel::compare_frame(Probe->Session->Game.frame(),Expected);
            oel::require(Probe->Receipt==UTF8_TO_TCHAR(Expected.receipt.c_str()));
            const auto& M = Expected.m;
            const auto X = Expected.body_x();
            oel::require(Actor->GetActorLocation().Equals(100.0*FVector(M[0],-M[1],M[2]),1e-4));
            oel::require(Actor->GetActorForwardVector().Equals(FVector(X[0],-X[1],X[2]),1e-6));
        }
        oel::require(Trace.peek()==std::char_traits<char>::eof());
        Probe->Session.Reset();
        oel::require(Probe->Advance(TEXT("")) && Probe->Session->Game.frame().tick=="0");
        Probe->Session.Reset();
    } catch (const std::exception&) {
        AddError(TEXT("OEL worker, trace or transform check failed"));
        return false;
    }
    UE_LOG(LogTemp, Display, TEXT("OEL_UNREAL_PASS 161"));
    return true;
}
#endif
