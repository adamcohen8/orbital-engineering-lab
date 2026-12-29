#pragma once
// Source example. Add to an Unreal C++ module with C++17 and exceptions enabled.
#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "OelDockComponent.generated.h"

UCLASS(ClassGroup=(OEL), meta=(BlueprintSpawnableComponent))
class UOelDockComponent : public UActorComponent {
    GENERATED_BODY()
public:
    UPROPERTY(EditAnywhere, Category="OEL")
    FFilePath Worker;
    UPROPERTY(BlueprintReadOnly, Category="OEL")
    FString Receipt;
    UPROPERTY(BlueprintReadOnly, Category="OEL")
    bool Pending = false;
    // True means accepted. Read Receipt only after Pending clears.
    UFUNCTION(BlueprintCallable, Category="OEL")
    bool RequestAdvance(const FString& Action);
    UFUNCTION(BlueprintCallable, Category="OEL", meta=(DeprecatedFunction,
        DeprecationMessage="Blocking compatibility call. Use RequestAdvance for play."))
    bool Advance(const FString& Action);
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;
private:
    friend class FOelDockTest;
    TSharedPtr<class FOelSession, ESPMode::ThreadSafe> Session;
    bool Stopped = false;
};
