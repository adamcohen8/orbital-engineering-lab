#pragma once
#include "CoreMinimal.h"
#include "../cpp/scene.hpp"

// One client per simulation. Apply each object's transform on the game thread.
inline FTransform OelSceneTransform(const oel::ScenePose& Pose) {
    const auto& P = Pose.m;
    const auto& Q = Pose.bn;
    return FTransform(FQuat(-Q[1],Q[2],-Q[3],Q[0]).GetNormalized(), FVector(P[0],-P[1],P[2])*100.0);
}
