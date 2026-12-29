#pragma once
#include "docking.hpp"
#include <fstream>

namespace oel {
inline Frame next_frame(std::istream& input) {
    std::string line;
    require(bool(std::getline(input,line)));
    return Decoder(line).read();
}
inline std::string reference_action(int t) {
    return t>=21 && t<=34 ? "left" : t>=35 && t<=48 ? "right" :
           t>=61 && t<=84 ? "arm" : t>=85 && t<=140 ? "mate" : "coast";
}
inline void compare_frame(const Frame& f, const Frame& expected) {
    require(f.tick==expected.tick && f.time_ns==expected.time_ns && f.phase==expected.phase &&
            f.command==expected.command && f.receipt==expected.receipt && f.events==expected.events);
    for (int i=0;i<3;i++) require(std::abs(f.m[i]-expected.m[i])<=1e-8);
    for (int i=0;i<4;i++) require(std::abs(f.bn[i]-expected.bn[i])<=1e-8);
}
}
