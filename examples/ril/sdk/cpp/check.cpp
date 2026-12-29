#include "scene.hpp"
#include "reference.hpp"
#include <iostream>

int main(int argc,char** argv) {
    using namespace oel;
    if (argc==4 && std::string(argv[3])=="--scene") {
        std::ifstream trace(argv[1]);
        SceneClient client(argv[2]);
        std::string line;
        int t=0;
        while (std::getline(trace,line)) {
            auto r=SceneDecoder(line).read();
            auto action=client.frame().actions.empty() || !t ? "coast" : reference_action(t);
            const auto& f=t ? client.step(action=="coast" ? "" : action) : client.frame();
            require(f.tick==r.tick && f.config==r.config && f.generation==r.generation &&
                    f.origin==r.origin && f.objects.size()==r.objects.size() && f.actions==r.actions &&
                    f.status==r.status && f.time_s==r.time_s && f.dt_s==r.dt_s && f.events==r.events &&
                    f.receipt==r.receipt && f.command==r.command && f.phase==r.phase && f.vehicle==r.vehicle);
            for (size_t i=0;i<f.objects.size();++i) {
                const auto& a=f.objects[i]; const auto& b=r.objects[i];
                require(a.id==b.id && a.m==b.m && a.bn==b.bn && a.velocity==b.velocity && a.mps==b.mps);
            }
            ++t;
        }
        require(t && client.frame().status=="completed");
        std::cout<<"C++ scene passed "<<t<<"\n";
        return 0;
    }
    require(argc==3);
    std::ifstream axes(std::string(argv[1])+"/axes.json");
    auto a=next_frame(axes);
    require(a.tick=="9007199254740993" && a.time_ns=="18446744073709551615" &&
            a.m==Vec{1,2,3} && std::abs(a.body_x()[1]-1)<1e-8);
    std::ifstream trace(std::string(argv[1])+"/golden.jsonl");
    Worker game(argv[2]);
    for (int t=0;t<=160;t++) {
        const auto& f=t==0 ? game.frame() : game.step(reference_action(t));
        compare_frame(f,next_frame(trace));
    }
    require(trace.peek()==std::char_traits<char>::eof());
    game.close();
    game.close();
    Worker early(argv[2]);
    early.close();
    std::cout<<"C++ 161 frames and early exit passed\n";
}
