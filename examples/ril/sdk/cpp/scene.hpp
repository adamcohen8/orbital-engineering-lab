#pragma once
#include "worker.hpp"
#include <algorithm>
#include <set>

namespace oel {
struct ScenePose {
    std::string id;
    Vec m{}, mps{};
    std::array<double,4> bn{};
    bool velocity=false;
};

struct SceneFrame {
    std::string session, generation, config, tick, origin, vehicle, phase, command, receipt, status;
    double time_s=0, dt_s=0;
    std::vector<std::string> actions, events;
    std::vector<ScenePose> objects;
};

// Canonical JSON from the trusted worker. Identifiers need no JSON escapes.
class SceneDecoder {
    Decoder d;
    std::string text() { return d.text(true); }
    double number() {
        double n=0;
        require(bool(d.in >> n) && std::isfinite(n));
        return n;
    }
    void strings(std::vector<std::string>& out) {
        d.literal("[");
        while (d.in.peek()!=']') {
            if (!out.empty()) d.literal(",");
            require(out.size()<64);
            out.push_back(text());
            require(!out.back().empty());
        }
        d.literal("]");
    }
public:
    explicit SceneDecoder(const std::string& line) : d(line,262144) {}
    SceneFrame read() {
        SceneFrame f;
        d.literal("{\"v\":\"oel.ril.scene.v1\",\"session\":"); f.session=text();
        d.literal(",\"generation\":"); f.generation=text();
        d.literal(",\"config_sha256\":"); f.config=text();
        d.literal(",\"tick\":"); f.tick=text();
        d.literal(",\"time_s\":"); f.time_s=number();
        d.literal(",\"dt_s\":"); f.dt_s=number();
        d.literal(",\"origin\":"); f.origin=text();
        d.literal(",\"vehicle\":"); f.vehicle=text();
        d.literal(",\"actions\":"); strings(f.actions);
        d.literal(",\"objects\":[");
        std::set<std::string> ids;
        while (d.in.peek()!=']') {
            if (!f.objects.empty()) d.literal(",");
            ScenePose p;
            d.literal("{\"id\":"); p.id=text();
            require(!p.id.empty() && ids.insert(p.id).second && ids.size()<=64);
            d.literal(",\"m\":"); d.numbers(p.m);
            d.literal(",\"bn\":"); d.numbers(p.bn);
            double norm=0;
            for (auto q:p.bn) norm+=q*q;
            require(std::abs(norm-1)<0.00003);
            d.literal(",\"mps\":[");
            if (d.in.peek()!=']') {
                p.velocity=true;
                p.mps[0]=number(); d.literal(","); p.mps[1]=number(); d.literal(","); p.mps[2]=number();
            }
            d.literal("]}");
            f.objects.push_back(std::move(p));
        }
        d.literal("],\"events\":"); strings(f.events);
        d.literal(",\"phase\":"); f.phase=text();
        d.literal(",\"command\":"); f.command=text();
        d.literal(",\"receipt\":"); f.receipt=text();
        d.literal(",\"status\":"); f.status=text();
        d.literal("}");
        require(d.in.peek()==std::char_traits<char>::eof() && !ids.empty() &&
                (f.origin.empty() || ids.count(f.origin)) && (f.vehicle.empty() || ids.count(f.vehicle)) &&
                !f.session.empty() && decimal(f.generation) && f.config.size()==64 && f.dt_s>0 &&
                (f.status=="running" || f.status=="completed"));
        return f;
    }
};

class SceneClient {
    WorkerPipe pipe;
    SceneFrame last;
    uint64_t tick=0;
    SceneFrame receive() { return SceneDecoder(pipe.receive(262144)).read(); }
public:
    explicit SceneClient(const std::string& executable) : pipe(executable), last(receive()) {
        require(last.tick=="0" && last.command.empty() && last.receipt.empty());
    }
    const SceneFrame& frame() const { return last; }
    const SceneFrame& step(const std::string& action="") {
        require(last.status=="running" && (action.empty() ||
            std::find(last.actions.begin(),last.actions.end(),action)!=last.actions.end()));
        try {
            auto id=std::to_string(++tick);
            pipe.writeLine("{\"v\":\"oel.ril.scene.v1\",\"session\":\""+last.session+
                "\",\"generation\":\""+last.generation+"\",\"tick\":\""+id+"\",\"action\":\""+action+"\"}\n");
            auto f=receive();
            require(f.tick==id && f.session==last.session && f.generation==last.generation &&
                f.config==last.config && f.dt_s==last.dt_s && f.origin==last.origin && f.vehicle==last.vehicle &&
                f.actions==last.actions && f.objects.size()==last.objects.size() &&
                f.command==(action.empty() ? "" : id) && f.receipt==(action.empty() ? "" : "released_to_stack"));
            for (size_t i=0;i<f.objects.size();++i)
                require(f.objects[i].id==last.objects[i].id && f.objects[i].velocity==last.objects[i].velocity);
            last=std::move(f);
            return last;
        } catch (...) { pipe.close(); throw; }
    }
};
} // namespace oel
