#pragma once
// The docking profile uses the canonical key order emitted by the offline helper.
#include <array>
#include <cmath>
#include <cstdint>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace oel {
using Vec = std::array<double,3>;
inline void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid docking frame");
}
struct Frame {
    std::string tick, time_ns, phase, command, receipt;
    Vec m{};
    std::array<double,4> bn{};
    std::vector<std::string> events;
    Vec body_x() const {
        const auto [w,x,y,z] = bn;
        return {1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)};
    }
};
inline bool decimal(const std::string& s) {
    return !s.empty() && s.find_first_not_of("0123456789")==std::string::npos &&
        (s.size()==1 || s.front()!='0') &&
        (s.size()<20 || (s.size()==20 && s<="18446744073709551615"));
}
class Decoder {
    friend class SceneDecoder;
    std::istringstream in;
    void literal(const char* s) {
        while (*s) require(in.get()==*s++);
    }
    std::string text(bool scene=false) {
        literal("\"");
        std::string result;
        require(bool(std::getline(in,result,'"')) && !in.eof());
        require(result.find_first_not_of(scene ? "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_/.-" : "0123456789abcdefghijklmnopqrstuvwxyz_/")==std::string::npos);
        return result;
    }
    template<size_t N> void numbers(std::array<double,N>& out) {
        literal("[");
        for (size_t i=0;i<N;i++) {
            if (i) literal(",");
            require(bool(in >> out[i]) && std::isfinite(out[i]));
        }
        literal("]");
    }
public:
    explicit Decoder(const std::string& line, size_t limit=2048) : in(line) {
        require(line.size()<=limit);
        in.imbue(std::locale::classic());
    }
    Frame read() {
        Frame f;
        literal("{\"v\":\"oel.ril.dock.v1\",\"tick\":");
        f.tick=text();
        literal(",\"time_ns\":");
        f.time_ns=text();
        require(decimal(f.tick) && decimal(f.time_ns));
        literal(",\"origin\":\"target\",\"id\":\"chaser\",\"m\":");
        numbers(f.m);
        literal(",\"bn\":");
        numbers(f.bn);
        double norm=0;
        for (auto q:f.bn) norm+=q*q;
        require(std::abs(norm-1)<1e-8);
        literal(",\"phase\":");
        f.phase=text();
        require(f.phase=="approach" || f.phase=="captured" || f.phase=="mated" ||
                f.phase=="contact" || f.phase=="separated");
        literal(",\"events\":[");
        while (in.peek()!=']') {
            if (!f.events.empty()) literal(",");
            auto event=text();
            auto split=event.find('/');
            require(f.events.size()<64 && split!=std::string::npos && split+1<event.size()
                    && decimal(event.substr(0,split)) && event.find('/',split+1)==std::string::npos);
            f.events.push_back(event);
        }
        literal("],\"command\":");
        f.command=text();
        literal(",\"receipt\":");
        f.receipt=text();
        require((f.command.empty() && f.receipt.empty()) ||
                (f.command==f.tick && f.receipt=="released_to_stack"));
        literal("}");
        require(in.peek()==std::char_traits<char>::eof());
        return f;
    }
};
inline std::string request(unsigned tick, const std::string& action) {
    require(tick>=1 && tick<=160 && (action=="left" || action=="right" ||
            action=="coast" || action=="arm" || action=="mate"));
    return "{\"v\":\"oel.ril.dock.v1\",\"tick\":\""+std::to_string(tick)+
           "\",\"action\":\""+action+"\"}\n";
}
} // namespace oel
