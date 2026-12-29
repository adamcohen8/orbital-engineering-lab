using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace Oel {
    public static class ReferenceFlight {
        public static async Task Compare(Docking game, string fixtures, Action<Frame> inspect) {
            var trace = File.ReadAllLines(Path.Combine(fixtures, "golden.jsonl"));
            if (trace.Length != 161) throw new InvalidDataException("trace size");
            for (int i = 0; i <= 160; i++) {
                var f = await game.Next(i>=21 && i<=34 ? "left" : i>=35 && i<=48 ? "right" :
                    i>=61 && i<=84 ? "arm" : i>=85 && i<=140 ? "mate" : "coast");
                var r = Frame.Parse(trace[i]);
                if (f.tick!=r.tick || f.phase!=r.phase || f.command!=r.command || f.receipt!=r.receipt ||
                    f.time_ns!=r.time_ns || !f.events.SequenceEqual(r.events) ||
                    f.m.Concat(f.bn).Zip(r.m.Concat(r.bn),(x,y)=>Math.Abs(x-y)).Max()>1e-8)
                    throw new InvalidDataException("frame " + i);
                inspect(f);
            }
        }
    }
}
