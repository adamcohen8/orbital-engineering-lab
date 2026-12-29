using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace Oel {
    [Serializable]
    public sealed class ScenePose {
        public string id;
        public double[] m, bn, mps;
#if UNITY_5_3_OR_NEWER
        // Bind any selected object under an ECI-aligned parent. Scale the parent for orbital scenes.
        public void Apply(UnityEngine.Transform target) {
            target.localPosition = new UnityEngine.Vector3((float)m[0], (float)m[2], (float)m[1]);
            target.localRotation = new UnityEngine.Quaternion(-(float)bn[1], -(float)bn[3],
                                                             -(float)bn[2], (float)bn[0]).normalized;
        }
#endif
    }

    [Serializable]
    public sealed class SceneFrame {
        public const string Version = "oel.ril.scene.v1";
        public string v, session, generation, config_sha256, tick, origin, vehicle, phase, command, receipt, status;
        public double time_s, dt_s;
        public ScenePose[] objects;
        public string[] actions, events;

        static bool Name(string s) => s != null && System.Text.RegularExpressions.Regex.IsMatch(s, @"\A[a-zA-Z0-9_.-]{1,96}\z");
        static bool Finite(double x) => !double.IsInfinity(x) && !double.IsNaN(x);

        internal static SceneFrame Parse(string line, SceneFrame last, string tick, bool sent) {
#if UNITY_5_3_OR_NEWER
            var f = UnityEngine.JsonUtility.FromJson<SceneFrame>(line);
#else
            var f = System.Text.Json.JsonSerializer.Deserialize<SceneFrame>(line,
                new System.Text.Json.JsonSerializerOptions { IncludeFields = true });
#endif
            if (f == null || f.v != Version || f.tick != tick || !Name(f.session) || !Name(f.generation) ||
                !Name(f.config_sha256) || !Finite(f.time_s) || !Finite(f.dt_s) || f.dt_s <= 0 ||
                (f.status != "running" && f.status != "completed") || f.objects == null ||
                f.objects.Length < 1 || f.objects.Length > 64 || f.actions == null || !f.actions.All(Name) ||
                f.events == null || f.events.Any(string.IsNullOrEmpty) ||
                f.command != (sent ? tick : "") || f.receipt != (sent ? "released_to_stack" : ""))
                throw new InvalidDataException("scene frame");
            foreach (var p in f.objects)
                if (p == null || !Name(p.id) || p.m?.Length != 3 || p.bn?.Length != 4 ||
                    (p.mps?.Length != 0 && p.mps?.Length != 3) || !p.m.Concat(p.bn).Concat(p.mps).All(Finite) ||
                    Math.Abs(p.bn.Sum(x => x*x)-1) > 0.00003)
                    throw new InvalidDataException("pose");
            var ids = f.objects.Select(p => p.id).ToArray();
            if (ids.Distinct().Count() != ids.Length || (f.origin != "" && !ids.Contains(f.origin)) ||
                (f.vehicle != "" && !ids.Contains(f.vehicle)) ||
                (last != null && (f.session != last.session || f.generation != last.generation ||
                f.config_sha256 != last.config_sha256 || f.dt_s != last.dt_s || f.origin != last.origin ||
                f.vehicle != last.vehicle || !f.actions.SequenceEqual(last.actions) ||
                !ids.SequenceEqual(last.objects.Select(p => p.id)))))
                throw new InvalidDataException("scene identity");
            return f;
        }
    }

    public sealed class SceneClient : IDisposable {
        readonly WorkerPipe pipe;
        SceneFrame last;
        long next;
        bool busy, closed;
        public SceneClient(string executable) { pipe = new WorkerPipe(executable, 262144); }
        public async Task<SceneFrame> Next(string action = "") {
            if (closed || busy || last?.status == "completed" ||
                (action != "" && (last == null || !last.actions.Contains(action))))
                throw new InvalidOperationException("scene step unavailable");
            busy = true;
            try {
                string tick = next.ToString(CultureInfo.InvariantCulture);
                string packet = last == null ? null :
                    "{\"v\":\"" + SceneFrame.Version + "\",\"session\":\"" + last.session +
                    "\",\"generation\":\"" + last.generation + "\",\"tick\":\"" + tick +
                    "\",\"action\":\"" + action + "\"}";
                last = SceneFrame.Parse(await pipe.Exchange(packet), last, tick, action != "");
                next++;
                return last;
            } catch { await Task.Run(Dispose); throw; }
            finally { busy = false; }
        }
        public void Dispose() { closed = true; pipe.Dispose(); }
    }
}
