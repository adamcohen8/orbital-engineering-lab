using System;
using System.Diagnostics;
using System.IO;
using System.Globalization;
using System.Threading.Tasks;

namespace Oel {
    [Serializable]
    public sealed class Frame {
        public string v, tick, time_ns, origin, id, phase, command, receipt;
        public double[] m, bn;
        public string[] events;

        static bool UInt(string s) {
            return ulong.TryParse(s, NumberStyles.None, CultureInfo.InvariantCulture, out var n)
                && n.ToString(CultureInfo.InvariantCulture) == s;
        }

        public static Frame Parse(string line) {
            if (line == null || line.Length > 2048) throw new InvalidDataException("frame size");
#if UNITY_5_3_OR_NEWER
            var f = UnityEngine.JsonUtility.FromJson<Frame>(line);
#else
            var f = System.Text.Json.JsonSerializer.Deserialize<Frame>(line,
                new System.Text.Json.JsonSerializerOptions { IncludeFields = true });
#endif
            if (f == null || f.v != "oel.ril.dock.v1" || f.origin != "target" || f.id != "chaser"
                || !UInt(f.tick) || !UInt(f.time_ns) || f.m?.Length != 3 || f.bn?.Length != 4
                || f.events == null || f.events.Length > 64
                || !(f.command == "" && f.receipt == "" || f.command == f.tick && f.receipt == "released_to_stack")
                || Array.IndexOf(new[]{"approach","contact","captured","mated","separated"},f.phase)<0)
                throw new InvalidDataException("docking profile");
            foreach (var entry in f.events) {
                var parts = entry.Split('/');
                if (parts.Length != 2 || !UInt(parts[0]) || parts[1].Length == 0)
                    throw new InvalidDataException("event");
            }
            double norm = 0;
            foreach (var x in f.bn) norm += x*x;
            if (!(Math.Abs(norm-1) < 1e-8) || Array.Exists(f.m,x=>double.IsInfinity(x)||double.IsNaN(x)))
                throw new InvalidDataException("pose");
            return f;
        }

        public double[] BodyX() {
            double w=bn[0], x=bn[1], y=bn[2], z=bn[3];
            return new[]{1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)};
        }
    }

    internal sealed class WorkerPipe : IDisposable {
        Process child;
        readonly int limit;
        internal WorkerPipe(string executable, int limit) {
            if (!Path.IsPathRooted(executable)) throw new ArgumentException("absolute worker path");
            this.limit = limit;
            var start = new ProcessStartInfo(executable) {
                UseShellExecute=false, RedirectStandardOutput=true, RedirectStandardInput=true,
                CreateNoWindow=true
            };
            if (executable.EndsWith(".py", StringComparison.OrdinalIgnoreCase)) {
                var python = Environment.GetEnvironmentVariable("OEL_PYTHON");
                if (string.IsNullOrEmpty(python))
                    python = Path.Combine(Path.GetDirectoryName(executable), "runtime", "python.exe");
                if (!Path.IsPathRooted(python) || !File.Exists(python) || executable.Contains("\""))
                    throw new ArgumentException("absolute OEL_PYTHON and trusted script required");
                start.FileName = python;
                start.Arguments = "-I -B -X utf8 \"" + executable + "\"";
            }
            child = Process.Start(start);
            child.StandardInput.NewLine = "\n";
        }

        string Read(Process process) {
            var buf = new char[limit];
            int count = 0;
            for (;;) {
                int c = process.StandardOutput.Read();
                if (c == '\n') return new string(buf,0,count);
                if (count == buf.Length || c < 0) throw new InvalidDataException("truncated or oversized");
                buf[count++] = (char)c;
            }
        }

        internal async Task<string> Exchange(string packet) {
            var process = child ?? throw new ObjectDisposedException(nameof(WorkerPipe));
            var exchange = Task.Run(() => {
                if (packet != null) process.StandardInput.WriteLine(packet);
                return Read(process);
            });
            using (var timeout = new System.Threading.CancellationTokenSource()) {
                var deadline = Task.Delay(15000, timeout.Token);
                if (await Task.WhenAny(exchange, deadline).ConfigureAwait(false) != exchange) {
                    _ = exchange.ContinueWith(t => { _ = t.Exception; }, TaskContinuationOptions.OnlyOnFaulted);
                    throw new TimeoutException();
                }
                timeout.Cancel();
                return await exchange.ConfigureAwait(false);
            }
        }

        public void Dispose() {
            var p = System.Threading.Interlocked.Exchange(ref child, null);
            if (p == null) return;
            try {
                p.StandardInput.Close();
                if (!p.WaitForExit(2000)) { p.Kill(); p.WaitForExit(2000); }
            } finally { p.Dispose(); }
        }
    }

    public sealed class Docking : IDisposable {
        WorkerPipe pipe;
        int tick = -1;
        int pending;
        public Docking(string executable) { pipe = new WorkerPipe(executable, 2048); }
        public void Dispose() { pipe?.Dispose(); pipe = null; }

        // Await one call at a time. The first receives the baseline.
        public async Task<Frame> Next(string action="coast") {
            if (pipe == null || tick >= 160 || (tick < 0 && action != "coast") ||
                Array.IndexOf(new[]{"coast","left","right","arm","mate"},action)<0)
                throw new InvalidOperationException("invalid action");
            if (System.Threading.Interlocked.Exchange(ref pending, 1) != 0)
                throw new InvalidOperationException("step already pending");
            try {
                string packet = tick < 0 ? null : "{\"v\":\"oel.ril.dock.v1\",\"tick\":\""+(tick+1)+"\",\"action\":\""+action+"\"}";
                var frame = Frame.Parse(await pipe.Exchange(packet));
                if (frame.tick != (++tick).ToString(CultureInfo.InvariantCulture) ||
                    (action=="coast") != (frame.command==""))
                    throw new InvalidDataException("release mismatch");
                return frame;
            } catch { await Task.Run(Dispose); throw; }
            finally { System.Threading.Interlocked.Exchange(ref pending, 0); }
        }
    }
}
