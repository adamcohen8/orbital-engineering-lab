#if !UNITY_5_3_OR_NEWER
using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Oel;

static class Check {
    static async Task Main(string[] args) {
        if (args.Length == 3 && args[2] == "--scene") {
            var lines = File.ReadAllLines(args[0]);
            using (var client = new SceneClient(args[1])) {
                var options = new System.Text.Json.JsonSerializerOptions { IncludeFields=true };
                var action = "";
                for (int i=0; i<lines.Length; ++i) {
                    var f = await client.Next(action);
                    var expected = System.Text.Json.JsonSerializer.Deserialize<SceneFrame>(lines[i],options);
                    expected.session = f.session;
                    if (System.Text.Json.JsonSerializer.Serialize(expected,options) !=
                        System.Text.Json.JsonSerializer.Serialize(f,options)) throw new Exception("scene " + i);
                    int t=i+1;
                    if (f.actions.Length>0)
                        action=t>=21 && t<=34 ? "left" : t>=35 && t<=48 ? "right" :
                               t>=61 && t<=84 ? "arm" : t>=85 && t<=140 ? "mate" : "";
                }
            }
            Console.WriteLine("C# scene passed " + lines.Length);
            return;
        }
        var a=Frame.Parse(File.ReadAllText(Path.Combine(args[0],"axes.json")));
        if (a.tick!="9007199254740993" || a.time_ns!="18446744073709551615" ||
            !a.m.SequenceEqual(new double[]{1,2,3}) || Math.Abs(a.BodyX()[1]-1)>1e-8) throw new Exception("axes");
        using (var game=new Docking(args[1])) {
            await ReferenceFlight.Compare(game, args[0], f => {});
        }
        using (var game=new Docking(args[1])) { await game.Next(); }
        Console.WriteLine("C# 161 frames and early exit passed");
    }
}
#endif
