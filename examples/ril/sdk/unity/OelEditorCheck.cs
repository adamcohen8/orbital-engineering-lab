#if UNITY_EDITOR
using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using Oel;

// Edit Mode, no scene files or Game view required. Omit -quit so awaits can finish.
public static class OelEditorCheck {
    static void Require(bool condition, string what) {
        if (!condition) throw new InvalidDataException(what);
    }

    static void CheckTransform(Probe probe, Frame frame) {
        probe.Apply(frame);
        var t = probe.transform;
        var p = t.localPosition;
        var x = t.localRotation * Vector3.right;
        var expected = frame.BodyX();
        Require(Math.Abs(p.x-frame.m[0]) < 1e-6 && Math.Abs(p.y-frame.m[2]) < 1e-6 &&
                Math.Abs(p.z-frame.m[1]) < 1e-6, "metres " + frame.tick);
        Require(Math.Abs(x.x-expected[0]) < 1e-6 && Math.Abs(x.y-expected[2]) < 1e-6 &&
                Math.Abs(x.z-expected[1]) < 1e-6, "body X " + frame.tick);
    }

    public static async void Run() {
        var obj = new GameObject("OEL test probe");
        int code = 1;
        try {
            var probe = obj.AddComponent<Probe>();
            probe.WorkerPath = Environment.GetEnvironmentVariable("OEL_WORKER");
            Require(!string.IsNullOrEmpty(probe.WorkerPath), "missing OEL_WORKER");
            var root = Path.Combine(Application.dataPath, "../Fixtures");
            var a = Frame.Parse(File.ReadAllText(Path.Combine(root, "axes.json")));
            Require(a.tick == "9007199254740993" && a.time_ns == "18446744073709551615", "IDs");
            CheckTransform(probe, a);
            Require(Vector3.Distance(obj.transform.localPosition, new Vector3(1,3,2)) < 1e-6 &&
                    Vector3.Distance(obj.transform.right, Vector3.forward) < 1e-6, "axes");
            using (var game = probe.OpenWorker()) {
                await ReferenceFlight.Compare(game, root, f => CheckTransform(probe, f));
            }
            using (var early = probe.OpenWorker()) { await early.Next(); }
            Debug.Log("OEL_UNITY_PASS 161 " + Application.unityVersion);
            code = 0;
        } catch (Exception ex) {
            Debug.LogException(ex);
        } finally {
            UnityEngine.Object.DestroyImmediate(obj);
            EditorApplication.Exit(code);
        }
    }
}
#endif
