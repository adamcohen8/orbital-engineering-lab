#if UNITY_5_3_OR_NEWER
using System.IO;
using System.Threading.Tasks;
using UnityEngine;

public sealed class Probe : MonoBehaviour {
    [Tooltip("Absolute path to a trusted local OEL worker. Leave blank for StreamingAssets.")]
    public string WorkerPath;
    Oel.Docking game;

    public void Apply(Oel.Frame f) {
        // ECI X,Z,Y -> Unity X,Y,Z. Reflect the axial quaternion vector.
        transform.localPosition = new Vector3((float)f.m[0], (float)f.m[2], (float)f.m[1]);
        transform.localRotation = new Quaternion(-(float)f.bn[1], -(float)f.bn[3],
                                                -(float)f.bn[2], (float)f.bn[0]);
    }

    string Executable => string.IsNullOrEmpty(WorkerPath)
        ? Path.Combine(Application.streamingAssetsPath, "oel-worker") : WorkerPath;
    public Oel.Docking OpenWorker() => new Oel.Docking(Executable);

    bool inhibited;
    void OnApplicationFocus(bool focused) { if (!focused) inhibited = true; }

    string Sample() {
        if (!Application.isFocused) return "coast";
        var action = Input.GetKey(KeyCode.LeftArrow) ? "left" : Input.GetKey(KeyCode.RightArrow) ? "right" :
                     Input.GetKey(KeyCode.Space) ? "arm" : Input.GetKey(KeyCode.Return) ? "mate" : "coast";
        if (action == "coast") inhibited = false;
        return inhibited ? "coast" : action;
    }

    async void Start() {
        var path = Executable;
        game = await Task.Run(() => new Oel.Docking(path));
        try {
            if (!this) return;
            string action = "coast";
            for (int tick = 0; tick <= 160; tick++) {
                var f = await game.Next(action);
                if (!this || game == null) return;
                Apply(f);
                await Task.Delay(50);
                if (!this || game == null) return;
                action = Sample();
            }
        } finally { OnDestroy(); }
    }

    async void OnDestroy() {
        var old = game;
        game = null;
        if (old != null) await Task.Run(old.Dispose);
    }
}
#endif
