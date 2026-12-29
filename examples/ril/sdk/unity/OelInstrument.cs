#if UNITY_EDITOR
// Batch-mode reference provider for a fresh built-in pipeline project.
using System;
using System.IO;
using System.Text;
using System.Security.Cryptography;
using UnityEditor;
using UnityEngine;

public static class OelInstrument {
    const string Version = "oel.ril.instrument.v1";
    [Serializable] class Model { public float radius; public float[] values; }
    [Serializable] class Request {
        public string v, key, scene, encoding;
        public int width, height;
        public float focal_px, near_m, far_m;
        public float[] matrix;
        public bool occluded;
    }
    [Serializable] class Hello {
        public string v = Version, provider = "unity", encoding = "rgb8";
        public string[] scenes;
        public int max_pixels = 76800;
    }

    static string folder, scene;
    static Camera camera;
    static Transform[] points;
    static float[] values;
    static GameObject shutter;
    static RenderTexture buffer;
    static Texture2D pixels;
    static string FileAt(string name) => Path.Combine(folder, name);

    static void Publish(string name, byte[] data) {
        File.WriteAllBytes(FileAt(name + ".tmp"), data);
        File.Move(FileAt(name + ".tmp"), FileAt(name));
    }

    static GameObject Add(PrimitiveType shape, Color color) {
        var obj = GameObject.CreatePrimitive(shape);
        obj.layer = 29;
        obj.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Unlit/Color")) {color = color};
        return obj;
    }

    public static void Run() {
        folder = Environment.GetEnvironmentVariable("OEL_INSTRUMENT");
        scene = Environment.GetEnvironmentVariable("OEL_SCENE");
        var model = JsonUtility.FromJson<Model>(File.ReadAllText(FileAt("model.json")));
        values = model.values;
        camera = new GameObject("Instrument").AddComponent<Camera>();
        camera.enabled = false;
        camera.cullingMask = 1 << 29;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = Color.black;
        camera.allowHDR = false;
        camera.allowMSAA = false;
        points = new Transform[values.Length / 6];
        for (int i = 0; i < points.Length; ++i) {
            int j = i * 6;
            points[i] = Add(PrimitiveType.Sphere, new Color(values[j+3], values[j+4], values[j+5])).transform;
            points[i].localScale = Vector3.one * (2 * model.radius);
        }
        shutter = Add(PrimitiveType.Cube, Color.black);
        shutter.transform.position = Vector3.forward * 0.2f;
        shutter.transform.localScale = new Vector3(1, 1, .01f);
        Publish("hello", Encoding.UTF8.GetBytes(JsonUtility.ToJson(new Hello {scenes = new[] {scene}})));
        EditorApplication.update += Poll;
    }

    static void Poll() {
        try {
            if (File.Exists(FileAt("stop"))) {
                EditorApplication.update -= Poll;
                EditorApplication.Exit(0);
                return;
            }
            string path = FileAt("request");
            if (!File.Exists(path)) return;
            Request r = JsonUtility.FromJson<Request>(File.ReadAllText(path));
            File.Delete(path);
            if (r.v != Version || r.scene != scene || r.encoding != "rgb8" || r.key.Length != 64 ||
                r.width < 1 || r.height < 1 || r.width > 2048 || r.height > 2048 ||
                r.width * r.height > 76800 || r.matrix.Length != 12) throw new InvalidDataException("Invalid camera ticket or dimensions");
            byte[] rgb = Capture(r);
            using (var sha = SHA256.Create()) {
                string hash = BitConverter.ToString(sha.ComputeHash(rgb)).Replace("-", "").ToLowerInvariant();
                byte[] payload = new byte[128 + rgb.Length];
                Encoding.ASCII.GetBytes(r.key + hash).CopyTo(payload, 0);
                rgb.CopyTo(payload, 128);
                Publish("response", payload);
            }
        } catch (Exception error) {
            Debug.LogException(error);
            EditorApplication.Exit(1);
        }
    }

    static byte[] Capture(Request r) {
        int w = r.width, h = r.height;
        if (!buffer || buffer.width != 4*w || buffer.height != 4*h) {
            if (buffer) {
                camera.targetTexture = null;
                UnityEngine.Object.DestroyImmediate(buffer);
                UnityEngine.Object.DestroyImmediate(pixels);
            }
            buffer = new RenderTexture(4*w, 4*h, 24, RenderTextureFormat.ARGB32);
            pixels = new Texture2D(4*w, 4*h, TextureFormat.RGBA32, false);
        }
        camera.targetTexture = buffer;
        camera.aspect = (float)w / h;
        camera.nearClipPlane = r.near_m;
        camera.farClipPlane = r.far_m;
        camera.fieldOfView = 2 * Mathf.Atan(h / (2 * r.focal_px)) * Mathf.Rad2Deg;
        shutter.SetActive(r.occluded);
        var m = r.matrix;
        for (int i = 0; i < points.Length; ++i) {
            float x = values[6*i], y = values[6*i+1], z = values[6*i+2];
            points[i].position = new Vector3(m[0]*x+m[1]*y+m[2]*z+m[3],
                -(m[4]*x+m[5]*y+m[6]*z+m[7]), m[8]*x+m[9]*y+m[10]*z+m[11]);
        }
        var old = RenderTexture.active;
        try {
            camera.Render();
            RenderTexture.active = buffer;
            pixels.ReadPixels(new Rect(0, 0, 4*w, 4*h), 0, 0, false);
        } finally { RenderTexture.active = old; }
        var data = pixels.GetRawTextureData<Color32>();
        byte[] result = new byte[3*w*h];
        int k = 0;
        for (int y = h-1; y >= 0; --y) for (int x = 0; x < w; ++x) {
            int red = 0, green = 0, blue = 0;
            for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) {
                var c = data[(y*4+j)*4*w+x*4+i];
                red += c.r; green += c.g; blue += c.b;
            }
            result[k++] = (byte)(red / 16);
            result[k++] = (byte)(green / 16);
            result[k++] = (byte)(blue / 16);
        }
        return result;
    }
}
#endif
