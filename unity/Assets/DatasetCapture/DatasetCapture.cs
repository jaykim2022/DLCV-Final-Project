// DatasetCapture.cs
// Generates YOLO training frames from the Unity scene.
//
// For each "layout" (one random arrangement of the room), it takes several
// camera views, aiming for a balanced mix of occlusion levels, plus some
// negative frames (target not in view). For every frame it saves:
//   images/<id>.png   the camera image
//   labels/<id>.txt   YOLO label: "0 cx cy w h" (normalized), empty if no target
//   meta.csv          one row per frame: layout seed, occlusion, distance, lighting...
//
// Put this on a Camera GameObject in your own capture scene (not Jay's RL scene),
// fill in the Inspector fields, and press Play. Unity stops when it's done.
//
// Label convention: the box covers the target's FULL extent in the image
// (clipped to the image edges), even when part of it is hidden behind an obstacle.
// State this in the report.

using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

[RequireComponent(typeof(Camera))]
public class DatasetCapture : MonoBehaviour
{
    [Header("Scene references")]
    [Tooltip("The target object. Needs a Collider (on it or a child).")]
    public Transform target;
    [Tooltip("Obstacle objects to move around. Each needs a Collider.")]
    public Transform[] obstacles;
    [Tooltip("Optional: non-target objects that could be confused with the target.")]
    public Transform[] distractors;
    public Renderer floor;
    public Renderer[] walls;
    public Light mainLight;
    [Tooltip("The agent's camera, to copy field of view and height from.")]
    public Camera agentCamera;

    [Header("Room bounds (world X/Z)")]
    public Vector2 roomMin = new Vector2(-5f, -5f);
    public Vector2 roomMax = new Vector2(5f, 5f);
    public float wallMargin = 0.6f;

    [Header("Randomization")]
    [Tooltip("Materials used for floor/walls in the normal dataset.")]
    public Material[] trainMaterials;
    [Tooltip("Materials ONLY used when Heldout Mode is on (unseen test set).")]
    public Material[] heldoutMaterials;
    public bool heldoutMode = false;
    public Vector2 obstacleScaleRange = new Vector2(0.6f, 1.8f);
    public Vector2 obstacleHeightRange = new Vector2(0.8f, 2.5f);
    public Vector2 lightIntensityRange = new Vector2(0.3f, 1.6f);
    public Vector2 heldoutLightIntensityRange = new Vector2(0.1f, 0.3f);
    [Tooltip("Heldout Mode only: overall (ambient) brightness, 0 = black, 1 = full.")]
    public Vector2 heldoutAmbientRange = new Vector2(0.05f, 0.2f);
    [Tooltip("Heldout Mode only: sky brightness (procedural skybox exposure). Normal is about 1.")]
    public Vector2 heldoutSkyExposureRange = new Vector2(0.15f, 0.4f);

    [Header("Camera placement")]
    public Vector2 distanceRange = new Vector2(0.8f, 5.0f);
    [Tooltip("How far (degrees) the camera may turn away from looking straight at the target.")]
    public float maxYawOffset = 25f;
    public float maxPitchJitter = 5f;

    [Header("Capture")]
    public string outputDir = "~/dataset_out/pool";
    public int numLayouts = 400;
    public int viewsPerLayout = 12;
    public int startSeed = 0;
    public int width = 640;
    public int height = 480;
    [Range(0f, 1f)] public float negativeFraction = 0.12f;
    [Tooltip("Frames where less than this share of the target is visible are not kept as positives.")]
    public float minVisible = 0.05f;
    public int verticesToSample = 128;

    // Occlusion bins (share of the in-view target hidden by other objects).
    static readonly float[] binLo = { 0.00f, 0.10f, 0.40f, 0.70f };
    static readonly float[] binHi = { 0.10f, 0.40f, 0.70f, 0.95f };
    static readonly string[] binName = { "none", "light", "medium", "heavy" };

    Camera cam;
    RenderTexture rt;
    Texture2D tex;
    Vector3[] targetLocalVerts;   // sampled points on the target, in the target's local space
    StringBuilder meta = new StringBuilder();
    Vector3[] layoutPos = new Vector3[0];
    Material heldoutSky;   // a copy of the skybox, so the real asset is never changed
    Quaternion[] layoutRot = new Quaternion[0];
    Vector3[] layoutScale = new Vector3[0];
    string root;
    int frameId = 0;

    IEnumerator Start()
    {
        cam = GetComponent<Camera>();
        if (agentCamera != null)
        {
            cam.fieldOfView = agentCamera.fieldOfView;
            cam.nearClipPlane = agentCamera.nearClipPlane;
            cam.farClipPlane = agentCamera.farClipPlane;
        }
        rt = new RenderTexture(width, height, 24);
        tex = new Texture2D(width, height, TextureFormat.RGB24, false);
        cam.targetTexture = rt;

        // Collect vertices from ALL mesh parts of the target (models often have
        // several: body, hose, nozzle...), expressed in the target's own space.
        var all = new List<Vector3>();
        foreach (var mf in target.GetComponentsInChildren<MeshFilter>())
        {
            if (mf.sharedMesh == null) continue;
            foreach (var v in mf.sharedMesh.vertices)
                all.Add(target.InverseTransformPoint(mf.transform.TransformPoint(v)));
        }
        if (all.Count == 0) { Debug.LogError("Target has no MeshFilter in it or its children."); yield break; }
        targetLocalVerts = SampleVertices(all.ToArray(), verticesToSample);

        if (heldoutMode && RenderSettings.skybox != null && RenderSettings.skybox.HasProperty("_Exposure"))
        {
            heldoutSky = new Material(RenderSettings.skybox);
            RenderSettings.skybox = heldoutSky;
        }

        root = ExpandHome(outputDir);
        Directory.CreateDirectory(Path.Combine(root, "images"));
        Directory.CreateDirectory(Path.Combine(root, "labels"));
        meta.AppendLine("id,layout_seed,heldout,negative,occl_bin_target,occlusion,visible_frac,truncated,distance,yaw_offset,light_intensity,floor_mat,wall_mat,cx,cy,w,h");

        for (int L = 0; L < numLayouts; L++)
        {
            int seed = startSeed + L;
            Random.InitState(seed);
            string floorMat, wallMat; float lightI;
            RandomizeLayout(out floorMat, out wallMat, out lightI);

            for (int v = 0; v < viewsPerLayout; v++)
            {
                bool negative = Random.value < negativeFraction;
                int bin = v % binLo.Length;
                CaptureView(seed, negative, bin, floorMat, wallMat, lightI);
                if (frameId % 20 == 0) yield return null; // keep the editor responsive
            }
            Debug.Log($"Layout {L + 1}/{numLayouts} done ({frameId} frames)");
        }

        File.WriteAllText(Path.Combine(root, "meta.csv"), meta.ToString());
        Debug.Log($"Dataset capture finished: {frameId} frames in {root}");
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#endif
    }

    // ---------- Layout randomization ----------

    void RandomizeLayout(out string floorMat, out string wallMat, out float lightI)
    {
        // Target: random position and rotation on the floor.
        target.position = new Vector3(RandX(), target.position.y, RandZ());
        target.rotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);

        // Obstacles: random position (not on top of the target), rotation, size, color.
        foreach (var o in obstacles) PlaceRandomly(o, 1.0f, true);
        layoutPos = new Vector3[obstacles.Length];
        layoutRot = new Quaternion[obstacles.Length];
        layoutScale = new Vector3[obstacles.Length];
        for (int i = 0; i < obstacles.Length; i++)
        {
            layoutPos[i] = obstacles[i].position;
            layoutRot[i] = obstacles[i].rotation;
            layoutScale[i] = obstacles[i].localScale;
        }
        if (distractors != null) foreach (var d in distractors) PlaceRandomly(d, 0.8f, false);

        // Floor and wall materials.
        Material[] pool = heldoutMode && heldoutMaterials.Length > 0 ? heldoutMaterials : trainMaterials;
        floorMat = wallMat = "default";
        if (pool != null && pool.Length > 0)
        {
            var fm = pool[Random.Range(0, pool.Length)];
            var wm = pool[Random.Range(0, pool.Length)];
            if (floor != null) floor.sharedMaterial = fm;
            foreach (var w in walls) w.sharedMaterial = wm;
            floorMat = fm.name; wallMat = wm.name;
        }

        // Lighting: intensity, color, direction.
        Vector2 range = heldoutMode ? heldoutLightIntensityRange : lightIntensityRange;
        lightI = Random.Range(range.x, range.y);
        if (mainLight != null)
        {
            mainLight.intensity = lightI;
            mainLight.color = Random.ColorHSV(0f, 1f, 0f, 0.3f, 0.8f, 1f);
            mainLight.transform.rotation = Quaternion.Euler(Random.Range(20f, 80f), Random.Range(0f, 360f), 0f);
        }
        if (heldoutMode)
        {
            // Dim the light that comes from the sky/environment, not just the sun-like light.
            RenderSettings.ambientMode = AmbientMode.Flat;
            float a = Random.Range(heldoutAmbientRange.x, heldoutAmbientRange.y);
            RenderSettings.ambientLight = new Color(a, a, a);
            if (heldoutSky != null)
                heldoutSky.SetFloat("_Exposure", Random.Range(heldoutSkyExposureRange.x, heldoutSkyExposureRange.y));
        }
        Physics.SyncTransforms();
    }

    void PlaceRandomly(Transform t, float minDistFromTarget, bool resize)
    {
        for (int tries = 0; tries < 30; tries++)
        {
            var p = new Vector3(RandX(), t.position.y, RandZ());
            if (Vector2.Distance(new Vector2(p.x, p.z), new Vector2(target.position.x, target.position.z)) > minDistFromTarget)
            {
                t.position = p;
                break;
            }
        }
        t.rotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
        if (resize)
        {
            float s = Random.Range(obstacleScaleRange.x, obstacleScaleRange.y);
            float h = Random.Range(obstacleHeightRange.x, obstacleHeightRange.y);
            t.localScale = new Vector3(s, h, Random.Range(obstacleScaleRange.x, obstacleScaleRange.y));
            // keep it standing on the floor (assumes pivot at center, unit-height mesh)
            t.position = new Vector3(t.position.x, h / 2f, t.position.z);
        }
        var r = t.GetComponentInChildren<Renderer>();
        if (r != null)
        {
            var mpb = new MaterialPropertyBlock();
            r.GetPropertyBlock(mpb);
            Color c = Random.ColorHSV(0f, 1f, 0.2f, 1f, 0.3f, 1f);
            mpb.SetColor("_Color", c);      // Built-in pipeline
            mpb.SetColor("_BaseColor", c);  // URP
            r.SetPropertyBlock(mpb);
        }
    }

    // ---------- One camera view ----------

    void CaptureView(int seed, bool negative, int bin, string floorMat, string wallMat, float lightI)
    {
        float bestErr = float.MaxValue;
        Pose bestCam = default;
        int bestOcc = -1; Vector3 bestOccPos = Vector3.zero, bestOccScale = Vector3.one;
        Quaternion bestOccRot = Quaternion.identity;
        float bestDist = 0f, bestYaw = 0f;

        for (int tries = 0; tries < 40; tries++)
        {
            ResetObstacles();
            float dist, yawOff;
            if (!PlaceCamera(negative, out dist, out yawOff)) continue;

            // For occluded bins, put one obstacle between camera and target.
            int occ = -1;
            if (!negative && bin > 0 && obstacles.Length > 0)
            {
                occ = Random.Range(0, obstacles.Length);
                if (!PlaceOccluder(obstacles[occ], bin)) continue; // too close to fit a box between
            }

            float occl, vis; bool trunc; Rect box; bool hasBox;
            Measure(out occl, out vis, out trunc, out box, out hasBox);

            float err;
            if (negative) err = (hasBox && vis > 0f) ? 1f : 0f;
            else if (!hasBox || vis < minVisible) err = 10f;
            else err = occl < binLo[bin] ? binLo[bin] - occl : (occl > binHi[bin] ? occl - binHi[bin] : 0f);

            if (err < bestErr)
            {
                bestErr = err;
                bestCam = new Pose(transform.position, transform.rotation);
                bestOcc = occ;
                if (occ >= 0)
                {
                    bestOccPos = obstacles[occ].position;
                    bestOccRot = obstacles[occ].rotation;
                    bestOccScale = obstacles[occ].localScale;
                }
                bestDist = dist; bestYaw = yawOff;
                if (err == 0f) break;
            }
        }

        ResetObstacles();
        if (bestErr >= 10f) return; // couldn't find a usable view for this slot

        // Re-create the best view, measure it, and save it.
        transform.SetPositionAndRotation(bestCam.position, bestCam.rotation);
        if (bestOcc >= 0)
        {
            obstacles[bestOcc].position = bestOccPos;
            obstacles[bestOcc].rotation = bestOccRot;
            obstacles[bestOcc].localScale = bestOccScale;
        }
        Physics.SyncTransforms();

        float occlF, visF; bool truncF; Rect b; bool has;
        Measure(out occlF, out visF, out truncF, out b, out has);
        bool isNeg = negative || !has || visF < minVisible;

        string id = frameId.ToString("D6");
        SaveImage(Path.Combine(root, "images", id + ".png"));
        string label = "";
        float cx = 0, cy = 0, w = 0, h = 0;
        if (!isNeg)
        {
            // Unity screen origin is bottom-left; YOLO's is top-left -> flip y.
            cx = (b.xMin + b.xMax) / 2f / width;
            cy = 1f - (b.yMin + b.yMax) / 2f / height;
            w = b.width / width;
            h = b.height / height;
            label = $"0 {cx:F6} {cy:F6} {w:F6} {h:F6}\n";
        }
        File.WriteAllText(Path.Combine(root, "labels", id + ".txt"), label);

        meta.AppendLine(string.Join(",", id, seed, heldoutMode ? 1 : 0, isNeg ? 1 : 0,
            negative ? "negative" : binName[bin], occlF.ToString("F3"), visF.ToString("F3"), truncF ? 1 : 0,
            bestDist.ToString("F2"), bestYaw.ToString("F1"), lightI.ToString("F2"), floorMat, wallMat,
            cx.ToString("F6"), cy.ToString("F6"), w.ToString("F6"), h.ToString("F6")));
        frameId++;

        ResetObstacles();
    }

    void ResetObstacles()
    {
        for (int i = 0; i < obstacles.Length; i++)
        {
            obstacles[i].position = layoutPos[i];
            obstacles[i].rotation = layoutRot[i];
            obstacles[i].localScale = layoutScale[i];
        }
        Physics.SyncTransforms();
    }

    bool PlaceCamera(bool negative, out float dist, out float yawOff)
    {
        dist = 0f; yawOff = 0f;
        float camHeight = agentCamera != null ? agentCamera.transform.position.y : 0.5f;
        for (int tries = 0; tries < 30; tries++)
        {
            var p = new Vector3(RandX(), camHeight, RandZ());
            var flatT = new Vector3(target.position.x, camHeight, target.position.z);
            dist = Vector3.Distance(p, flatT);
            if (dist < distanceRange.x || dist > distanceRange.y) continue;
            if (Physics.CheckSphere(p, 0.3f)) continue; // inside an obstacle

            transform.position = p;
            transform.LookAt(new Vector3(target.position.x, target.position.y, target.position.z));
            yawOff = negative ? Random.Range(100f, 260f) : Random.Range(-maxYawOffset, maxYawOffset);
            transform.Rotate(Random.Range(-maxPitchJitter, maxPitchJitter), yawOff, 0f, Space.Self);
            var e = transform.eulerAngles; transform.rotation = Quaternion.Euler(e.x, e.y, 0f); // no roll
            Physics.SyncTransforms();
            return true;
        }
        return false;
    }

    // Put a box between camera and target so that its EDGE covers roughly a chosen
    // fraction f of the target's width (f drawn from the bin's range).
    // Geometry: box at distance d along the view line (t = d / D). Seen from the camera,
    // the target spans [-r, r] (scaled to the box's distance: [-t*r, t*r]). Placing the
    // box's near edge at t*r*(1 - 2f) hides fraction f of the target, from one side.
    bool PlaceOccluder(Transform occ, int bin)
    {
        Bounds tb = TargetBounds();
        Vector3 cam = transform.position;
        Vector3 dir = new Vector3(tb.center.x - cam.x, 0f, tb.center.z - cam.z);
        float D = dir.magnitude;
        if (D < 0.01f) return false;
        dir /= D;
        Vector3 perp = Vector3.Cross(Vector3.up, dir);

        float r = Mathf.Max(tb.extents.x, tb.extents.z);      // target half-width
        float w = occ.localScale.x, depth = occ.localScale.z; // box width / depth
        float minFromCam = depth / 2f + 0.3f;
        float maxDist = D - (depth / 2f + r + 0.1f);          // keep clear of the target
        if (maxDist < minFromCam) return false;

        float d = Random.Range(minFromCam, maxDist);
        float t = (d - depth / 2f) / D;   // use the box's FRONT face (it hides the most)
        float f = Random.Range(binLo[bin], binHi[bin]);
        float sign = Random.value < 0.5f ? -1f : 1f;
        float c = sign * (w / 2f + t * r * (1f - 2f * f));    // box center, sideways

        // Make sure the box is tall enough to block the line of sight.
        float needH = Mathf.Max(cam.y, tb.max.y) + 0.3f;
        if (occ.localScale.y < needH)
            occ.localScale = new Vector3(occ.localScale.x, needH, occ.localScale.z);

        Vector3 p = cam + dir * d + perp * c;
        occ.position = new Vector3(p.x, occ.localScale.y / 2f, p.z);
        occ.rotation = Quaternion.LookRotation(dir, Vector3.up); // face the camera squarely
        Physics.SyncTransforms();
        return true;
    }

    Bounds TargetBounds()
    {
        var rs = target.GetComponentsInChildren<Renderer>();
        Bounds b = rs.Length > 0 ? rs[0].bounds : new Bounds(target.position, Vector3.one * 0.3f);
        for (int i = 1; i < rs.Length; i++) b.Encapsulate(rs[i].bounds);
        return b;
    }

    // ---------- Measurement: box, occlusion, visibility ----------

    void Measure(out float occlusion, out float visibleFrac, out bool truncated, out Rect box, out bool hasBox)
    {
        float xmin = float.MaxValue, ymin = float.MaxValue, xmax = float.MinValue, ymax = float.MinValue;
        int inView = 0, unblocked = 0, inFront = 0;
        Vector3 camPos = transform.position;

        foreach (var lv in targetLocalVerts)
        {
            Vector3 wv = target.TransformPoint(lv);
            Vector3 sp = cam.WorldToScreenPoint(wv);
            if (sp.z <= 0f) continue;
            inFront++;
            xmin = Mathf.Min(xmin, sp.x); xmax = Mathf.Max(xmax, sp.x);
            ymin = Mathf.Min(ymin, sp.y); ymax = Mathf.Max(ymax, sp.y);

            bool onScreen = sp.x >= 0 && sp.x < width && sp.y >= 0 && sp.y < height;
            if (!onScreen) continue;
            inView++;
            // Is this point blocked by something that is NOT the target?
            Vector3 d = wv - camPos;
            // Stop just short of the point, and ignore the floor (bottom points touch it).
            if (Physics.Raycast(camPos, d.normalized, out RaycastHit hit, Mathf.Max(0f, d.magnitude - 0.03f)))
            {
                bool isTarget = hit.transform == target || hit.transform.IsChildOf(target);
                bool isFloor = floor != null && hit.transform == floor.transform;
                if (isTarget || isFloor) unblocked++;
            }
            else unblocked++;
        }

        hasBox = false; box = new Rect();
        truncated = inFront > 0 && inView < inFront;
        visibleFrac = targetLocalVerts.Length > 0 ? (float)unblocked / targetLocalVerts.Length : 0f;
        occlusion = inView > 0 ? 1f - (float)unblocked / inView : 1f;

        if (inFront == 0) return;
        xmin = Mathf.Clamp(xmin, 0, width); xmax = Mathf.Clamp(xmax, 0, width);
        ymin = Mathf.Clamp(ymin, 0, height); ymax = Mathf.Clamp(ymax, 0, height);
        if (xmax - xmin < 2f || ymax - ymin < 2f) return; // too small or off-screen
        box = Rect.MinMaxRect(xmin, ymin, xmax, ymax);
        hasBox = true;
    }

    // ---------- Helpers ----------

    void SaveImage(string path)
    {
        cam.Render();
        RenderTexture.active = rt;
        tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        tex.Apply();
        RenderTexture.active = null;
        File.WriteAllBytes(path, tex.EncodeToPNG());
    }

    float RandX() { return Random.Range(roomMin.x + wallMargin, roomMax.x - wallMargin); }
    float RandZ() { return Random.Range(roomMin.y + wallMargin, roomMax.y - wallMargin); }

    static Vector3[] SampleVertices(Vector3[] verts, int n)
    {
        if (verts.Length <= n) return verts;
        var outV = new Vector3[n];
        float step = verts.Length / (float)n;
        for (int i = 0; i < n; i++) outV[i] = verts[(int)(i * step)];
        return outV;
    }

    static string ExpandHome(string p)
    {
        if (p.StartsWith("~"))
            p = System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile) + p.Substring(1);
        return p;
    }

    void OnDestroy()
    {
        if (cam != null) cam.targetTexture = null;
        if (rt != null) rt.Release();
    }
}
