using System.Collections.Generic;
using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

// Optional debug/presentation view:
//  - top-down camera (full Game view)
//  - picture-in-picture showing what the agent sees
//  - runtime-built marker, path trail, and view funnel (drawn only on the "Spectator" layer)
// The agent's sensor camera and the PiP camera must NOT render the Spectator layer,
// otherwise the overlays would leak into the agent's observations.
public class SpectatorView : MonoBehaviour
{
    public Camera topDownCam;        // overview camera
    public Camera agentPipCam;       // child of the sensor camera, shown in a corner
    public Camera sensorCam;         // the agent's actual sensor camera (pose + FOV for the funnel)
    public Transform agentBody;      // the agent's root object (the one SeekerAgent is on); marker goes here
    public bool startOn = true;      // untick for training / timing runs

    public string spectatorLayerName = "Spectator";
    public float funnelLength = 6f;  // max length of the view funnel (meters)
    public int funnelRays = 16;      // rays across the field of view
    public int maxTrailPoints = 400; // path length kept on screen

    bool on;
    bool visualsOk;
    GameObject root;
    LineRenderer funnel, trail;
    Transform marker;
    readonly List<Vector3> trailPts = new List<Vector3>();
    Vector3 lastPos;
    bool hasLast;
    float lastWarn;

    void Start()
    {
        if (agentPipCam != null) agentPipCam.aspect = 1f;  // match the square sensor image
        BuildVisuals();
        SetOn(startOn);
    }

    Material Mat(Color c)
    {
        var m = new Material(Shader.Find("Sprites/Default"));
        m.color = c;
        return m;
    }

    GameObject Child(string name, int layer)
    {
        var go = new GameObject(name);
        go.transform.SetParent(root.transform, false);
        go.layer = layer;
        return go;
    }

    LineRenderer MakeLine(string name, int layer, Color c, float width)
    {
        var lr = Child(name, layer).AddComponent<LineRenderer>();
        lr.useWorldSpace = true;
        lr.material = Mat(c);
        lr.startColor = lr.endColor = c;
        lr.startWidth = lr.endWidth = width;
        lr.numCapVertices = 2;
        lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        lr.receiveShadows = false;
        return lr;
    }

    void BuildVisuals()
    {
        visualsOk = false;
        if (sensorCam == null) { Debug.LogWarning("SpectatorView: assign Sensor Cam. Overlays disabled."); return; }
        int layer = LayerMask.NameToLayer(spectatorLayerName);
        if (layer < 0)
        {
            Debug.LogWarning($"SpectatorView: layer '{spectatorLayerName}' does not exist. Overlays disabled.");
            return;
        }
        if ((sensorCam.cullingMask & (1 << layer)) != 0)
        {
            Debug.LogWarning("SpectatorView: the sensor camera still renders the Spectator layer. " +
                             "Uncheck it in the camera's Culling Mask. Overlays disabled.");
            return;
        }
        if (agentPipCam != null && (agentPipCam.cullingMask & (1 << layer)) != 0)
            Debug.LogWarning("SpectatorView: AgentPipCam still renders the Spectator layer (uncheck it in its Culling Mask).");

        root = new GameObject("SpectatorVisuals");
        root.layer = layer;

        funnel = MakeLine("Funnel", layer, new Color(1f, 0.85f, 0.1f, 1f), 0.06f);
        trail = MakeLine("Trail", layer, new Color(0.2f, 0.8f, 1f, 1f), 0.08f);

        var m = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        DestroyImmediate(m.GetComponent<Collider>()); // must not affect FreeSpot's CheckSphere or raycasts
        m.name = "Marker";
        m.layer = layer;
        m.transform.SetParent(root.transform, false);
        m.transform.localScale = Vector3.one * 0.6f;
        m.GetComponent<Renderer>().material = Mat(new Color(1f, 0.9f, 0f, 1f));
        marker = m.transform;

        visualsOk = true;
    }

    void Update()
    {
        bool pressed;
#if ENABLE_INPUT_SYSTEM
        pressed = Keyboard.current != null && Keyboard.current.tKey.wasPressedThisFrame;
#else
        pressed = Input.GetKeyDown(KeyCode.T);
#endif
        if (pressed) SetOn(!on);
    }

    // Record the path every physics step so it stays continuous even when frames are skipped.
    void FixedUpdate()
    {
        if (!on || !visualsOk) return;
        Vector3 p = sensorCam.transform.position;
        if (hasLast && (p - lastPos).sqrMagnitude > 0.25f) trailPts.Clear(); // teleport = new episode
        if (!hasLast || (p - lastPos).sqrMagnitude > 1e-4f)
        {
            trailPts.Add(p);
            if (trailPts.Count > maxTrailPoints) trailPts.RemoveAt(0);
            lastPos = p;
            hasLast = true;
        }
    }

    void LateUpdate()
    {
        if (!on || !visualsOk) return;

        Vector3 o = sensorCam.transform.position;
        if (agentBody != null)
        {
            Vector3 b = agentBody.position;
            marker.position = new Vector3(b.x, o.y, b.z);
            float off = Vector2.Distance(new Vector2(b.x, b.z), new Vector2(o.x, o.z));
            if (off > 0.3f && Time.unscaledTime - lastWarn > 2f)
            {
                lastWarn = Time.unscaledTime;
                Debug.LogWarning($"SpectatorView: sensor camera '{sensorCam.name}' is {off:F2} m from agent body " +
                                 $"'{agentBody.name}' (body {b}, camera {o}). The camera is not rigidly attached to the body.");
            }
        }
        else marker.position = o;

        trail.positionCount = trailPts.Count;
        trail.SetPositions(trailPts.ToArray());

        // Funnel: horizontal slice of the camera's view, clipped by obstacles.
        // Assumes a square sensor image (320x320), so horizontal FOV = vertical FOV.
        Vector3 fwd = sensorCam.transform.forward; fwd.y = 0f; fwd.Normalize();
        float half = sensorCam.fieldOfView * 0.5f;
        int n = Mathf.Max(2, funnelRays);
        funnel.positionCount = n + 3;
        funnel.SetPosition(0, o);
        for (int i = 0; i <= n; i++)
        {
            float ang = Mathf.Lerp(-half, half, i / (float)n);
            Vector3 dir = Quaternion.AngleAxis(ang, Vector3.up) * fwd;
            float len = funnelLength;
            if (Physics.Raycast(o, dir, out RaycastHit hit, funnelLength)) len = hit.distance;
            funnel.SetPosition(i + 1, o + dir * len);
        }
        funnel.SetPosition(n + 2, o);
    }

    void SetOn(bool value)
    {
        on = value;
        if (topDownCam != null) topDownCam.enabled = value;
        if (agentPipCam != null) agentPipCam.enabled = value;
        if (root != null) root.SetActive(value);
        if (value) { trailPts.Clear(); hasLast = false; }
    }
}