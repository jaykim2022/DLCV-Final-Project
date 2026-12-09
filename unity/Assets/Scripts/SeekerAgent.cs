using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

public class SeekerAgent : Agent
{
    public Transform target;
    public Camera cam;
    public float roomHalf = 4f;
    public float moveStep = 0.2f;   // meters per action
    public float turnStep = 15f;    // degrees per action

    [Header("Spawning")]
    public LayerMask obstacleMask;      // set to the Obstacle layer in the Inspector
    public float agentRadius = 0.4f;
    public float minStartDist = 1.0f;   // agent never starts closer than this to the target
    public float wallMargin = 0.6f;     // keep spawns this far from the room edge
    [Tooltip("Block forward/back moves that bring the camera closer than this to the target (0 = off). The detector was trained on 0.8-5 m views.")]
    public float minApproachDist = 0.8f;
    [Header("Scene randomization (mirrors the teammate's DatasetCapture.cs)")]
    public bool randomizeTargetYaw = true;
    public bool randomizeObstacles = true;
    public bool randomizeLighting = true;
    public bool randomizeMaterials = true;
    [Tooltip("Cubes that block the view. Must be on the Obstacle layer.")]
    public Transform[] obstacles;
    [Tooltip("Optional non-target objects (e.g. red backpack). Moved but never resized or recolored.")]
    public Transform[] distractors;
    public Renderer floor;
    public Renderer[] walls;
    public Light mainLight;
    [Tooltip("Same training materials as the dataset kit. Leave empty to skip material randomization.")]
    public Material[] trainMaterials;
    public Vector2 obstacleScaleRange = new Vector2(0.6f, 1.8f);
    public Vector2 obstacleHeightRange = new Vector2(0.8f, 2.5f);
    public Vector2 lightIntensityRange = new Vector2(0.3f, 1.6f);

    CharacterController cc;
    Renderer[] targetRenderers;
    int placementFailures = 0;

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.DiscreteActions;
        a[0] = 0;
#if ENABLE_INPUT_SYSTEM
        var k = Keyboard.current;
        if (k == null) return;
        if (k.upArrowKey.isPressed) a[0] = 1;
        else if (k.downArrowKey.isPressed) a[0] = 2;
        else if (k.leftArrowKey.isPressed) a[0] = 3;
        else if (k.rightArrowKey.isPressed) a[0] = 4;
#endif
    }

    public override void Initialize()
    {
        cc = GetComponent<CharacterController>();
        targetRenderers = target.GetComponentsInChildren<Renderer>();
        if (obstacleMask.value == 0)
            Debug.LogWarning("SeekerAgent: obstacleMask is empty. Set it to the Obstacle layer in the Inspector.");
    }

    Bounds TargetBounds()
    {
        Bounds b = targetRenderers[0].bounds;
        for (int i = 1; i < targetRenderers.Length; i++) b.Encapsulate(targetRenderers[i].bounds);
        return b;
    }

    float Lim() { return roomHalf - wallMargin; }

    // ---------- Randomization ----------

    void RandomColor(Transform t)
    {
        var r = t.GetComponentInChildren<Renderer>();
        if (r == null) return;
        var mpb = new MaterialPropertyBlock();
        r.GetPropertyBlock(mpb);
        Color c = Random.ColorHSV(0f, 1f, 0.2f, 1f, 0.3f, 1f);
        mpb.SetColor("_Color", c);      // Built-in pipeline
        mpb.SetColor("_BaseColor", c);  // URP
        r.SetPropertyBlock(mpb);
    }

    void RandomizeObstacles()
    {
        float lim = Lim();
        if (obstacles != null)
        {
            foreach (var o in obstacles)
            {
                if (o == null) continue;
                float sx = Random.Range(obstacleScaleRange.x, obstacleScaleRange.y);
                float sz = Random.Range(obstacleScaleRange.x, obstacleScaleRange.y);
                float h = Random.Range(obstacleHeightRange.x, obstacleHeightRange.y);
                o.localScale = new Vector3(sx, h, sz);
                o.rotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
                // assumes a standard Unity cube (pivot in the center, height 1)
                o.position = new Vector3(Random.Range(-lim, lim), h / 2f, Random.Range(-lim, lim));
                RandomColor(o);
            }
        }
        if (distractors != null)
        {
            foreach (var d in distractors)
            {
                if (d == null) continue;
                d.rotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
                d.position = new Vector3(Random.Range(-lim, lim), d.position.y, Random.Range(-lim, lim));
            }
        }
        Physics.SyncTransforms();
    }

    void RandomizeLighting()
    {
        if (mainLight == null) return;
        mainLight.intensity = Random.Range(lightIntensityRange.x, lightIntensityRange.y);
        mainLight.color = Random.ColorHSV(0f, 1f, 0f, 0.3f, 0.8f, 1f);
        mainLight.transform.rotation = Quaternion.Euler(Random.Range(20f, 80f), Random.Range(0f, 360f), 0f);
    }

    void RandomizeMaterials()
    {
        if (trainMaterials == null || trainMaterials.Length == 0) return;
        if (floor != null) floor.sharedMaterial = trainMaterials[Random.Range(0, trainMaterials.Length)];
        if (walls != null && walls.Length > 0)
        {
            var wm = trainMaterials[Random.Range(0, trainMaterials.Length)];
            foreach (var w in walls) if (w != null) w.sharedMaterial = wm;
        }
    }

    // ---------- Spawning ----------

    bool PlaceTarget(float y)
    {
        float lim = Lim();
        for (int i = 0; i < 50; i++)
        {
            if (randomizeTargetYaw) target.rotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);
            target.position = new Vector3(Random.Range(-lim, lim), y, Random.Range(-lim, lim));
            Physics.SyncTransforms();
            Bounds b = TargetBounds();
            if (!Physics.CheckBox(b.center, b.extents + Vector3.one * 0.1f,
                                  Quaternion.identity, obstacleMask,
                                  QueryTriggerInteraction.Ignore))
                return true;
        }
        placementFailures++;
        Debug.LogWarning("SeekerAgent: could not find a free target spot (failures so far: " + placementFailures + ")");
        return false;
    }

    Vector3 FreeAgentSpot()
    {
        float lim = Lim();
        for (int i = 0; i < 50; i++)
        {
            var p = new Vector3(Random.Range(-lim, lim), 0f, Random.Range(-lim, lim));
            if (Physics.CheckSphere(p + Vector3.up, agentRadius, obstacleMask,
                                    QueryTriggerInteraction.Ignore)) continue;
            if (Vector3.Distance(p, target.position) < minStartDist) continue;
            return p;
        }
        return new Vector3(0f, 0f, 0f);
    }

    public override void OnEpisodeBegin()
    {
        if (randomizeObstacles) RandomizeObstacles();   // obstacles first, so the target avoids them
        if (randomizeLighting) RandomizeLighting();
        if (randomizeMaterials) RandomizeMaterials();
        PlaceTarget(target.position.y);
        cc.enabled = false;
        transform.position = FreeAgentSpot();
        transform.rotation = Quaternion.Euler(0, Random.Range(0f, 360f), 0);
        cc.enabled = true;
        Physics.SyncTransforms();
    }

    // ---------- Observations and actions ----------

    public override void CollectObservations(VectorSensor sensor)
    {
        Bounds b = TargetBounds();
        float xMin = 1, yMin = 1, xMax = 0, yMax = 0;
        bool front = false;
        for (int i = 0; i < 8; i++)
        {
            var corner = b.center + Vector3.Scale(b.extents, new Vector3(
                (i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
            var v = cam.WorldToViewportPoint(corner);
            if (v.z <= 0) continue;
            front = true;
            xMin = Mathf.Min(xMin, v.x); xMax = Mathf.Max(xMax, v.x);
            yMin = Mathf.Min(yMin, v.y); yMax = Mathf.Max(yMax, v.y);
        }
        bool inFrame = front && xMax > 0 && xMin < 1 && yMax > 0 && yMin < 1;

        Vector3 origin = cam.transform.position;
        Vector3 dir = b.center - origin;
        bool clear = Physics.Raycast(origin, dir, out RaycastHit hit, dir.magnitude + 0.1f)
                     && (hit.transform == target || hit.transform.IsChildOf(target));
        bool visible = inFrame && clear;

        sensor.AddObservation(visible ? 1f : 0f);
        sensor.AddObservation(inFrame ? Mathf.Clamp01(xMin) : 0f);
        sensor.AddObservation(inFrame ? Mathf.Clamp01(yMin) : 0f);
        sensor.AddObservation(inFrame ? Mathf.Clamp01(xMax) : 0f);
        sensor.AddObservation(inFrame ? Mathf.Clamp01(yMax) : 0f);
        sensor.AddObservation(dir.magnitude / (roomHalf * 3f));
    }

    bool MoveAllowed(Vector3 delta)
    {
        if (minApproachDist <= 0f) return true;
        Vector3 c = TargetBounds().center;
        Vector3 p = cam.transform.position;
        float dOld = Vector2.Distance(new Vector2(p.x, p.z), new Vector2(c.x, c.z));
        float dNew = Vector2.Distance(new Vector2(p.x + delta.x, p.z + delta.z), new Vector2(c.x, c.z));
        return dNew >= minApproachDist || dNew >= dOld;   // moving away is always allowed
    }
    
    public override void OnActionReceived(ActionBuffers actions)
    {
        switch (actions.DiscreteActions[0])
        {
            case 1: { var d = transform.forward * moveStep; if (MoveAllowed(d)) cc.Move(d); break; }
            case 2: { var d = -transform.forward * moveStep; if (MoveAllowed(d)) cc.Move(d); break; }
            case 3: transform.Rotate(0, -turnStep, 0); break;
            case 4: transform.Rotate(0, turnStep, 0); break;
            default: break; // 0 = stay
        }
    }
}