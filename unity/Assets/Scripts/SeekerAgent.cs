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

    bool PlaceTarget(float y)
    {
        for (int i = 0; i < 50; i++)
        {
            target.position = new Vector3(Random.Range(-roomHalf, roomHalf), y,
                                          Random.Range(-roomHalf, roomHalf));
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
        for (int i = 0; i < 50; i++)
        {
            var p = new Vector3(Random.Range(-roomHalf, roomHalf), 0f,
                                Random.Range(-roomHalf, roomHalf));
            if (Physics.CheckSphere(p + Vector3.up, agentRadius, obstacleMask,
                                    QueryTriggerInteraction.Ignore)) continue;
            if (Vector3.Distance(p, target.position) < minStartDist) continue;
            return p;
        }
        return new Vector3(0f, 0f, 0f);
    }

    public override void OnEpisodeBegin()
    {
        PlaceTarget(target.position.y);
        cc.enabled = false;
        transform.position = FreeAgentSpot();
        transform.rotation = Quaternion.Euler(0, Random.Range(0f, 360f), 0);
        cc.enabled = true;
        Physics.SyncTransforms();
    }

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

    public override void OnActionReceived(ActionBuffers actions)
    {
        switch (actions.DiscreteActions[0])
        {
            case 1: cc.Move(transform.forward * moveStep); break;
            case 2: cc.Move(-transform.forward * moveStep); break;
            case 3: transform.Rotate(0, -turnStep, 0); break;
            case 4: transform.Rotate(0, turnStep, 0); break;
            default: break; // 0 = stay
        }
    }
}