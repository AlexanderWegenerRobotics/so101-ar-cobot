using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Cobot
{
    /// <summary>
    /// AR marker at the proposed handover point from handover/goal (base frame, placed under the WorldAnchor like
    /// everything else). The color and label follow the supervisor mode from safety: proposed, arm moving,
    /// reach in (monitored stop), releasing. Fallback or stale safety data shows WAIT, never REACH IN.
    /// </summary>
    public class HandoverMarker : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [SerializeField] float handoverRadius = 0.04f;
        [SerializeField] float pointRadius = 0.012f;
        [SerializeField] float labelHeight = 0.06f;
        [SerializeField] float maxSafetyAge = 0.5f;
        [SerializeField] Color proposedColor = new Color(0.25f, 0.55f, 1f);
        [SerializeField] Color movingColor = new Color(1f, 0.6f, 0.1f);
        [SerializeField] Color safeColor = new Color(0.2f, 0.85f, 0.35f);
        [SerializeField] Color releasingColor = new Color(0.3f, 1f, 0.9f);
        [SerializeField] Color holdColor = new Color(0.6f, 0.6f, 0.6f);

        const int RingSegments = 48;

        Transform root;
        Transform point;
        LineRenderer ring;
        LineRenderer drop;
        TextMesh label;
        Material pointMat;
        Material lineMat;
        Transform head;

        bool goalActive;
        bool hasTarget;
        string goalId;
        Vector3 target;
        string mode;
        float safetyTime = float.NegativeInfinity;

        public HandoverMarkerState State { get; private set; } = HandoverMarkerState.Hidden;
        public string GoalId => goalId;

        void Start()
        {
            if (anchor == null)
                anchor = WorldAnchor.Instance;
            if (Camera.main != null)
                head = Camera.main.transform;
            Build();
            CobotBridge.Instance.Subscribe(Topics.HandoverGoal, OnGoal);
            CobotBridge.Instance.Subscribe(Topics.Safety, OnSafety);
        }

        void OnDestroy()
        {
            if (CobotBridge.Instance != null)
            {
                CobotBridge.Instance.Unsubscribe(Topics.HandoverGoal, OnGoal);
                CobotBridge.Instance.Unsubscribe(Topics.Safety, OnSafety);
            }
            if (pointMat != null)
                Destroy(pointMat);
            if (lineMat != null)
                Destroy(lineMat);
        }

        void OnGoal(JObject msg)
        {
            goalActive = msg["active"]?.Type != JTokenType.Boolean || (bool)msg["active"];
            goalId = (string)msg["goal_id"];
            var pos = msg["target"]?["pos"] as JArray;
            hasTarget = pos != null && pos.Count >= 3;
            if (hasTarget)
                target = BaseFrame.ToUnity(pos);
        }

        void OnSafety(JObject msg)
        {
            mode = (string)msg["mode"] ?? HandoverMarkerLogic.Normal;
            safetyTime = Time.unscaledTime;
        }

        void Build()
        {
            var shader = Shader.Find("Sprites/Default");
            pointMat = new Material(shader) { renderQueue = 3000 };
            lineMat = new Material(shader) { renderQueue = 3000 };

            root = new GameObject("HandoverMarker").transform;
            root.SetParent(anchor.transform, false);

            var sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sphere.name = "point";
            var collider = sphere.GetComponent<Collider>();
            if (collider != null)
                Destroy(collider);
            sphere.GetComponent<MeshRenderer>().sharedMaterial = pointMat;
            point = sphere.transform;
            point.SetParent(root, false);
            point.localScale = Vector3.one * (2f * pointRadius);

            ring = MakeLine("ring", RingSegments, true);
            for (var i = 0; i < RingSegments; i++)
            {
                var a = i / (float)RingSegments * Mathf.PI * 2f;
                ring.SetPosition(i, new Vector3(Mathf.Cos(a) * handoverRadius, 0f, Mathf.Sin(a) * handoverRadius));
            }

            drop = MakeLine("drop", 2, false);
            drop.useWorldSpace = false;

            var labelGo = new GameObject("label");
            labelGo.transform.SetParent(root, false);
            label = labelGo.AddComponent<TextMesh>();
            label.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            labelGo.GetComponent<MeshRenderer>().sharedMaterial = label.font.material;
            label.characterSize = 0.0018f;
            label.fontSize = 70;
            label.anchor = TextAnchor.LowerCenter;
            label.alignment = TextAlignment.Center;
            label.fontStyle = FontStyle.Bold;

            root.gameObject.SetActive(false);
        }

        LineRenderer MakeLine(string name, int count, bool loop)
        {
            var go = new GameObject(name);
            go.transform.SetParent(root, false);
            var lr = go.AddComponent<LineRenderer>();
            lr.useWorldSpace = false;
            lr.loop = loop;
            lr.positionCount = count;
            lr.sharedMaterial = lineMat;
            lr.numCapVertices = 2;
            lr.widthMultiplier = 0.003f;
            return lr;
        }

        void Update()
        {
            var age = Time.unscaledTime - safetyTime;
            State = HandoverMarkerLogic.Evaluate(goalActive, hasTarget, mode, age, maxSafetyAge);
            var visible = State != HandoverMarkerState.Hidden && anchor != null;
            if (root.gameObject.activeSelf != visible)
                root.gameObject.SetActive(visible);
            if (!visible)
                return;

            root.localPosition = target;
            root.localRotation = Quaternion.identity;
            var tableY = -root.localPosition.y;
            drop.SetPosition(0, Vector3.zero);
            drop.SetPosition(1, new Vector3(0f, tableY, 0f));

            Color color;
            string text;
            float pulse;
            switch (State)
            {
                case HandoverMarkerState.Proposed:
                    color = proposedColor;
                    text = "HANDOVER\nproposed";
                    pulse = Pulse(2f, 0.25f);
                    break;
                case HandoverMarkerState.ArmMoving:
                    color = movingColor;
                    text = "ARM MOVING\nwait";
                    pulse = 1f;
                    break;
                case HandoverMarkerState.SafeToReach:
                    color = safeColor;
                    text = "REACH IN";
                    pulse = Pulse(3f, 0.15f);
                    break;
                case HandoverMarkerState.Releasing:
                    color = releasingColor;
                    text = "RELEASING";
                    pulse = Pulse(10f, 0.3f);
                    break;
                default:
                    color = holdColor;
                    text = "WAIT";
                    pulse = 1f;
                    break;
            }

            pointMat.color = new Color(color.r, color.g, color.b, 0.9f);
            lineMat.color = color;
            ring.transform.localScale = Vector3.one * pulse;
            drop.widthMultiplier = 0.0015f;
            label.color = color;
            label.text = text;
            label.transform.localPosition = new Vector3(0f, labelHeight, 0f);
            if (head != null)
            {
                var p = label.transform.position;
                label.transform.rotation = Quaternion.LookRotation(p - head.position, Vector3.up);
            }
        }

        static float Pulse(float speed, float amount) => 1f + amount * (0.5f + 0.5f * Mathf.Sin(Time.unscaledTime * speed));
    }
}
