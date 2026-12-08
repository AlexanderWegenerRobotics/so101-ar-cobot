using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Cobot
{
    /// <summary>
    /// AR marker at the proposed handover point from handover/goal (base frame, placed under the WorldAnchor like
    /// everything else). State and text come from HandoverMarkerLogic (Cobot.Core): ARM MOVING, REACH IN (fingers to
    /// the cube, the gripper opens by itself), HOLD with a ring that fills with safety.release_progress, RELEASING,
    /// TAKEN for a moment after the retreat begins, WAIT in fallback, on a safety stop in monitored stop or on stale
    /// safety data. The ring radius is handover_radius (config/handover.yaml, fingertips).
    /// Stacking (HandoverGoal.preview set): preview true shows GET READY with a second ring at HandoverGoal.ready
    /// while the arm approaches (BACK OFF if the supervisor stops it), preview false hides everything until the
    /// monitored stop (baseline). Also adds the StackGhost if the scene doesn't have one yet.
    /// </summary>
    public class HandoverMarker : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [SerializeField] float handoverRadius = 0.06f;
        [SerializeField] float pointRadius = 0.012f;
        [SerializeField] float labelHeight = 0.06f;
        [SerializeField] float maxSafetyAge = 0.5f;
        [SerializeField] Color movingColor = new Color(1f, 0.6f, 0.1f);
        [SerializeField] Color safeColor = new Color(0.2f, 0.85f, 0.35f);
        [SerializeField] Color releasingColor = new Color(0.3f, 1f, 0.9f);
        [SerializeField] Color takenColor = new Color(0.4f, 0.75f, 1f);
        [SerializeField] Color holdColor = new Color(0.6f, 0.6f, 0.6f);

        const int RingSegments = 48;

        Transform root;
        Transform point;
        LineRenderer ring;
        LineRenderer drop;
        LineRenderer progressArc;
        TextMesh label;
        Material pointMat;
        Material lineMat;
        Transform head;
        Transform readyRing;

        bool? preview;
        bool hasReady;
        Vector3 ready;

        bool goalActive;
        bool hasTarget;
        string goalId;
        Vector3 target;
        string mode;
        bool stop = true;
        double? releaseProgress;
        float safetyTime = float.NegativeInfinity;
        readonly ModeTimer modeTimer = new ModeTimer();

        public HandoverMarkerState State { get; private set; } = HandoverMarkerState.Hidden;
        public string GoalId => goalId;

        void Start()
        {
            if (anchor == null)
                anchor = WorldAnchor.Instance;
            if (Camera.main != null)
                head = Camera.main.transform;
            Build();
            if (GetComponent<StackGhost>() == null)
                gameObject.AddComponent<StackGhost>();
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
            preview = msg["preview"]?.Type == JTokenType.Boolean ? (bool?)(bool)msg["preview"] : null;
            var r = msg["ready"] as JArray;
            hasReady = r != null && r.Count >= 3;
            if (hasReady)
                ready = BaseFrame.ToUnity(r);
        }

        void OnSafety(JObject msg)
        {
            mode = (string)msg["mode"] ?? HandoverMarkerLogic.Normal;
            stop = msg["stop"]?.Type != JTokenType.Boolean || (bool)msg["stop"];
            var progress = msg["release_progress"];
            releaseProgress = progress != null && (progress.Type == JTokenType.Float || progress.Type == JTokenType.Integer)
                ? (double?)(double)progress : null;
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

            var rr = MakeLine("ready_ring", RingSegments, true);
            for (var i = 0; i < RingSegments; i++)
            {
                var a = i / (float)RingSegments * Mathf.PI * 2f;
                rr.SetPosition(i, new Vector3(Mathf.Cos(a) * handoverRadius, 0f, Mathf.Sin(a) * handoverRadius));
            }
            rr.widthMultiplier = 0.006f;
            readyRing = rr.transform;

            drop = MakeLine("drop", 2, false);
            drop.useWorldSpace = false;

            progressArc = MakeLine("progress", RingSegments + 1, false);
            progressArc.widthMultiplier = 0.008f;
            progressArc.positionCount = 0;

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
            var modeAge = modeTimer.Update(mode, Time.unscaledTime);
            var progress = HandoverMarkerLogic.Progress(releaseProgress);
            State = HandoverMarkerLogic.Evaluate(goalActive, hasTarget, mode, stop, age, maxSafetyAge, progress, modeAge,
                preview);
            var visible = State != HandoverMarkerState.Hidden && anchor != null;
            if (root.gameObject.activeSelf != visible)
                root.gameObject.SetActive(visible);
            if (!visible)
                return;

            root.localPosition = target;
            root.localRotation = Quaternion.identity;
            var showReady = hasReady && HandoverMarkerLogic.ShowsReadyRing(State);
            readyRing.gameObject.SetActive(showReady);
            if (showReady)
                readyRing.localPosition = ready - target;
            var tableY = -root.localPosition.y;
            drop.SetPosition(0, Vector3.zero);
            drop.SetPosition(1, new Vector3(0f, tableY, 0f));

            Color color;
            float pulse;
            switch (State)
            {
                case HandoverMarkerState.ArmMoving:
                case HandoverMarkerState.GetReady:
                    color = movingColor;
                    pulse = 1f;
                    break;
                case HandoverMarkerState.BackOff:
                    color = holdColor;
                    pulse = Pulse(6f, 0.15f);
                    break;
                case HandoverMarkerState.ReachIn:
                    color = safeColor;
                    pulse = Pulse(3f, 0.15f);
                    break;
                case HandoverMarkerState.Hold:
                    color = safeColor;
                    pulse = 1f;
                    break;
                case HandoverMarkerState.Releasing:
                    color = releasingColor;
                    pulse = Pulse(10f, 0.3f);
                    break;
                case HandoverMarkerState.Taken:
                    color = takenColor;
                    pulse = 1f;
                    break;
                default:
                    color = holdColor;
                    pulse = 1f;
                    break;
            }
            var text = HandoverMarkerLogic.Label(State);
            var fill = State == HandoverMarkerState.Hold ? (float)progress
                : State == HandoverMarkerState.Releasing || State == HandoverMarkerState.Taken ? 1f : 0f;
            SetProgress(fill);

            pointMat.color = new Color(color.r, color.g, color.b, 0.9f);
            lineMat.color = color;
            ring.transform.localScale = Vector3.one * pulse;
            drop.widthMultiplier = 0.0015f;
            label.color = color;
            var cut = text.IndexOf('\n');
            label.text = cut < 0 ? text : text.Substring(0, cut) + "\n<size=40>" + text.Substring(cut + 1) + "</size>";
            label.transform.localPosition = new Vector3(0f, labelHeight, 0f);
            if (head != null)
            {
                var p = label.transform.position;
                label.transform.rotation = Quaternion.LookRotation(p - head.position, Vector3.up);
            }
        }

        void SetProgress(float fill)
        {
            var n = Mathf.RoundToInt(Mathf.Clamp01(fill) * RingSegments);
            progressArc.positionCount = n > 0 ? n + 1 : 0;
            var r = handoverRadius * 1.25f;
            for (var i = 0; i <= n && n > 0; i++)
            {
                var a = Mathf.PI * 0.5f - i / (float)RingSegments * Mathf.PI * 2f;
                progressArc.SetPosition(i, new Vector3(Mathf.Cos(a) * r, 0f, Mathf.Sin(a) * r));
            }
        }

        static float Pulse(float speed, float amount) => 1f + amount * (0.5f + 0.5f * Mathf.Sin(Time.unscaledTime * speed));
    }
}
