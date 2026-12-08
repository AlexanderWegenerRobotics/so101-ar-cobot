using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Cobot
{
    /// <summary>
    /// Stacking scenario: a translucent cube at the next slot of the pyramid and a faint wire outline at every filled
    /// slot, from task/state (TaskState.stack, base frame, placed under the WorldAnchor). Also the split of the table:
    /// the stacking zone (YOU BUILD HERE) and the ring the robot picks from (ROBOT PICKS HERE), as outlines with a
    /// label lying on the table. Hidden in the other scenarios. What to show comes from StackGhostLogic (Cobot.Core).
    /// </summary>
    public class StackGhost : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [SerializeField] Color ghostColor = new Color(0.3f, 0.85f, 1f, 0.35f);
        [SerializeField] Color outlineColor = new Color(1f, 1f, 1f, 0.25f);
        [SerializeField] float areaLift = 0.002f;
        [SerializeField] float areaLineWidth = 0.004f;
        [SerializeField] float areaLabelHeight = 0.014f;
        [SerializeField] float pickHalfAngleDeg = 70f;
        [SerializeField] float pickMinRadius = 0.13f;

        Transform root;
        Transform ghost;
        Material ghostMat;
        Material lineMat;
        readonly List<LineRenderer> outlines = new List<LineRenderer>();
        readonly List<Vector3> slots = new List<Vector3>();
        float size = 0.03f;
        float yaw;
        string scenario;
        int filled;
        int? nextSlot;
        bool done;
        LineRenderer zoneLine;
        LineRenderer pickLine;
        TextMesh zoneLabel;
        TextMesh pickLabel;
        Material zoneMat;
        Material pickMat;
        float[] zone;
        float[] pick;
        bool areasDirty;

        void Start()
        {
            if (anchor == null)
                anchor = WorldAnchor.Instance;
            Build();
            CobotBridge.Instance.Subscribe(Topics.TaskState, OnTaskState);
        }

        void OnDestroy()
        {
            if (CobotBridge.Instance != null)
                CobotBridge.Instance.Unsubscribe(Topics.TaskState, OnTaskState);
            if (ghostMat != null)
                Destroy(ghostMat);
            if (lineMat != null)
                Destroy(lineMat);
            if (zoneMat != null)
                Destroy(zoneMat);
            if (pickMat != null)
                Destroy(pickMat);
        }

        void OnTaskState(JObject msg)
        {
            scenario = (string)msg["scenario"];
            var stack = msg["stack"] as JObject;
            slots.Clear();
            nextSlot = null;
            filled = 0;
            done = false;
            if (stack == null)
                return;
            if (stack["slots"] is JArray arr)
                foreach (var s in arr)
                    if (s is JArray p && p.Count >= 3)
                        slots.Add(BaseFrame.ToUnity(p));
            size = stack["size"] != null ? (float)stack["size"] : size;
            yaw = stack["yaw_deg"] != null ? (float)stack["yaw_deg"] : 0f;
            filled = stack["filled"]?.Type == JTokenType.Integer ? (int)stack["filled"] : 0;
            nextSlot = stack["next_slot"]?.Type == JTokenType.Integer ? (int?)(int)stack["next_slot"] : null;
            done = stack["done"]?.Type == JTokenType.Boolean && (bool)stack["done"];
            SetArea(ref zone, stack["zone"] is JArray z && z.Count >= 4
                ? new[] { (float)z[0], (float)z[1], (float)z[2], (float)z[3] } : null);
            SetArea(ref pick, stack["pick"] is JObject p0 && p0["axis"] is JArray axis && axis.Count >= 2
                ? new[] { (float)axis[0], (float)axis[1], (float)p0["r_min"], (float)p0["r_max"] } : null);
        }

        void SetArea(ref float[] current, float[] next)
        {
            var same = current == null ? next == null : next != null && current.Length == next.Length;
            if (same && current != null)
                for (var i = 0; i < current.Length; i++)
                    same &= Mathf.Approximately(current[i], next[i]);
            if (same)
                return;
            current = next;
            areasDirty = true;
        }

        LineRenderer AreaLine(string name, Material mat)
        {
            var go = new GameObject(name);
            go.transform.SetParent(root, false);
            var lr = go.AddComponent<LineRenderer>();
            lr.useWorldSpace = false;
            lr.loop = true;
            lr.sharedMaterial = mat;
            lr.widthMultiplier = areaLineWidth;
            lr.numCornerVertices = 2;
            lr.positionCount = 0;
            return lr;
        }

        TextMesh AreaLabel(string name, string text, Color color)
        {
            var tm = UiKit.Text(root, name, Vector2.zero, areaLabelHeight, TextAnchor.MiddleCenter, color,
                FontStyle.Bold, text);
            tm.transform.localRotation = Quaternion.LookRotation(BaseFrame.ToUnity(0f, 0f, -1f),
                BaseFrame.ToUnity(-1f, 0f, 0f));
            return tm;
        }

        void BuildAreas()
        {
            areasDirty = false;
            zoneLine.gameObject.SetActive(zone != null);
            zoneLabel.gameObject.SetActive(zone != null);
            if (zone != null)
            {
                zoneLine.positionCount = 4;
                zoneLine.SetPosition(0, BaseFrame.ToUnity(zone[0], zone[2], areaLift));
                zoneLine.SetPosition(1, BaseFrame.ToUnity(zone[1], zone[2], areaLift));
                zoneLine.SetPosition(2, BaseFrame.ToUnity(zone[1], zone[3], areaLift));
                zoneLine.SetPosition(3, BaseFrame.ToUnity(zone[0], zone[3], areaLift));
                zoneLabel.transform.localPosition = BaseFrame.ToUnity(zone[0] - areaLabelHeight * 1.2f,
                    (zone[2] + zone[3]) / 2f, areaLift);
            }
            pickLine.gameObject.SetActive(pick != null);
            pickLabel.gameObject.SetActive(pick != null);
            if (pick != null)
            {
                const int steps = 32;
                var half = pickHalfAngleDeg * Mathf.Deg2Rad;
                var inner = Mathf.Min(Mathf.Max(pick[2], pickMinRadius), pick[3]);
                pickLine.positionCount = 2 * (steps + 1);
                for (var i = 0; i <= steps; i++)
                {
                    var a = -half + 2f * half * i / steps;
                    pickLine.SetPosition(i, BaseFrame.ToUnity(pick[0] + pick[3] * Mathf.Cos(a),
                        pick[1] + pick[3] * Mathf.Sin(a), areaLift));
                    pickLine.SetPosition(2 * steps + 1 - i, BaseFrame.ToUnity(pick[0] + inner * Mathf.Cos(a),
                        pick[1] + inner * Mathf.Sin(a), areaLift));
                }
                pickLabel.transform.localPosition = BaseFrame.ToUnity(pick[0] + pick[3] + areaLabelHeight * 1.2f,
                    pick[1], areaLift);
            }
        }

        void Build()
        {
            var shader = Shader.Find("Sprites/Default");
            ghostMat = new Material(shader) { renderQueue = 3000, color = ghostColor };
            lineMat = new Material(shader) { renderQueue = 3000, color = outlineColor };
            root = new GameObject("StackGhost").transform;
            root.SetParent(anchor.transform, false);
            var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cube.name = "next_slot";
            var collider = cube.GetComponent<Collider>();
            if (collider != null)
                Destroy(collider);
            cube.GetComponent<MeshRenderer>().sharedMaterial = ghostMat;
            ghost = cube.transform;
            ghost.SetParent(root, false);
            var human = new Color(UiKit.Human.r, UiKit.Human.g, UiKit.Human.b, 0.9f);
            var robot = new Color(UiKit.Robot.r, UiKit.Robot.g, UiKit.Robot.b, 0.9f);
            zoneMat = new Material(shader) { renderQueue = 3000, color = human };
            pickMat = new Material(shader) { renderQueue = 3000, color = robot };
            zoneLine = AreaLine("zone", zoneMat);
            pickLine = AreaLine("pick", pickMat);
            zoneLabel = AreaLabel("zone_label", "YOU BUILD HERE", human);
            pickLabel = AreaLabel("pick_label", "ROBOT PICKS HERE", robot);
            areasDirty = true;
            root.gameObject.SetActive(false);
        }

        LineRenderer Outline(int i)
        {
            while (outlines.Count <= i)
            {
                var go = new GameObject($"filled_{outlines.Count}");
                go.transform.SetParent(root, false);
                var lr = go.AddComponent<LineRenderer>();
                lr.useWorldSpace = false;
                lr.sharedMaterial = lineMat;
                lr.widthMultiplier = 0.0015f;
                lr.positionCount = WireCube.Length;
                for (var k = 0; k < WireCube.Length; k++)
                    lr.SetPosition(k, WireCube[k] * 0.5f);
                outlines.Add(lr);
            }
            return outlines[i];
        }

        static readonly Vector3[] WireCube =
        {
            new Vector3(-1, -1, -1), new Vector3(1, -1, -1), new Vector3(1, -1, 1), new Vector3(-1, -1, 1),
            new Vector3(-1, -1, -1), new Vector3(-1, 1, -1), new Vector3(1, 1, -1), new Vector3(1, -1, -1),
            new Vector3(1, 1, -1), new Vector3(1, 1, 1), new Vector3(1, -1, 1), new Vector3(1, 1, 1),
            new Vector3(-1, 1, 1), new Vector3(-1, -1, 1), new Vector3(-1, 1, 1), new Vector3(-1, 1, -1),
        };

        void Update()
        {
            var view = StackGhostLogic.Evaluate(scenario, slots.Count, filled, nextSlot, done);
            if (root.gameObject.activeSelf != view.Visible)
                root.gameObject.SetActive(view.Visible);
            if (!view.Visible)
                return;
            if (areasDirty)
                BuildAreas();
            var rot = Quaternion.Euler(0f, -yaw, 0f);
            ghost.gameObject.SetActive(view.Next >= 0);
            if (view.Next >= 0)
            {
                ghost.localPosition = slots[view.Next];
                ghost.localRotation = rot;
                ghost.localScale = Vector3.one * size;
            }
            for (var i = 0; i < outlines.Count; i++)
                outlines[i].gameObject.SetActive(false);
            foreach (var i in view.Filled)
            {
                var lr = Outline(i);
                lr.gameObject.SetActive(true);
                lr.transform.localPosition = slots[i];
                lr.transform.localRotation = rot;
                lr.transform.localScale = Vector3.one * size;
            }
        }
    }
}
