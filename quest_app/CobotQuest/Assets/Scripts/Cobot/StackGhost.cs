using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Cobot
{
    /// <summary>
    /// Stacking scenario: a translucent cube at the next slot of the pyramid and a faint wire outline at every filled
    /// slot, from task/state (TaskState.stack, base frame, placed under the WorldAnchor). Hidden in the other
    /// scenarios. What to show comes from StackGhostLogic (Cobot.Core).
    /// </summary>
    public class StackGhost : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [SerializeField] Color ghostColor = new Color(0.3f, 0.85f, 1f, 0.35f);
        [SerializeField] Color outlineColor = new Color(1f, 1f, 1f, 0.25f);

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
