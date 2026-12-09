using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace Cobot
{
    /// <summary>
    /// Streams both hands as HandSample on the hand topic. Two stamps per sample, both on the QuestClock:
    /// quest_pose_stamp is the time the runtime gives for the joint poses (HandState.SampleTimeStamp; with
    /// Step.Render on OpenXR this is the predicted display time, i.e. in the future), quest_stamp is the capture time
    /// used for latency: the pose stamp if it is not ahead of the moment the pose was read, otherwise the read time.
    /// The pipeline delay before the read (camera to pose) is not visible here; the PC adds it as tracking_latency
    /// (measured offline). Velocity is differenced over the pose stamps, which match the poses.
    /// </summary>
    public class HandStreamer : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [SerializeField] float rateHz = 60f;
        [SerializeField] float pinchClosed = 0.015f;
        [SerializeField] float pinchOpen = 0.06f;
        [SerializeField] float velocitySmoothing = 0.02f;
        [SerializeField] float velocityMaxGap = 0.1f;
        [SerializeField] float maxHandSpeed = 5f;
        [SerializeField] float maxStampSkew = 1f;

        static readonly OVRSkeleton.BoneId[] Joints =
        {
            OVRSkeleton.BoneId.XRHand_Palm,
            OVRSkeleton.BoneId.XRHand_Wrist,
            OVRSkeleton.BoneId.XRHand_ThumbMetacarpal,
            OVRSkeleton.BoneId.XRHand_ThumbProximal,
            OVRSkeleton.BoneId.XRHand_ThumbDistal,
            OVRSkeleton.BoneId.XRHand_ThumbTip,
            OVRSkeleton.BoneId.XRHand_IndexMetacarpal,
            OVRSkeleton.BoneId.XRHand_IndexProximal,
            OVRSkeleton.BoneId.XRHand_IndexIntermediate,
            OVRSkeleton.BoneId.XRHand_IndexDistal,
            OVRSkeleton.BoneId.XRHand_IndexTip,
            OVRSkeleton.BoneId.XRHand_MiddleMetacarpal,
            OVRSkeleton.BoneId.XRHand_MiddleProximal,
            OVRSkeleton.BoneId.XRHand_MiddleIntermediate,
            OVRSkeleton.BoneId.XRHand_MiddleDistal,
            OVRSkeleton.BoneId.XRHand_MiddleTip,
            OVRSkeleton.BoneId.XRHand_RingMetacarpal,
            OVRSkeleton.BoneId.XRHand_RingProximal,
            OVRSkeleton.BoneId.XRHand_RingIntermediate,
            OVRSkeleton.BoneId.XRHand_RingDistal,
            OVRSkeleton.BoneId.XRHand_RingTip,
            OVRSkeleton.BoneId.XRHand_LittleMetacarpal,
            OVRSkeleton.BoneId.XRHand_LittleProximal,
            OVRSkeleton.BoneId.XRHand_LittleIntermediate,
            OVRSkeleton.BoneId.XRHand_LittleDistal,
            OVRSkeleton.BoneId.XRHand_LittleTip,
        };

        const int Palm = 0;
        const int ThumbTip = 5;
        const int IndexProximal = 7;
        const int IndexTip = 10;

        class TrackedHand
        {
            public string side;
            public OVRSkeleton skeleton;
            public OVRHand hand;
            public OVRPlugin.HandState state;
            public HandVelocityEstimator velocity;
            public readonly Vector3[] points = new Vector3[26];
            public Vector3 palmWorld;
            public bool tracked;
            public double captureStamp;
            public double poseStamp;
            public double lastSentStamp = double.NaN;
            public float lastSendTime = -1f;
            public long seq;
        }

        readonly List<TrackedHand> hands = new List<TrackedHand>();
        readonly Dictionary<OVRSkeleton.BoneId, Transform> bones = new Dictionary<OVRSkeleton.BoneId, Transform>();
        float nextSearch;
        bool warned;
        bool warnedStamp;

        public int HandCount => hands.Count;
        public float LastTrackedTime { get; private set; } = -1f;

        void Start()
        {
            if (anchor == null)
                anchor = WorldAnchor.Instance;
        }

        void Update()
        {
            if (hands.Count < 2 && Time.unscaledTime >= nextSearch)
                FindHands();
            if (!QuestClock.Ready)
                return;
            foreach (var h in hands)
                Sample(h);
            var bridge = CobotBridge.Instance;
            if (bridge == null || !bridge.Connected)
                return;
            var now = Time.unscaledTime;
            var minInterval = 0.75f / rateHz;
            foreach (var h in hands)
            {
                if (now - h.lastSendTime < minInterval)
                    continue;
                if (h.tracked && h.poseStamp == h.lastSentStamp)
                    continue;
                if (!h.tracked && now - h.lastSendTime < 1f / rateHz)
                    continue;
                Send(bridge, h);
                h.lastSendTime = now;
                h.lastSentStamp = h.tracked ? h.poseStamp : double.NaN;
            }
        }

        void FindHands()
        {
            nextSearch = Time.unscaledTime + 1f;
            var found = new List<TrackedHand>();
            foreach (var skeleton in FindObjectsByType<OVRSkeleton>(FindObjectsSortMode.None))
            {
                var type = skeleton.GetSkeletonType();
                string side = null;
                if (type == OVRSkeleton.SkeletonType.XRHandLeft)
                    side = "left";
                else if (type == OVRSkeleton.SkeletonType.XRHandRight)
                    side = "right";
                if (side == null)
                    continue;
                var existing = hands.Find(h => h.skeleton == skeleton);
                found.Add(existing ?? new TrackedHand
                {
                    side = side,
                    skeleton = skeleton,
                    hand = skeleton.GetComponent<OVRHand>(),
                    velocity = new HandVelocityEstimator(),
                });
            }
            hands.Clear();
            hands.AddRange(found);
            if (hands.Count == 0 && !warned && Time.unscaledTime > 5f)
            {
                Debug.LogWarning("HandStreamer: no OVRSkeleton with an XRHand skeleton in the scene. Add the Hand Tracking building block.");
                warned = true;
            }
        }

        void Sample(TrackedHand h)
        {
            h.velocity.SmoothingTime = velocitySmoothing;
            h.velocity.MaxGap = velocityMaxGap;
            h.velocity.MaxSpeed = maxHandSpeed;
            var skeleton = h.skeleton;
            h.tracked = skeleton != null && skeleton.IsInitialized && skeleton.IsDataValid &&
                        (h.hand == null || h.hand.IsTracked) && !QrCalibration.HoldHands && ReadJoints(h);
            if (!h.tracked)
            {
                h.velocity.Reset();
                return;
            }
            var read = QuestClock.Now();
            h.poseStamp = PoseStamp(h, read);
            h.captureStamp = HandStamps.Capture(h.poseStamp, read);
            h.velocity.Add(h.poseStamp, h.palmWorld.x, h.palmWorld.y, h.palmWorld.z);
            LastTrackedTime = Time.unscaledTime;
        }

        double PoseStamp(TrackedHand h, double now)
        {
            if (!QuestClock.UsesXrClock)
                return now;
            var side = h.side == "left" ? OVRPlugin.Hand.HandLeft : OVRPlugin.Hand.HandRight;
            if (!OVRPlugin.GetHandState(OVRPlugin.Step.Render, side, ref h.state))
                return now;
            var stamp = h.state.SampleTimeStamp;
            if (stamp > 0 && System.Math.Abs(stamp - now) < maxStampSkew)
                return stamp;
            if (!warnedStamp)
            {
                Debug.LogWarning($"HandStreamer: hand SampleTimeStamp {stamp:F4} is not on the XR clock ({now:F4}), using the frame time instead.");
                warnedStamp = true;
            }
            return now;
        }

        void Send(CobotBridge bridge, TrackedHand h)
        {
            h.seq++;
            var msg = new JObject
            {
                ["type"] = "HandSample",
                ["side"] = h.side,
                ["source"] = "quest",
                ["stamp"] = CobotBridge.Now(),
                ["seq"] = h.seq,
            };
            if (!h.tracked)
            {
                msg["tracked"] = false;
                msg["joints"] = new JArray();
                msg["position"] = null;
                msg["velocity"] = null;
                msg["quest_stamp"] = QuestClock.Now();
                msg["confidence"] = 0.0;
                bridge.Publish(Topics.Hand, msg);
                return;
            }
            var points = h.points;
            var joints = new JArray();
            foreach (var p in points)
                joints.Add(BaseFrame.ToArray(p));
            var pinch = 1f - Mathf.InverseLerp(pinchClosed, pinchOpen, Vector3.Distance(points[ThumbTip], points[IndexTip]));
            var dir = (points[IndexTip] - points[IndexProximal]).normalized;
            msg["tracked"] = true;
            msg["joints"] = joints;
            msg["pinch"] = System.Math.Round(pinch, 3);
            msg["ray_origin"] = BaseFrame.ToArray(points[IndexTip]);
            msg["ray_dir"] = BaseFrame.ToArray(dir);
            msg["position"] = BaseFrame.ToArray(points[Palm]);
            if (h.velocity.HasVelocity)
            {
                var world = new Vector3((float)h.velocity.Vx, (float)h.velocity.Vy, (float)h.velocity.Vz);
                msg["velocity"] = BaseFrame.ToArray(anchor.ToBaseDirection(world));
            }
            else
            {
                msg["velocity"] = null;
            }
            msg["quest_stamp"] = h.captureStamp;
            msg["quest_pose_stamp"] = h.poseStamp;
            msg["confidence"] = Confidence(h.hand);
            bridge.Publish(Topics.Hand, msg);
        }

        static double Confidence(OVRHand hand)
        {
            if (hand == null)
                return 1.0;
            return hand.HandConfidence == OVRHand.TrackingConfidence.High ? 1.0 : 0.0;
        }

        bool ReadJoints(TrackedHand h)
        {
            bones.Clear();
            foreach (var bone in h.skeleton.Bones)
                if (bone != null && bone.Transform != null)
                    bones[bone.Id] = bone.Transform;
            for (var i = 0; i < Joints.Length; i++)
            {
                if (!bones.TryGetValue(Joints[i], out var t))
                    return false;
                if (i == Palm)
                    h.palmWorld = t.position;
                h.points[i] = anchor.ToBase(t.position);
            }
            return true;
        }
    }
}
