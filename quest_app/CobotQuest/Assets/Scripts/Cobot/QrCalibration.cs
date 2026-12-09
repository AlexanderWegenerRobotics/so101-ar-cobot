using System.Collections.Generic;
using UnityEngine;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace Cobot
{
    // Places the robot base frame (WorldAnchor) from the QR codes on the base plate. The headset tracks the codes,
    // their centers are averaged, and QrFit finds the level pose that puts the codes where config/world_markers.yaml
    // says they are. Once it fits it locks, and A no longer moves the frame. B scans again.
    // Green squares show where the codes should be: after the lock they must sit on the printed codes.
    public class QrCalibration : MonoBehaviour
    {
        public static QrCalibration Instance { get; private set; }
        public bool Locked { get; private set; }

        // With the real arm (no sim scene streamed) hands are sent as not tracked while the frame is not placed
        // from the codes, so the supervisor treats them as lost instead of trusting a wrong frame
        public static bool HoldHands => Instance != null && !Instance.frameValid && !Instance.SimScene &&
                                        (Instance.trackerReady || !UseQr);

        // The headset reports the code positions in a space we could not map to Unity's yet (right spacing and
        // height, 1-2 m off on the table). Until that is solved the frame comes from touching the code centers
        // with the right index fingertip: hand tracking is in Unity's space, the same one the hands are sent in.
        const bool UseQr = false;

        bool frameValid;
        WorldRenderer simWorld;
        bool SimScene
        {
            get
            {
                if (simWorld == null)
                    simWorld = FindFirstObjectByType<WorldRenderer>();
                return simWorld != null && simWorld.SceneVersion != null;
            }
        }

        // config/world_markers.yaml, base frame (x forward, y left, z up), code centers and code size
        static readonly (string payload, Vector3 pos, float size)[] Markers =
        {
            ("so101-W1", new Vector3(0.0111f, 0.0915f, 0.0034f), 0.0504f),
            ("so101-W2", new Vector3(0.0111f, -0.0915f, 0.0034f), 0.0504f),
            ("so101-W3", new Vector3(0.1116f, 0.0f, 0.0034f), 0.042f),
        };

        const int Window = 60;
        const int MinSamples = 30;
        const int MinMarkers = 2;
        const float WaitForAll = 10f;
        const float MaxRms = 0.008f;
        const float MoveThreshold = 0.015f;
        const float SampleInterval = 0.1f;
        const float FetchInterval = 1f;

        WorldAnchor anchor;
        Camera cam;
        Transform trackingSpace;
        OVRAnchor.Tracker tracker;
        bool trackerReady, fetching, permissionAsked;
        float nextFetch, nextSample, eligibleSince = -1f;
        readonly List<OVRAnchor> trackables = new();
        readonly Dictionary<string, Queue<Vector3>> samples = new();
        readonly HashSet<System.Guid> enabling = new();
        readonly HashSet<string> reported = new();
        TextMesh label;
        string status = "QR: starting";
        string lastStatus;
        int corrections;
        string found = "no codes found";
        float lockedAt = -1f;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Install()
        {
            var a = FindAnyObjectByType<WorldAnchor>();
            if (a != null && a.GetComponent<QrCalibration>() == null)
                a.gameObject.AddComponent<QrCalibration>();
        }

        void Awake()
        {
            Instance = this;
            anchor = GetComponent<WorldAnchor>();
        }

        void Start()
        {
            cam = Camera.main;
            MakeGhosts();
            MakeLabel();
        }

        void OnEnable()
        {
            OVRManager.HMDMounted += OnTrackingReset;
            OVRManager.TrackingAcquired += OnTrackingReset;
            if (OVRManager.display != null)
                OVRManager.display.RecenteredPose += OnTrackingReset;
        }

        void OnDisable()
        {
            OVRManager.HMDMounted -= OnTrackingReset;
            OVRManager.TrackingAcquired -= OnTrackingReset;
            if (OVRManager.display != null)
                OVRManager.display.RecenteredPose -= OnTrackingReset;
        }

        void OnTrackingReset()
        {
            // the frame keeps its old world pose while the tracking space moved: start over with fresh samples, the
            // frame follows as soon as the codes are seen again
            samples.Clear();
            frameValid = false;
            touches.Clear();
            Debug.Log("[QrCalibration] tracking reset (recenter, headset on, tracking back), look at the plate");
            if (Locked)
                status = "QR: tracking was reset, look at the plate (hands held back)";
        }

        void OnDestroy()
        {
            tracker?.Dispose();
        }

        void Update()
        {
            if (OVRInput.GetDown(OVRInput.Button.Two))
                Rescan();

            if (!UseQr)
            {
                TouchUpdate();
            }
            else if (!trackerReady)
            {
                if (Time.unscaledTime >= nextStartTry)
                {
                    nextStartTry = Time.unscaledTime + 0.25f;
                    StartTracker();
                }
            }
            else
            {
                // keeps watching the codes after the lock: if the headset's tracking jumps (recenter, taking the
                // headset off, lost tracking), the codes move against the frame and the frame follows them
                if (Time.unscaledTime >= nextFetch && !fetching)
                    Fetch();
                if (Time.unscaledTime >= nextSample)
                {
                    nextSample = Time.unscaledTime + SampleInterval;
                    Sample();
                    TryLock();
                }
            }

            if (status != lastStatus)
            {
                lastStatus = status;
                lockedAt = Locked ? Time.unscaledTime : -1f;
                Debug.Log($"[QrCalibration] {status}");
            }
            if (label != null && cam != null)
            {
                var hide = Locked && Time.unscaledTime - lockedAt > 8f;
                label.text = hide ? "" : status;
                var head = cam.transform;
                label.transform.SetPositionAndRotation(head.position + head.forward * 0.6f - head.up * 0.18f,
                    Quaternion.LookRotation(head.forward, head.up));
            }
        }

        public void Rescan()
        {
            Locked = false;
            frameValid = false;
            samples.Clear();
            reported.Clear();
            touches.Clear();
            eligibleSince = -1f;
            status = UseQr ? "QR: scanning, look at the base plate" : "";
        }

        bool HasPermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            if (Permission.HasUserAuthorizedPermission(OVRPermissionsRequester.ScenePermission))
                return true;
            if (!permissionAsked)
            {
                permissionAsked = true;
                Permission.RequestUserPermission(OVRPermissionsRequester.ScenePermission);
            }
            status = "QR: allow spatial data in the dialog";
            return false;
#else
            return true;
#endif
        }

        bool starting;
        int supportChecks;
        float nextStartTry;

        async void StartTracker()
        {
            if (starting || !HasPermission())
                return;
            if (!OVRAnchor.TrackerConfiguration.QRCodeTrackingSupported)
            {
                // the runtime can answer false until the session is fully up, so ask again for a while
                if (supportChecks++ < 60)
                {
                    status = "QR: waiting for QR tracking support";
                    return;
                }
                starting = true;
                status = "QR tracking not supported (experimental features on? headset OS updated?), place with A";
                return;
            }
            starting = true;
            tracker = new OVRAnchor.Tracker();
            var result = await tracker.ConfigureAsync(new OVRAnchor.TrackerConfiguration { QRCodeTrackingEnabled = true });
            if (!result.Success || !tracker.Configuration.QRCodeTrackingEnabled)
            {
                status = $"QR tracker failed ({result.Status}), place with A";
                Debug.LogWarning($"[QrCalibration] configure failed: {result.Status}");
                return;
            }
            trackerReady = true;
            status = "QR: scanning, look at the base plate";
        }

        async void Fetch()
        {
            fetching = true;
            nextFetch = Time.unscaledTime + FetchInterval;
            var fetched = new List<OVRAnchor>();
            var result = await tracker.FetchTrackablesAsync(fetched);
            if (result.Success)
            {
                trackables.Clear();
                trackables.AddRange(fetched);
            }
            fetching = false;
        }

        void Sample()
        {
            if (cam == null)
                cam = Camera.main;
            if (trackingSpace == null)
            {
                var rig = FindAnyObjectByType<OVRCameraRig>();
                if (rig != null)
                    trackingSpace = rig.trackingSpace;
            }
            var payloads = new List<string>();
            foreach (var t in trackables)
            {
                if (!t.TryGetComponent<OVRMarkerPayload>(out var payload) || !payload.IsEnabled)
                {
                    payloads.Add("?");
                    continue;
                }
                // the runtime hands the string over with its terminating 0 byte
                var text = (payload.AsString() ?? "").TrimEnd('\0').Trim();
                if (IndexOf(text) < 0)
                {
                    payloads.Add($"'{text}' (not ours)");
                    continue;
                }
                var name = text.Substring(6);
                if (!t.TryGetComponent<OVRLocatable>(out var loc))
                {
                    payloads.Add($"{name} no pose");
                    continue;
                }
                if (!loc.IsEnabled)
                {
                    payloads.Add($"{name} enabling");
                    if (enabling.Add(t.Uuid))
                        EnableLocatable(loc, t.Uuid);
                    continue;
                }
                if (!loc.TryGetSceneAnchorPose(out var pose) || !pose.IsPositionTracked || trackingSpace == null)
                {
                    payloads.Add($"{name} not located");
                    continue;
                }
                // The code pose is in OVRPlugin's tracking origin, which under Unity OpenXR is not the rig's tracking
                // space (another origin and yaw, same floor: the frame landed 1-2 m off, at the right height). Go
                // through the head, which both know: head pose in OVRPlugin's origin and the center eye in Unity.
                var raw = ToTrackingSpace(pose.Position.Value);
                if (!raw.HasValue)
                {
                    payloads.Add($"{name} picking axis convention");
                    continue;
                }
                Vector3? world = trackingSpace.TransformPoint(raw.Value);
                Quaternion? rot = Quaternion.identity;
                if (!world.HasValue || !rot.HasValue)
                {
                    payloads.Add($"{name} not located");
                    continue;
                }
                // The anchor need not sit on the code's center: take the center of the code's 2D bounds, which
                // lie in the anchor's xy plane (the runtime enables them on QR trackables)
                var box = new Rect(0f, 0f, 0f, 0f);
                var hasBox = false;
                if (t.TryGetComponent<OVRBounded2D>(out var bounds) && bounds.IsEnabled)
                {
                    try { box = bounds.BoundingBox; hasBox = true; }
                    catch (System.InvalidOperationException) { }
                }
                if (hasBox)
                {
                    // another print of the same code lying around (old sheet, cut stickers) has another size
                    var plateSize = Markers[IndexOf(text)].size;
                    if (Mathf.Abs(box.width - plateSize) > 0.2f * plateSize)
                    {
                        payloads.Add($"{name} wrong size {box.width * 1000:F0} mm, ignored");
                        continue;
                    }
                    world = world.Value + rot.Value * new Vector3(box.center.x, box.center.y, 0f);
                }
                if (!reported.Contains(text + t.Uuid))
                {
                    reported.Add(text + t.Uuid);
                    Debug.Log(!hasBox ? $"[QrCalibration] {name} has no bounds, using the anchor position" : $"[QrCalibration] {name} bounds center ({box.center.x * 1000:F1}, {box.center.y * 1000:F1}) mm, size {box.width * 1000:F1} x {box.height * 1000:F1} mm, plate code {Markers[IndexOf(text)].size * 1000:F1} mm");
                }
                // one queue per detected code, not per payload: a second print of the same code elsewhere in the
                // room stays separate, and TryLock picks the copies that fit the plate
                var key = text + "|" + t.Uuid;
                if (!samples.TryGetValue(key, out var q))
                    samples[key] = q = new Queue<Vector3>();
                q.Enqueue(world.Value);
                while (q.Count > Window)
                    q.Dequeue();
                payloads.Add($"{name} {System.Math.Min(q.Count, MinSamples)}/{MinSamples}");
            }
            found = payloads.Count == 0 ? "no codes found" : "found " + string.Join(", ", payloads);
        }

        async void EnableLocatable(OVRLocatable loc, System.Guid id)
        {
            await loc.SetEnabledAsync(true);
            enabling.Remove(id);
        }

        // Touch calibration: hold the right index fingertip still on the center of W1, then W2, then W3.
        const float TouchHold = 1.2f;
        const float TouchStill = 0.006f;
        const float TouchLift = 0.05f;
        const float TouchMaxRms = 0.03f;
        const float FingertipAbovePaper = 0.008f;
        readonly List<Vector3> touches = new();
        readonly Queue<(float t, Vector3 p)> tipTrail = new();
        Transform rightTip;
        OVRSkeleton rightSkeleton;
        bool waitLift;
        Vector3 lastTouch;

        void TouchUpdate()
        {
            if (Locked && frameValid)
                return;
            if (rightTip == null || rightSkeleton == null)
            {
                foreach (var sk in FindObjectsByType<OVRSkeleton>(FindObjectsSortMode.None))
                {
                    if (sk.GetSkeletonType() != OVRSkeleton.SkeletonType.XRHandRight || sk.Bones == null)
                        continue;
                    foreach (var b in sk.Bones)
                        if (b != null && b.Id == OVRSkeleton.BoneId.XRHand_IndexTip)
                        {
                            rightTip = b.Transform;
                            rightSkeleton = sk;
                        }
                }
            }
            var next = Markers[touches.Count].payload.Substring(6);
            if (rightTip == null || !rightSkeleton.IsDataValid)
            {
                status = $"Touch calibration: show your right hand, then touch the center of {next}";
                tipTrail.Clear();
                return;
            }
            var now = Time.unscaledTime;
            var tip = rightTip.position;
            var rightHand = rightSkeleton.GetComponent<OVRHand>();
            // a hand that is not really tracked reports its bones at the origin
            if (tip.sqrMagnitude < 0.01f || (rightHand != null && (!rightHand.IsTracked ||
                rightHand.HandConfidence != OVRHand.TrackingConfidence.High)))
            {
                tipTrail.Clear();
                return;
            }
            if (waitLift)
            {
                status = touches.Count == 0 ? "Lift the finger, then touch the center of W1" : $"Got it. Lift the finger, then touch the center of {next}";
                if (Vector3.Distance(tip, lastTouch) > TouchLift)
                    waitLift = false;
                return;
            }
            tipTrail.Enqueue((now, tip));
            while (tipTrail.Count > 0 && now - tipTrail.Peek().t > TouchHold)
                tipTrail.Dequeue();
            var mean = Vector3.zero;
            foreach (var e in tipTrail)
                mean += e.p / tipTrail.Count;
            var still = tipTrail.Count >= 10 && now - tipTrail.Peek().t > TouchHold * 0.9f;
            foreach (var e in tipTrail)
                if (Vector3.Distance(e.p, mean) > TouchStill)
                    still = false;
            status = $"Touch calibration {touches.Count}/{Markers.Length}: hold your right index fingertip still on the center of {next}";
            if (!still)
                return;
            touches.Add(mean);
            lastTouch = mean;
            waitLift = true;
            tipTrail.Clear();
            Debug.Log($"[QrCalibration] touched {next} at {mean:F3}");
            if (touches.Count < Markers.Length)
                return;
            // the touches are fit in every order: W1 is on the robot's left, which is your right when you face it
            int[][] orders = { new[] { 0, 1, 2 }, new[] { 0, 2, 1 }, new[] { 1, 0, 2 }, new[] { 1, 2, 0 }, new[] { 2, 0, 1 }, new[] { 2, 1, 0 } };
            var bestRms = double.PositiveInfinity;
            double yaw = 0;
            double[] t = null;
            string dist = "";
            foreach (var order in orders)
            {
                var local = new double[Markers.Length][];
                var world = new double[Markers.Length][];
                for (var i = 0; i < Markers.Length; i++)
                {
                    var m = Markers[order[i]];
                    var u = BaseFrame.ToUnity(m.pos.x, m.pos.y, m.pos.z + FingertipAbovePaper);
                    local[i] = new double[] { u.x, u.y, u.z };
                    world[i] = new double[] { touches[i].x, touches[i].y, touches[i].z };
                }
                if (!QrFit.Solve(local, world, out var y, out var tr, out var r) || r >= bestRms)
                    continue;
                bestRms = r;
                yaw = y;
                t = tr;
                dist = Distances(new List<double[]>(local), new List<double[]>(world));
            }
            var rms = bestRms;
            touches.Clear();
            if (t == null || rms > TouchMaxRms)
            {
                status = $"Touches do not fit the sheet ({rms * 1000:F0} mm, {dist}), lift the finger and start again";
                Debug.Log($"[QrCalibration] {status}");
                return;
            }
            waitLift = false;
            anchor.SetPose(new Vector3((float)t[0], (float)t[1], (float)t[2]), Quaternion.Euler(0f, (float)yaw, 0f));
            Locked = true;
            frameValid = true;
            status = $"Frame placed by touch, fit {rms * 1000:F0} mm, {dist}";
            Debug.Log($"[QrCalibration] {status}, pos {anchor.transform.position:F3}, yaw {yaw:F1}");
        }

        void TryLock()
        {
            // candidates per plate code: every detected copy with enough samples
            var candidates = new List<List<Vector3>>();
            var copies = new List<string>();
            foreach (var m in Markers)
            {
                var list = new List<Vector3>();
                foreach (var kv in samples)
                    if (kv.Key.StartsWith(m.payload + "|") && kv.Value.Count >= MinSamples)
                        list.Add(Median(kv.Value));
                candidates.Add(list);
                if (list.Count > 1)
                    copies.Add($"{m.payload.Substring(6)} x{list.Count}");
            }
            // every way of picking at most one copy per code; most codes first, then the best fit
            var local = new List<double[]>();
            var world = new List<double[]>();
            var seen = new List<string>();
            var bestRms = double.PositiveInfinity;
            var pick = new int[Markers.Length];
            void Search(int i)
            {
                if (i == Markers.Length)
                {
                    var l = new List<double[]>();
                    var w = new List<double[]>();
                    var names = new List<string>();
                    for (var k = 0; k < Markers.Length; k++)
                    {
                        if (pick[k] < 0)
                            continue;
                        var m = Markers[k];
                        var u = BaseFrame.ToUnity(m.pos.x, m.pos.y, m.pos.z);
                        var c = candidates[k][pick[k]];
                        l.Add(new double[] { u.x, u.y, u.z });
                        w.Add(new double[] { c.x, c.y, c.z });
                        names.Add(m.payload.Substring(6));
                    }
                    if (l.Count < MinMarkers)
                        return;
                    if (!QrFit.Solve(l.ToArray(), w.ToArray(), out _, out _, out var r))
                        return;
                    // a set that fits beats one that does not, then more codes, then the smaller error
                    var fits = r <= MaxRms;
                    var bestFits = bestRms <= MaxRms;
                    var better = fits != bestFits ? fits
                        : l.Count != local.Count ? l.Count > local.Count
                        : r < bestRms;
                    if (better)
                    {
                        bestRms = r;
                        local = l;
                        world = w;
                        seen = names;
                    }
                    return;
                }
                for (var c = -1; c < candidates[i].Count; c++)
                {
                    pick[i] = c;
                    Search(i + 1);
                }
            }
            Search(0);
            if (copies.Count > 0 && !Locked)
                found += $" (copies: {string.Join(", ", copies)}, picking the ones that fit)";
            var seenText = seen.Count > 0 ? string.Join(" ", seen) : "none";
            if (local.Count < MinMarkers)
            {
                eligibleSince = -1f;
                if (!Locked)
                    status = $"QR: scanning, {found}";
                return;
            }
            if (!QrFit.Solve(local.ToArray(), world.ToArray(), out var yaw, out var t, out var rms))
                return;
            if (rms > MaxRms)
            {
                if (Locked)
                    return;
                status = $"QR: {seenText} do not fit ({rms * 1000:F0} mm), {Distances(local, world)}";
                eligibleSince = -1f;
                return;
            }
            if (eligibleSince < 0f)
                eligibleSince = Time.unscaledTime;
            if (!Locked && local.Count < Markers.Length && Time.unscaledTime - eligibleSince < WaitForAll)
            {
                status = $"QR: have {seenText}, looking for the rest";
                return;
            }
            var newPos = new Vector3((float)t[0], (float)t[1], (float)t[2]);
            var newRot = Quaternion.Euler(0f, (float)yaw, 0f);
            if (Locked)
            {
                // largest move of a plate code between the current frame and the fresh fit
                var shift = 0f;
                foreach (var l in local)
                {
                    var p = new Vector3((float)l[0], (float)l[1], (float)l[2]);
                    shift = Mathf.Max(shift, Vector3.Distance(anchor.transform.TransformPoint(p), newPos + newRot * p));
                }
                if (shift < MoveThreshold)
                {
                    if (!frameValid)
                    {
                        frameValid = true;
                        status = $"QR locked, frame checked after the reset, fit {rms * 1000:F1} mm";
                    }
                    return;
                }
                anchor.SetPose(newPos, newRot);
                samples.Clear();
                frameValid = true;
                corrections++;
                status = $"QR locked, frame moved {shift * 1000:F0} mm and followed ({corrections}x), fit {rms * 1000:F1} mm";
                Debug.Log($"[QrCalibration] {status}");
                return;
            }
            anchor.SetPose(newPos, newRot);
            samples.Clear();
            Locked = true;
            frameValid = true;
            status = $"QR locked: {seenText}, fit {rms * 1000:F1} mm (B: scan again), {Distances(local, world)}";
            Debug.Log($"[QrCalibration] {status}, pos {anchor.transform.position:F3}, yaw {yaw:F1}");
        }

        static string Distances(List<double[]> local, List<double[]> world)
        {
            var parts = new List<string>();
            for (var i = 0; i < local.Count; i++)
                for (var j = i + 1; j < local.Count; j++)
                    parts.Add($"{Dist(world[i], world[j]) * 1000:F0}/{Dist(local[i], local[j]) * 1000:F0}");
            return "measured/plate mm " + string.Join(" ", parts);
        }

        static double Dist(double[] a, double[] b) =>
            System.Math.Sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));

        static Vector3 Median(Queue<Vector3> q)
        {
            var xs = new List<float>(); var ys = new List<float>(); var zs = new List<float>();
            foreach (var p in q) { xs.Add(p.x); ys.Add(p.y); zs.Add(p.z); }
            xs.Sort(); ys.Sort(); zs.Sort();
            var m = xs.Count / 2;
            return new Vector3(xs[m], ys[m], zs[m]);
        }

        // The code positions came out mirrored or turned against the hands (right spacing and height, 1-2 m off
        // on the table). A code is only detected while the headset looks at it, so the right axis convention is
        // the one that puts it in front of the head and close. Vote over the first samples, then keep it.
        static readonly string[] Conventions = { "as is", "z flipped", "x flipped", "turned 180" };
        readonly int[] votes = new int[4];
        int convention = -1;
        int checks;

        static Vector3 Apply(int c, Vector3 p) => c switch
        {
            1 => new Vector3(p.x, p.y, -p.z),
            2 => new Vector3(-p.x, p.y, p.z),
            3 => new Vector3(-p.x, p.y, -p.z),
            _ => p,
        };

        Vector3? ToTrackingSpace(Vector3 p)
        {
            if (convention >= 0)
                return Apply(convention, p);
            if (centerEye == null)
            {
                var rig = FindAnyObjectByType<OVRCameraRig>();
                if (rig != null)
                    centerEye = rig.centerEyeAnchor;
            }
            if (centerEye == null)
                return null;
            var head = trackingSpace.InverseTransformPoint(centerEye.position);
            var fwd = trackingSpace.InverseTransformDirection(centerEye.forward);
            var line = "";
            for (var c = 0; c < 4; c++)
            {
                var d = Apply(c, p) - head;
                var cos = Vector3.Dot(d.normalized, fwd);
                line += $"{Conventions[c]} {d.magnitude:F2} m, cos {cos:F2}; ";
                if (d.magnitude < 1.2f && cos > 0.6f)
                    votes[c]++;
            }
            var total = votes[0] + votes[1] + votes[2] + votes[3];
            if (total >= 20)
            {
                var best = 0;
                for (var c = 1; c < 4; c++)
                    if (votes[c] > votes[best])
                        best = c;
                convention = best;
                Debug.Log($"[QrCalibration] axis convention: {Conventions[best]} (votes {votes[0]} {votes[1]} {votes[2]} {votes[3]}); last sample {line}");
                return Apply(convention, p);
            }
            if (checks++ % 10 == 0)
                Debug.Log($"[QrCalibration] convention check: {line}");
            return null;
        }

        Transform centerEye;
        bool loggedOrigin;

        // a point in OVRPlugin's tracking origin to Unity world; headRot takes a rotation along
        Vector3? ToWorld(Vector3 p, out Quaternion headRot)
        {
            headRot = Quaternion.identity;
            if (centerEye == null)
            {
                var rig = FindAnyObjectByType<OVRCameraRig>();
                if (rig != null)
                    centerEye = rig.centerEyeAnchor;
            }
            if (centerEye == null)
                return null;
            var head = OVRPlugin.GetNodePose(OVRPlugin.Node.EyeCenter, OVRPlugin.Step.Render).ToOVRPose();
            if (head.orientation == Quaternion.identity && head.position == Vector3.zero)
                return null;
            var inv = Quaternion.Inverse(head.orientation);
            headRot = centerEye.rotation * inv;
            var world = centerEye.TransformPoint(inv * (p - head.position));
            if (!loggedOrigin && trackingSpace != null)
            {
                loggedOrigin = true;
                Debug.Log($"[QrCalibration] OVRPlugin origin against the rig's tracking space: a code at {trackingSpace.TransformPoint(p):F3} through the rig is at {world:F3} through the head");
            }
            return world;
        }

        static int IndexOf(string payload)
        {
            for (var i = 0; i < Markers.Length; i++)
                if (Markers[i].payload == payload)
                    return i;
            return -1;
        }

        void MakeGhosts()
        {
            var mat = new Material(Shader.Find("Sprites/Default")) { color = new Color(0.2f, 1f, 0.3f, 0.9f) };
            foreach (var m in Markers)
            {
                var go = new GameObject($"QrGhost {m.payload}");
                go.transform.SetParent(transform, false);
                go.transform.localPosition = BaseFrame.ToUnity(m.pos.x, m.pos.y, m.pos.z) + Vector3.up * 0.001f;
                var lr = go.AddComponent<LineRenderer>();
                lr.useWorldSpace = false;
                lr.loop = true;
                lr.positionCount = 4;
                lr.widthMultiplier = 0.002f;
                lr.sharedMaterial = mat;
                var h = m.size / 2f;
                lr.SetPositions(new[]
                {
                    new Vector3(-h, 0f, -h), new Vector3(-h, 0f, h), new Vector3(h, 0f, h), new Vector3(h, 0f, -h),
                });
            }
        }

        void MakeLabel()
        {
            var go = new GameObject("QrStatus");
            label = go.AddComponent<TextMesh>();
            label.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            go.GetComponent<MeshRenderer>().sharedMaterial = label.font.material;
            label.characterSize = 0.0015f;
            label.fontSize = 60;
            label.anchor = TextAnchor.MiddleCenter;
            label.color = new Color(0.4f, 1f, 1f);
        }
    }
}
