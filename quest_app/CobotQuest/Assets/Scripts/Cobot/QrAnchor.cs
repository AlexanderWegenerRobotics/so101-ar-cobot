using System.Collections.Generic;
using Meta.XR.MRUtilityKit;
using UnityEngine;

namespace Cobot
{
    // Puts WorldAnchor on the robot base frame from the three base plate QR codes (positions from
    // config/world_markers.yaml). Wire OnTrackableAdded and OnTrackableRemoved to the Trackable Added and
    // Trackable Removed events of the MRUK component.
    public class QrAnchor : MonoBehaviour
    {
        [SerializeField] WorldAnchor anchor;
        [Tooltip("Height of the code surface above the table in meters: 0 for the paper sheet, 0.0034 for the printed plate")]
        [SerializeField] float codeHeight = 0f;

        static readonly Dictionary<string, Vector2> CodeCenters = new Dictionary<string, Vector2>
        {
            { "so101-W1", new Vector2(0.0111f, 0.0915f) },
            { "so101-W2", new Vector2(0.0111f, -0.0915f) },
            { "so101-W3", new Vector2(0.1116f, 0f) },
        };

        readonly Dictionary<string, MRUKTrackable> codes = new Dictionary<string, MRUKTrackable>();

        public bool IsCalibrated { get; private set; }

        void Start()
        {
            if (anchor == null)
                anchor = WorldAnchor.Instance;
        }

        public void OnTrackableAdded(MRUKTrackable trackable)
        {
            if (trackable.TrackableType != OVRAnchor.TrackableType.QRCode)
                return;
            var payload = trackable.MarkerPayloadString;
            if (payload == null || !CodeCenters.ContainsKey(payload))
                return;
            codes[payload] = trackable;
            Debug.Log($"QrAnchor: found {payload} ({codes.Count} of {CodeCenters.Count})");
        }

        public void OnTrackableRemoved(MRUKTrackable trackable)
        {
            var payload = trackable.MarkerPayloadString;
            if (payload != null && codes.TryGetValue(payload, out var known) && known == trackable)
                codes.Remove(payload);
        }

        void Update()
        {
            if (anchor == null || codes.Count < CodeCenters.Count)
                return;

            // The middle of W1 and W2 lies on the base x axis, and W3 lies further along it.
            var w1 = codes["so101-W1"].transform.position;
            var w2 = codes["so101-W2"].transform.position;
            var w3 = codes["so101-W3"].transform.position;
            var forward = w3 - (w1 + w2) / 2f;
            forward.y = 0f;
            if (forward.sqrMagnitude < 1e-4f)
                return;
            var rotation = Quaternion.LookRotation(forward, Vector3.up);

            // Each code gives one estimate of the base origin; average them.
            var position = Vector3.zero;
            foreach (var pair in codes)
            {
                var center = CodeCenters[pair.Key];
                position += pair.Value.transform.position - rotation * BaseFrame.ToUnity(center.x, center.y, codeHeight);
            }
            anchor.SetPose(position / codes.Count, rotation);

            if (!IsCalibrated)
                Debug.Log("QrAnchor: robot base frame set from the QR codes");
            IsCalibrated = true;
        }
    }
}
