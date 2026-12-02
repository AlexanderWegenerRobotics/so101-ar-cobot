"""NTP style clock offset between the Quest and the PC, `offset = quest clock - pc clock`.

Each `ClockSyncReply` gives an offset estimate whose error is at most half its round trip time, so the estimate
used is the one with the smallest round trip among the last `keep` valid replies. Replies with a round trip above
`max_rtt` or a negative one are ignored. The sync counts as lost when no valid reply came for `timeout` seconds.
"""
from collections import deque


class ClockSync:
    def __init__(self, keep=8, max_rtt=0.10, min_samples=3, timeout=5.0):
        self.max_rtt = float(max_rtt)
        self.min_samples = int(min_samples)
        self.timeout = float(timeout)
        self.samples = deque(maxlen=int(keep))
        self.last_rtt = None
        self.last_valid = None
        self.rejected = 0
        self._last_seq = None

    def add(self, reply):
        """Add a reply. Returns True if it was used."""
        if reply.pc_recv is None or (self._last_seq is not None and reply.seq == self._last_seq):
            self.rejected += 1
            return False
        rtt = reply.rtt()
        self.last_rtt = rtt
        if rtt < 0.0 or rtt > self.max_rtt:
            self.rejected += 1
            return False
        self._last_seq = reply.seq
        self.samples.append((rtt, reply.offset(), reply.pc_recv))
        self.last_valid = reply.pc_recv
        return True

    def synced(self, now):
        return (len(self.samples) >= self.min_samples and self.last_valid is not None
                and now - self.last_valid <= self.timeout)

    @property
    def offset(self):
        if not self.samples:
            return None
        return min(self.samples)[1]

    @property
    def offset_rtt(self):
        if not self.samples:
            return None
        return min(self.samples)[0]

    def to_pc(self, quest_time):
        off = self.offset
        return None if off is None or quest_time is None else quest_time - off
