"""Server-side greeting via KV-cache priming for moshi 0.2.13.

Ports native/generate_kv_shift.py (validated prime-then-free-generate) to the
streaming server, replacing the prior whole-greeting forcing build.

Prime P=12 frames synchronously after the handshake, before any client audio:
row0 text forced to the name spm tokens (pad-3) via on_text_hook; user-stream
rows fed -1 (zero_token); audio rows written -1 with the depformer skipped via
depformer_replace_tokens=-1. Prime output discarded. The hook then auto-disarms
and the model free-generates the greeting. Empty name => no prime => base.
"""

P = 12
TEXT_PADDING_ID = 3


def prefix_ids(spm, name):
    ids = spm.encode(name)[:P]
    row = [TEXT_PADDING_ID] * P
    for i, t in enumerate(ids):
        row[i] = t
    return row


class GreetingPrimer:
    def __init__(self, spm, device):
        self.spm = spm
        self.device = device
        self._prefix = None
        self._idx = 0

    def reset(self, name=""):
        self._idx = 0
        if not name:
            self._prefix = None
            return None
        self._prefix = prefix_ids(self.spm, name)
        return self._prefix

    def hook(self, text_token):
        prefix = self._prefix
        if prefix is None:
            return
        i = self._idx
        if i < len(prefix):
            forced = prefix[i]
            self._idx = i + 1
            if forced is not None and forced >= 0:
                text_token.fill_(int(forced))


def arm_from_request(primer, request, log=None):
    name = request.query.get("name", "")
    try:
        prefix = primer.reset(name)
        if prefix and log is not None:
            log("info", "greeting prime armed name=%r prefix_ids=%s" % (name, prefix))
    except Exception as e:
        if log is not None:
            log("error", "greeting prime failed name=%r: %s" % (name, e))
        primer.reset("")
    return name
