"""Epoch sample and geometry trace, serialized within committed metric history."""
import hashlib
import json


class BatchAudit:
    def __init__(self, expected_names):
        self.expected = set(expected_names)
        self.delivered = []
        self.geometry = []

    def add(self, batch):
        names = list(batch['file'])
        codes = batch['geometry'].tolist()
        if len(names) != len(codes) or any(type(code) is not int or not 0 <= code < 16 for code in codes):
            raise ValueError('Invalid geometry trace')
        self.delivered.extend(names)
        self.geometry.extend(list(pair) for pair in zip(names, codes))

    def finish(self):
        if len(self.delivered) != len(self.expected) or set(self.delivered) != self.expected:
            raise ValueError('Epoch omitted, repeated or added a fit sample')
        def digest(value):
            return hashlib.sha256(json.dumps(value, separators=(',', ':')).encode()).hexdigest()
        return {'draw_order_sha256': digest(self.delivered),
                'geometry_sha256': digest(self.geometry), 'draws': len(self.delivered)}
