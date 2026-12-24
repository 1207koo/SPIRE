"""Record loaded cameras and actual training resolution coverage."""
from collections import Counter
import json
from pathlib import Path


class CameraManifest:
    def __init__(self, scene, directory):
        self.path = Path(directory) / 'camera_manifest.json'
        self.data = {}
        for split, cameras in [('train', scene.getTrainCameras()), ('test', scene.getTestCameras())]:
            entries = [{'name': c.image_name, 'width': int(c.image_width), 'height': int(c.image_height)} for c in cameras]
            counts = Counter(f"{c['width']}x{c['height']}" for c in entries)
            self.data[split] = {'count': len(entries), 'by_resolution': dict(counts), 'cameras': entries}
        self.used = Counter()
        self.save()

    def record(self, camera):
        self.used[f'{int(camera.image_width)}x{int(camera.image_height)}'] += 1

    def save(self):
        self.data['training_steps_by_resolution'] = dict(self.used)
        self.path.write_text(json.dumps(self.data, indent=2) + '\n')
