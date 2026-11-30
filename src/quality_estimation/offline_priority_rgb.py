"""Raw RGB to offline review priority; no GT reader or vehicle interface."""
from pathlib import Path
import hashlib,time
import cv2,numpy as np,torch
from camera_semantic_perception.geometry import letterbox_bgr
from .offline_priority import OfflineReviewPriority
from .shadow_worker import PersistentReviewScorer
from .selected_region_features import extract_selected_features
from .component_quality import extract_components
from .roi10 import reduce_heads
from .rgb_encoding import jpeg_roundtrip_rgb
from .image_io import decoded_pixel_sha256


class OfflinePriorityRGB:
    def __init__(self,bundle,perception_release,device='cuda',*,external_histograms=False):
        self.priority=OfflineReviewPriority(bundle)
        self.scorer=PersistentReviewScorer(perception_release,{'primary':self.priority.base.root},device)
        if self.priority.identity!=self.scorer.identity:raise ValueError('priority/perception version differs')
        reference=self.priority.environment.spec.get('offline_fit_execution',{})
        self.environment_numpy_reference=reference.get('numpy')
        self.environment_numpy_matches=self.environment_numpy_reference==np.__version__
        self.external_histograms=external_histograms
        if self.priority.policy['component_gate']['grouping']!='global'and not self.environment_numpy_matches and not external_histograms:
            raise ValueError('conditional RGB histograms require the fitting NumPy version; use the verified packed-feature path')
        expected=list(dict.fromkeys(self.priority.columns+self.priority.environment.columns))
        if self.scorer.columns!=expected:raise ValueError('RGB extraction column order differs')

    @torch.inference_mode()
    def score(self,path,*,input_transform,environment_histograms=None):
        source=Path(path);data=source.read_bytes()
        if input_transform not in ['capture-png-jpeg90','camera-jpeg-once']:
            raise ValueError('declare the exact input RGB transform')
        if (input_transform=='camera-jpeg-once'and not data.startswith(b'\xff\xd8')or
            input_transform=='capture-png-jpeg90'and not data.startswith(b'\x89PNG\r\n\x1a\n')):
            raise ValueError('input bytes do not match the declared capture/camera transform')
        if len(data)>8*1024**2:raise ValueError('bounded front-camera image required')
        tick=time.monotonic();bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=(720,1280,3):raise ValueError('fixed1280x720 front-camera RGB required')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if input_transform=='capture-png-jpeg90':
            rgb=jpeg_roundtrip_rgb(rgb,90);bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        image,geometry=letterbox_bgr(bgr,(384,640));tensor=torch.from_numpy(image[None]).to(self.scorer.device)
        drive,mark=self.scorer.perception.model(tensor)
        drivable=drive.argmax(1).cpu().numpy()[0];probability=mark.float().softmax(1).cpu().numpy()[0]
        if self.external_histograms!=(environment_histograms is not None):
            raise ValueError('declared external histogram mode and frame input differ')
        columns=self.scorer.columns
        if self.external_histograms:
            columns=[name for name in columns if name not in self.priority.environment.hist_columns]
        vector=extract_selected_features(rgb,reduce_heads(drivable,probability,geometry),
            self.priority.profile,columns,marking_probability=probability)
        values=dict(zip(columns,vector))
        if self.external_histograms:
            hist=np.asarray(environment_histograms)
            if hist.shape!=(len(self.priority.environment.hist_columns),)or not np.isfinite(hist).all():
                raise ValueError('aligned finite external RGB histogram required')
            values.update(zip(self.priority.environment.hist_columns,hist))
        x=np.array([[values[n]for n in self.priority.columns]],np.float32)
        environment=np.array([[values[n]for n in self.priority.environment.columns]],np.float32)
        objects=extract_components(rgb,probability[:,12:372],self.priority.profile)
        cp=dict(X=objects.X,areas=objects.areas,offsets=np.array([0,len(objects.areas)],np.int64))
        pred=self.priority.predict(x,environment,components=cp)
        return dict(prediction=pred,summary_features=x[0],environment_features=environment[0],
            component_features=objects.X,component_areas=objects.areas,
            prediction_bits=np.packbits(np.isin(probability[:,12:372].argmax(0),[1,2])),
            input_pixel_sha256=decoded_pixel_sha256(rgb),source_image_sha256=hashlib.sha256(data).hexdigest(),
            seconds=time.monotonic()-tick,uses_GT=False,uses_simulator_weather_time=False,
            online_trigger_validated=False,automatic_training_admission=False)
